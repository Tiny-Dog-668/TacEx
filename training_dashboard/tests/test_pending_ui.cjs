"use strict";
const test=require('node:test'), assert=require('node:assert/strict'), fs=require('node:fs'), vm=require('node:vm'), path=require('node:path');
async function page({fail=false,items=[],evaluationJobs=[],deleteError=null}={}) {
 const nodes=new Map(),listeners=[],handlers=new Map(),requests=[],copied=[];
 const document={querySelector(s){if(!nodes.has(s))nodes.set(s,{value:'',textContent:'',innerHTML:'',style:{},showModal(){this.open=true;},close(){this.open=false;}});return nodes.get(s);},querySelectorAll(){return [];},addEventListener(type,fn){if(type==='click')listeners.push(fn);if(!handlers.has(type))handlers.set(type,[]);handlers.get(type).push(fn);}};
 const info={items,scanned_at:1700000000,errors:[]};
 const state={token:"test-token",paused:true,max_parallel:1,jobs:[],catalog:{task_options:[]},now:1700000000};
 const ctx=vm.createContext({document,location:{hash:''},navigator:{clipboard:{async writeText(v){copied.push(v);}}},setInterval(){},setTimeout(){},clearTimeout(){},async fetch(url,options){requests.push({url,...options});if(deleteError&&url.endsWith('/delete'))return {ok:false,json:async()=>({error:deleteError})};if(fail&&url.startsWith('/api/pending'))return {ok:false,json:async()=>({error:'读取失败'})};return {ok:true,json:async()=>url.startsWith('/api/pending')?info:url==='/api/evaluations'?{jobs:evaluationJobs}:state};}});
 for(const name of ['shared.js','evaluations.js'])vm.runInContext(fs.readFileSync(path.join(__dirname,'../static',name),'utf8'),ctx);
 await new Promise(setImmediate);return {nodes,listeners,requests,copied,render(jobs){ctx.renderEvaluationJobs({jobs});},groups(jobs){return JSON.parse(JSON.stringify(ctx.groupEvaluationJobs(jobs)));},async emit(type,event){for(const fn of handlers.get(type)||[])await fn(event);},async click(selector,dataset){for(const fn of listeners)await fn({target:{closest(s){return s===selector?{dataset}:null;}}});}};
}
const row={id:'abc',task_id:'TacEx-Paper-<script>',training_seed:43,timesteps:200000,grid_points:1300,completed_at:1700000000,time_source:'checkpoint_mtime',run_dir:'/run/<new>',checkpoint:'/weight.pt',command:'cd /repo && python evaluate.py',note:'单次评测'};
test('pending model shows run, seed, command and escaped text',async()=>{const {nodes}=await page({items:[row]});const html=nodes.get('#pending-items').innerHTML;assert.match(html,/seed 43/);assert.match(html,/最终权重保存于/);assert.match(html,/&lt;script&gt;/);assert.doesNotMatch(html,/<script>/);assert.match(html,/python evaluate.py/);assert.equal(nodes.get('#pending-count').textContent,1);});
test('copy only writes command to clipboard and never starts a job',async()=>{const p=await page({items:[row]});for(const fn of p.listeners)await fn({target:{closest(selector){return selector==='[data-copy-evaluation]'?{dataset:{copyEvaluation:'abc'}}:null;}}});assert.deepEqual(p.copied,[row.command]);assert.ok(p.requests.every(r=>r.method==='GET'));});
test('empty and failed inventory remain explicit; refresh uses read-only API',async()=>{const p=await page();assert.match(p.nodes.get('#pending-items').innerHTML,/暂无/);await p.nodes.get('#refresh-pending').onclick();assert.ok(p.requests.some(r=>r.url==='/api/pending-evaluations?refresh=1'));const failed=await page({fail:true});assert.match(failed.nodes.get('#pending-status').textContent,/读取失败/);assert.equal(failed.nodes.get('#refresh-pending').disabled,false);});

test('evaluation center excludes budgets below 200000 and retains boundary and larger budgets',async()=>{
 const p=await page({items:[{...row,id:'short',task_id:'TacEx-Paper-short',timesteps:199999},{...row,id:'boundary',task_id:'TacEx-Paper-boundary',timesteps:200000},{...row,id:'long',task_id:'TacEx-Paper-long',timesteps:300000}]});
 const html=p.nodes.get('#pending-items').innerHTML;
 assert.equal(p.nodes.get('#pending-count').textContent,2);
 assert.doesNotMatch(html,/data-copy-evaluation="short"/);
 assert.match(html,/data-copy-evaluation="boundary"/);
 assert.match(html,/data-copy-evaluation="long"/);
});

test('single start posts only server candidate ID with dashboard token',async()=>{
 const p=await page({items:[row]}); await p.click('[data-start-evaluation]',{startEvaluation:'abc'});
 const post=p.requests.find(r=>r.method==='POST');
 assert.equal(post.url,'/api/evaluations');assert.equal(post.headers['X-Dashboard-Token'],'test-token');
 assert.deepEqual(JSON.parse(post.body),{ids:['abc']});
});
test('bulk select submits all eligible IDs once and excludes already scheduled models',async()=>{
 const p=await page({items:[row,{...row,id:'other'}]});
 p.nodes.get('#select-all-evaluations').onchange({target:{checked:true}});
 assert.equal(p.nodes.get('#start-selected-evaluations').textContent,'批量评测（2 个模型，共 10 次）');
 await p.nodes.get('#start-selected-evaluations').onclick();
 assert.deepEqual(JSON.parse(p.requests.find(r=>r.method==='POST').body),{ids:['abc','other']});
 const active=await page({items:[row,{...row,id:'other'}],evaluationJobs:[{id:'job1',candidate_id:'abc',task_id:row.task_id,status:'queued',training_seed:43,grid_points:1300}]});
 active.nodes.get('#select-all-evaluations').onchange({target:{checked:true}});
 assert.equal(active.nodes.get('#start-selected-evaluations').textContent,'批量评测（1 个模型，共 5 次）');
 await active.nodes.get('#start-selected-evaluations').onclick();
 assert.deepEqual(JSON.parse(active.requests.find(r=>r.method==='POST').body),{ids:['other']});
});

test('four selected models display twenty launches and job rows identify each repeat',async()=>{
 const p=await page({items:[row,{...row,id:'two'},{...row,id:'three'},{...row,id:'four'}],evaluationJobs:[{id:'past',candidate_id:'past-model',task_id:row.task_id,status:'succeeded',training_seed:43,grid_points:1300,repeat_index:3,repeat_count:5,completed_trials:1300,success_rate:.8}]});
 p.nodes.get('#select-all-evaluations').onchange({target:{checked:true}});
 assert.equal(p.nodes.get('#start-selected-evaluations').textContent,'批量评测（4 个模型，共 20 次）');
 assert.match(p.nodes.get('#evaluation-jobs').innerHTML,/第 3 \/ 5 次/);
 await p.nodes.get('#start-selected-evaluations').onclick();
 assert.deepEqual(JSON.parse(p.requests.find(r=>r.method==='POST').body),{ids:['abc','two','three','four']});
});

test('running evaluation shows native progress, remaining duration and Beijing finish time',async()=>{
 const p=await page({evaluationJobs:[{id:'active',candidate_id:'active-model',task_id:row.task_id,status:'running',training_seed:43,grid_points:1300,completed_trials:650,repeat_index:2,repeat_count:5,elapsed_seconds:90,eta_seconds:120,estimated_finish_at:1700000120,eta_note:'按近期完成点数估算'}]});
 const html=p.nodes.get('#evaluation-jobs').innerHTML;
 assert.match(html,/<progress max="1300" value="650" aria-label="本次评测进度">50.0%/);
 assert.match(html,/预计剩余 <strong>2 分 0 秒/);
 assert.match(html,/预计结束（北京时间）/);
 assert.match(html,/第 2 \/ 5 次/);
});
test('initializing and queued jobs do not invent an ETA',async()=>{
 const p=await page({evaluationJobs:[{id:'initial',candidate_id:'initial-model',task_id:row.task_id,status:'running',training_seed:43,grid_points:1300,completed_trials:0,eta_seconds:null,estimated_finish_at:null},{id:'waiting',candidate_id:'waiting-model',task_id:row.task_id,status:'queued',training_seed:43,grid_points:1300,completed_trials:0}]});
 const html=p.nodes.get('#evaluation-jobs').innerHTML;
 assert.match(html,/预计剩余 <strong>待估计/);
 assert.match(html,/预计剩余 <strong>等待启动/);
 assert.match(html,/预计结束（北京时间） <strong>—/);
 assert.doesNotMatch(html,/NaN|Infinity|undefined/);
});

function repeats(overrides={}) {
 return Array.from({length:5},(_,i)=>({id:`round-${i+1}`,batch_id:'batch-one',candidate_id:'model-one',
  task_id:'TacEx-Paper-VTP-Cube-v3',checkpoint:'/run/checkpoints/agent_200000.pt',training_seed:43,
  repeat_index:i+1,repeat_count:5,grid_points:1300,completed_trials:0,status:'queued',...overrides}));
}
test('five repeats become one collapsed card with combined progress and complete-run success',async()=>{
 const jobs=repeats();
 Object.assign(jobs[0],{status:'succeeded',completed_trials:1300,successes:1040,trials:1300,success_rate:.8,elapsed_seconds:100});
 Object.assign(jobs[1],{status:'succeeded',completed_trials:1300,successes:780,trials:1300,success_rate:.6,elapsed_seconds:100});
 Object.assign(jobs[2],{status:'running',completed_trials:650,elapsed_seconds:50,eta_seconds:50,estimated_finish_at:1700000050});
 const p=await page({evaluationJobs:jobs}),html=p.nodes.get('#evaluation-jobs').innerHTML;
 assert.equal(p.nodes.get('#evaluation-job-count').textContent,1);
 assert.equal((html.match(/<article /g)||[]).length,1);
 assert.match(html,/已完成 2 \/ 5 次/);assert.match(html,/70.00%/);
 assert.match(html,/<progress max="6500" value="3250" aria-label="本组评测进度">50.0%/);
 assert.match(html,/本组预计剩余 <strong>4 分 10 秒/);
 assert.equal((html.match(/data-evaluation-log=/g)||[]).length,5);
 assert.equal((html.match(/data-cancel-evaluation=/g)||[]).length,2);
 assert.match(html,/<details class="evaluation-details" data-evaluation-details="batch-one" >/);
});
test('four model requests render four environment cards, and different batches stay separate',async()=>{
 const jobs=Array.from({length:4},(_,i)=>repeats({batch_id:`batch-${i}`,candidate_id:`model-${i}`,training_seed:i,checkpoint:`/run${i}/agent.pt`})).flat();
 const p=await page({evaluationJobs:jobs});
 assert.equal(p.nodes.get('#evaluation-job-count').textContent,4);
 assert.equal((p.nodes.get('#evaluation-jobs').innerHTML.match(/<article /g)||[]).length,4);
 const legacy={...jobs[0],id:'legacy'};delete legacy.batch_id;delete legacy.repeat_count;
 p.render([...jobs,legacy]);assert.equal(p.nodes.get('#evaluation-job-count').textContent,5);
});
test('failed and cancelled repeats remain explicit without depressing completed success rate',async()=>{
 const jobs=repeats({status:'cancelled'});
 Object.assign(jobs[0],{status:'succeeded',completed_trials:1300,successes:1040,trials:1300,success_rate:.8});
 Object.assign(jobs[1],{status:'failed',completed_trials:100,error:'<bad failure>'});
 const p=await page({evaluationJobs:jobs}),html=p.nodes.get('#evaluation-jobs').innerHTML;
 assert.match(html,/已完成 1 \/ 5 次/);assert.match(html,/失败 1 次/);assert.match(html,/取消 3 次/);
 assert.match(html,/80.00%/);assert.match(html,/&lt;bad failure&gt;/);assert.doesNotMatch(html,/<bad failure>/);
 assert.match(html,/失败与取消项不计入成功率/);assert.match(html,/value="1400"/);
 const empty=await page({evaluationJobs:repeats({status:'failed'})});
 assert.match(empty.nodes.get('#evaluation-jobs').innerHTML,/等待完整评测结果/);
});
test('details remain expanded across polling and can collapse again',async()=>{
 const jobs=repeats(),p=await page({evaluationJobs:jobs});
 await p.emit('toggle',{target:{dataset:{evaluationDetails:'batch-one'},open:true}});
 jobs[0].completed_trials=1;p.render(jobs);
 assert.match(p.nodes.get('#evaluation-jobs').innerHTML,/data-evaluation-details="batch-one" open/);
 await p.emit('toggle',{target:{dataset:{evaluationDetails:'batch-one'},open:false}});
 jobs[0].completed_trials=2;p.render(jobs);
 assert.doesNotMatch(p.nodes.get('#evaluation-jobs').innerHTML,/data-evaluation-details="batch-one" open/);
});
test('group ETA waits for samples and pauses when the active round has stale progress',async()=>{
 const jobs=repeats();Object.assign(jobs[0],{status:'running',elapsed_seconds:50,eta_seconds:null,estimated_finish_at:null,eta_note:'进度暂未更新'});
 const p=await page({evaluationJobs:jobs}),group=p.groups(jobs)[0];
 assert.equal(group.eta_seconds,null);assert.equal(group.estimated_finish_at,null);
 assert.match(p.nodes.get('#evaluation-jobs').innerHTML,/本组预计剩余 <strong>待估计/);
 assert.match(p.nodes.get('#evaluation-jobs').innerHTML,/进度暂未更新/);
});
test('expanded repeat actions still address the individual log and queued cancellation',async()=>{
 const p=await page({evaluationJobs:repeats()});
 await p.click('[data-evaluation-log]',{evaluationLog:'round-2'});
 assert.ok(p.requests.some(r=>r.url==='/api/evaluations/round-2/log'));
 assert.match(p.nodes.get('#evaluation-log-title').textContent,/第 2 \/ 5 次/);
 await p.click('[data-cancel-evaluation]',{cancelEvaluation:'round-4'});
 assert.ok(p.requests.some(r=>r.url==='/api/evaluations/round-4/cancel'&&r.method==='POST'));
});

test('historical failure shows server traceback detail instead of secondary missing summary',async()=>{
 const jobs=repeats({status:'failed',error:'No such file: summary.json',failure_detail:'训练源码版本不兼容：<source error>'});
 const p=await page({evaluationJobs:jobs}),html=p.nodes.get('#evaluation-jobs').innerHTML;
 assert.match(html,/训练源码版本不兼容：&lt;source error&gt;/);
 assert.doesNotMatch(html,/No such file: summary.json|<source error>/);
});

test('only fully failed evaluation groups show the delete button',async()=>{
 const p=await page({evaluationJobs:repeats({status:'failed'})});
 assert.match(p.nodes.get('#evaluation-jobs').innerHTML,/data-delete-evaluation-group="batch-one"/);
 for(const state of ['running','queued','succeeded','cancelled']) {
  const jobs=repeats({status:'failed'});jobs[0].status=state;p.render(jobs);
  assert.doesNotMatch(p.nodes.get('#evaluation-jobs').innerHTML,/data-delete-evaluation-group=/);
 }
});
test('delete posts the batch ID with token and removes just that failed card',async()=>{
 const jobs=[...repeats({status:'failed'}),...repeats({batch_id:'other-batch',candidate_id:'other-model'})];
 const p=await page({evaluationJobs:jobs});
 await p.click('[data-delete-evaluation-group]',{deleteEvaluationGroup:'batch-one'});
 const post=p.requests.find(r=>r.method==='POST');
 assert.equal(post.url,'/api/evaluations/batch-one/delete');
 assert.equal(post.headers['X-Dashboard-Token'],'test-token');
 assert.deepEqual(JSON.parse(post.body),{});
 assert.equal(p.nodes.get('#evaluation-job-count').textContent,1);
 assert.doesNotMatch(p.nodes.get('#evaluation-jobs').innerHTML,/data-evaluation-details="batch-one"/);
 assert.match(p.nodes.get('#evaluation-jobs').innerHTML,/data-evaluation-details="other-batch"/);
 assert.match(p.nodes.get('#toast').textContent,/模型和日志保留/);
});
test('failed delete retains the card and shows the server error',async()=>{
 const p=await page({evaluationJobs:repeats({status:'failed'}),deleteError:'评测进程尚未退出'});
 await p.click('[data-delete-evaluation-group]',{deleteEvaluationGroup:'batch-one'});
 assert.equal(p.nodes.get('#evaluation-job-count').textContent,1);
 assert.match(p.nodes.get('#evaluation-jobs').innerHTML,/data-delete-evaluation-group="batch-one"/);
 assert.equal(p.nodes.get('#toast').textContent,'评测进程尚未退出');
});
