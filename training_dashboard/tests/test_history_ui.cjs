"use strict";
const test=require('node:test'), assert=require('node:assert/strict'), fs=require('node:fs'), vm=require('node:vm'), path=require('node:path');
async function page(confirmed=true){
 const nodes=new Map(),listeners=[],requests=[];
 const document={querySelector(s){if(!nodes.has(s))nodes.set(s,{textContent:'',innerHTML:'',style:{},open:false,showModal(){this.open=true;}});return nodes.get(s);},querySelectorAll(){return [];},addEventListener(type,fn){listeners.push(fn);}};
 const jobs=['running','succeeded','failed','cancelled','stopped','queued'].map((status,i)=>({id:String(i),status,config:{name:'<model>',task:'test-task',seed:42,num_envs:128},finished_at:i,started_at:1,elapsed_seconds:10,command:'python train.py',run_dir:'/run'}));
 const state={jobs,token:'test-token',now:1700000000};
 const ctx=vm.createContext({document,confirm:()=>confirmed,navigator:{},setInterval(){},setTimeout(){},clearTimeout(){},async fetch(url,options){requests.push({url,...options});return {ok:true,json:async()=>url.startsWith('/api/log/')?{text:'saved log'}:state};}});
 for(const name of ['shared.js','history.js'])vm.runInContext(fs.readFileSync(path.join(__dirname,'../static',name),'utf8'),ctx);
 await new Promise(setImmediate);
 return {nodes,requests,async click(action,id='1'){for(const fn of listeners)await fn({target:{closest:()=>({dataset:{historyAction:action,id}})}});}};
}
test('history only displays terminal jobs and escapes names',async()=>{const p=await page();assert.equal(p.nodes.get('#history-count').textContent,'4 条记录');assert.match(p.nodes.get('#history-body').innerHTML,/&lt;model&gt;/);assert.doesNotMatch(p.nodes.get('#history-body').innerHTML,/data-id="0"|data-id="5"/);assert.ok(p.requests.every(r=>r.method==='GET'));});
test('details fetches saved log and displays training command',async()=>{const p=await page();await p.click('details');assert.equal(p.nodes.get('#details-command').textContent,'python train.py');assert.equal(p.nodes.get('#details-log').textContent,'saved log');assert.equal(p.nodes.get('#details-dialog').open,true);});
test('retry requires confirmation and posts with dashboard token',async()=>{const p=await page();await p.click('retry');const post=p.requests.find(r=>r.method==='POST');assert.equal(post.url,'/api/jobs/1/retry');assert.equal(post.headers['X-Dashboard-Token'],'test-token');const no=await page(false);await no.click('retry');assert.ok(no.requests.every(r=>r.method==='GET'));});
