"use strict";
if (location.hash === "#leaderboard") location.replace("/leaderboard");
if (location.hash === "#history") location.replace("/history");
if (location.hash === "#pending-evaluations") location.replace("/evaluations");
const $ = (selector) => document.querySelector(selector);
let state = null, editing = null, detailId = null, formRequest = 0, busy = false, autoName = "", parallelSaving = false;
const names = {queued:"等待训练", starting:"正在启动", running:"训练中", verifying:"校验权重", succeeded:"已完成", failed:"失败", cancelled:"已移除", stop_requested:"等待停止", stopped:"已停止"};
const active = new Set(["starting","running","verifying","stop_requested"]);
const percent = (n) => n == null ? "—" : (n * 100).toFixed(1) + "%";
const date = (t) => t ? new Date(t * 1000).toLocaleString("zh-CN", {timeZone:"Asia/Shanghai",month:"2-digit",day:"2-digit",hour:"2-digit",minute:"2-digit"}) : "—";
function estimatedFinish(job, now) {
  if (job.status === "verifying") return "正在校验";
  if (job.status === "stop_requested") return "等待停止";
  const {eta_seconds: remaining, updated_at: sampledAt} = job.metrics || {};
  if (!Number.isFinite(remaining) || remaining < 0 || !Number.isFinite(sampledAt)) return "待估计";
  // ETA is measured at the actual progress sample, not each browser poll.
  // Anchoring it there keeps the finish time stable between sparse log writes.
  const finish = sampledAt + remaining;
  return finish < now ? "待更新" : date(finish);
}
const status = (j) => `<span class="status ${escapeHTML(j.status)}">${names[j.status] || escapeHTML(j.status)}</span>`;
const title = (j) => `<div class="job-name">${escapeHTML(j.config.name)}</div><div class="job-task">${escapeHTML(j.config.task)}</div>`;
function render() {
  const jobs=state.jobs, current=jobs.filter(j=>active.has(j.status)), queue=jobs.filter(j=>j.status==="queued").sort((a,b)=>a.position-b.position);
  $("#stat-running").textContent=current.length;$("#stat-queued").textContent=queue.length;
  $("#stat-running-note").textContent=current.some(j=>!j.managed)?"已接入现有训练，仅监控":current.length?"面板启动的训练":"工作站当前空闲";
  $("#nav-count").textContent=queue.length;$("#queue-count").textContent=queue.length;$("#current-count").textContent=current.length ? `${current.length} 个活跃任务` : "暂无运行任务";
  $("#stat-mode").textContent=state.paused?"已暂停":"自动接续";$("#stat-mode").style.color=state.paused?"var(--amber)":"var(--accent)";
  if (!parallelSaving) $("#max-parallel").value=String(state.max_parallel || 1);
  $("#queue-description").textContent=state.exclusive_gpu ? "Cylinder 任务独占 GPU，其他训练与评测等待。" : state.evaluation_reserved ? "评测已预留名额：最多同时运行 1 个训练和 1 个评测。" : `${state.max_parallel === 2 ? "双开：最多同时训练 2 个任务" : "单开：最多同时训练 1 个任务"}，按队列顺序补充空位。`;
  $("#parallel-hint").textContent=state.exclusive_gpu ? "Cylinder 结束后恢复所选上限；暂停队列不会停止当前任务。" : state.evaluation_reserved ? "评测结束后恢复所选训练上限；已有双训练继续，空出名额后启动评测。" : "已有训练与权重校验占用名额；Cylinder 任务独占 GPU，其他任务可按所选上限并行。";
  $("#stat-mode-note").textContent=state.paused?"当前训练继续运行":`最多 ${state.effective_max_parallel || state.max_parallel || 1} 个训练 · 空位自动接续`;$("#toggle-queue").textContent=state.paused?"▶ 开启自动接续":"Ⅱ 暂停队列";
  $("#notice").textContent=state.notice;$("#connection").textContent=state.worker_error?"调度异常，请查看提示":"已连接 · 本地数据持久化";
  $("#current-jobs").innerHTML=current.length?current.map(j=>{const m=j.metrics||{},step=m.step||0,target=j.config.timesteps,p=Math.min(100,100*step/target);return `<article class="current-card"><div class="job-top"><div>${title(j)}<div class="badges"><span class="badge">seed ${number(j.config.seed)}</span><span class="badge">${number(j.config.num_envs)} 个环境</span><span class="badge">${j.managed?"面板调度":"已有训练 · 仅监控"}</span><span class="badge">PID ${j.pid||"—"}</span></div></div>${status(j)}</div><div class="progress-label"><span>${number(step)} / ${number(target)} 步</span><b>${p.toFixed(1)}<small>%</small></b></div><div class="progress-track"><div class="progress-fill" data-progress="${p}"></div></div><div class="metrics"><div class="metric"><span>已用时间</span><strong>${duration(j.elapsed_seconds)}</strong><small>${date(j.started_at)} 开始</small></div><div class="metric"><span>预计剩余</span><strong>${j.status==="verifying"?"正在校验":duration(m.eta_seconds)}</strong><small>${m.rate?m.rate.toFixed(2)+" 策略步 / 秒":"等待足够的进度采样"}</small></div><div class="metric"><span>预计结束时间</span><strong class="estimated-finish">${estimatedFinish(j,state.now)}</strong><small>北京时间 · 按训练进度估计</small></div><div class="metric"><span>训练累计成功率</span><strong>${percent(m.success_cumulative)}</strong><small>训练回合统计，非固定点评测</small></div><div class="metric"><span>最近窗口成功率</span><strong>${percent(m.success_window)}</strong><small>${m.reward_mean==null?"需控制台日志支持":"窗口平均奖励 "+m.reward_mean.toFixed(3)}</small></div></div><div class="current-foot"><span class="muted">${m.updated_at?"日志更新于 "+date(m.updated_at)+" · "+duration(j.metrics_age_seconds)+"前":"等待初始化或首条 TensorBoard 日志"}</span><div class="row-actions"><button class="text-button" data-action="details" data-id="${j.id}">查看详情 / 日志 ↗</button>${j.managed&&j.status!=="verifying"?`<button class="text-button danger" data-action="${j.status==="stop_requested"?"terminate":"stop"}" data-id="${j.id}">${j.status==="stop_requested"?"强制终止":"停止训练"}</button>`:""}</div></div>${m.metrics_note?`<p class="error-inline">${escapeHTML(m.metrics_note)}</p>`:""}</article>`;}).join(""):'<div class="empty">暂无运行中的 Paper 训练。已有训练启动后会自动接入监控。</div>';
  document.querySelectorAll("[data-progress]").forEach(el=>el.style.width=el.dataset.progress+"%");
  $("#queue-body").innerHTML=queue.map((j,i)=>`<tr><td class="order-number">${String(i+1).padStart(2,"0")}</td><td>${title(j)}</td><td>seed ${j.config.seed}<br>${number(j.config.num_envs)} env · ${number(j.config.timesteps)} 步</td><td>${duration(j.estimated_duration_seconds)}${j.estimated_duration_seconds?'<div class="job-task">手动估计</div>':''}</td><td><div class="row-actions"><button class="icon" title="上移" aria-label="上移" data-action="up" data-id="${j.id}">↑</button><button class="icon" title="下移" aria-label="下移" data-action="down" data-id="${j.id}">↓</button><button class="text-button" data-action="edit" data-id="${j.id}">编辑</button><button class="text-button danger" data-action="cancel" data-id="${j.id}">移除</button></div></td></tr>`).join("");$("#queue-empty").hidden=queue.length>0;$(".queue .table-scroll").hidden=queue.length===0;
  $("#updated").textContent="同步于 "+date(state.now);
}
async function refresh(){if(busy)return;busy=true;try{state=await api("/api/state");token=state.token;render();}catch(e){$("#connection").textContent="连接中断，正在重试";$("#notice").textContent="无法连接面板服务。关闭网页不会停止训练；请确认服务仍在运行。";}finally{busy=false;}}
let gpuBusy = false;
const gpuNumber = (value, unit="", digits=0) => Number.isFinite(value) ? `${value.toLocaleString("zh-CN", {maximumFractionDigits:digits})}${unit}` : "—";
function renderGpu(info) {
  const devices=info.gpus || [], stale=info.status === "error";
  const readable=devices.length && devices.every(g=>Number.isFinite(g.memory_used_mib)&&Number.isFinite(g.memory_total_mib));
  const used=readable?devices.reduce((sum,g)=>sum+g.memory_used_mib,0)/1024:null;
  const total=readable?devices.reduce((sum,g)=>sum+g.memory_total_mib,0)/1024:null;
  $("#gpu-summary-memory").textContent=devices.length?`${gpuNumber(used,"",1)} / ${gpuNumber(total," GiB",1)}`:info.status==="loading"?"—":"不可用";
  const utilization=devices.map(g=>g.gpu_util_percent).filter(Number.isFinite);
  const temperatures=devices.map(g=>g.temperature_c).filter(Number.isFinite);
  const detail=`${devices.length>1?`${devices.length} 卡 · 最高利用率`:"GPU"} ${gpuNumber(utilization.length?Math.max(...utilization):null,"%")} · ${gpuNumber(temperatures.length?Math.max(...temperatures):null," °C")}`;
  $("#gpu-summary-note").textContent=devices.length?`${detail}${stale?" · 上次读数":""}`:info.status==="loading"?"正在读取…":"点击详情查看原因";
  $("#gpu-summary-memory").title=devices.map(g=>g.name).join(" / ");
  const expanded=new Set([...document.querySelectorAll(".gpu-processes[open]")].map(el=>el.dataset.gpuUuid));
  $("#gpu-updated").textContent=info.updated_at ? `${stale?"上次成功采样":"采样于"} ${new Date(info.updated_at*1000).toLocaleString("zh-CN", {timeZone:"Asia/Shanghai",month:"2-digit",day:"2-digit",hour:"2-digit",minute:"2-digit",second:"2-digit",hour12:false})}` : "尚无采样";
  $("#gpu-message").textContent=stale ? `${info.error || "GPU 采样失败"}${devices.length?"；下方保留上次读数。":""}` :
    info.status === "loading" ? "正在读取 NVIDIA GPU…" : !devices.length ? "未检测到 NVIDIA GPU。" :
    info.process_error ? `整卡读数已更新；计算进程信息不可用：${info.process_error}` :
    "整卡显存包含训练、图形和其他进程；下方仅列计算进程。";
  $("#gpu-cards").innerHTML=devices.map(g=>{
    const used=g.memory_used_mib, total=g.memory_total_mib;
    const ratio=Number.isFinite(used)&&Number.isFinite(total)&&total>0 ? Math.max(0,Math.min(100,used/total*100)) : null;
    const processes=(g.processes || []).map(p=>{
      const job=state?.jobs.find(j=>active.has(j.status)&&j.pid===p.pid);
      return `<tr><td>${gpuNumber(p.pid)}</td><td>${escapeHTML(job?.config.name || p.name)}${job?`<small>${escapeHTML(p.name)}</small>`:""}</td><td>${gpuNumber(p.memory_used_mib," MiB")}</td></tr>`;
    }).join("");
    return `<article class="gpu-card${stale?" gpu-stale":""}"><div class="gpu-card-head"><strong>GPU ${gpuNumber(g.index)} · ${escapeHTML(g.name)}</strong><span>驱动 ${escapeHTML(g.driver)} · ${escapeHTML(g.pstate)}</span></div><div class="gpu-memory"><span>显存占用</span><strong>${gpuNumber(used)} / ${gpuNumber(total)} MiB</strong><span>${gpuNumber(ratio,"%",1)}</span></div><div class="progress-track gpu-memory-track"><div class="progress-fill" data-gpu-progress="${ratio ?? 0}"></div></div><div class="gpu-stats"><div><span>可用显存</span><strong>${gpuNumber(g.memory_free_mib," MiB")}</strong></div><div><span>GPU 利用率</span><strong>${gpuNumber(g.gpu_util_percent,"%")}</strong></div><div><span>显存读写利用率</span><strong>${gpuNumber(g.memory_util_percent,"%")}</strong></div><div><span>温度</span><strong>${gpuNumber(g.temperature_c," °C")}</strong></div><div><span>功耗 / 上限</span><strong>${gpuNumber(g.power_w,"",1)} / ${gpuNumber(g.power_limit_w," W",1)}</strong></div><div><span>风扇转速</span><strong>${gpuNumber(g.fan_percent,"%")}</strong></div></div><details class="gpu-processes" data-gpu-uuid="${escapeHTML(g.uuid || String(g.index))}"${expanded.has(g.uuid || String(g.index))?" open":""}><summary>计算进程 · ${info.process_error?"不可用":`${(g.processes || []).length} 个`}</summary>${info.process_error?'<p>本次未能读取计算进程。</p>':processes?`<div class="table-scroll"><table><thead><tr><th>PID</th><th>进程 / 训练任务</th><th>显存</th></tr></thead><tbody>${processes}</tbody></table></div>`:'<p>当前未报告计算进程。</p>'}</details></article>`;
  }).join("");
  document.querySelectorAll("[data-gpu-progress]").forEach(el=>el.style.width=el.dataset.gpuProgress+"%");
}
async function refreshGpu() {
  if(gpuBusy)return;
  gpuBusy=true;
  try {renderGpu(await api("/api/gpu"));}
  catch(e) {$("#gpu-summary-note").textContent="更新失败 · 已有读数可能过期";$("#gpu-message").textContent=`GPU 状态更新失败：${e.message}；已有读数可能已过期。`;}
  finally {gpuBusy=false;}
}
function fill(config) {
  const form = $("#job-form");
  for (const [key, value] of Object.entries(config)) if (form.elements[key]) form.elements[key].value = value ?? "";
  if ("task" in config && "occlusion_predictor" in config) {
    const entry = taskChoices().find(t => t.id === config.task);
    const need = entry?.needs_predictor;
    const spatial = entry?.method === "vtp_dual_pretrained" ? "A2 · 冻结预训练视觉和预训练 1×1 触觉 CNN" :
      entry?.method === "vtp_visual_pretrained_spatial" ? "B1 · 冻结预训练视觉和随机 4×4 触觉 CNN" :
      entry?.method === "vtp_dual_pretrained_spatial" ? "B2 · 冻结预训练视觉和预训练 4×4 触觉 CNN" : "";
    $("#encoder-status").textContent = spatial ? spatial + (config.encoder_artifact ? "，已匹配。" : "，缺少权重。") :
      entry?.modality === "P" ? "编码器：此任务不使用图像编码器。" :
      config.encoder_artifact ? "编码器：保留此排队任务已选定的冻结权重。" :
      "编码器：统一固定初始化，各物体共用相同权重；不随训练种子变化。";
    $("#predictor-status").textContent = !need ? "遮挡预测器：此任务无需使用。" :
      config.occlusion_predictor ? `遮挡预测器：已匹配 ${entry.object}。` :
      `遮挡预测器：${entry.object} 尚未就绪。`;
    $("#artifact-source").textContent = [config.encoder_artifact ? `编码器：${config.encoder_artifact}` :
      spatial ? "尚未匹配所需预训练权重" : entry?.modality === "P" ? "无图像编码器" : "视觉：ImageNet ResNet18；触觉：固定种子 43（按任务所需模态启用）。",
      need ? `预测器：${config.occlusion_predictor || "未找到"}` : "无需预测器"].join("\n");
  }
}

const taskChoices = () => state?.catalog.task_options || [];
function pickerOptions(selector, entries, wanted) {
  const el = $(selector);
  el.innerHTML = entries.map(([value, label]) => `<option value="${escapeHTML(value)}">${escapeHTML(label)}</option>`).join("");
  el.value = entries.some(([value]) => value === wanted) ? wanted : entries[0]?.[0] || "";
  el.disabled = entries.length < 2;
}

function renderTaskSearch() {
  const search = $("#task-search").value.trim().toLowerCase();
  const matches = taskChoices().filter(t => [t.id, t.method_label, t.object_label, t.vision_label].join(" ").toLowerCase().includes(search));
  $("#task-select").innerHTML = '<option value="">请选择匹配的环境 ID</option>' + matches.map(t => `<option value="${escapeHTML(t.id)}">${escapeHTML(t.id)}</option>`).join("");
  $("#task-select").value = matches.some(t => t.id === $("#selected-task").value) ? $("#selected-task").value : "";
  $("#task-search-count").textContent = `${matches.length} 个匹配环境；选择后会同步上方选项。`;
}

function selectTask(task, reloadDefaults = true, initialize = false) {
  const entry = taskChoices().find(t => t.id === task);
  if (!entry) return;
  const methods = [...new Map(taskChoices().map(t => [t.method, t.method_label]))];
  pickerOptions("#method-select", methods, entry.method);
  const sameMethod = taskChoices().filter(t => t.method === entry.method);
  const objects = [...new Map(sameMethod.map(t => [t.object, t.object_label]))];
  const order = {Cube: 0, Cuboid: 1, Cylinder: 2};
  objects.sort((a, b) => (order[a[0]] ?? 9) - (order[b[0]] ?? 9));
  pickerOptions("#object-select", objects, entry.object);
  const sameObject = sameMethod.filter(t => t.object === entry.object);
  pickerOptions("#vision-select", [...new Map(sameObject.map(t => [t.vision, t.vision_label]))], entry.vision);
  $("#selected-task").value = entry.id;
  $("#resolved-task-id").textContent = entry.id;
  const restricted = sameMethod.length === 1 ? `当前仅注册 ${entry.object}＋${entry.vision_label}。` : "";
  $("#task-picker-hint").textContent = restricted + (entry.needs_predictor ? "遮挡预测器按物体自动匹配。" : "无需遮挡预测器。");
  renderTaskSearch();
  if (reloadDefaults) return loadDefaults(entry.id, initialize);
}

function selectCombination() {
  const sameMethod = taskChoices().filter(t => t.method === $("#method-select").value);
  const object = sameMethod.some(t => t.object === $("#object-select").value) ? $("#object-select").value :
    sameMethod.find(t => t.object === "Cuboid")?.object || sameMethod[0]?.object;
  const candidates = sameMethod.filter(t => t.object === object);
  const chosen = candidates.find(t => t.vision === $("#vision-select").value) ||
    candidates.find(t => t.vision === "Downsample32") || candidates[0];
  if (chosen) selectTask(chosen.id);
}

async function loadDefaults(task, initialize = false) {
  const request = ++formRequest;
  $("#submit-job").disabled = true;
  $("#form-error").textContent = "";
  $("#predictor-status").textContent = "正在匹配训练资源…";
  let loaded = false;
  try {
    const cfg = await api("/api/defaults?task=" + encodeURIComponent(task));
    if (request !== formRequest) return;
    const form = $("#job-form"), previousName = form.elements.name.value;
    const preserved = Object.fromEntries(["seed", "num_envs", "timesteps", "estimate_minutes"].map(key => [key, form.elements[key].value]));
    const keepName = !initialize && previousName && previousName !== autoName;
    fill(cfg);
    if (!initialize) fill(preserved);
    autoName = task.replace("TacEx-Paper-", "");
    form.elements.name.value = keepName ? previousName : autoName;
    loaded = cfg.artifacts_ready !== false;
    $("#form-error").textContent = cfg.artifact_error || "";
  } catch (error) {
    if (request === formRequest) $("#form-error").textContent = error.message;
  } finally {
    if (request === formRequest) $("#submit-job").disabled = !loaded;
  }
}

async function openForm(job = null) {
  if (!state) return;
  ++formRequest;
  editing = job?.id || null;
  autoName = job ? job.config.task.replace("TacEx-Paper-", "") : "";
  $("#job-form").reset();
  $(".task-search").open = false;
  $("#form-error").textContent = "";
  $("#form-title").textContent = job ? "编辑排队任务" : "添加训练任务";
  $("#submit-job").textContent = job ? "保存修改" : "加入队列";
  $("#submit-job").disabled = true;
  $("#job-dialog").showModal();
  $("#job-form .form-body").scrollTop = 0;
  if (!taskChoices().length) { $("#form-error").textContent = "任务目录尚未加载，请刷新面板。"; return; }
  if (job) {
    if (!taskChoices().some(t => t.id === job.config.task)) { $("#form-error").textContent = "此任务不在当前注册表中。"; return; }
    selectTask(job.config.task, false);
    fill({...job.config, artifact_mode: job.config.artifact_mode || "explicit"});
    if (job.config.artifact_mode === "auto") await loadDefaults(job.config.task);
    else $("#submit-job").disabled = false;
  } else {
    const initial = taskChoices().find(t => t.method === "baseline_vtp" && t.object === "Cuboid" && t.vision === "Downsample32") || taskChoices()[0];
    await selectTask(initial.id, true, true);
  }
}
async function details(id){detailId=id;const job=state.jobs.find(j=>j.id===id);if(!job)return;$("#details-name").textContent=job.config.name;$("#details-info").textContent=[`状态：${names[job.status]}　seed：${job.config.seed}　环境数：${job.config.num_envs}`,`目录：${job.run_dir||"尚未生成"}`,`最终权重：${job.checkpoint||"尚未校验"}`,`错误：${job.error||"无"}`].join("\n");$("#details-command").textContent=job.command;if(!$("#details-dialog").open)$("#details-dialog").showModal();await loadLog();}
async function loadLog(){try{const id=detailId;const log=await api("/api/log/"+id);if(detailId===id){$("#details-log").textContent=log.text;$("#details-log").scrollTop=$("#details-log").scrollHeight;}}catch(e){toast(e.message);}}
$("#gpu-details-open").onclick=()=>{if(!$("#gpu-dialog").open)$("#gpu-dialog").showModal();};
$("#add-job").onclick=()=>openForm();$("#add-empty").onclick=()=>openForm();$("#task-select").onchange=e=>selectTask(e.target.value);
$("#task-search").oninput=renderTaskSearch;
$("#refresh-artifacts").onclick=()=>loadDefaults($("#selected-task").value);
for (const id of ["method", "object", "vision"]) $("#"+id+"-select").onchange=selectCombination;
document.querySelectorAll("[data-preset]").forEach(b=>b.onclick=()=>{
  const method = {VTP:"baseline_vtp", "VTP-NoAlpha":"vtp_noalpha", "VTP-NoGRU":"vtp_nogru"}[b.dataset.preset];
  const entry = taskChoices().find(t => t.method === method && t.object === "Cuboid" && t.vision === "Downsample32");
  if (entry) selectTask(entry.id);
});
document.querySelectorAll(".close-dialog").forEach(b=>b.onclick=()=>b.closest("dialog").close());
$("#max-parallel").onchange=async e=>{
  const select=e.target, previous=state.max_parallel || 1;
  parallelSaving=true;select.disabled=true;
  try {
    const result=await api("/api/queue/settings","PUT",{max_parallel:Number(select.value)});
    state.max_parallel=result.max_parallel;
    toast(result.max_parallel===2?"已选择双开，最多同时运行两个训练任务":"已选择单开，当前运行任务继续");
  } catch(e) {select.value=String(previous);toast(e.message);}
  finally {parallelSaving=false;select.disabled=false;await refresh();}
};
$("#toggle-queue").onclick=async()=>{try{await api("/api/queue/"+(state.paused?"start":"pause"),"POST");await refresh();}catch(e){toast(e.message);}};
$("#job-form").onsubmit=async e=>{e.preventDefault();const button=$("#submit-job");button.disabled=true;try{const data=Object.fromEntries(new FormData(e.target));await api(editing?"/api/jobs/"+editing:"/api/jobs",editing?"PUT":"POST",data);$("#job-dialog").close();toast(editing?"排队任务已更新":"实验已加入队列");await refresh();}catch(e){$("#form-error").textContent=e.message;}finally{button.disabled=false;}};
document.addEventListener("click",async e=>{const b=e.target.closest("[data-action]");if(!b)return;const {action,id}=b.dataset, job=state.jobs.find(j=>j.id===id);if(action==="details")return details(id);if(action==="edit")return openForm(job);if(action==="retry"&&!confirm("将此实验从头重新训练并加入队列？原 run 和权重会保留。"))return;if(["stop","terminate"].includes(action)&&!confirm(action==="stop"?"停止此训练并暂停队列？已保存的周期权重会保留，之后不会自动续训。":"向该训练进程组发送终止信号？尚未保存的训练进度会丢失。"))return;try{await api(`/api/jobs/${id}/${action}`,"POST");await refresh();}catch(e){toast(e.message);}});
$("#refresh-log").onclick=loadLog;$("#copy-command").onclick=async()=>{try{await navigator.clipboard.writeText($("#details-command").textContent);toast("训练命令已复制");}catch(e){toast("复制失败，请手动选中命令复制");}};
refresh();refreshGpu();setInterval(refresh,3000);setInterval(refreshGpu,3000);
