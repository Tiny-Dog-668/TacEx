"use strict";
const $ = selector => document.querySelector(selector);
const date = t => t ? new Date(t * 1000).toLocaleString("zh-CN", {timeZone:"Asia/Shanghai",month:"2-digit",day:"2-digit",hour:"2-digit",minute:"2-digit"}) : "—";
let pendingBusy = false, pendingRows = [], pendingSignature = "", evaluationJobs = [], submitting = false, pendingInfo = null;
const selectedEvaluations = new Set();
const liveEvaluationStates = new Set(["queued", "starting", "running"]);
const scheduled = id => evaluationJobs.some(job => job.candidate_id === id && liveEvaluationStates.has(job.status));
function updateEvaluationSelection() {
  const rows = pendingRows.filter(row => !scheduled(row.id));
  for (const id of selectedEvaluations) if (!rows.some(row => row.id === id)) selectedEvaluations.delete(id);
  $("#start-selected-evaluations").textContent = `批量评测（${selectedEvaluations.size} 个模型，共 ${selectedEvaluations.size * 5} 次）`;
  $("#start-selected-evaluations").disabled = submitting || !selectedEvaluations.size;
  $("#select-all-evaluations").checked = rows.length > 0 && rows.every(row => selectedEvaluations.has(row.id));
  $("#select-all-evaluations").indeterminate = selectedEvaluations.size > 0 && selectedEvaluations.size < rows.length;
  $("#select-all-evaluations").disabled = submitting || !rows.length;
}
function renderPending(info) {
  pendingInfo = info;
  pendingRows = (info.items || []).filter(row => row.timesteps >= 200000);
  $("#pending-count").textContent = pendingRows.length;
  $("#connection").textContent = "已连接 · 本地评测产物";
  const signature = JSON.stringify([pendingRows, evaluationJobs.filter(job => liveEvaluationStates.has(job.status)).map(job => job.candidate_id)]);
  if (signature !== pendingSignature) {
    pendingSignature = signature;
    $("#pending-items").innerHTML = pendingRows.length ? pendingRows.map(row => `
      <article class="pending-card">
        <div class="pending-top"><div><label class="evaluation-choice"><input type="checkbox" data-select-evaluation="${escapeHTML(row.id)}" ${selectedEvaluations.has(row.id) ? "checked" : ""} ${scheduled(row.id) ? "disabled" : ""}> 选择此模型</label><strong class="job-name">${escapeHTML(row.task_id.replace("TacEx-Paper-", ""))}</strong>
        <div class="pending-meta">训练 seed ${escapeHTML(row.training_seed)} · ${number(row.timesteps)} 步 · ${number(row.grid_points)} 点评测 · ${row.time_source === "queue" ? "完成于" : "最终权重保存于"} ${date(row.completed_at)}</div>
        <div class="pending-run">${escapeHTML(row.run_dir)}</div></div><div class="row-actions"><button type="button" class="primary" data-start-evaluation="${escapeHTML(row.id)}" ${scheduled(row.id) ? "disabled" : ""}>${scheduled(row.id) ? "已加入评测队列" : "开始评测（5次）"}</button><button type="button" class="secondary" data-copy-evaluation="${escapeHTML(row.id)}">复制评测命令</button></div></div>
        <details class="pending-command"><summary>查看评测命令与权重路径</summary><p>${escapeHTML(row.checkpoint)}</p><pre>${escapeHTML(row.command)}</pre><small>${escapeHTML(row.note)}</small></details>
      </article>`).join("") : '<div class="empty">暂无训练完成但尚未正式评测的 checkpoint。</div>';
  }
  updateEvaluationSelection();
  $("#pending-status").textContent = `检查于 ${date(info.scanned_at)} · 每 30 秒更新` +
    (info.errors?.length ? ` · ${info.errors.length} 个产物读取或身份检查失败，未计入列表` : "");
}
async function refreshPending(force = false) {
  if (pendingBusy) return;
  pendingBusy = true;
  $("#refresh-pending").disabled = true;
  try { renderPending(await api("/api/pending-evaluations" + (force ? "?refresh=1" : ""))); }
  catch (error) { $("#pending-status").textContent = `待评测列表更新失败：${error.message}。请确认面板服务已加载最新代码。`; }
  finally { pendingBusy = false; $("#refresh-pending").disabled = false; }
}
$("#refresh-pending").onclick = () => refreshPending(true);
document.addEventListener("click", async event => {
  const button = event.target.closest("[data-copy-evaluation]");
  if (!button) return;
  const row = pendingRows.find(item => item.id === button.dataset.copyEvaluation);
  if (!row) return;
  try { await navigator.clipboard.writeText(row.command); toast("评测命令已复制，请在终端运行"); }
  catch (error) { toast("复制失败，请展开命令手动复制"); }
});
async function startEvaluations(ids) {
  if (submitting || !ids.length) return;
  submitting = true; updateEvaluationSelection();
  try {
    if (!token) { const state = await api("/api/state"); token = state.token; }
    await api("/api/evaluations", "POST", {ids});
    for (const id of ids) selectedEvaluations.delete(id);
    toast("已加入评测队列：每个模型5次独立评测，可与1个训练并行");
    await refreshEvaluationJobs();
  } catch (error) { toast(error.message); }
  finally { submitting = false; updateEvaluationSelection(); }
}
$("#start-selected-evaluations").onclick = () => startEvaluations([...selectedEvaluations]);
$("#select-all-evaluations").onchange = event => {
  for (const row of pendingRows.filter(row => !scheduled(row.id))) {
    if (event.target.checked) selectedEvaluations.add(row.id); else selectedEvaluations.delete(row.id);
  }
  pendingSignature = ""; if (pendingInfo) renderPending(pendingInfo);
};
document.addEventListener("change", event => {
  const input = event.target.closest("[data-select-evaluation]");
  if (!input) return;
  if (input.checked) selectedEvaluations.add(input.dataset.selectEvaluation); else selectedEvaluations.delete(input.dataset.selectEvaluation);
  updateEvaluationSelection();
});
let evaluationBusy = false, evaluationLogId = null, evaluationSignature = "";
const evaluationNames = {queued:"等待评测",starting:"正在启动",running:"评测中",succeeded:"已完成",failed:"含失败评测",cancelled:"已取消",incomplete:"记录不完整"};
const openEvaluationGroups = new Set();
const deletingEvaluationGroups = new Set();
function deleteEvaluationButton(group) {
  return group.jobs.length && group.jobs.every(job => job.status === "failed") ?
    `<button type="button" class="text-button danger" data-delete-evaluation-group="${escapeHTML(group.id)}" ${deletingEvaluationGroups.has(group.id) ? "disabled" : ""}>删除失败记录</button>` : "";
}
function evaluationProgress(job, grouped = false) {
  const total = Number.isFinite(job.grid_points) && job.grid_points > 0 ? job.grid_points : 1;
  const completed = Math.max(0, Math.min(total, Number.isFinite(job.completed_trials) ? job.completed_trials : 0));
  const percent = 100 * completed / total;
  const running = job.status === "running" || job.status === "starting";
  const remaining = running && Number.isFinite(job.eta_seconds) ? duration(job.eta_seconds) :
    job.status === "queued" ? "等待启动" : running ? "待估计" : "—";
  const finish = running && Number.isFinite(job.estimated_finish_at) ? date(job.estimated_finish_at) : "—";
  return `<div class="evaluation-progress ${escapeHTML(job.status)}"><div class="progress-label"><span>${number(completed)} / ${number(total)} 点</span><b>${percent.toFixed(1)}%</b></div><progress max="${total}" value="${completed}" aria-label="${grouped ? "本组" : "本次"}评测进度">${percent.toFixed(1)}%</progress><div class="evaluation-time"><span>${grouped ? "累计运行时间" : "已用时间"} <strong>${Number.isFinite(job.elapsed_seconds) ? duration(job.elapsed_seconds) : "—"}</strong></span><span>${grouped ? "本组" : ""}预计剩余 <strong>${remaining}</strong></span><span>预计结束（北京时间） <strong>${finish}</strong></span></div><small>${escapeHTML(job.eta_note || "预计时间等待足够的进度采样")}</small></div>`;
}
function groupEvaluationJobs(jobs) {
  const groups = new Map();
  for (const job of jobs) {
    const key = job.batch_id || job.id;
    if (!groups.has(key)) groups.set(key, {id:key, jobs:[]});
    groups.get(key).jobs.push(job);
  }
  return [...groups.values()].reverse().map(group => {
    group.jobs.sort((a, b) => (a.repeat_index || 1) - (b.repeat_index || 1));
    const first = group.jobs[0], total = Math.max(group.jobs.length, ...group.jobs.map(job => job.repeat_count || 1));
    const done = group.jobs.filter(job => job.status === "succeeded");
    const failed = group.jobs.filter(job => job.status === "failed").length;
    const cancelled = group.jobs.filter(job => job.status === "cancelled").length;
    const current = group.jobs.find(job => job.status === "running" || job.status === "starting");
    const queued = group.jobs.filter(job => job.status === "queued");
    const points = job => Number.isFinite(job.grid_points) && job.grid_points > 0 ? job.grid_points : 1;
    const completed = job => Math.max(0, Math.min(points(job), Number.isFinite(job.completed_trials) ? job.completed_trials : 0));
    const trials = done.reduce((sum, job) => sum + (job.trials || points(job)), 0);
    // Only validated, complete runs contribute to success; partial/failed runs
    // retain their diagnostic progress without being counted as zero successes.
    const successes = done.reduce((sum, job) => sum + (Number.isFinite(job.successes) ? job.successes : (job.success_rate || 0) * (job.trials || points(job))), 0);
    const elapsed = group.jobs.filter(job => Number.isFinite(job.elapsed_seconds));
    const durations = done.map(job => job.elapsed_seconds).filter(value => Number.isFinite(value) && value > 0);
    const rateDuration = durations.length ? durations.reduce((sum, value) => sum + value, 0) / durations.length :
      current && Number.isFinite(current.elapsed_seconds) && Number.isFinite(current.eta_seconds) ? current.elapsed_seconds + current.eta_seconds : null;
    const remainingRuns = queued.length + total - group.jobs.length;
    const estimable = current && Number.isFinite(current.eta_seconds) && Number.isFinite(current.estimated_finish_at) && (!remainingRuns || rateDuration > 0);
    const extraTime = estimable ? remainingRuns * (rateDuration || 0) : 0;
    return {...group, task_id:first.task_id, training_seed:first.training_seed, checkpoint:first.checkpoint,
      total, done:done.length, failed, cancelled, current,
      status:current ? current.status : queued.length ? "queued" : failed ? "failed" : cancelled ? "cancelled" : done.length === total ? "succeeded" : "incomplete",
      grid_points:group.jobs.reduce((sum, job) => sum + points(job), 0) + (total - group.jobs.length) * points(first),
      completed_trials:group.jobs.reduce((sum, job) => sum + completed(job), 0),
      elapsed_seconds:elapsed.length ? elapsed.reduce((sum, job) => sum + job.elapsed_seconds, 0) : null,
      success_rate:trials ? successes / trials : null,
      eta_seconds:estimable ? current.eta_seconds + extraTime : null,
      estimated_finish_at:estimable ? current.estimated_finish_at + extraTime : null,
      eta_note:current ? estimable ? "按本轮进度与完整轮次耗时估算整组，包含后续初始化，尾段可能变慢" : current.eta_note :
        queued.length ? queued[0].waiting_reason : failed || cancelled ? "本组已结束，失败与取消项不计入成功率" : "本组已完成"};
  });
}
function evaluationDetails(job) {
  return `<div class="evaluation-repeat"><div class="pending-top"><div><strong>第 ${job.repeat_index || 1} / ${job.repeat_count || 1} 次 · ${escapeHTML(job.status === "failed" ? "失败" : evaluationNames[job.status] || job.status)}</strong><p class="pending-meta">${job.status === "succeeded" ? `成功率 ${(job.success_rate * 100).toFixed(2)}%` : ""}</p><p class="pending-run">${escapeHTML(job.waiting_reason || job.failure_detail || job.error || job.output)}</p></div><div class="row-actions"><button type="button" class="text-button" data-evaluation-log="${escapeHTML(job.id)}">查看日志</button>${job.status === "queued" ? `<button type="button" class="text-button danger" data-cancel-evaluation="${escapeHTML(job.id)}">取消排队</button>` : ""}</div></div>${evaluationProgress(job)}</div>`;
}
function renderEvaluationJobs(info) {
  evaluationJobs = info.jobs || [];
  const groups = groupEvaluationJobs(evaluationJobs);
  $("#evaluation-job-count").textContent = groups.length;
  const signature = JSON.stringify(evaluationJobs);
  if (signature !== evaluationSignature) {
    evaluationSignature = signature;
    $("#evaluation-jobs").innerHTML = groups.length ? groups.map(group => `<article class="pending-card evaluation-group"><div class="pending-top"><div><strong class="job-name">${escapeHTML(group.task_id.replace("TacEx-Paper-", ""))}</strong><p class="pending-meta">训练 seed ${escapeHTML(group.training_seed)} · 已完成 ${group.done} / ${group.total} 次 · ${escapeHTML(evaluationNames[group.status] || group.status)}${group.current ? `（第 ${group.current.repeat_index || 1} / ${group.total} 次）` : ""}${group.failed ? ` · 失败 ${group.failed} 次` : ""}${group.cancelled ? ` · 取消 ${group.cancelled} 次` : ""}</p><p class="pending-run">${escapeHTML(group.checkpoint || group.jobs[0].output)}</p></div><div class="evaluation-result"><strong>${Number.isFinite(group.success_rate) ? `${(group.success_rate * 100).toFixed(2)}%` : "—"}</strong><small>${group.done ? `${group.done} 次完整评测成功率` : "等待完整评测结果"}</small>${deleteEvaluationButton(group)}</div></div>${evaluationProgress(group, true)}<details class="evaluation-details" data-evaluation-details="${escapeHTML(group.id)}" ${openEvaluationGroups.has(group.id) ? "open" : ""}><summary>展开 ${group.jobs.length} 次评测详情与日志</summary>${group.jobs.map(evaluationDetails).join("")}</details></article>`).join("") : '<div class="empty">尚无页面发起的评测。</div>';
  }
  if (pendingInfo) renderPending(pendingInfo);
}
async function refreshEvaluationJobs() {
  if (evaluationBusy) return;
  evaluationBusy = true;
  try { const info = await api("/api/evaluations"); renderEvaluationJobs(info); $("#evaluation-policy").textContent = info.policy || "每个模型独立评测5次；最多1个评测与1个训练并行。"; }
  catch(error) { $("#evaluation-policy").textContent = `评测队列读取失败：${error.message}`; }
  finally { evaluationBusy = false; }
}
async function loadEvaluationLog() {
  const id = evaluationLogId;
  if (!id) return;
  try { const log = await api(`/api/evaluations/${encodeURIComponent(id)}/log`); if (evaluationLogId === id) $("#evaluation-log-text").textContent = log.text; }
  catch(error) { toast(error.message); }
}
document.addEventListener("click", async event => {
  const remove = event.target.closest("[data-delete-evaluation-group]");
  if (remove) {
    const id = remove.dataset.deleteEvaluationGroup;
    if (deletingEvaluationGroups.has(id)) return;
    deletingEvaluationGroups.add(id); remove.disabled = true;
    try {
      if (!token) token = (await api("/api/state")).token;
      await api(`/api/evaluations/${encodeURIComponent(id)}/delete`, "POST");
      if (evaluationJobs.some(job => (job.batch_id || job.id) === id && job.id === evaluationLogId)) {
        $("#evaluation-log-dialog").close(); evaluationLogId = null;
      }
      openEvaluationGroups.delete(id);
      evaluationJobs = evaluationJobs.filter(job => (job.batch_id || job.id) !== id);
      toast("失败评测记录已删除，模型和日志保留");
    } catch(error) { toast(error.message); }
    finally {
      deletingEvaluationGroups.delete(id); evaluationSignature = "";
      renderEvaluationJobs({jobs:evaluationJobs});
    }
    return;
  }
  const start = event.target.closest("[data-start-evaluation]");
  if (start) { if (!submitting) { start.disabled = true; await startEvaluations([start.dataset.startEvaluation]); start.disabled = scheduled(start.dataset.startEvaluation); } return; }
  const log = event.target.closest("[data-evaluation-log]");
  if (log) { evaluationLogId = log.dataset.evaluationLog; const job = evaluationJobs.find(job => job.id === evaluationLogId); $("#evaluation-log-title").textContent = job ? `${job.task_id} · 第 ${job.repeat_index || 1} / ${job.repeat_count || 1} 次` : ""; $("#evaluation-log-text").textContent = "正在读取…"; $("#evaluation-log-dialog").showModal(); await loadEvaluationLog(); return; }
  const cancel = event.target.closest("[data-cancel-evaluation]");
  if (cancel) {
    try { if (!token) token = (await api("/api/state")).token; await api(`/api/evaluations/${encodeURIComponent(cancel.dataset.cancelEvaluation)}/cancel`, "POST"); await refreshEvaluationJobs(); }
    catch(error) { toast(error.message); }
  }
});
document.addEventListener("toggle", event => {
  const id = event.target.dataset?.evaluationDetails;
  if (!id) return;
  if (event.target.open) openEvaluationGroups.add(id); else openEvaluationGroups.delete(id);
}, true);
$("#close-evaluation-log").onclick = () => { $("#evaluation-log-dialog").close(); evaluationLogId = null; };
$("#refresh-evaluation-log").onclick = loadEvaluationLog;
refreshPending(); refreshEvaluationJobs();
setInterval(refreshPending, 30000);
setInterval(refreshEvaluationJobs, 3000);
