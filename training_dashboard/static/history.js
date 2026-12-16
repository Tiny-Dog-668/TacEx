"use strict";
const $ = selector => document.querySelector(selector);
const date = t => t ? new Date(t * 1000).toLocaleString("zh-CN", {timeZone:"Asia/Shanghai",month:"2-digit",day:"2-digit",hour:"2-digit",minute:"2-digit"}) : "—";
const names = {succeeded:"已完成", failed:"失败", cancelled:"已移除", stopped:"已停止"};
let state = null, detailId = null, busy = false;
function renderHistory() {
  const jobs = state.jobs.filter(j => Object.hasOwn(names, j.status)).sort((a,b) => (b.finished_at || 0) - (a.finished_at || 0));
  $("#history-body").innerHTML = jobs.map(j => `<tr><td><div class="job-name">${escapeHTML(j.config.name)}</div><div class="job-task">${escapeHTML(j.config.task)} · seed ${escapeHTML(j.config.seed)}</div>${j.error ? `<div class="error-inline">${escapeHTML(j.error.slice(0,160))}</div>` : ""}</td><td><span class="status ${escapeHTML(j.status)}">${names[j.status]}</span></td><td>${j.started_at ? duration(j.elapsed_seconds) : "—"}</td><td>${date(j.finished_at)}</td><td><div class="row-actions"><button class="text-button" data-history-action="details" data-id="${escapeHTML(j.id)}">详情</button><button class="text-button" data-history-action="retry" data-id="${escapeHTML(j.id)}">重新排队</button></div></td></tr>`).join("");
  $("#history-count").textContent = `${jobs.length} 条记录`;
  $("#history-empty").hidden = jobs.length > 0;
  $("#connection").textContent = "已连接 · 同步于 " + date(state.now);
}
async function refreshHistory() {
  if (busy) return;
  busy = true;
  try { state = await api("/api/state"); token = state.token; renderHistory(); }
  catch (error) { $("#connection").textContent = "连接中断，正在重试"; toast(error.message); }
  finally { busy = false; }
}
async function loadLog() {
  const id = detailId;
  try { const log = await api("/api/log/" + encodeURIComponent(id)); if (detailId === id) $("#details-log").textContent = log.text; }
  catch (error) { toast(error.message); }
}
async function details(id) {
  const job = state?.jobs.find(j => j.id === id);
  if (!job) return;
  detailId = id;
  $("#details-name").textContent = job.config.name;
  $("#details-info").textContent = [`状态：${names[job.status] || job.status}　seed：${job.config.seed}　环境数：${job.config.num_envs}`,
    `目录：${job.run_dir || "尚未生成"}`, `最终权重：${job.checkpoint || "尚未校验"}`, `错误：${job.error || "无"}`].join("\n");
  $("#details-command").textContent = job.command;
  $("#details-log").textContent = "正在读取日志…";
  if (!$("#details-dialog").open) $("#details-dialog").showModal();
  await loadLog();
}
document.addEventListener("click", async event => {
  const button = event.target.closest("[data-history-action]");
  if (!button || !state) return;
  const {historyAction: action, id} = button.dataset;
  if (action === "details") return details(id);
  if (action !== "retry" || !confirm("将此实验从头重新训练并加入队列？原 run 和权重会保留。")) return;
  button.disabled = true;
  try { await api(`/api/jobs/${encodeURIComponent(id)}/retry`, "POST"); toast("实验已重新加入训练队列"); await refreshHistory(); }
  catch (error) { toast(error.message); }
  finally { button.disabled = false; }
});
document.querySelectorAll(".close-dialog").forEach(button => button.onclick = () => button.closest("dialog").close());
$("#refresh-log").onclick = loadLog;
$("#copy-command").onclick = async () => {
  try { await navigator.clipboard.writeText($("#details-command").textContent); toast("训练命令已复制"); }
  catch (error) { toast("复制失败，请手动选中命令复制"); }
};
refreshHistory();
setInterval(refreshHistory, 3000);
