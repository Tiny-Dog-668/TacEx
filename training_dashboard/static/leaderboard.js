"use strict";

function groupLeaderboardRecords(records) {
  const buckets = new Map();
  for (const row of records) {
    // Never combine evaluation protocols or different training budgets/sizes.
    const key = JSON.stringify([row.task_id, row.protocol_id, row.training_budget, row.training_num_envs]);
    if (!buckets.has(key)) buckets.set(key, []);
    buckets.get(key).push(row);
  }
  const average = values => values.reduce((sum, value) => sum + value, 0) / values.length;
  const groups = [];
  for (const [key, input] of buckets) {
    const members = [...input].sort((a, b) => a.training_seed - b.training_seed ||
      (a.timing.started_at ?? Infinity) - (b.timing.started_at ?? Infinity) || a.id.localeCompare(b.id));
    const bySeed = new Map();
    for (const row of members) {
      if (!bySeed.has(row.training_seed)) bySeed.set(row.training_seed, []);
      bySeed.get(row.training_seed).push(row);
    }
    const seeds = [...bySeed].map(([seed, rows]) => ({
      seed, record_count: rows.length, mean_success_rate: average(rows.map(row => row.mean_success_rate))
    }));
    // First average evaluations per checkpoint (API), then checkpoints within
    // each seed, then seeds equally. Extra evaluations never overweight a seed.
    const mean = average(seeds.map(seed => seed.mean_success_rate));
    const std = seeds.length > 1 ? Math.sqrt(seeds.reduce((sum, seed) =>
      sum + (seed.mean_success_rate - mean) ** 2, 0) / (seeds.length - 1)) : null;
    const starts = members.map(row => row.timing.started_at).filter(Number.isFinite);
    groups.push({id: encodeURIComponent(key), task_id: members[0].task_id,
      protocol_id: members[0].protocol_id, training_budget: members[0].training_budget,
      training_num_envs: members[0].training_num_envs, members, seeds,
      seed_count: seeds.length, record_count: members.length,
      mean_success_rate: mean, std_seed_success_rate: std,
      evaluation_count: members.reduce((sum, row) => sum + row.evaluation_count, 0),
      total_trials: members.reduce((sum, row) => sum + row.total_trials, 0),
      latest_training_at: starts.length ? Math.max(...starts) : null});
  }
  return groups.sort((a, b) => b.mean_success_rate - a.mean_success_rate ||
    b.seed_count - a.seed_count || a.task_id.localeCompare(b.task_id) || a.id.localeCompare(b.id));
}

if (typeof module !== "undefined" && module.exports) module.exports = {groupLeaderboardRecords};

if (typeof document !== "undefined") (() => {
  let data = null, loading = false, initialized = false, selected = null;
  const collapsedGroups = new Set();
  const q = (s) => document.querySelector(s);
  const e = escapeHTML;
  const rate = (v) => (v * 100).toFixed(2) + "%";
  const time = (v) => v == null ? "未知" : new Date(v * 1000).toLocaleString("zh-CN", {
    timeZone: "Asia/Shanghai", year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit"
  });

  function options(selector, values, fallback) {
    const el = q(selector), previous = el.value;
    el.innerHTML = values.map(([value, label]) => `<option value="${e(value)}">${e(label)}</option>`).join("");
    el.value = values.some(([v]) => String(v) === previous) ? previous : fallback;
  }

  function configure() {
    options("#leaderboard-protocol", data.protocols.map(p => [p.id, p.label]), data.protocols[0]?.id || "");
    const seeds = [...new Set(data.records.map(r => r.training_seed))].sort((a, b) => a - b);
    options("#leaderboard-seed", [["all", "全部种子"], ...seeds.map(s => [String(s), "seed " + s])], "all");
    const budgets = [...new Set(data.records.map(r => r.training_budget).filter(v => v != null))].sort((a, b) => b - a);
    options("#leaderboard-budget", [["all", "全部预算"], ...budgets.map(v => [String(v), number(v) + " 步"]), ["unknown", "预算未知"]],
      !initialized && budgets.includes(200000) ? "200000" : "all");
    initialized = true;
  }

  function filtered() {
    if (!data) return [];
    const protocol = q("#leaderboard-protocol").value, seed = q("#leaderboard-seed").value;
    const budget = q("#leaderboard-budget").value, minimum = Number(q("#leaderboard-minimum").value);
    const search = q("#leaderboard-search").value.trim().toLowerCase();
    return data.records.filter(r => r.protocol_id === protocol &&
      (seed === "all" || String(r.training_seed) === seed) &&
      (budget === "all" || (budget === "unknown" ? r.training_budget == null : String(r.training_budget) === budget)) &&
      r.evaluation_count >= minimum && (!search || (r.task_id + " " + r.method).toLowerCase().includes(search)));
  }

  function renderRanking() {
    if (!data) return;
    const matchingRecords = filtered(), matching = groupLeaderboardRecords(matchingRecords);
    const limit = q("#leaderboard-limit").value;
    const groups = limit === "all" ? matching : matching.slice(0, Number(limit));
    q("#leaderboard-count").textContent = `${groups.length} / ${matching.length}`;
    q("#leaderboard-empty").hidden = groups.length > 0;
    q("#leaderboard-body").innerHTML = groups.map((group, index) => {
      const multiple = group.record_count > 1, expanded = !collapsedGroups.has(group.id);
      const single = group.members[0], timing = single.timing;
      const short = group.task_id.replace(/^TacEx-Paper-/, "");
      const spread = group.std_seed_success_rate != null ? `种子间 ± ${(group.std_seed_success_rate * 100).toFixed(2)} 个百分点` :
        !multiple && single.std_success_rate != null ? `评测 ± ${(single.std_success_rate * 100).toFixed(2)} 个百分点` :
        multiple ? "仅1个训练种子 · 评测波动见明细" : "单次评测 · 波动未知";
      const summary = `<tr class="environment-summary" data-environment="${e(group.task_id)}"><td><span class="rank-number ${index < 3 ? "rank-top" : ""}">${String(index + 1).padStart(2, "0")}</span></td>
        <td class="rank-environment"><div class="job-name">${e(short)}</div><div class="job-task" title="${e(group.task_id)}">${e(group.task_id)}</div><div class="seed-group-summary">${group.seed_count} 个种子 · ${group.record_count} 份权重</div></td>
        <td>seed <b>${group.seeds.map(seed => seed.seed).join("、")}</b><div class="job-task">${group.training_budget == null ? "预算未知" : number(group.training_budget) + " 步预算"}</div><div class="job-task">训练 ${group.training_num_envs == null ? "未知" : number(group.training_num_envs)} 环境</div></td>
        <td><strong class="rank-rate environment-rate">${rate(group.mean_success_rate)}</strong><div class="job-task">${spread}</div><div class="rank-bar"><span data-rank-progress="${group.mean_success_rate * 100}"></span></div></td>
        <td><b>${group.evaluation_count}</b> 次完整评测<div class="job-task">${number(group.total_trials)} 总回合</div></td>
        <td class="rank-time">${e(time(group.latest_training_at))}<div class="job-task">${multiple ? "最近一份权重的训练时间" : timing.source === "queue" ? "队列开始时间" : timing.source === "tensorboard" ? "首条日志时间（约）" : "无时间记录"}</div></td>
        <td>${multiple ? "见各权重明细" : timing.duration_seconds == null ? "未知" : (timing.approximate ? "约 " : "") + duration(timing.duration_seconds)}<div class="job-task">${!multiple && timing.source === "tensorboard" ? "日志时间窗口" : ""}</div></td>
        <td>${multiple ? `<button class="text-button seed-group-toggle" data-group-toggle="${e(group.id)}" data-group-task="${e(group.task_id)}" aria-expanded="${expanded}">${expanded ? "▾ 收起" : "▸ 展开"} ${group.record_count} 份权重</button>` : `<button class="text-button" data-ranking-id="${single.id}">查看 ↗</button>`}</td></tr>`;
      return summary + (multiple && expanded ? group.members.map(r => {
        const timing = r.timing;
        return `<tr class="seed-member" data-parent-environment="${e(group.task_id)}" data-member-seed="${r.training_seed}"><td><span class="seed-tree">↳</span></td>
        <td class="rank-environment"><div class="job-name">seed ${r.training_seed} · ${e(r.checkpoint.split("/").pop())}</div><div class="job-task" title="${e(r.train_run)}">${e(r.train_run.split("/").filter(Boolean).pop())}</div><div class="job-task">权重 ${e(r.checkpoint_sha256.slice(0, 10))}</div></td>
        <td>seed <b>${r.training_seed}</b><div class="job-task">${r.training_budget == null ? "预算未知" : number(r.training_budget) + " 步预算"}</div><div class="job-task">训练 ${r.training_num_envs == null ? "未知" : number(r.training_num_envs)} 环境</div></td>
        <td><strong class="rank-rate">${rate(r.mean_success_rate)}</strong><div class="job-task">${r.std_success_rate == null ? "单次评测 · 波动未知" : "评测 ± " + (r.std_success_rate * 100).toFixed(2) + " 个百分点"}</div><div class="rank-bar"><span data-rank-progress="${r.mean_success_rate * 100}"></span></div></td>
        <td><b>${r.evaluation_count}</b> 次完整评测<div class="job-task">${number(r.total_successes)} / ${number(r.total_trials)}</div></td>
        <td class="rank-time" title="${e(timing.note)}">${e(time(timing.started_at))}<div class="job-task">${timing.source === "queue" ? "队列开始时间" : timing.source === "tensorboard" ? "首条日志时间（约）" : "无时间记录"}</div></td>
        <td title="${e(timing.note)}">${timing.duration_seconds == null ? "未知" : (timing.approximate ? "约 " : "") + duration(timing.duration_seconds)}<div class="job-task">${timing.source === "tensorboard" ? "日志时间窗口" : timing.source === "queue" ? "含初始化与收尾" : ""}</div></td>
        <td><button class="text-button" data-ranking-id="${r.id}">查看 ↗</button></td></tr>`;
      }).join("") : "");
    }).join("");
    document.querySelectorAll("[data-rank-progress]").forEach(el => el.style.width = el.dataset.rankProgress + "%");
    const skipped = Object.values(data.skipped).reduce((a, b) => a + b, 0);
    q("#leaderboard-note").textContent = `当前显示 ${groups.length} / ${matching.length} 个环境组，筛选后共 ${matchingRecords.length} 份权重。环境均值按训练种子等权；同种子多份权重先取均值。收录 ${data.valid_evaluations} 次完整评测，跳过 ${skipped} 条未完成或不适用记录；同一权重合并全部完整评测。`;
    q("#leaderboard-updated").textContent = "更新于 " + time(data.scanned_at);
  }

  async function load(force = false) {
    if (loading) return;
    loading = true;
    q("#leaderboard-refresh").disabled = true;
    try {
      data = await api("/api/leaderboard" + (force ? "?refresh=1" : ""));
      configure();
      renderRanking();
      q("#connection").textContent = "已连接 · 排行榜每 30 秒更新";
    } catch (error) {
      q("#leaderboard-note").textContent = "排行榜暂不可用：" + error.message;
      q("#connection").textContent = "连接中断，正在重试";
    } finally {
      loading = false;
      q("#leaderboard-refresh").disabled = false;
    }
  }

  function showDetails(id) {
    const r = data.records.find(row => row.id === id);
    if (!r) return;
    selected = r;
    const p = data.protocols.find(p => p.id === r.protocol_id);
    q("#ranking-name").textContent = r.task_id;
    q("#ranking-info").textContent = [
      `训练种子：${r.training_seed}　训练预算：${r.training_budget == null ? "未知" : number(r.training_budget)} 步`,
      `平均成功率：${rate(r.mean_success_rate)}　${r.evaluation_count} 次独立评测启动`,
      `最低～最高：${rate(r.min_success_rate)} ～ ${rate(r.max_success_rate)}`,
      `评测协议：${p.label}`, `场景：${p.scene_hash}`,
      `训练时间：${time(r.timing.started_at)}；${r.timing.note}`,
      `编码器：${r.encoder_sha256 || "未知"}`, `遮挡预测器：${r.predictor_sha256 || "未记录"}`,
      `权重 SHA256：${r.checkpoint_sha256}`
    ].join("\n");
    q("#ranking-paths").textContent = `训练目录：${r.train_run}\n权重：${r.checkpoint}`;
    q("#ranking-evaluations").innerHTML = r.evaluations.map((item, index) =>
      `<article class="ranking-evaluation"><div><b>评测 ${index + 1}</b><span>${item.successes}/${item.trials} · ${rate(item.success_rate)}</span></div><small>${e(time(item.evaluated_at))}（汇总文件时间）</small><pre>${e(item.summary_path)}</pre></article>`).join("");
    q("#ranking-details").showModal();
  }

  q("#leaderboard-refresh").onclick = () => load(true);
  for (const id of ["protocol", "seed", "budget", "minimum"]) q("#leaderboard-" + id).onchange = renderRanking;
  q("#leaderboard-search").oninput = renderRanking;
  try {
    const saved = localStorage.getItem("tacex.leaderboard.limit");
    if (["5", "10", "all"].includes(saved)) q("#leaderboard-limit").value = saved;
  } catch { /* Browser storage may be disabled; the selector still works. */ }
  q("#leaderboard-limit").onchange = () => {
    try { localStorage.setItem("tacex.leaderboard.limit", q("#leaderboard-limit").value); } catch { /* Optional preference. */ }
    if (data) renderRanking();
  };
  q("#leaderboard-body").onclick = event => {
    const toggle = event.target.closest("[data-group-toggle]");
    if (toggle) {
      const id = toggle.dataset.groupToggle;
      if (collapsedGroups.has(id)) collapsedGroups.delete(id); else collapsedGroups.add(id);
      renderRanking();
      return;
    }
    const button = event.target.closest("[data-ranking-id]");
    if (button) showDetails(button.dataset.rankingId);
  };
  q("#ranking-close").onclick = () => q("#ranking-details").close();
  q("#ranking-copy").onclick = async () => {
    try { await navigator.clipboard.writeText(selected.checkpoint); toast("权重路径已复制"); }
    catch { toast("复制失败，请手动复制路径"); }
  };
  q("#leaderboard-export").onclick = () => {
    if (!data) return;
    const records = filtered(), groups = groupLeaderboardRecords(records);
    const parents = new Map(groups.flatMap(group => group.members.map(row => [row.id, group])));
    const rows = [["环境ID", "训练种子", "训练预算", "平均成功率", "评测标准差", "完整评测次数", "成功总数", "总回合数", "训练时间_北京时间", "训练耗时_秒", "时间来源", "评测协议", "权重路径", "环境组均值", "种子间标准差", "组内训练种子数"]];
    for (const r of groups.flatMap(group => group.members)) rows.push([r.task_id, r.training_seed, r.training_budget ?? "", r.mean_success_rate,
      r.std_success_rate ?? "", r.evaluation_count, r.total_successes, r.total_trials, time(r.timing.started_at),
      r.timing.duration_seconds ?? "", r.timing.note, data.protocols.find(p => p.id === r.protocol_id).label, r.checkpoint,
      parents.get(r.id).mean_success_rate, parents.get(r.id).std_seed_success_rate ?? "", parents.get(r.id).seed_count]);
    const cell = value => '"' + String(value).replace(/^[=+\-@]/, "'$&").replace(/"/g, '""') + '"';
    const url = URL.createObjectURL(new Blob(["\uFEFF" + rows.map(row => row.map(cell).join(",")).join("\r\n")], {type: "text/csv;charset=utf-8"}));
    const link = document.createElement("a"); link.href = url; link.download = "tacex_success_leaderboard.csv"; link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
  load();
  setInterval(() => load(), 30000);
})();
