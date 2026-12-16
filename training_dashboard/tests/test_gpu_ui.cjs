"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

async function page(gpu, {fail = false, jobs = []} = {}) {
  const nodes = new Map();
  const document = {
    querySelector(selector) {
      if (!nodes.has(selector)) nodes.set(selector, {value: "", textContent: "", innerHTML: "", style: {},
        open: false, showModal() { this.open = true; }});
      return nodes.get(selector);
    },
    querySelectorAll() { return []; }, addEventListener() {},
  };
  const state = {paused: true, max_parallel: 2, jobs, catalog: {task_options: []},
                 notice: "队列已暂停", now: 1700000000, token: "test-token"};
  const context = vm.createContext({document, location: {hash: ""}, navigator: {},
    setInterval() {}, setTimeout() {}, clearTimeout() {},
    async fetch(url) {
      if (url === "/api/gpu" && fail) throw new Error("网络中断");
      return {ok: true, json: async () => url === "/api/gpu" ? gpu : state};
    },
  });
  for (const name of ["shared.js", "app.js"])
    vm.runInContext(fs.readFileSync(path.join(__dirname, "../static", name), "utf8"), context);
  await new Promise(setImmediate);
  return nodes;
}

function snapshot(overrides = {}) {
  return {status: "ok", updated_at: 1700000000, process_error: null,
    gpus: [{index: 0, name: "Test GPU", driver: "580.1", pstate: "P2",
      memory_used_mib: 12000, memory_total_mib: 24000, memory_free_mib: 11500,
      gpu_util_percent: 80, memory_util_percent: 45, temperature_c: 70,
      power_w: 250.5, power_limit_w: 350, fan_percent: 60, processes: []}], ...overrides};
}

test("device metrics show real free memory and distinct utilization labels", async () => {
  const nodes = await page(snapshot());
  const html = nodes.get("#gpu-cards").innerHTML;
  for (const value of ["12,000 / 24,000 MiB", "11,500 MiB", "50%", "80%", "70 °C", "250.5 / 350 W"])
    assert.ok(html.includes(value), value);
  assert.match(html, /显存读写利用率/);
  assert.match(nodes.get("#gpu-updated").textContent, /采样于/);
});

test("missing GPU fields show dash, while measured zero is retained", async () => {
  const info = snapshot();
  info.gpus[0].power_w = null;
  info.gpus[0].gpu_util_percent = 0;
  const nodes = await page(info);
  const html = nodes.get("#gpu-cards").innerHTML;
  assert.match(html, /— \/ 350 W/);
  assert.match(html, /<strong>0%<\/strong>/);
  assert.doesNotMatch(html, /NaN|undefined/);
});

test("failed sample marks cached values and preserves the last sample time", async () => {
  const nodes = await page(snapshot({status: "error", error: "查询超时"}));
  assert.match(nodes.get("#gpu-cards").innerHTML, /gpu-stale/);
  assert.match(nodes.get("#gpu-message").textContent, /查询超时.*保留上次读数/);
  assert.match(nodes.get("#gpu-updated").textContent, /上次成功采样/);
});

test("processes match active training PID and escape names", async () => {
  const info = snapshot();
  info.gpus[0].processes = [{pid: 123, name: "<python>", memory_used_mib: 10000}];
  const jobs = [{id: "job", pid: 123, status: "running", managed: true, metrics: {},
    config: {name: "<training>", task: "test-task", timesteps: 100, seed: 42, num_envs: 2}}];
  const nodes = await page(info, {jobs});
  const html = nodes.get("#gpu-cards").innerHTML;
  assert.match(html, /&lt;training&gt;/);
  assert.match(html, /&lt;python&gt;/);
  assert.match(html, /10,000 MiB/);
  assert.doesNotMatch(html, /<training>|<python>/);
});

test("partial and HTTP failures do not break queue display", async () => {
  const partial = await page(snapshot({process_error: "denied"}));
  assert.match(partial.get("#gpu-message").textContent, /计算进程信息不可用/);
  assert.match(partial.get("#gpu-cards").innerHTML, /计算进程 · 不可用/);
  const failed = await page(null, {fail: true});
  assert.match(failed.get("#gpu-message").textContent, /网络中断/);
  assert.equal(failed.get("#max-parallel").value, "2");
  assert.equal(failed.get("#stat-mode").textContent, "已暂停");
});

test("empty devices and loading state are explicit", async () => {
  const loading = await page({status: "loading", gpus: []});
  assert.match(loading.get("#gpu-message").textContent, /正在读取/);
  const empty = await page(snapshot({gpus: []}));
  assert.match(empty.get("#gpu-message").textContent, /未检测到 NVIDIA GPU/);
});

test("compact summary shows GiB, utilization and temperature and opens details", async () => {
  const nodes = await page(snapshot());
  assert.equal(nodes.get("#gpu-summary-memory").textContent, "11.7 / 23.4 GiB");
  assert.equal(nodes.get("#gpu-summary-note").textContent, "GPU 80% · 70 °C");
  const dialog = nodes.get("#gpu-dialog");
  assert.ok(!dialog || !dialog.open);
  nodes.get("#gpu-details-open").onclick();
  assert.equal(nodes.get("#gpu-dialog").open, true);
  assert.match(nodes.get("#gpu-cards").innerHTML, /功耗 \/ 上限/);
});

test("summary aggregates multiple cards and explicitly marks stale readings", async () => {
  const info = snapshot();
  info.gpus.push({...info.gpus[0], index: 1, name: "Second GPU", gpu_util_percent: 90});
  const nodes = await page(info);
  assert.equal(nodes.get("#gpu-summary-memory").textContent, "23.4 / 46.9 GiB");
  assert.match(nodes.get("#gpu-summary-note").textContent, /2 卡 · 最高利用率 90%/);
  const stale = await page(snapshot({status: "error", error: "查询超时"}));
  assert.match(stale.get("#gpu-summary-note").textContent, /上次读数/);
});

test("GPU replaces the completed summary and details take no main-page space", () => {
  const html = fs.readFileSync(path.join(__dirname, "../static/index.html"), "utf8");
  const summary = html.match(/<section class="summary">([\s\S]*?)<\/section>/)[1];
  assert.equal((summary.match(/<article\b/g) || []).length, 4);
  assert.match(summary, /id="gpu-summary-memory"/);
  assert.doesNotMatch(summary, /stat-done|已完成/);
  const main = html.split("</main>")[0];
  assert.doesNotMatch(main, /id="gpu-cards"|gpu-panel/);
  assert.match(html, /<dialog id="gpu-dialog" aria-labelledby="gpu-heading">/);
  assert.doesNotMatch(main, /id="history"|id="pending-evaluations"/);
  assert.match(main, /href="\/history"/);
});
