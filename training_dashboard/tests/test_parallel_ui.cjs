"use strict";
// Execute the shipped scripts with a small DOM and HTTP stub, without a browser.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

async function page({parallel = 1, fail = false, jobs = [], evaluationReserved = false, exclusive = false} = {}) {
  const nodes = new Map(), requests = [];
  const state = {paused: true, max_parallel: parallel, effective_max_parallel:evaluationReserved?1:parallel,
    evaluation_reserved:evaluationReserved, exclusive_gpu:exclusive, jobs, catalog: {task_options: []},
    notice: "队列已暂停", token: "test-token", now: 1700000000};
  const document = {
    querySelector(selector) {
      if (!nodes.has(selector)) nodes.set(selector, {value: "", textContent: "", innerHTML: "", style: {}, disabled: false});
      return nodes.get(selector);
    },
    querySelectorAll() { return []; },
    addEventListener() {},
  };
  const context = vm.createContext({document, location: {hash: ""}, navigator: {},
    setInterval() {}, setTimeout() {}, clearTimeout() {},
    async fetch(url, options) {
      requests.push({url, ...options});
      if (options.method === "PUT") {
        if (fail) return {ok: false, json: async () => ({error: "保存失败"})};
        state.max_parallel = JSON.parse(options.body).max_parallel;
        return {ok: true, json: async () => ({max_parallel: state.max_parallel})};
      }
      return {ok: true, json: async () => JSON.parse(JSON.stringify(state))};
    },
  });
  for (const name of ["shared.js", "app.js"])
    vm.runInContext(fs.readFileSync(path.join(__dirname, "../static", name), "utf8"), context);
  await new Promise(setImmediate);
  return {nodes, requests, state};
}

test("single/double selector loads persisted capacity", async () => {
  const {nodes} = await page({parallel: 2});
  assert.equal(nodes.get("#max-parallel").value, "2");
  assert.match(nodes.get("#queue-description").textContent, /双开/);
});

test("selection saves with token and does not enable paused queue", async () => {
  const {nodes, requests, state} = await page();
  const select = nodes.get("#max-parallel");
  select.value = "2";
  await select.onchange({target: select});
  const mutations = requests.filter(r => r.method !== "GET");
  assert.equal(mutations.length, 1);
  assert.equal(mutations[0].url, "/api/queue/settings");
  assert.equal(mutations[0].headers["X-Dashboard-Token"], "test-token");
  assert.deepEqual(JSON.parse(mutations[0].body), {max_parallel: 2});
  assert.equal(state.paused, true);
  assert.equal(select.value, "2");
  assert.equal(select.disabled, false);
});

test("failed setting restores saved capacity and shows error", async () => {
  const {nodes} = await page({fail: true});
  const select = nodes.get("#max-parallel");
  select.value = "2";
  await select.onchange({target: select});
  assert.equal(select.value, "1");
  assert.equal(select.disabled, false);
  assert.equal(nodes.get("#toast").textContent, "保存失败");
});

test("both running tasks remain visible when switching to single", async () => {
  const jobs = ["first", "second"].map((id, index) => ({id, status: "running", managed: true,
    config: {name: id, task: "test-task", timesteps: 100, seed: index, num_envs: 2},
    pid: index + 1, metrics: {}, elapsed_seconds: 1, started_at: 1699999990}));
  const {nodes} = await page({parallel: 2, jobs});
  const select = nodes.get("#max-parallel");
  select.value = "1";
  await select.onchange({target: select});
  assert.equal(nodes.get("#stat-running").textContent, 2);
  const cards = nodes.get("#current-jobs").innerHTML;
  assert.match(cards, /first/);
  assert.match(cards, /second/);
  assert.match(nodes.get("#queue-description").textContent, /单开/);
});

test("evaluation reservation explains effective capacity without overwriting saved double training", async () => {
  const {nodes} = await page({parallel:2,evaluationReserved:true});
  assert.equal(nodes.get("#max-parallel").value,"2");
  assert.match(nodes.get("#queue-description").textContent,/1 个训练和 1 个评测/);
  assert.match(nodes.get("#parallel-hint").textContent,/评测结束后恢复/);
});

test("Cylinder reservation explains GPU exclusivity while retaining saved capacity", async () => {
  const {nodes} = await page({parallel:2,evaluationReserved:true,exclusive:true});
  assert.equal(nodes.get("#max-parallel").value,"2");
  assert.match(nodes.get("#queue-description").textContent,/Cylinder.*独占/);
  assert.match(nodes.get("#parallel-hint").textContent,/Cylinder 结束后恢复/);
});
