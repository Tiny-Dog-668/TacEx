"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const {groupLeaderboardRecords} = require("../static/leaderboard.js");

function row(overrides = {}) {
  return {id: "a", task_id: "VTP", protocol_id: "grid128", training_seed: 42,
    training_budget: 200000, training_num_envs: 128, timing: {started_at: 100},
    mean_success_rate: 0.8, std_success_rate: 0.02, evaluation_count: 5,
    total_trials: 6500, ...overrides};
}

test("groups the same environment and orders members by seed without mutating records", () => {
  const records = [row({id: "b", training_seed: 43}), row(), row({id: "c", task_id: "Concat"})];
  const before = JSON.stringify(records);
  const groups = groupLeaderboardRecords(records);
  const vtp = groups.find(g => g.task_id === "VTP");
  assert.equal(groups.length, 2);
  assert.equal(vtp.seed_count, 2);
  assert.equal(vtp.record_count, 2);
  assert.deepEqual(vtp.members.map(r => r.training_seed), [42, 43]);
  assert.equal(JSON.stringify(records), before);
});

test("uses equal seed weights despite unequal evaluation counts", () => {
  const [group] = groupLeaderboardRecords([
    row({mean_success_rate: 0.9, evaluation_count: 7, total_trials: 9100}),
    row({id: "b", training_seed: 43, mean_success_rate: 0.7})
  ]);
  assert.equal(group.mean_success_rate, 0.8);
  assert.ok(Math.abs(group.std_seed_success_rate - Math.sqrt(0.02)) < 1e-12);
  assert.equal(group.evaluation_count, 12);
  assert.equal(group.total_trials, 15600);
});

test("averages multiple weights within a seed before averaging seeds", () => {
  const [group] = groupLeaderboardRecords([
    row({mean_success_rate: 1}), row({id: "b", mean_success_rate: 0.8}),
    row({id: "c", training_seed: 43, mean_success_rate: 0.5})
  ]);
  assert.equal(group.seed_count, 2);
  assert.equal(group.record_count, 3);
  assert.equal(group.mean_success_rate, 0.7);
  assert.deepEqual(group.seeds.map(s => s.mean_success_rate), [0.9, 0.5]);
});

test("keeps different protocols, budgets and training environment counts separate", () => {
  const groups = groupLeaderboardRecords([row(),
    row({id: "b", protocol_id: "grid64"}),
    row({id: "c", training_budget: 100000}),
    row({id: "d", training_num_envs: 64})]);
  assert.equal(groups.length, 4);
  assert.equal(new Set(groups.map(g => g.id)).size, 4);
});

test("does not treat repeated evaluations or same-seed weights as independent seeds", () => {
  const [single] = groupLeaderboardRecords([row()]);
  assert.equal(single.std_seed_success_rate, null);
  const [repeated] = groupLeaderboardRecords([row(), row({id: "b", mean_success_rate: 0.6})]);
  assert.equal(repeated.std_seed_success_rate, null);
  assert.equal(repeated.seed_count, 1);
});

test("ranks by seed mean, retains unknown times, and is deterministic for ties", () => {
  const records = [row({task_id: "Z", timing: {started_at: null}}),
    row({id: "b", task_id: "A", timing: {started_at: null}}),
    row({id: "c", task_id: "Winner", mean_success_rate: 0.9})];
  const groups = groupLeaderboardRecords(records);
  assert.deepEqual(groups.map(g => g.task_id), ["Winner", "A", "Z"]);
  assert.equal(groups[1].latest_training_at, null);
  assert.deepEqual(groupLeaderboardRecords([...records].reverse()), groups);
  assert.deepEqual(groupLeaderboardRecords([]), []);
});
