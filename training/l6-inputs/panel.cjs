// Input comparison only. Development has two trained estimators, whereas
// holdout compares the locked 54-input candidate with the two fixed references.
const assert = require("node:assert/strict");
const {initial,digest} = require("../l6-routes/learning.cjs");
const {opponents} = require("../l6-routes/report.cjs");
const {names} = require("./features.cjs");

function plan(config,{candidate,parent}) {
  const {kind,seeds,locked} = config, dev = kind==="dev";
  assert.ok(dev || kind==="holdout");
  assert.deepEqual(config.search,{width:4,depth:10});
  const base = initial();
  for (const model of dev?[candidate,parent]:[candidate]) {
    assert.deepEqual(model.policy,base.policy);
    assert.ok(model.value.length===names.length && model.value.every(Number.isFinite));
  }
  if (!dev) assert.equal(locked,digest(candidate));
  assert.equal(new Set(seeds).size,seeds.length);
  assert.ok(seeds.length && config.opponents.length);
  const jobs = [];
  for (const seed of seeds) for (const opponent of config.opponents) for (const seat of [0,1]) {
    assert.ok(opponents.includes(opponent));
    jobs.push({index:jobs.length,kind,seed,opponent,seat,inputs:true,arms:dev?
      ["searched","parentSearch","next","initial"]:["searched","initialSearch","frozen"]});
  }
  return {config,jobs,models:{initial:base,candidate,...(dev?{parent}:{})}};
}
module.exports = {plan};
