// One unit of work = one update, one development panel, or one locked holdout.
const assert = require("node:assert/strict");
const {initial,digest} = require("../l6-routes/learning.cjs");
const {limits} = require("../l6-budget/search.cjs");
const {opponents} = require("../l6-routes/report.cjs");

const thresholds = Object.freeze({promote:.03,regress:.05,guard:.05,gain:.05});
const arms = {
  direct:{dev:["next","parent"],holdout:["next","initial"]},
  search:{dev:["searched","parentSearch","next","initial"],holdout:["searched","initialSearch","frozen"]}
};

function plan(options, snapshots) {
  const {profile,kind,excludedSeeds,search} = options;
  assert.ok(["smoke","formal"].includes(profile));
  assert.ok(["train","dev","holdout","attribution"].includes(kind));
  assert.ok(Array.isArray(excludedSeeds),"Supply the reserved and previously used shuffle seeds");
  const valid = n=>Number.isSafeInteger(n) && n>=0 && n<=0xffffffff;
  assert.ok(excludedSeeds.every(valid));
  const used = new Set(excludedSeeds), jobs = [];
  function reserve(seed) {
    assert.ok(valid(seed) && !used.has(seed),"Invalid or reused shuffle");
    used.add(seed);
  }
  const models = {initial:initial()};
  function take(name) {
    const m = snapshots[name];
    for (const key of ["policy","value"]) {
      assert.ok(Array.isArray(m[key]) && m[key].length===models.initial[key].length &&
        m[key].every(Number.isFinite),"Invalid model "+name);
    }
    models[name] = structuredClone(m);
  }
  if (kind==="train" || kind==="dev") take("parent");
  if (kind==="attribution") {
    assert.deepEqual(search,{width:4,depth:10});
    const smoke = profile==="smoke";
    assert.equal(options.panels.length,smoke?1:2);
    for (const [i,panel] of options.panels.entries()) {
      const round = i+1, key = "round"+round;
      take(key);
      assert.equal(digest(models[key]),panel.candidate);
      assert.equal(panel.seeds.length,smoke?1:32);
      for (const seed of panel.seeds) {
        reserve(seed);
        for (const opponent of smoke?["L3"]:opponents) for (const seat of [0,1]) {
          const index = jobs.length, ref = options.references[index];
          assert.deepEqual([ref.round,ref.seed,ref.opponent,ref.seat],[round,seed,opponent,seat]);
          jobs.push({index,kind,round,seed,opponent,seat,sourceIndex:ref.sourceIndex,
            controlHash:ref.controlHash,arms:["rank","leaf","base","both"]});
        }
      }
    }
    assert.equal(options.references.length,jobs.length);
  } else if (kind==="train") {
    const {mix,games} = options;
    assert.ok(mix>=0 && mix<1 && Number.isFinite(mix));
    assert.ok(Array.isArray(games) && games.length);
    if (games.some(g=>g.opponent==="history")) take("history");
    for (const {seed,rng,opponent,seat} of games) {
      reserve(seed);
      assert.ok(valid(rng) && [0,1].includes(seat));
      assert.ok([...opponents,"mirror","history"].includes(opponent));
      jobs.push({index:jobs.length,kind,seed,rng,opponent,seat,mix});
    }
  } else {
    take("candidate");
    const {tracks,seeds,opponents:panel} = options;
    assert.ok(Array.isArray(tracks) && tracks.length && tracks.every(t=>typeof t==="string" && Object.hasOwn(arms,t)));
    assert.equal(new Set(tracks).size,tracks.length);
    if (kind==="holdout") {
      assert.equal(tracks.length,1,"Lock one track and snapshot per holdout");
      assert.equal(options.locked,digest(models.candidate));
    }
    if (tracks.includes("search")) {
      assert.ok(search && [search.width,search.depth].every(x=>Number.isSafeInteger(x) && x>0));
    }
    assert.ok(Array.isArray(panel) && panel.length && panel.every(o=>opponents.includes(o)));
    assert.equal(panel.length,new Set(panel).size);
    assert.ok(Array.isArray(seeds) && seeds.length);
    const names = [...new Set(tracks.flatMap(t=>arms[t][kind]))];
    for (const seed of seeds) {
      reserve(seed);
      for (const opponent of panel) for (const seat of [0,1]) {
        jobs.push({index:jobs.length,kind,seed,opponent,seat,arms:names});
      }
    }
  }
  const config = {...structuredClone(options),version:1,players:2,maxActions:600,
    thresholds:kind==="attribution"?null:thresholds,bootstrap:{unit:"shuffle",samples:5000,rng:317},
    frozen:{width:limits.width,depth:limits.frozen},continuation:"L3"};
  return {config,models,jobs};
}
module.exports = {plan,thresholds};
