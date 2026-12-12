const assert = require("node:assert/strict");
const {manifest,hash} = require("../l4-oracle/protocol.cjs");
const {initial,digest,update} = require("../l6-routes/learning.cjs");
const {opponents} = require("../l6-routes/report.cjs");
const {assess} = require("./report.cjs");
require("./worker.cjs");

// Independent streams for shuffled games, sampling and archived opponents.
// Each gradient is taken at the policy that generated that batch.
function schedule(cfg) {
  const jobs = [], used = new Set(), smoke = cfg.profile==="smoke";
  function fresh(key) {
    const freshPanel = cfg.exploration && (smoke || key.startsWith("holdout"));
    const n = parseInt(hash((freshPanel?"l6-exploration-v1/":"l6-selfplay-v1/")+cfg.profile+"/"+key).slice(0,8),16);
    assert.ok(n && !used.has(n),"Repeated random stream");
    used.add(n);
    return n;
  }
  function add(data) {
    const index = jobs.length;
    if (cfg.exploration && data.kind!=="holdout") {
      if (data.kind==="train") data.mix = cfg.exploration.mix;
      if (!smoke && data.kind==="dev") {
        data.reference = cfg.reference[index];
        assert.ok(data.reference);
      }
    }
    jobs.push({index,n:2,...data});
  }
  function panel(kind,round,deals) {
    const split = kind+round;
    const arms = ["next","initial","searched","initialSearch","frozen"];
    if (kind==="dev") arms.unshift("parent");
    for (let k=0;k<deals;k++) {
      const seed = fresh(split+"/"+k);
      for (const opponent of smoke?["L3"]:opponents) for (const seat of smoke?[round%2]:[0,1]) {
        add({kind,round,split,seed,opponent,seat,arms});
      }
    }
  }
  for (let round=1;round<=cfg.rounds;round++) {
    for (let batch=1;batch<=cfg.batches;batch++) {
      const split = "train"+round+"-"+batch;
      for (let i=0;i<cfg.batchSize;i++) {
        const key = split+"/"+i, bucket = i%32;
        const opponent = smoke ? (i===0?"mirror":"history") :
          bucket<16?"mirror":bucket<24?"history":opponents[Math.floor((bucket-24)/2)];
        add({kind:"train",round,batch,split,opponent,seat:i%2,seed:fresh(key),
          rng:fresh(key+"/sample"),draw:fresh(key+"/history")});
      }
    }
    panel("dev",round,cfg.devDeals);
  }
  if (cfg.holdoutDeals) panel("holdout",0,cfg.holdoutDeals);
  return jobs;
}

function plan(cfg) {
  const jobs = schedule(cfg), base = manifest(cfg.profile==="smoke"), file = "training/l6-local/model.json";
  const config = {...cfg,jobs,initial:initial(),opponents,maxActions:600,
    data:cfg.exploration?"Batch 26 paired training and development. Two independent starts. New holdout only.":
      "New two-player shuffles. Current self-play, random promoted history, fixed opponents. No previously sealed deals.",
    learner:"Batch 17 per-game mean policy and value gradient, unit step, fresh trajectories for every update",
    vision:"L3 prior plus true refill points and discount. Real decks in search. Opponents retain normal observation policies",
    search:"Top 4, ten actions, public L3 continuation, snapshot leaf. Frozen L6 measured separately",
    bootstrap:{unit:"shuffle",samples:5000,rng:317}};
  const identity = {config,sources:base.sources,node:base.node,models:{...base.models,l6:{file,sha256:base.sources[file]}}};
  return {...identity,signature:hash(JSON.stringify(identity)),hardware:base.hardware,commit:base.commit};
}

function createCycle(config) {
  const smoke = config.profile==="smoke";
  const experiment = config.exploration;
  const diagnostics = experiment && require("../l6-exploration/report.cjs");
  const seed = initial(), pool = [seed], snapshots = [{model:seed,hash:digest(seed),round:0,batch:0}];
  const curve = [], batches = [];
  let incumbent = seed, model = seed, misses = 0, trainingGames = 0, holdout = null;
  let locked = false, best = -Infinity, selected = null;
  const parentOf = job=>experiment && job.kind==="dev"?seed:incumbent;
  function task(job) {
    assert.equal(locked,job.kind==="holdout");
    if (job.kind==="train") {
      const history = experiment?seed:pool[Math.floor(job.draw/2**32*pool.length)];
      return {job,model,history};
    }
    return {job,parent:parentOf(job),model};
  }
  function validate(row,job) {
    for (const [k,v] of Object.entries(job)) assert.deepEqual(row[k],v);
    if (job.kind==="train") {
      if (experiment) diagnostics.checkTrace(row);
      assert.equal(row.parent,digest(model));
      assert.equal(row.history,digest(task(job).history));
      for (const k of ["value","policy"]) {
        assert.equal(row.gradient[k].length,model[k].length);
        assert.ok(row.gradient[k].every(Number.isFinite));
      }
    } else {
      assert.equal(row.parent,digest(parentOf(job)));
      assert.equal(row.candidate,digest(model));
      assert.deepEqual(Object.keys(row.results),job.arms);
      if (job.reference) assert.equal(hash(JSON.stringify(diagnostics.controls(row.results))),job.reference.controls);
    }
  }
  function complete(jobs,rows,elapsedMs) {
    const {round,batch,kind,split} = jobs[0];
    assert.equal(rows.length,jobs.length);
    for (const [i,r] of rows.entries()) {
      assert.equal(jobs[i].split,split);
      validate(r,jobs[i]);
    }
    if (kind==="train") {
      const parent = digest(model);
      model = update(model,rows);
      trainingGames+=rows.length;
      const hash = digest(model);
      snapshots.push({round,batch,hash,parent,model});
      batches.push({round,batch,hash,parent,elapsedMs,games:rows.length,
        ...(experiment?{sampling:diagnostics.sample(rows,config.reference)}:{}),
        decisions:rows.reduce((n,r)=>n+r.traces.length,0)});
    } else if (kind==="dev") {
      const stats = assess(rows,config);
      const parent = digest(parentOf(jobs[0])), candidate = digest(model);
      if (experiment && !smoke) stats.paired = diagnostics.paired(rows);
      // Exercise promoted-parent handoff in smoke even with a one-deal panel.
      const accepted = smoke ? round===1 : stats.promote;
      if (accepted) {
        const gain = stats.pooled["next-parent"].gain.mean;
        if (!experiment || gain>best) {
          incumbent = model;
          selected = round;
          best = gain;
        }
        pool.push(model);
        misses = 0;
      } else misses++;
      model = experiment?seed:incumbent;
      curve.push({round,parent,candidate,accepted,incumbent:digest(incumbent),
        games:trainingGames,elapsedMs,stats});
    } else {
      assert.ok(locked && pool.length>1 && !holdout);
      holdout = assess(rows,config);
    }
  }
  function stopReason(elapsedMs) {
    if (misses>=config.patience) return "连续 "+misses+" 轮未晋级";
    if (curve.length>=config.rounds) return "已达到轮数上限";
    if (elapsedMs>=config.trainMs) return "已达到训练时间上限";
    return "";
  }
  function lockCandidate() {
    locked = true;
    model = incumbent; // discard any unassessed partial generation
    return pool.length>1 && !!config.holdoutDeals;
  }
  const models = ()=>({snapshots,promoted:pool.map(digest),incumbent:digest(incumbent)});
  const stats = ()=>({batches,curve,holdout,trainingGames,incumbent:digest(incumbent),
    ...(experiment?{exploration:experiment,selected}:{})});
  return {task,validate,complete,stopReason,lockCandidate,models,stats};
}
module.exports = {plan,schedule,createCycle};
