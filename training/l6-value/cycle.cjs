const assert = require("node:assert/strict");
const sim = require("../../game.simulation.cjs");
const {initial,digest} = require("../l6-routes/learning.cjs");
const {opponents} = require("../l6-routes/report.cjs");
const {hash} = require("../l4-oracle/protocol.cjs");
const {plan,thresholds} = require("../l6-experiment/plan.cjs");
const {report} = require("../l6-experiment/report.cjs");
const {compare} = require("../l6-selfplay/report.cjs");
const {search} = require("./worker.cjs");

function schedule(profile) {
  assert.ok(["formal","smoke"].includes(profile));
  const smoke = profile==="smoke", used = new Set(), stages = [];
  const config = {profile,version:1,players:2,search,maxActions:600,stepSize:1,
    rounds:smoke?1:4,batches:smoke?1:8,batchSize:smoke?2:32,
    devDeals:smoke?1:32,holdoutDeals:smoke?1:64,opponents:smoke?["L3"]:opponents,
    thresholds,patience:3,severe:.05,severeLimit:2,bootstrap:{unit:"shuffle",samples:5000,rng:317},
    sampling:"One uniform eligible root per game. All non-terminal leaves vs same real root.",
    history:"Uniform over initial and promoted search snapshots. Frozen during each batch.",
    smokeLock:smoke,stages};
  function fresh(key) {
    const n = parseInt(hash("l6-value-v1/"+profile+"/"+key).slice(0,8),16);
    assert.ok(n && !used.has(n),"Repeated random stream");
    used.add(n);
    return n;
  }
  let offset = 0;
  function panel(kind,round,n) {
    const id = kind+"-"+round;
    const seeds = Array.from({length:n},(_,i)=>fresh(id+"/"+i));
    stages.push({id,kind,round,seeds,offset});
    offset+=n*config.opponents.length*2;
  }
  for (let round=1;round<=config.rounds;round++) {
    for (let batch=1;batch<=config.batches;batch++) {
      const id = "train-"+round+"-"+batch;
      const games = Array.from({length:config.batchSize},(_,i)=>{
        const k = id+"/"+i;
        const opponent = smoke ? ["mirror","history"][i] :
          i<16?"mirror":i<24?"history":opponents[Math.floor((i-24)/2)];
        return {seat:i%2,opponent,seed:fresh(k),rng:fresh(k+"/sample"),draw:fresh(k+"/history")};
      });
      stages.push({id,kind:"train",round,batch,games,offset});
      offset+=games.length;
    }
    panel("dev",round,config.devDeals);
  }
  panel("holdout",0,config.holdoutDeals);
  return config;
}

// For each game average over its branches first, then average across valid games.
function fit(model,rows,leaf) {
  const gradient = model.value.map(()=>0);
  let loss = 0, labels = 0;
  for (const {sample,winner} of rows) {
    const examples = leaf ? sample.branches.filter(z=>z.x!==null) :
      [{x:sample.x,target:Number(winner===sample.seat)}];
    assert.ok(examples.length);
    labels+=examples.length;
    const weight = 1/(rows.length*examples.length);
    for (const {x,target} of examples) {
      const logit = model.value.reduce((sum,w,i)=>sum+w*x[i],0);
      loss+=weight*(Math.max(0,logit)-target*logit+Math.log1p(Math.exp(-Math.abs(logit))));
      const error = target-sim.valueProbability(model.value,x);
      x.forEach((v,i)=>gradient[i]+=weight*error*v);
    }
  }
  const value = model.value.map((w,i)=>w+gradient[i]);
  assert.ok(Number.isFinite(loss) && value.every(Number.isFinite));
  assert.deepEqual(model.policy,initial().policy);
  return {model:{policy:model.policy.slice(),value},loss,labels};
}

function update(models,rows) {
  const valid = rows.filter(r=>r.sample);
  assert.ok(valid.length,"No usable root in batch");
  const main = fit(models.candidate,valid,true), shadow = fit(models.shadow,valid,false);
  const sum = k=>rows.reduce((n,r)=>n+r[k],0);
  return {candidate:main.model,shadow:shadow.model,stats:{games:rows.length,valid:valid.length,
    skipped:rows.length-valid.length,leaves:main.labels,leafLoss:main.loss,rootLoss:shadow.loss,
    mainCpuUs:sum("mainCpuUs"),extraCpuUs:sum("extraCpuUs")}};
}

function createCycle(config) {
  const seed = initial(), pool = [seed], batches = [], curve = [];
  const snapshots = [{round:0,batch:0,candidate:seed,shadow:seed}];
  let candidate = seed, shadow = seed, parent = seed;
  let index = 0, misses = 0, severe = 0, reason = "", locked = null, holdout = null;
  const smoke = config.profile==="smoke";

  function next() {
    const s = config.stages[index];
    if (!s) return null;
    const {id,kind,round,offset} = s;
    if (kind==="train") {
      const source = digest(candidate), control = digest(shadow);
      const tasks = s.games.map((game,i)=>{
        const history = game.opponent==="history" ? pool[Math.floor(game.draw/2**32*pool.length)] : null;
        return {job:{index:offset+i,kind,split:id,...game,source,control,history:history?digest(history):null},
          models:{candidate,history}};
      });
      return {s,tasks};
    }
    const dev = kind==="dev", model = dev?candidate:parent;
    if (!dev) assert.ok(locked && locked.hash===digest(model) && !holdout);
    const panel = plan({kind,profile:config.profile,tracks:["search"],search,seeds:s.seeds,
      opponents:config.opponents,excludedSeeds:[],locked:locked?.hash},{candidate:model,parent});
    if (dev) panel.models.shadow = shadow;
    for (const j of panel.jobs) {
      j.index+=offset;
      j.split = id;
      j.model = digest(model);
      if (dev) {
        j.arms = [...j.arms,"shadow"];
        j.parent = digest(parent);
        j.control = digest(shadow);
      }
    }
    return {s,panel,tasks:panel.jobs.map(job=>({job,models:panel.models}))};
  }

  function complete({s,panel,tasks},rows) {
    assert.equal(s,config.stages[index]);
    assert.equal(rows.length,tasks.length);
    const {round,batch,kind} = s;
    index++;
    if (kind==="train") {
      const result = update({candidate,shadow},rows);
      const source = digest(candidate), control = digest(shadow);
      candidate = result.candidate;
      shadow = result.shadow;
      snapshots.push({round,batch,candidate,shadow});
      batches.push({round,batch,source,control,candidate:digest(candidate),shadow:digest(shadow),...result.stats});
      return;
    }
    // The shared report indexes jobs locally. Archive indices remain global.
    const local = (r,i)=>({...r,index:i});
    const stats = report({...panel,jobs:panel.jobs.map(local)},rows.map(local));
    if (kind==="holdout") {
      holdout = stats;
      return;
    }
    const track = stats.tracks.search;
    const contrast = group=>compare(group,"searched","shadow");
    const control = {pooled:contrast(rows),byOpponent:Object.fromEntries(config.opponents.map(o=>
      [o,contrast(rows.filter(r=>r.opponent===o))]))};
    const before = digest(parent);
    if (track.promote) {
      parent = candidate;
      pool.push(parent);
      misses = severe = 0;
    } else if (!smoke) {
      misses++;
      severe = track.comparisons.parentSearch.pooled.gain.mean<=-config.severe ? severe+1 : 0;
    }
    curve.push({round,parent:before,candidate:digest(candidate),shadow:digest(shadow),
      incumbent:digest(parent),misses,severe,stats,control});
    reason = smoke?"工程冒烟":severe>=config.severeLimit?"连续两轮严重退步":
      misses>=config.patience?"连续三轮未晋级":round===config.rounds?"达到四轮上限":"";
    if (reason) {
      // Only smoke exercises the holdout path with an unpromoted test snapshot.
      if (smoke) parent = candidate;
      if (smoke || pool.length>1) {
        locked = {hash:digest(parent),round:smoke?round:curve.filter(c=>c.stats.tracks.search.promote).at(-1).round,
          smokeOnly:smoke};
        index = config.stages.length-1;
      } else index = config.stages.length;
    }
  }
  function state() {
    return {snapshots,pool:pool.map(digest),training:digest(candidate),shadow:digest(shadow),
      incumbent:digest(parent),misses,severe,locked,index};
  }
  function stats() {
    return {batches,curve,locked,holdout,reason,quality:holdout?.quality??"NOT RUN"};
  }
  return {next,complete,state,stats};
}
module.exports = {schedule,update,createCycle};
