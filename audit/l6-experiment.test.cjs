const test = require("node:test"), assert = require("node:assert/strict");
const fs = require("node:fs"), os = require("node:os"), path = require("node:path");
const {plan} = require("../training/l6-experiment/plan.cjs");
const {evaluate,validate} = require("../training/l6-experiment/game.cjs");
const {report} = require("../training/l6-experiment/report.cjs");
const {run,verify} = require("../training/l6-experiment/run.cjs");
const {initial,digest,update} = require("../training/l6-routes/learning.cjs");
const {evaluate:legacy} = require("../training/l6-selfplay/worker.cjs");

const models = {parent:initial(),candidate:initial(),history:initial()};
models.parent.policy[0] = .25;
models.candidate.policy[1] = -.45;
const dev = {profile:"smoke",kind:"dev",tracks:["direct","search"],opponents:["L3"],
  seeds:[12345],excludedSeeds:[],search:{width:4,depth:10}};
const train = {profile:"smoke",kind:"train",mix:.8,excludedSeeds:[],
  games:["mirror","history","R4+","R4+","L3","L4","L6"].map((opponent,i)=>
    ({seed:151+i,seat:i%2,rng:501+i,opponent}))};

test("explicit panel, locked snapshot, reserved shuffles and 32-bit seed aliases",()=>{
  for (const change of [{seeds:[12345,12345]},{excludedSeeds:[12345]},{seeds:[2**32+12345]},
    {opponents:["L3","L3"]},{search:{width:0,depth:10}},{tracks:["bad"]},
    {kind:"holdout",tracks:["direct"],locked:digest(models.parent)}]) {
    assert.throws(()=>plan({...dev,...change},models));
  }
  assert.throws(()=>plan({...train,games:[train.games[0],train.games[0]]},models));
  assert.deepEqual(plan(dev,models).jobs.map(j=>j.seat),[0,1]);
});

test("shared actor loop matches legacy trajectories, probabilities, gradients and update",async()=>{
  for (const mix of [0,.8]) {
    const stage = plan({...train,mix,games:mix?train.games:train.games.slice(0,2)},models);
    const rows = [], old = [];
    for (const job of stage.jobs) {
      const row = await evaluate(job,stage);
      validate(row,job,stage);
      const ref = await legacy({job,model:models.parent,history:models.history});
      for (const k of ["moves","traces","dictionary","gradient","winner"]) assert.deepEqual(row[k],ref[k]);
      old.push(ref);
      rows.push(row);
    }
    assert.deepEqual(report(stage,rows).candidate,update(models.parent,old));
  }
});

test("four roots and ten actions match old greedy search, including a distinct searched parent",async()=>{
  const stage = plan(dev,models), job = stage.jobs[0];
  const row = await evaluate(job,stage);
  validate(row,job,stage);
  const old = model=>legacy({job:{...job,arms:["next","searched"]},model,parent:models.parent});
  for (const [model,direct,search] of [[models.parent,"parent","parentSearch"],[models.candidate,"next","searched"]]) {
    const ref = await old(model);
    assert.deepEqual(row.results[direct].moves,ref.results.next.moves);
    assert.deepEqual(row.results[search].moves,ref.results.searched.moves);
  }
  assert.equal(report(stage,[row]).tracks,undefined);
  assert.throws(()=>report(stage,[row,row]));
});

// Synthetic outcomes exercise thresholds only. No formal games or holdout seeds are run.
function panel(kind,tracks,win) {
  const stage = plan({...dev,kind,tracks,profile:"formal",locked:digest(models.candidate),
    seeds:Array.from({length:50},(_,i)=>100+i),opponents:["L3","L4"]},models);
  const rows = stage.jobs.map(j=>({...j,results:Object.fromEntries(j.arms.map(k=>{
    const won = win(k,j.index,j.opponent);
    return [k,{winner:won?j.seat:1-j.seat,moves:[Number(won)],ms:[1],cpu:1}];
  }))}));
  return report(stage,rows);
}

test("development gates separate direct and search, guard is pooled versus initial",()=>{
  function trial(loss,gain) {
    return panel("dev",dev.tracks,(k,i)=>k==="initial"?i<loss:k==="searched" && i<gain).tracks;
  }
  const exact = trial(10,6);
  assert.equal(exact.direct.promote,false);
  assert.equal(exact.search.promote,true);
  assert.equal(trial(11,10).search.promote,false);
  assert.equal(trial(0,5).search.promote,false);
  const direct = panel("dev",dev.tracks,(k,i)=>k==="next" && i<6);
  assert.equal(direct.tracks.direct.promote,true);
  assert.equal(direct.tracks.search.promote,false);
  assert.equal(direct.quality,"NOT RUN");
});

test("each track checks each opponent against its own parent, including exactly minus five",()=>{
  for (const n of [5,6]) {
    const result = panel("dev",dev.tracks,(k,i,o)=>["next","searched"].includes(k)?
      o==="L3" && i<28:["parent","parentSearch"].includes(k) && o==="L4" && i<2*n);
    for (const t of Object.values(result.tracks)) assert.equal(t.promote,n===5);
  }
});

test("holdout requires effect size and strictly positive lower bound for each control",()=>{
  const direct = fn=>panel("holdout",["direct"],fn);
  assert.equal(direct((k,i)=>k==="next" && i%20===0).quality,"PASS");
  assert.equal(direct((k,i)=>k==="next" && i%25===0).quality,"FAIL");
  const uncertain = direct((k,i)=>k==="next"?i<105:i>=105);
  assert.equal(uncertain.tracks.direct.comparisons.initial.pooled.gain.seeds,50);
  assert.equal(uncertain.quality,"FAIL");
  const zero = direct((k,i)=>k==="next" && i<12);
  const gain = zero.tracks.direct.comparisons.initial.pooled.gain;
  assert.equal(gain.mean,.06);
  assert.equal(gain.ci95[0],0);
  assert.equal(zero.quality,"FAIL");
  for (const tied of ["initialSearch","frozen",null]) {
    const r = panel("holdout",["search"],k=>k==="searched" || k===tied);
    assert.equal(r.quality,tied?"FAIL":"PASS");
    assert.equal(r.tracks.search.identicalControls,tied?0:200);
  }
});

function output(t) {
  const out = fs.mkdtempSync(path.join(os.tmpdir(),"l6-experiment-"));
  t.after(()=>fs.rmSync(out,{force:true,recursive:true}));
  return out;
}

test("training resumes from hashed checkpoints and replays its update from the portable archive",async t=>{
  const out = output(t), tar = path.join(out,"RETURN.tar.gz");
  const options = {...train,games:train.games.slice(0,3)};
  await run(options,models,{out,maxJobs:1});
  assert.equal(verify(tar).status,"paused");
  await assert.rejects(run({...options,mix:.7},models,{out}),/config/);
  await assert.rejects(run(options,{...models,parent:initial()},{out}),/snapshots/);
  const result = await run(options,models,{out,workers:2});
  assert.equal(result.status,"complete");
  assert.deepEqual(verify(tar),result);
  const file = path.join(out,"checkpoints","0.json");
  const bad = JSON.parse(fs.readFileSync(file));
  bad.row.winner = 1-bad.row.winner;
  fs.writeFileSync(file,JSON.stringify(bad));
  await assert.rejects(run(options,models,{out}));
});

test("smoke exercises both seats and archive evidence without a quality verdict",async t=>{
  const out = output(t);
  const result = await run(dev,models,{out,workers:2});
  assert.equal(result.quality,"NOT RUN");
  assert.equal(result.tracks.search.promote,undefined);
  assert.equal(result.completed,2);
  assert.deepEqual(verify(path.join(out,"RETURN.tar.gz")),result);
  const {spec} = JSON.parse(fs.readFileSync(path.join(out,"handoff","MANIFEST.json")));
  for (const file of ["game.engine.js","training/l6-local/model.json","training/p4-paired/l3.json"]) {
    assert.ok(spec.decision[file],file);
  }
  assert.ok(spec.tooling["training/l6-experiment/run.cjs"]);
});

test("locked search smoke records both controls, validates signatures and has no quality verdict",async t=>{
  const out = output(t), tar = path.join(out,"RETURN.tar.gz");
  const result = await run({...dev,kind:"holdout",tracks:["search"],locked:digest(models.candidate),
    seeds:[12346],excludedSeeds:dev.seeds},models,{out,workers:2});
  assert.equal(result.quality,"NOT RUN");
  assert.equal(result.tracks.search.passed,undefined);
  assert.deepEqual(Object.keys(result.costs),["searched","initialSearch","frozen"]);
  const {signature} = JSON.parse(fs.readFileSync(path.join(out,"identity.json")));
  assert.deepEqual(verify(tar,signature),result);
  assert.throws(()=>verify(tar,"different"));
});
