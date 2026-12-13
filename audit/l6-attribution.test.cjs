const test = require("node:test"), assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path"), os = require("node:os");
const {execFileSync} = require("node:child_process");
const {gunzipSync} = require("node:zlib");
const {root} = require("../training/l4-oracle/protocol.cjs");
const {settings,prepare} = require("../training/l6-attribution/run.cjs");
const {analyze,describe} = require("../training/l6-attribution/report.cjs");
const {initial} = require("../training/l6-routes/learning.cjs");
const {evaluate:legacy} = require("../training/l6-selfplay/worker.cjs");
const {plan} = require("../training/l6-experiment/plan.cjs");
const {validate} = require("../training/l6-experiment/game.cjs");
const {report} = require("../training/l6-experiment/report.cjs");
const missing = !["l6-selfplay-v1","l6-exploration-v2"].every(name=>
  fs.existsSync(path.join(root,"offline-results",name,"RETURN.tar.gz")));

test("a diagnostic needs explicit scope and smoke never writes to the full output",()=>{
  for (const args of [[],["--rounds","1"],["--smoke","--full"],["--full","--hours","0"]]) {
    assert.throws(()=>settings(args));
  }
  assert.notEqual(settings(["--smoke"]).out,settings(["--full"]).out);
});

test("factorial effects, interaction, average contributions and paired difference cluster on shuffles",()=>{
  const rows = [];
  for (const [round,wins] of [[1,["both"]],[2,["rank","both"]]]) {
    for (const seed of [1,2]) for (const seat of [0,1]) {
      const results = Object.fromEntries(["base","rank","leaf","both"].map(k=>
        [k,{winner:wins.includes(k)?seat:1-seat,moves:[wins.includes(k)]}]));
      rows.push({round,seed:round*10+seed,seat,opponent:"L3",results});
    }
  }
  const rounds = analyze(rows), [a,b] = rounds.map(r=>r.pooled.measures);
  assert.deepEqual(a.interaction.ci95,[1,1]);
  assert.equal(a.rankAverage.mean,.5);
  assert.equal(a.leafAverage.mean,.5);
  assert.equal(b.rankOnly.mean,1);
  assert.equal(b.difference.mean,1);
  assert.equal(b.interaction.mean,0);
  assert.equal(b.total.seeds,2);
  assert.equal(rounds[1].byOpponent.L3.contrasts["rank-base"].rescued,4);
  assert.equal(rounds[0].bySeat[0].measures.total.positions,2);
  assert.doesNotMatch(describe({rounds}),/NaN|undefined/);
  // A win by either individual change can be redundant when used together.
  for (const r of rows) r.results.leaf = r.results.both;
  const m = analyze(rows)[1].pooled.measures;
  assert.equal(m.interaction.mean,-1);
  assert.equal(m.rankOnly.mean+m.leafOnly.mean+m.interaction.mean,m.total.mean);
  assert.equal(m.rankAverage.mean+m.leafAverage.mean,m.total.mean);
});

test("the pinned schedule contains only paired development tasks, never training or independent data",{skip:missing},()=>{
  const {config,models,controls} = prepare(settings(["--full"]));
  const stage = plan(config,models);
  assert.equal(stage.jobs.length,512);
  assert.equal(stage.config.thresholds,null);
  assert.throws(()=>plan({...config,panels:config.panels.slice(0,1)},models));
  assert.equal(controls.length,512);
  assert.equal(new Set(stage.jobs.map(j=>j.seed)).size,64);
  assert.equal(new Set(stage.jobs.map(j=>j.sourceIndex)).size,512);
  assert.notDeepEqual(models.round1,models.round2);
  for (const j of stage.jobs) assert.ok(j.sourceIndex>=1024+(j.round-1)*1280 && j.sourceIndex<1280*j.round);
  assert.throws(()=>plan(config,{...models,round2:models.round1}));
  // Synthetic hybrids duplicate base. Only the archived total should remain.
  const rows = stage.jobs.map(j=>({...j,results:{...controls[j.index],
    rank:controls[j.index].base,leaf:controls[j.index].base}}));
  assert.equal(report(stage,rows.slice(0,256)).rounds,undefined);
  const result = report(stage,rows);
  assert.equal(result.quality,"NOT RUN");
  assert.equal(result.tracks,undefined);
  assert.deepEqual(result.rounds.map(r=>r.pooled.measures.total.mean),[14/256,8/256]);
  assert.deepEqual(result.rounds.map(r=>r.pooled.measures.total.ci95),[[5/256,23/256],[-9/256,24/256]]);
  config.references.reverse();
  assert.throws(()=>plan(config,models));
});

test("one smoke shuffle resumes, matches both original hybrid policies and rejects edited controls",{skip:missing},async t=>{
  const out = fs.mkdtempSync(path.join(os.tmpdir(),"l6-attribution-"));
  t.after(()=>fs.rmSync(out,{recursive:true,force:true}));
  const cli = (...args)=>execFileSync(process.execPath,[require.resolve("../training/l6-attribution/run.cjs"),
    "--smoke","--out",out,...args],{encoding:"utf8",timeout:120000});
  assert.match(cli("--max-jobs","1"),/paused 1\/2/);
  assert.match(cli(),/complete 2\/2/);
  assert.match(cli("--verify"),/complete 2\/2/);
  const read = file=>fs.readFileSync(path.join(out,"handoff",file));
  const models = JSON.parse(read("MODELS.json"));
  const stage = plan(JSON.parse(read("MANIFEST.json")).spec.config,models);
  const rows = gunzipSync(read("POSITIONS.jsonl.gz")).toString().trimEnd().split("\n").map(JSON.parse);
  const result = report(stage,rows);
  assert.equal(result.quality,"NOT RUN");
  assert.equal(result.rounds,undefined);
  assert.equal(result.tracks,undefined);
  assert.equal(result.timingSource.base,"batch26");
  const zero = initial(), next = models.round1;
  for (const [k,model] of Object.entries({rank:{policy:next.policy,value:zero.value},
    leaf:{policy:zero.policy,value:next.value},base:zero,both:next})) {
    const job = {...stage.jobs[0],kind:"dev",arms:["searched"]};
    const ref = await legacy({job,model,parent:zero});
    assert.deepEqual(rows[0].results[k].moves,ref.results.searched.moves);
    assert.equal(rows[0].results[k].winner,ref.results.searched.winner);
  }
  rows[0].results.both.cpu++;
  assert.throws(()=>validate(rows[0],stage.jobs[0],stage),/controls mismatch/);
});
