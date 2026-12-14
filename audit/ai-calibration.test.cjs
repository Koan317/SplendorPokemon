const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs"), os = require("node:os"), path = require("node:path");
const {execFileSync} = require("node:child_process");
const {schedule,checkSeeds,report,summary} = require("../training/ai-calibration/run.cjs");
const {validate} = require("../training/ai-calibration/game.cjs");

test("current 20 percentage point limit uses unrounded wins and preserves individual gates",()=>{
  const {maxSpread} = require("./ai-calibration-v2.cjs");
  const {judgeTable} = require("../training/ai-calibration/run.cjs");
  assert.equal(maxSpread,.20);
  for (const games of [100,256,384,512]) {
    const allowed = Math.floor(games*.20);
    const check = (gap,passed=true)=>judgeTable({maxSpread},games/128,
      [games,games-gap,games-1].map(wins=>({games,wins,passed}))).passed;
    assert.equal(check(allowed),true);
    assert.equal(check(allowed+1),false);
    assert.equal(check(allowed,false),false);
  }
});

test("three published matchups share every fresh shuffle and rotate every seat",()=>{
  const {jobs,config} = schedule(false);
  assert.equal(jobs.length,3456);
  assert.equal(checkSeeds(config).shuffles,128);
  const keys = new Set(jobs.map(j=>[j.seed,j.n,j.high,j.seat].join("/")));
  assert.equal(keys.size,jobs.length);
  for (const seed of config.seeds.adjacent) for (const n of [2,3,4]) {
    for (const high of [2,3,4]) for (let seat=0;seat<n;seat++) {
      assert.ok(keys.has([seed,n,high,seat].join("/")));
    }
  }
});

test("historical v1 protocol preserves its original floors, confidence bounds and 15 point limit",()=>{
  const stage = schedule(false);
  const rows = stage.jobs.map(job=>({job,on:{moves:["end"],ms:[1],winner:job.seat},peakRssKiB:1}));
  const result = ()=>report(stage,rows);
  assert.equal(result().quality,"PASS");
  assert.equal(report(stage,rows.slice(1)).quality,"NOT RUN");
  assert.throws(()=>report(stage,[rows[0],rows[0]]));
  const two = rows.filter(r=>r.job.high===4 && r.job.n===2);
  const lose = row=>{row.on.winner=1-row.job.seat;};
  two.slice(0,38).forEach(lose);
  assert.equal(result().quality,"PASS");
  lose(two[38]);
  const wide = result();
  assert.ok(wide.tables[0].pairs.every(p=>p.passed));
  assert.equal(wide.tables[0].uniform,false);
  assert.equal(wide.tables[1].passed,true);
  assert.equal(wide.quality,"FAIL");
  assert.match(summary(wide),/均匀性 FAIL/);
  two.slice(39,103).forEach(lose);
  assert.equal(result().tables[0].pairs[2].passed,false);
  const equal = structuredClone(stage);
  equal.config.floor[2]=.50;
  for (const [i,row] of two.entries()) row.on.winner = i%2 ? row.job.seat : 1-row.job.seat;
  const pair = report(equal,rows).tables[0].pairs[2];
  assert.equal(pair.rate,.50);
  assert.equal(pair.ci95[0],.50);
  assert.equal(pair.passed,false);
});

test("tiny published calibration pauses, resumes, verifies and rejects a different winner",t=>{
  const out = fs.mkdtempSync(path.join(os.tmpdir(),"ai-calibration-"));
  t.after(()=>fs.rmSync(out,{force:true,recursive:true}));
  const cli = (...args)=>execFileSync(process.execPath,[require.resolve("../training/ai-calibration/run.cjs"),
    "--smoke","--out",out,...args],{encoding:"utf8",stdio:"pipe",timeout:120000});
  const read = file=>JSON.parse(fs.readFileSync(path.join(out,file)));
  assert.match(cli("--workers","1","--max-jobs","1"),/paused 1 NOT RUN/);
  assert.match(cli("--workers","2"),/complete 3 NOT RUN/);
  assert.match(cli("--verify"),/complete 3 NOT RUN/);
  const r = read("handoff/RESULTS.json");
  assert.equal(r.games,3);
  assert.equal(r.tables,undefined);
  const {spec} = read("handoff/MANIFEST.json");
  assert.ok(spec.sources["training/l4-acceptance/candidate.js"]);
  assert.ok(spec.sources["game.l1.js"]);
  assert.deepEqual(Object.keys(spec.snapshots).sort(),["base","capacity","l2","l3","pair","threat"]);
  const saved = read("checkpoints/0.json"), job = schedule(true).jobs[0];
  validate(saved.row,job);
  saved.row.on.winner = 1-saved.row.on.winner;
  assert.throws(()=>validate(saved.row,job));
  fs.writeFileSync(path.join(out,"checkpoints/0.json"),JSON.stringify(saved));
  assert.throws(()=>cli("--workers","1"),/损坏的断点/);
});
