const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs"), os = require("node:os"), path = require("node:path");
const {execFileSync} = require("node:child_process");
const {gunzipSync} = require("node:zlib");
const sim = require("../game.simulation.cjs");
const {enter,armsFor,control,fromRecord,check} = require("../training/l6-timing/game.cjs");
const {panel,compare,summary,conclusion,selectCandidate} = require("../training/l6-timing/report.cjs");
const {protocol,schedule,verify} = require("../training/l6-timing/run.cjs");

test("switch at a fresh turn by leader score, never mid-turn, then stay active",()=>{
  const b = sim.createSimulation(2,317);
  assert.ok(enter(b,"opening",false));
  assert.ok(!enter(b,"middle",false));
  b.players[1].hand = [{point:6}];
  assert.ok(enter(b,"middle",false));
  assert.ok(!enter(b,"late",false));
  b.players[1].hand.push({point:6});
  assert.ok(enter(b,"late",false));
  for (const p of [{evolved:true},{returning:true},{primaryAction:"buy"}]) {
    b.perTurn = p;
    assert.ok(!enter(b,"late",false));
    assert.ok(enter(b,"late",true));
    assert.ok(!enter(b,"frozen",false));
  }
  assert.deepEqual(armsFor("late"),["frozen","opening","late","fixed"]);
  assert.deepEqual(armsFor("middle"),["frozen","opening","late","middle","fixed"]);
});

test("flat control is reproducible with recorded visits, compressed terminal tables respect seats",()=>{
  const b = sim.createSimulation(2,317);
  const a = control(b,25000,317);
  const d = control(b,1,317,a.visits);
  assert.deepEqual([a.id,a.visits,a.actions,a.copies],[d.id,d.visits,d.actions,d.copies]);
  const data = {original:"a",ids:["a","b"],counts:{seen:2,L3:2,L4:0},
    tables:["01","10","10"].map(winners=>({winners,lengths:[1,2]}))};
  assert.equal(fromRecord(data,0),"a");
  assert.equal(fromRecord(data,1),"a");
  data.counts = {seen:4,L3:4,L4:0};
  assert.equal(fromRecord(data,0),"a");
  assert.equal(fromRecord(data,1),"b");
  data.tables[1].winners="13";
  assert.throws(()=>fromRecord(data,1));
});

test("new shuffles are paired only within stage, rotate all seats and keep L6 out of selection",()=>{
  const jobs = schedule(false);
  assert.equal(jobs.length,320);
  const seeds = new Set(jobs.map(j=>j.seed));
  assert.equal(seeds.size,144);
  assert.equal(new Set(jobs.map(j=>j.rng)).size,320);
  for (const j of schedule(true)) assert.ok(!seeds.has(j.seed));
  for (const seed of seeds) {
    const group = jobs.filter(j=>j.seed===seed);
    assert.equal(new Set(group.map(j=>j.split)).size,1);
    for (const o of new Set(group.map(j=>j.opponent))) {
      assert.deepEqual(group.filter(j=>j.opponent===o).map(j=>j.seat),[0,1]);
      assert.equal(o==="L6",group[0].split==="transfer");
    }
  }
});

function fake(seed,seat,opponent,improve=false) {
  const d = {us:100,ms:1,tables:[{lengths:[3]}],ids:["a"]};
  const results = {};
  for (const arm of armsFor(null)) {
    const c = arm==="frozen"?{method:"frozen",us:5,ms:1,actions:3,copies:1}:
      arm==="fixed"?{method:"fixed",us:100,ms:1,allowance:100,ref:0,actions:4,copies:2}:{method:"risk",ref:0};
    results[arm] = {choices:[c],winner:improve && c.method==="risk"?seat:1-seat};
  }
  return {seed,seat,opponent,selected:null,results,records:[d],seconds:1};
}
test("pilot counted once, no signal stops, strongest eligible timing locked with ties preferring late",()=>{
  for (const improve of [false,true]) {
    const rows = schedule(false).slice(0,12).map(j=>fake(j.seed,j.seat,j.opponent,improve));
    const p = protocol(false);
    p.summarize("pilot",rows.slice(0,4));
    const d = p.summarize("development",rows.slice(4));
    assert.equal(d.pooled.late.pairs,12);
    assert.equal(d.pooled.late.gain.seeds,3);
    assert.equal(d.selected,improve?"late":null);
    assert.equal(!!p.stopAfter("development"),!improve);
    if (improve) {
      assert.throws(()=>p.summarize("replication",rows));
      d.byOpponent.L4.vsFrozen.late.gain.mean=-.01;
      assert.equal(selectCandidate(d.pooled,d.byOpponent),"middle");
    } else assert.match(summary("complete","",rows,12,{development:d},false),/没有|未动用/);
  }
});

test("cost mismatch blocks a same-budget claim, paired seat contrast uses shared shuffles",()=>{
  const rows = [1,2].flatMap(s=>[fake(s,0,"L4"),fake(s,1,"L4",true)]);
  assert.equal(compare(rows,"opening","frozen").seatGap.mean,1);
  const a = panel(rows,null);
  assert.ok(a.comparable);
  rows[0].results.fixed.choices[0].us=130;
  const b = panel(rows,null);
  assert.ok(!b.comparable);
  assert.equal(conclusion({replication:a,transfer:b},"opening").vsFixed,false);
});

test("offline smoke resumes across the pilot, development and both independent panels",t=>{
  const out = fs.mkdtempSync(path.join(os.tmpdir(),"timing-"));
  t.after(()=>fs.rmSync(out,{force:true,recursive:true}));
  const read = n=>fs.readFileSync(path.join(out,"handoff",n));
  const run = (...args)=>execFileSync(process.execPath,[require.resolve("../training/l6-timing/run.cjs"),
    "--smoke","--workers","2","--out",out,...args],{timeout:180000});
  run("--max-jobs","2");
  assert.equal(verify(out,true),"paused");
  const file = path.join(out,"checkpoints","0.json"), saved = fs.readFileSync(file);
  run();
  assert.equal(verify(out,true),"complete");
  assert.deepEqual(fs.readFileSync(file),saved);
  assert.ok(fs.existsSync(path.join(out,"RETURN.tar.gz")));
  const rows = gunzipSync(read("POSITIONS.jsonl.gz")).toString().trimEnd().split("\n").map(JSON.parse);
  assert.equal(rows.length,4);
  const {stats} = JSON.parse(read("RESULTS.json"));
  assert.equal(stats.development.pooled.late.pairs,2);
  assert.equal(rows[2].selected,"middle");
  assert.equal(rows[3].selected,"middle");
  stats.development.selected="middle";
  assert.doesNotMatch(summary("complete","",rows,4,stats,false),/undefined|NaN/);
  const r = rows.find(row=>row.records.length>0);
  assert.ok(r);
  const c = r.results.fixed.choices.find(x=>x.method==="fixed");
  const b = sim.createSimulation(2,r.seed);
  for (const id of r.results.fixed.moves.slice(0,c.step)) sim.applyGameAction(b,id);
  const d = control(b,c.allowance,c.rng,c.visits);
  assert.deepEqual([d.id,d.actions],[c.id,c.actions]);
  fs.appendFileSync(path.join(out,"handoff","SUMMARY.md"),"x");
  assert.throws(()=>verify(out,true));
  c.allowance++;
  return assert.rejects(check(r,true));
});
