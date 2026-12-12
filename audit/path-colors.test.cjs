const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs"), os = require("node:os"), path = require("node:path");
const {execFileSync} = require("node:child_process");
const {gunzipSync} = require("node:zlib");
const sim = require("../game.simulation.cjs");
const {opening} = require("../training/path-study/targets.cjs");
const {variants,initialPrices} = require("../training/path-colors/policy.cjs");
const {evaluate,replay} = require("../training/path-colors/worker.cjs");
const {summarize,summary} = require("../training/path-colors/report.cjs");
const {plan,verify} = require("../training/path-colors/run.cjs");

test("same visible setup and legal payment give the same choices with reversed hidden decks",()=>{
  const b = sim.createSimulation(2,317), market = b.market.slotsByLevel;
  const target = opening(market).cheap, prices = initialPrices(market,target);
  const input = ()=>sim.prepareDecision(b,2).input;
  assert.equal(variants(input(),prices,target,"take3:0,1,4"),null);
  for (const id of ["take3:0,1,4","end","take3:0,1,3","end"]) sim.applyGameAction(b,id);
  const original = input(), snapshot = JSON.stringify(original), id = "take3:1,2,4";
  const v = variants(original,prices,target,id);
  assert.equal(JSON.stringify(original),snapshot);
  assert.equal(new Set([v.base,v.high,v.low]).size,3);
  assert.equal(new Set(v.matched.map(a=>a.left.reduce((n,x)=>n+x))).size,1);
  for (const deck of Object.values(b.decks)) deck.reverse();
  assert.deepEqual(variants(input(),prices,target,id),v);
  const tie = variants(input(),[],target,id);
  assert.equal(tie.high,id);
  assert.equal(tie.low,id);
  sim.applyGameAction(b,id);
  sim.applyGameAction(b,"end");
  const steal = sim.enumerateActions(b).find(a=>a.type==="reserve" && a.cardId===target);
  sim.applyGameAction(b,steal.id);
  sim.applyGameAction(b,"end");
  assert.equal(variants(input(),prices,target,id),null);
});

test("fork once, verify the purchased card, turn and actual payment on every replay",async()=>{
  const job = {n:2,seed:317,seat:0,follow:"R4+",opponent:"L3"};
  const row = await evaluate({job}), {games,plan:p} = row.targets[row.cheap];
  assert.equal(row.cheap,row.useful);
  assert.equal(Object.keys(row.targets).length,1);
  assert.equal(Object.keys(games).length,3);
  for (const [k,g] of Object.entries(games)) {
    assert.deepEqual(g.moves.slice(0,p.step),games[p.base].moves.slice(0,p.step));
    assert.equal(g.moves[p.step],k);
    assert.deepEqual(g.first,{id:row.cheap,turn:3,left:p.matched.find(x=>x.id===k).left});
    assert.throws(()=>replay(job,row.cheap,p,g.moves.slice(0,-1)));
  }
});

test("missed targets and no-ops stay paired, selectors and seats share the shuffle",()=>{
  function fake(seed,seat,change) {
    const original = {winner:1-seat,stolen:{turn:1},first:null,six:10,reached:null};
    const high = {winner:seat,stolen:null,first:{id:"t"},six:8,reached:30};
    return {seed,seat,n:2,cheap:"t",useful:"t",targets:{t:{
      games:{original,high},plan:change?{}:null,
      choices:{base:"original",high:change?"high":"original",low:"original"}}}};
  }
  const s = summarize("primary",[fake(1,0,true),fake(1,1,false),fake(2,0,false),fake(2,1,false)]);
  assert.deepEqual([s.primary.pairs,s.primary.net.seeds,s.primary.changed,s.arms.high.stolen],[8,2,2,6]);
  assert.equal(s.primary.net.mean,0.25);
  assert.equal(s.primary.saved18Both,null);
  assert.equal(s.primary.savedCapped.mean,1.75);
  assert.deepEqual(s.primary.net.ci95,[0,0.5]);
});

test("all panels fixed before results, fresh shuffles and complete seat rotations",()=>{
  const {tasks,identity} = plan(false), {seeds} = identity.config;
  const all = new Set(Object.values(seeds).flat());
  assert.equal(all.size,192);
  assert.equal(tasks.length,832);
  for (const {job} of plan(true).tasks) assert.ok(!all.has(job.seed));
  for (const seed of require("./p5-adjacent-seeds.json")) assert.ok(!all.has(seed));
  for (const {job:{seed,n,split}} of tasks) {
    const seats = tasks.filter(t=>t.job.seed===seed && t.job.split===split).map(t=>t.job.seat);
    assert.deepEqual(seats,Array.from({length:n},(_,i)=>i));
  }
});

test("one offline command pauses and resumes through all five panels and exports evidence",t=>{
  const out = fs.mkdtempSync(path.join(os.tmpdir(),"path-colors-"));
  t.after(()=>fs.rmSync(out,{recursive:true,force:true}));
  const read = name=>fs.readFileSync(path.join(out,"handoff",name));
  const run = (...args)=>execFileSync(process.execPath,[require.resolve("../training/path-colors/run.cjs"),
    "--smoke","--workers","2","--out",out,...args]);
  run("--max-jobs","2");
  assert.equal(verify(out),"paused");
  const file = i=>path.join(out,"checkpoints",i+".json");
  const original = fs.readFileSync(file(0));
  fs.writeFileSync(file(1),"invalid");
  run();
  assert.equal(verify(out),"complete");
  assert.deepEqual(fs.readFileSync(file(0)),original);
  assert.match(read("RUN.jsonl").toString(),/bad-checkpoint/);
  const r = JSON.parse(read("RESULTS.json"));
  const rows = gunzipSync(read("POSITIONS.jsonl.gz")).toString().trimEnd().split("\n").map(JSON.parse);
  assert.equal(rows.length,6);
  assert.equal(r.profile,"smoke");
  for (const split of Object.keys(r.stats)) {
    assert.deepEqual(r.stats[split],summarize(split,rows.filter(row=>row.split===split)));
  }
  assert.doesNotMatch(summary("complete","",rows,6,r.stats,false),/undefined|NaN/);
  assert.match(read("SUMMARY.md").toString(),/冒烟/);
  const tar = path.join(out,"RETURN.tar.gz");
  const listing = execFileSync("tar",["-tzf",tar],{encoding:"utf8"});
  for (const name of ["RESULTS.json","MANIFEST.json","RUN.jsonl","POSITIONS.jsonl.gz","SUMMARY.md"]) {
    assert.ok(listing.includes(name));
  }
  const report = path.join(out,"handoff","SUMMARY.md"), saved = read("SUMMARY.md");
  fs.appendFileSync(report,"x");
  assert.throws(()=>verify(out),/Archive mismatch/);
  fs.writeFileSync(report,saved);
  fs.appendFileSync(path.join(out,"handoff","POSITIONS.jsonl.gz"),"x");
  assert.throws(()=>verify(out));
});
