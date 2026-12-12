const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs"), os = require("node:os"), path = require("node:path");
const {execFileSync} = require("node:child_process");
const {gunzipSync,gzipSync} = require("node:zlib");
const {hash} = require("../training/l4-oracle/protocol.cjs");
const {verify:verifyBatch} = require("../training/l6-timing/run.cjs");
const {strictChoice,fromRecord} = require("../training/l6-timing/game.cjs");
const {cost} = require("../training/l6-timing/report.cjs");
const {inspect} = require("../training/l6-strict/worker.cjs");
const {summary,advance,verdict} = require("../training/l6-strict/report.cjs");
const {schedule,protocol,verify} = require("../training/l6-strict/run.cjs");
const {opponents} = require("../training/l6-late/worker.cjs");

function table(labels,seat) {
  const d = {original:"a",ids:["a","b","c"],counts:{seen:2,L3:2,L4:0},
    tables:labels.map(winners=>({winners,lengths:[2,2,2]}))};
  d.id = fromRecord(d,seat);
  return d;
}

test("keep frozen on exact weighted ties even with different vote counts, for either seat",()=>{
  for (const seat of [0,1]) {
    const d = table(["011","100","100"],seat);
    assert.equal(d.id,"a");
    assert.deepEqual(strictChoice(d,seat,"b"),{id:"b",best:10,old:10});
    assert.throws(()=>strictChoice(d,seat,"missing"));
    const flat = table(["000","000","000"],seat);
    assert.equal(strictChoice(flat,seat,"c").id,"c");
  }
});

test("strict improvement retains the pre-existing risk choice among tied alternatives",()=>{
  const d = table(["100","100","100"],0);
  assert.equal(d.id,"b");
  assert.deepEqual(strictChoice(d,0,"a"),{id:"b",best:20,old:0});
  assert.equal(strictChoice(d,0,"c").id,"c");
});

test("new shuffles are isolated, development failures stop without consuming validation",()=>{
  const jobs = schedule(false);
  assert.equal(jobs.length,640);
  assert.equal(jobs.filter(j=>j.split==="development").length,128);
  const seen = new Set([...require("../training/l6-late/run.cjs").schedule(false),...schedule(true)].map(j=>j.seed));
  for (let i=0;i<jobs.length;i+=2) {
    const a=jobs[i],b=jobs[i+1];
    assert.deepEqual([a.seat,b.seat],[0,1]);
    assert.deepEqual([a.seed,a.replySeed,a.split],[b.seed,b.replySeed,b.split]);
    assert.ok(!seen.has(a.seed));
    seen.add(a.seed);
  }
  const score = (mean,lo=.01)=>({gain:{mean,ci95:[lo,1]}});
  const groups = Object.fromEntries(opponents.map(k=>[k,{vsLate:score(.05),vsFrozen:{strict:score(.05)},
    vsFixed:score(.05),comparable:true}]));
  assert.ok(advance(score(.05),groups));
  assert.ok(!advance(score(.049),groups));
  assert.ok(!advance(score(.05,0),groups));
  assert.ok(verdict(groups).vsFixed);
  groups.mcts.comparable=false;
  groups.L4.vsLate=score(-.01);
  assert.ok(!advance(score(.1),groups));
  assert.deepEqual(verdict(groups),{vsLate:false,vsFrozen:true,comparable:false,vsFixed:false});
  assert.ok(protocol(false).stopAfter("development",{development:{advance:false}}));
  assert.ok(!protocol(false).stopAfter("development",{development:{advance:true}}));
});

test("formal return verification applies the development gate before requiring later rows",t=>{
  // Only test the handoff contract. No games or real holdout seeds are needed.
  const out = fs.mkdtempSync(path.join(os.tmpdir(),"strict-gate-"));
  t.after(()=>fs.rmSync(out,{force:true,recursive:true}));
  const dir = path.join(out,"handoff");
  fs.mkdirSync(dir);
  const write = (name,data)=>fs.writeFileSync(path.join(dir,name),data);
  const jobs = [{index:0,split:"development"},{index:1,split:"L4"}];
  const identity = {config:{profile:"formal",jobs},sources:{},node:process.version,models:{}};
  const signature = hash(JSON.stringify(identity));
  write("MANIFEST.json",JSON.stringify({...identity,signature}));
  write("RUN.jsonl",JSON.stringify({event:"complete"}));
  const p = protocol(false);
  const batch = {schedule:()=>jobs,summary:()=>"",protocol:()=>({
    stages:["development","L4"],stopAfter:p.stopAfter,
    summarize:(_,group)=>({advance:group[0].advance})
  })};
  write("SUMMARY.md","\n");
  function fixture(advance,includeValidation) {
    const rows = [{...jobs[0],advance}], stats = {development:{advance}};
    if (includeValidation) {
      rows.push({...jobs[1],advance:true});
      stats.L4={advance:true};
    }
    const bytes = gzipSync(rows.map(r=>JSON.stringify(r)).join("\n"));
    write("POSITIONS.jsonl.gz",bytes);
    write("RESULTS.json",JSON.stringify({signature,profile:"formal",status:"complete",stats,
      planned:rows.length,completed:rows.length,positionsSha256:hash(bytes),
      reason:p.stopAfter("development",stats)??""}));
  }
  fixture(false,false);
  assert.equal(verifyBatch(out,false,batch),"complete");
  fixture(true,true);
  assert.equal(verifyBatch(out,false,batch),"complete");
  fixture(true,false);
  assert.throws(()=>verifyBatch(out,false,batch),assert.AssertionError);
  fixture(false,true);
  assert.throws(()=>verifyBatch(out,false,batch),assert.AssertionError);
});

test("strict CPU, simulation steps and copies include its frozen lookup",()=>{
  const r={records:[{us:20,ms:2,ids:["a","b"],tables:[{lengths:[3,4]}]}],
    results:{strict:{choices:[{method:"risk",ref:0,base:{us:5,ms:1,actions:3,copies:1}}]}}};
  const x = cost([r],"strict");
  assert.deepEqual([x.cpu,x.meanMs,x.actions,x.copies],[25,3,10,3]);
});

test("one offline run resumes both phases, replays weighted ties and verifies archive",t=>{
  const out = fs.mkdtempSync(path.join(os.tmpdir(),"l6-strict-"));
  t.after(()=>fs.rmSync(out,{recursive:true,force:true}));
  const read = n=>fs.readFileSync(path.join(out,"handoff",n));
  const run = (...args)=>execFileSync(process.execPath,[require.resolve("../training/l6-strict/run.cjs"),
    "--smoke","--workers","2","--out",out,...args],{timeout:180000});
  run("--max-jobs","4");
  assert.equal(verify(out,true),"paused");
  const file = path.join(out,"checkpoints","0.json"), saved = fs.readFileSync(file);
  run();
  assert.equal(verify(out,true),"complete");
  assert.deepEqual(fs.readFileSync(file),saved);
  assert.ok(fs.existsSync(path.join(out,"RETURN.tar.gz")));
  const rows = gunzipSync(read("POSITIONS.jsonl.gz")).toString().trimEnd().split("\n").map(JSON.parse);
  const {stats} = JSON.parse(read("RESULTS.json"));
  assert.equal(rows.length,8);
  assert.equal(stats.development.pooled.pairs,4);
  for (const r of rows) {
    assert.equal(!!r.results.fixed,r.split!=="development");
    assert.deepEqual(inspect(r),r.audit);
    for(const c of r.results.fixed?.choices??[]) if (c.method==="fixed") {
      assert.equal(c.allowance,Math.max(1,r.records[c.ref].us+c.extra));
    }
  }
  const r = rows.find(r=>r.audit.first);
  assert.ok(r);
  const c = r.results.strict.choices.find(c=>c.step===r.audit.first.step);
  c.old++;
  assert.throws(()=>inspect(r));
  for (const advance of [true,false]) {
    stats.development.advance=advance;
    assert.doesNotMatch(summary("complete","",rows,8,stats,false),/undefined|NaN/);
  }
  assert.match(read("SUMMARY.md").toString(),/冒烟/);
  fs.appendFileSync(path.join(out,"handoff","SUMMARY.md"),"x");
  assert.throws(()=>verify(out,true));
});
