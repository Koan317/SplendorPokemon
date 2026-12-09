const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const os = require("node:os");
const {execFileSync} = require("node:child_process");
const {gunzipSync} = require("node:zlib");
const {choose,policies,worldSeed} = require("../training/l4-oracle/position.cjs");
const {jobsFor,manifest,splits,hash} = require("../training/l4-oracle/protocol.cjs");
const {verify} = require("../training/l4-oracle/report.cjs");
const {runJobs} = require("../training/l4-oracle/workers.cjs");

test("full coverage choices preserve reference ties and only use the configured search worlds",() => {
  const search = [[1,1,1,0],[1,1,1,0],[1,0,1,1],[1,1,0,1]].map(row => row.map(w => [w,25]));
  assert.equal(choose(search,0,0,policies.full),3);
  assert.equal(choose(search,0,3,policies.full),3);
  assert.equal(choose(search,0,1,policies.guarded),1);
  assert.equal(choose(search,0,1,policies.half),3);
});

test("two workers complete two isolated one-world smoke jobs",async () => {
  const {config} = manifest(true);
  const rules = {2:["full"]};
  const jobs = ["discovery","development"].flatMap(split => jobsFor(config,split,rules));
  const seen = new Set();
  await runJobs(jobs,2,new AbortController().signal,{progress() {},log() {},save(row,job) {
    verify(row,job);
    seen.add(job.index);
  }});
  assert.equal(seen.size,2);
});

test("formal plan separates source, selection and evaluation seeds, and rotates every seat without playing",() => {
  const {config,models} = manifest(false);
  const sources = Object.values(config.sets).flat();
  assert.equal(new Set(sources).size,88);
  for (const m of Object.values(models)) assert.match(m.sha256,/^[a-f0-9]{64}$/);
  const used = new Set(sources);
  const rules = Object.fromEntries(config.players.map(n => [n,["full"]]));
  const jobs = splits.flatMap(split => jobsFor(config,split,rules));
  assert.equal(jobs.length,792);
  for (const job of jobs) {
    for (const offset of [0,64]) for (let i=0;i<48;i++) {
      const seed = worldSeed(job,offset+i);
      assert.ok(!used.has(seed));
      used.add(seed);
    }
  }
  for (const seed of sources) for (const n of config.players) {
    assert.deepEqual(jobs.filter(j => j.n===n && j.seed===seed).map(j => j.seat),Array.from({length:n},(_,i) => i));
  }
});

test("tiny offline run pauses, resumes, repairs a corrupt checkpoint, and exports reproducible outcomes",t => {
  const out = fs.mkdtempSync(path.join(os.tmpdir(),"splendor-oracle-test-"));
  t.after(() => fs.rmSync(out,{recursive:true,force:true}));
  const run = (...args) => execFileSync(process.execPath,[require.resolve("../training/l4-oracle/run.cjs"),
    "--smoke","--workers","1","--out",out,...args],{encoding:"utf8"});
  const files = path.join(out,"handoff");
  const read = name => JSON.parse(fs.readFileSync(path.join(files,name)));
  run("--max-jobs","1");
  assert.equal(read("RESULTS.json").status,"paused");
  assert.equal(read("RESULTS.json").completed,1);
  run();
  const report = read("RESULTS.json"), m = read("MANIFEST.json");
  assert.equal(report.status,"complete");
  assert.equal(report.completed,3);
  const details = () => gunzipSync(fs.readFileSync(path.join(files,"POSITIONS.jsonl.gz"))).toString().trim();
  const first = details();
  const rows = first.split("\n").map(line => JSON.parse(line));
  assert.equal(rows.length,3);
  for (const row of rows) {
    verify(row,row.job);
    assert.equal(row.actions.length,row.ids.length);
  }
  assert.equal(report.signature,m.signature);
  assert.equal(hash(fs.readFileSync(path.join(files,"POSITIONS.jsonl.gz"))),report.positionsSha256);
  assert.ok(fs.existsSync(path.join(files,"SUMMARY.md")));
  const bundle = path.join(out,"RETURN.tar.gz");
  if (fs.existsSync(bundle)) {
    const listing = execFileSync("tar",["-tf",bundle],{encoding:"utf8"});
    for (const name of ["SUMMARY.md","RESULTS.json","MANIFEST.json","RUN.jsonl","POSITIONS.jsonl.gz"]) {
      assert.ok(listing.includes(name));
    }
  }
  fs.writeFileSync(path.join(out,"checkpoints","2.json"),"interrupted");
  run();
  assert.equal(details(),first);
  assert.match(fs.readFileSync(path.join(files,"RUN.jsonl"),"utf8"),/invalid-checkpoint/);
});
