const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path");
const {execFileSync} = require("node:child_process");
const {gzipSync,gunzipSync} = require("node:zlib");
const {hash} = require("../l4-oracle/protocol.cjs");
const {atomic} = require("../l4-oracle/run.cjs");
const {schedule,createCycle} = require("./cycle.cjs");
const {summary} = require("./report.cjs");

function groups(jobs) {
  const splits = new Map();
  for (const j of jobs) {
    if (!splits.has(j.split)) splits.set(j.split,[]);
    splits.get(j.split).push(j);
  }
  return splits;
}
function json(file,data) { atomic(file,JSON.stringify(data,null,2)+"\n"); }
function pack(out,identity,rows,cycle,info) {
  const dir = path.join(out,"handoff"), file = n=>path.join(dir,n);
  const chunks = [];
  for (let i=0;i<rows.length;i+=64) {
    chunks.push(gzipSync(rows.slice(i,i+64).map(r=>JSON.stringify(r)+"\n").join("")));
  }
  const bytes = chunks.length?Buffer.concat(chunks):gzipSync("");
  atomic(file("POSITIONS.jsonl.gz"),bytes);
  json(file("MODELS.json"),cycle.models());
  const result = {...info,...cycle.stats(),profile:identity.config.profile,
    signature:identity.signature,completed:rows.length,positionsSha256:hash(bytes),
    modelsSha256:hash(fs.readFileSync(file("MODELS.json")))};
  json(file("RESULTS.json"),result);
  atomic(file("SUMMARY.md"),summary(result.profile,result)+"\n");
  const dest = path.join(out,"RETURN.tar.gz");
  try {
    execFileSync("tar",["-czf",dest+".tmp","-C",dir,"."],{stdio:"pipe"});
    fs.renameSync(dest+".tmp",dest);
  } catch (e) {
    if (fs.existsSync(dest)) fs.renameSync(dest,dest+".previous-"+Date.now());
    console.error("打包失败，请压缩整个目录",dir,e.message);
  }
}

// Reconstruct each model from the archived, ordered per-game gradients.
// No new game, policy sampling, or holdout decision is made here.
function verify(out) {
  const tar = path.join(out,"RETURN.tar.gz");
  function read(name) {
    const f = path.join(out,"handoff",name);
    if (!fs.existsSync(tar)) return fs.readFileSync(f);
    const data = execFileSync("tar",["-xOzf",tar,"./"+name],{maxBuffer:256*2**20});
    if (fs.existsSync(f)) assert.ok(fs.readFileSync(f).equals(data),name);
    return data;
  }
  const {config,sources,node,models,signature} = JSON.parse(read("MANIFEST.json"));
  const r = JSON.parse(read("RESULTS.json")), saved = read("MODELS.json"), bytes = read("POSITIONS.jsonl.gz");
  assert.equal(signature,hash(JSON.stringify({config,sources,node,models})));
  assert.equal(r.signature,signature);
  assert.equal(r.profile,config.profile);
  assert.deepEqual(config.jobs,schedule(config));
  assert.equal(hash(bytes),r.positionsSha256);
  assert.equal(hash(saved),r.modelsSha256);
  assert.equal(JSON.parse(read("RUN.jsonl").toString().trimEnd().split("\n").at(-1)).event,r.status);
  const rows = new Map();
  // Decode one game at a time. A full run can exceed V8's single-string limit.
  const data = gunzipSync(bytes);
  for (let offset=0;offset<data.length;) {
    const end = data.indexOf(10,offset);
    assert.ok(end>offset,"Missing or incomplete game record");
    const row = JSON.parse(data.toString("utf8",offset,end)), job = config.jobs[row.index];
    offset = end+1;
    assert.ok(job && !rows.has(row.index));
    for (const [k,v] of Object.entries(job)) assert.deepEqual(row[k],v);
    rows.set(row.index,row);
  }
  assert.equal(rows.size,r.completed);
  if (r.status==="complete") {
    const cycle = createCycle(config);
    let elapsed = 0, reason = "", validate = false;
    for (const [split,jobs] of groups(config.jobs)) {
      const validation = jobs[0].kind==="holdout";
      const part = jobs.map(j=>rows.get(j.index)).filter(Boolean);
      const end = r.finished[split];
      if (validation && !reason) {
        reason = cycle.stopReason(r.trainMs);
        validate = cycle.lockCandidate();
      }
      if (validation ? !validate : reason) {
        assert.equal(part.length,0);
        assert.equal(end,undefined);
        continue;
      }
      if (end===undefined) {
        assert.ok(!validation && r.trainMs>=config.trainMs);
        for (const row of part) cycle.validate(row,config.jobs[row.index]);
        reason = cycle.stopReason(r.trainMs);
        validate = cycle.lockCandidate();
        continue;
      }
      assert.ok(end>=elapsed && end<=r.trainMs);
      elapsed = end;
      cycle.complete(jobs,part,end);
      if (!validation) {
        reason = cycle.stopReason(end);
        if (reason) validate = cycle.lockCandidate();
      }
    }
    assert.ok(reason && reason===r.reason);
    assert.equal(r.planned,r.completed);
    assert.deepEqual(cycle.models(),JSON.parse(saved));
    for (const [key,value] of Object.entries(cycle.stats())) assert.deepEqual(r[key],value,key);
    assert.equal(read("SUMMARY.md").toString(),summary(config.profile,r)+"\n");
  } else read("SUMMARY.md");
  return r.status;
}
module.exports = {groups,json,pack,verify};
