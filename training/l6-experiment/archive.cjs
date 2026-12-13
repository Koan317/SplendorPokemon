const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path"), os = require("node:os");
const {execFileSync} = require("node:child_process");
const {gzipSync,gunzipSync} = require("node:zlib");
const {hash,root} = require("../l4-oracle/protocol.cjs");
const {atomic} = require("../l4-oracle/run.cjs");
const {plan} = require("./plan.cjs");
const {validate} = require("./game.cjs");
const {report,summary} = require("./report.cjs");

const json = x=>JSON.stringify(x,null,2)+"\n";
const fingerprint = obj=>hash(JSON.stringify(obj));
function sources(entry) {
  // Follow this entry's imports, excluding unrelated modules loaded by the caller.
  const files = new Set();
  function visit(m) {
    if (files.has(m.filename) || !m.filename.startsWith(root+path.sep)) return;
    files.add(m.filename);
    for (const child of m.children) visit(child);
  }
  visit(require.cache[require.resolve(entry)]);
  if (files.has(require.resolve("../../game.simulation.cjs"))) {
    // The simulator loads classic scripts in a VM, outside the CJS import graph.
    const src = fs.readFileSync(require.resolve("../../game.simulation.cjs"),"utf8");
    const modules = JSON.parse(src.match(/const modules = (\[.*?\]);/)[1]);
    for (const name of modules) files.add(path.join(root,"game."+name+".js"));
    for (const name of ["cards.json","trainers.json"]) files.add(path.join(root,name));
  }
  return Object.fromEntries([...files].sort().map(f=>[path.relative(root,f).split(path.sep).join("/"),hash(fs.readFileSync(f))]));
}

function identity({config,models}) {
  const decision = sources("./game.cjs"), tooling = sources("./run.cjs");
  for (const file of Object.keys(decision)) delete tooling[file];
  const snapshots = Object.fromEntries(Object.entries(models).map(([k,m])=>[k,fingerprint(m)]));
  const spec = {config,snapshots,decision,tooling,node:process.version};
  let commit = null, commitError = null;
  try { commit = execFileSync("git",["rev-parse","HEAD"],{cwd:root,encoding:"utf8",stdio:"pipe"}).trim(); }
  catch (e) { commitError = e.message; }
  return {spec,signature:fingerprint(spec),commit,commitError,
    environment:{platform:process.platform,arch:process.arch,cpu:os.cpus()[0].model,logical:os.availableParallelism()}};
}

function pack(out,manifest,stage,rows,log) {
  const result = report(stage,rows);
  log({event:result.status,completed:rows.length});
  const dir = path.join(out,"handoff");
  fs.mkdirSync(dir,{recursive:true});
  const files = {
    "MODELS.json":json(stage.models),
    "POSITIONS.jsonl.gz":gzipSync(rows.map(r=>JSON.stringify(r)+"\n").join("")),
    "RESULTS.json":json(result),"SUMMARY.md":summary(result),
    "RUN.jsonl":fs.readFileSync(path.join(out,"RUN.jsonl"))
  };
  const hashes = {};
  for (const [file,data] of Object.entries(files)) {
    atomic(path.join(dir,file),data);
    hashes[file] = hash(data);
  }
  atomic(path.join(dir,"MANIFEST.json"),json({...manifest,hashes}));
  const dest = path.join(out,"RETURN.tar.gz");
  execFileSync("tar",["-czf",dest+".tmp","-C",dir,"."],{stdio:"pipe"});
  fs.renameSync(dest+".tmp",dest);
  return result;
}

// Read only named members. Rebuild the schedule, replay games and recompute the
// report and update from recorded evidence without calling either policy.
function verify(tar,expectedSignature) {
  const read = file=>execFileSync("tar",["-xOzf",tar,"./"+file],{maxBuffer:256*2**20});
  const {spec,signature,hashes} = JSON.parse(read("MANIFEST.json"));
  assert.equal(signature,fingerprint(spec));
  if (expectedSignature!==undefined) assert.equal(signature,expectedSignature);
  function checked(file) {
    const data = read(file);
    assert.equal(hash(data),hashes[file],file);
    return data;
  }
  const models = JSON.parse(checked("MODELS.json"));
  const stage = plan(spec.config,models);
  assert.deepEqual(stage.models,models);
  assert.deepEqual(stage.config,spec.config);
  for (const [name,m] of Object.entries(models)) assert.equal(fingerprint(m),spec.snapshots[name]);
  const rows = gunzipSync(checked("POSITIONS.jsonl.gz")).toString().split("\n").filter(Boolean).map(s=>JSON.parse(s));
  for (const row of rows) validate(row,stage.jobs[row.index],stage);
  const result = report(stage,rows);
  assert.deepEqual(JSON.parse(checked("RESULTS.json")),result);
  assert.equal(checked("SUMMARY.md").toString(),summary(result));
  const events = checked("RUN.jsonl").toString().trimEnd().split("\n").map(s=>JSON.parse(s));
  assert.equal(events.at(-1).event,result.status);
  assert.equal(events.at(-1).completed,rows.length);
  assert.ok(events.every(e=>e.signature===signature));
  return result;
}
module.exports = {identity,pack,verify,fingerprint};
