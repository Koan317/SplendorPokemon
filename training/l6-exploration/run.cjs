const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path");
const {execFileSync} = require("node:child_process");
const {gunzipSync} = require("node:zlib");
const {root,hash} = require("../l4-oracle/protocol.cjs");
const {settings:base,start} = require("../l6-selfplay/run.cjs");
const {schedule} = require("../l6-selfplay/cycle.cjs");
const {initial,digest} = require("../l6-routes/learning.cjs");
const {controls} = require("./report.cjs");
require("./policy.cjs"); // include the worker's training policy in the source fingerprint
const archiveHash = "e599d654737de8aeb4738edeee023527049f5b42e8b5a1abfc88e3cd101577bd";

function settings(args) {
  const {opt,cfg} = base(args);
  if (!args.some(a=>a==="--out" || a.startsWith("--out="))) {
    // Keep incompatible pre-fix checkpoints intact. The paired schedule stays unchanged.
    opt.out = path.join(root,"offline-results",opt.smoke?"l6-exploration-smoke-v2":"l6-exploration-v2");
  }
  cfg.rounds = 2;
  cfg.exploration = {mix:.8,source:opt.smoke?null:archiveHash,
    gradient:"Stable first-max branch. Multiply original log-policy gradient by (1-mix)*p/q.",
    selection:"Two starts at G0. Highest direct improvement among eligible candidates. Earlier wins ties."};
  return {opt,cfg};
}

// Load the pinned batch once. Only labels and digests enter the manifest.
// Do not give the learner any previous moves, gradients, or validation labels.
function reference(cfg) {
  assert.equal(cfg.exploration.source,archiveHash);
  const tar = path.join(root,"offline-results","l6-selfplay-v1","RETURN.tar.gz");
  assert.ok(fs.existsSync(tar),"请保留第 26 批原始文件 "+tar);
  assert.equal(hash(fs.readFileSync(tar)),archiveHash,"第 26 批原始文件校验失败");
  const read = name=>execFileSync("tar",["-xOzf",tar,"./"+name],{maxBuffer:24*2**20});
  const m = JSON.parse(read("MANIFEST.json"));
  assert.equal(m.node,process.version,"配对实验需使用第 26 批的 Node 版本 "+m.node);
  for (const [file,sha] of Object.entries(m.sources)) {
    if (file.startsWith("training/l6-selfplay/")) continue;
    assert.equal(hash(fs.readFileSync(path.join(root,file))),sha,file);
  }
  const paired = new Map(), zero = digest(initial());
  const expected = schedule({...cfg,exploration:null,holdoutDeals:0});
  const records = gunzipSync(read("POSITIONS.jsonl.gz")).toString().trimEnd().split("\n");
  assert.equal(records.length,expected.length);
  const labels = records.map((text,i)=>{
    const row = JSON.parse(text);
    for (const [key,value] of Object.entries(expected[i])) assert.deepEqual(row[key],value);
    if (row.kind==="train") {
      assert.equal(row.history,zero);
      return {winner:row.winner};
    }
    assert.equal(row.parent,zero);
    const old = controls(row.results);
    paired.set(i,old);
    return {controls:hash(JSON.stringify(old)),next:row.results.next.winner,searched:row.results.searched.winner};
  });
  const archived = new Set(m.config.jobs.map(j=>j.seed));
  const jobs = schedule({...cfg,reference:labels});
  for (const j of jobs) if (j.kind==="holdout") assert.ok(!archived.has(j.seed));
  return {labels,prepare:task=>task.job.kind==="dev"?{...task,controls:paired.get(task.job.index)}:task};
}

async function main() {
  const {opt,cfg} = settings(process.argv.slice(2));
  if (opt.help) return console.log("node training/l6-exploration/run.cjs [--workers N] [--hours H] [--max-jobs N] [--out DIR] [--smoke]\n正式运行需要第 26 批原包。两个独立起点共 2048 局，最多两小时，晋级后另计验证时间。");
  assert.equal(typeof process.threadCpuUsage,"function");
  const ref = opt.smoke?null:reference(cfg);
  if (ref) cfg.reference = ref.labels;
  console.log(cfg.profile,opt.workers+" 线程",opt.out);
  await start(opt,cfg,ref?.prepare);
}
if (require.main===module) main().catch(e=>{console.error(e);process.exitCode=1;});
module.exports = {settings,reference};
