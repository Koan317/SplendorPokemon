// Batch 27 development diagnostics only. Never trains or opens a holdout.
const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path");
const {parseArgs} = require("node:util");
const {root,hash,options} = require("../l4-oracle/protocol.cjs");
const {readBatch} = require("../../audit/l6-exploration-return.cjs");
const {digest,initial} = require("../l6-routes/learning.cjs");
const {run,verify} = require("../l6-experiment/run.cjs");
const {plan} = require("../l6-experiment/plan.cjs");
const {identity} = require("../l6-experiment/archive.cjs");

function settings(args) {
  const {values:v} = parseArgs({args,options:{smoke:{type:"boolean"},full:{type:"boolean"},
    help:{type:"boolean"},verify:{type:"boolean"},out:{type:"string"},workers:{type:"string"},
    "max-jobs":{type:"string"},hours:{type:"string"}}});
  if (v.help) return {help:true};
  assert.ok(!!v.smoke!==!!v.full,"请明确选择 --smoke 或 --full");
  const opts = options(["workers","hours","max-jobs"].flatMap(k=>v[k]===undefined?[]:["--"+k,v[k]]));
  if (v.hours!==undefined) assert.ok(opts.hours*3600000<2**31,"单次时间限制超出定时器范围");
  const tag = v.smoke?"smoke":"full";
  return {smoke:!!v.smoke,verify:!!v.verify,
    workers:v.smoke?Math.min(opts.workers,2):opts.workers,hours:opts.hours,maxJobs:opts.maxJobs,
    out:path.resolve(v.out??path.join(root,"offline-results","l6-attribution-"+tag+"-v1"))};
}

function prepare({smoke}) {
  // readBatch pins both original tarballs and checks the old source and job hashes.
  const source = readBatch();
  const models = {}, panels = [], references = [], controls = [];
  const dev = source.rows.filter(r=>r.kind==="dev");
  assert.equal(dev.length,512);
  const zero = digest(initial());
  for (let round=1;round<=(smoke?1:2);round++) {
    const snapshot = source.models.snapshots.find(s=>s.round===round && s.batch===16);
    assert.equal(digest(snapshot.model),snapshot.hash);
    models["round"+round] = snapshot.model;
    const rows = dev.filter(r=>r.round===round);
    assert.equal(rows.length,256);
    const seeds = [...new Set(rows.map(r=>r.seed))];
    assert.equal(seeds.length,32);
    panels.push({seeds:smoke?seeds.slice(0,1):seeds,candidate:snapshot.hash});
    for (const r of rows) {
      if (smoke && (r.seed!==seeds[0] || r.opponent!=="L3")) continue;
      assert.equal(r.parent,zero);
      assert.equal(r.candidate,snapshot.hash);
      const {initialSearch:base,searched:both,frozen} = r.results;
      assert.deepEqual(base.moves,frozen.moves);
      assert.equal(base.winner,frozen.winner);
      controls.push({base,both});
      references.push({sourceIndex:r.index,round,seed:r.seed,opponent:r.opponent,seat:r.seat,
        controlHash:digest({base,both})});
    }
  }
  const input = file=>hash(fs.readFileSync(file));
  const config = {kind:"attribution",profile:smoke?"smoke":"formal",search:{width:4,depth:10},
    excludedSeeds:source.rows.filter(r=>r.kind==="train").map(r=>r.seed),
    panels,references,source:{batch:27,split:"dev",
      batch26:input(path.join(root,"offline-results/l6-selfplay-v1/RETURN.tar.gz")),
      batch27:input(path.join(root,"offline-results/l6-exploration-v2/RETURN.tar.gz")),
      reader:input(require.resolve("../../audit/l6-exploration-return.cjs")),runner:input(__filename)}};
  return {config,models,controls};
}

async function main(args) {
  const opt = settings(args);
  if (opt.help) return console.log("node training/l6-attribution/run.cjs (--smoke | --full)"+
    " [--workers N] [--max-jobs N] [--hours H] [--out DIR] [--verify]\n正式 512 项，每项补跑两局。Ctrl+C 暂停，同命令恢复。");
  console.log("正在核对第 26、27 批原包与快照。");
  const {config,models,controls} = prepare(opt);
  const tar = path.join(opt.out,"RETURN.tar.gz");
  const check = ()=>verify(tar,identity(plan(config,models)).signature);
  if (opt.verify) {
    const r = check();
    return console.log("归档已核验",r.status,r.completed+"/"+r.planned,tar);
  }
  const controller = new AbortController();
  const pause = ()=>controller.abort();
  process.on("SIGINT",pause);
  const timer = Number.isFinite(opt.hours)?setTimeout(pause,opt.hours*3600000):null;
  try {
    console.log(config.profile,controls.length+" 项，每项补跑两局",opt.workers+" 线程",opt.out);
    const result = await run(config,models,{...opt,signal:controller.signal,controls,
      progress:n=>{ if (n%32===0) console.log(n+"/"+controls.length+" 项已保存"); }});
    assert.deepEqual(check(),result);
    console.log(result.status,result.completed+"/"+result.planned,"已回放核验",tar);
  } finally {
    clearTimeout(timer);
    process.off("SIGINT",pause);
  }
}
if (require.main===module) main(process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1;});
module.exports = {settings,prepare};
