const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path");
const {execFileSync} = require("node:child_process");
const {gzipSync,gunzipSync} = require("node:zlib");
const {root,hash} = require("../l4-oracle/protocol.cjs");
const {atomic} = require("../l4-oracle/run.cjs");
const {initial,digest} = require("../l6-routes/learning.cjs");
// Load the shared runner's source graph for its existing provenance checks.
require("../l6-experiment/run.cjs");
const {identity} = require("../l6-experiment/archive.cjs");
const {schedule,createCycle} = require("./cycle.cjs");
const {validate} = require("./worker.cjs");

function manifest(profile,inputs=false) {
  const config = schedule(profile,inputs);
  config.sources = {};
  for (const name of ["branches","cycle","worker","archive","run"]) {
    config.sources[name+".cjs"] = hash(fs.readFileSync(path.join(__dirname,name+".cjs")));
  }
  const models = {initial:initial()};
  if (inputs) {
    for (const name of ["features","search","panel","run"]) {
      const file = "../l6-inputs/"+name+".cjs";
      config.sources[file] = hash(fs.readFileSync(path.join(__dirname,file)));
    }
    models.expanded = require("../l6-inputs/features.cjs").expandedInitial();
  }
  return identity({config,models});
}

// Check archived manifests and checked-in historical data without loading past
// game outcomes into the training process or requiring any old return package.
function checkSeeds(config) {
  const known = new Set();
  function visit(value) {
    if (Number.isSafeInteger(value)) known.add(value>>>0);
    else if (value && typeof value==="object") for (const v of Object.values(value)) visit(v);
  }
  function scan(file) { visit(JSON.parse(fs.readFileSync(file))); }
  for (const dir of ["training","audit"]) {
    for (const name of fs.readdirSync(path.join(root,dir),{recursive:true})) {
      if (name.endsWith(".json")) scan(path.join(root,dir,name));
    }
  }
  const offline = path.join(root,"offline-results");
  let manifests = 0;
  if (fs.existsSync(offline)) for (const name of fs.readdirSync(offline)) {
    const file = path.join(offline,name,"handoff","MANIFEST.json");
    if (!fs.existsSync(file)) continue;
    const m = JSON.parse(fs.readFileSync(file));
    if (m.spec?.config?.sources?.["branches.cjs"] &&
        digest(m.spec.config.stages)===digest(config.stages)) continue;
    visit(m);
    manifests++;
  }
  const seeds = config.stages.flatMap(s=>s.seeds??s.games.map(g=>g.seed));
  if (config.inputs) {
    // Reserve all prior value schedules even when their returns are not installed.
    for (const profile of ["smoke","formal"]) visit(schedule(profile).stages);
    visit(schedule(config.profile==="formal"?"smoke":"formal",true).stages);
  }
  for (const seed of seeds) assert.ok(!known.has(seed),"Historical seed collision "+seed);
  return {manifests,shuffles:seeds.length};
}

const fmt = g=>(100*g.mean).toFixed(2)+(g.ci95?" ["+g.ci95.map(x=>(100*x).toFixed(2)).join(", ")+"]":"");
function summary(r) {
  const title = r.inputs?"# P5 · 54 项与 17 项估值输入对照":"# P5 · 搜索叶子估值连续训练";
  const lines = [title,"",r.profile+" · "+r.status+" · 已存 "+r.completed+" 项",
    "独立质量验收 "+r.quality+"。"+(r.reason||"")];
  if (r.profile==="smoke") return lines.concat("仅工程冒烟。锁定只用于检查归档与恢复。","").join("\n");
  lines.push("","完整批次累计 "+r.games+" 主局，"+r.valid+" 个有效根，"+r.leaves+" 条非终局叶子续局。",
    "胜率差为百分点，按洗牌聚类给出逐项 95% 区间。"+(r.inputs?
      "两组共享训练叶子及标签。17 项对照仅参与开发比较，不参与晋级或独立验收。":
      "主模型和实战根对照共享主局，额外续局成本单列。"),
    "","| 轮次 | 搜索对晋级父代 | "+(r.inputs?"54 项对 17 项":"搜索对实战根对照")+" | 直推对初始 | 晋级 |","|---:|---|---|---|---|");
  for (const c of r.curve) {
    const t = c.stats.tracks.search;
    lines.push("| "+[c.round,fmt(t.comparisons.parentSearch.pooled.gain),fmt(c.control.pooled.gain),
      fmt(t.guard.pooled.gain),t.promote?"是":"否"].join(" | ")+" |");
  }
  if (r.inputs && r.curve.length) {
    lines.push("","开发集各轮对照分项。CPU 秒仅统计焦点方多选决策。","",
      "| 轮次 | 54 项胜 / 17 项胜 | 挽回 / 丢胜 | 54 项 / 17 项 CPU 秒 |",
      "|---:|---:|---:|---:|");
    for (const c of r.curve) {
      const v = c.control.pooled, secs = k=>(c.stats.costs[k].cpuUs/1e6).toFixed(2);
      lines.push("| "+[c.round,v.wins+" / "+v.baseWins,v.rescued+" / "+v.lost,
        secs("searched")+" / "+secs("shadow")].join(" | ")+" |");
    }
  }
  if (r.status==="paused") lines.push("","本次暂停，未完成单元不用于更新或质量结论。");
  else if (!r.locked) lines.push("","没有晋级模型，未使用独立洗牌。");
  else {
    lines.push("","锁定第 "+r.locked.round+" 轮 "+r.locked.hash);
    const t = r.holdout.tracks.search;
    for (const [k,v] of Object.entries(t.comparisons)) {
      lines.push("","对"+(k==="frozen"?"冻结十步":"初始同搜索")+" "+fmt(v.pooled.gain)+
        "，挽回 "+v.pooled.rescued+" 胜，丢 "+v.pooled.lost+" 胜。");
    }
    lines.push("","对照走法相同 "+t.identicalControls+"/"+r.holdout.completed+" 项，共享对局不重复计证。");
  }
  return lines.concat("","仅限双人全知研究，未替换游戏策略。","").join("\n");
}

function result(config,cycle,rows) {
  const stats = cycle.stats();
  const sum = key=>stats.batches.reduce((n,b)=>n+b[key],0);
  return {profile:config.profile,...(config.inputs?{inputs:true}:{}),
    status:cycle.next()?"paused":"complete",completed:rows.length,
    games:sum("games"),valid:sum("valid"),leaves:sum("leaves"),extraCpuUs:sum("extraCpuUs"),...stats};
}

function pack(out,id,cycle,rows,log) {
  const dir = path.join(out,"handoff"), tar = path.join(out,"RETURN.tar.gz");
  fs.mkdirSync(dir,{recursive:true});
  const r = result(id.spec.config,cycle,rows);
  log({event:r.status,completed:r.completed});
  const json = x=>JSON.stringify(x,null,2)+"\n";
  const files = {"MODELS.json":json(cycle.state()),"RESULTS.json":json(r),"SUMMARY.md":summary(r),
    "POSITIONS.jsonl.gz":gzipSync(rows.map(row=>JSON.stringify(row)+"\n").join("")),
    "RUN.jsonl":fs.readFileSync(path.join(out,"RUN.jsonl"))};
  const hashes = {};
  for (const [name,data] of Object.entries(files)) {
    atomic(path.join(dir,name),data);
    hashes[name] = hash(data);
  }
  atomic(path.join(dir,"MANIFEST.json"),json({...id,hashes}));
  execFileSync("tar",["-czf",tar+".tmp","-C",dir,"."],{stdio:"pipe"});
  fs.renameSync(tar+".tmp",tar);
  return r;
}

// Rebuild every model, opponent draw, gate and lock from ordered game evidence.
function verify(tar,profile,inputs=false) {
  const read = name=>execFileSync("tar",["-xOzf",tar,"./"+name],{maxBuffer:256*2**20});
  const {spec,signature,hashes} = JSON.parse(read("MANIFEST.json"));
  assert.equal(digest(spec),signature);
  const expected = manifest(profile,inputs);
  // Only the exact, previously audited step 5 tarball may predate the shared
  // runner. Recheck all other dependencies, then replay its original protocol.
  if (!inputs && profile==="formal" && signature==="4e41a622cd4a29e2716175afd8fbca0e5dfd4baf55242be027b908c58e28646a") {
    assert.equal(hash(fs.readFileSync(tar)),"f4b4b24004ef1eea3cea30fadd306a5bd323950f7b3177c63635aa2461a69b96");
    const sources = expected.spec.config.sources;
    for (const file of ["cycle.cjs","worker.cjs","archive.cjs","run.cjs"]) sources[file] = spec.config.sources[file];
    assert.deepEqual(expected.spec,spec);
  } else assert.equal(expected.signature,signature,"Different schedule, source, model or Node version");
  const checked = name=>{
    const data = read(name);
    assert.equal(hash(data),hashes[name],name);
    return data;
  };
  const rows = gunzipSync(checked("POSITIONS.jsonl.gz")).toString().split("\n").filter(Boolean).map(s=>JSON.parse(s));
  const cycle = createCycle(spec.config), markers = new Map();
  let cursor = 0;
  while (cursor<rows.length) {
    const stage = cycle.next();
    assert.ok(stage,"Unexpected data after stop");
    const start = cursor;
    for (const task of stage.tasks) {
      if (rows[cursor]?.index===task.job.index) validate(rows[cursor++],task);
    }
    if (cursor-start<stage.tasks.length) {
      assert.equal(cursor,rows.length,"Unexpected or duplicated task");
      break;
    }
    cycle.complete(stage,rows.slice(start,cursor));
    markers.set(stage.s.id,{state:digest(cycle.state()),completed:cursor});
  }
  assert.deepEqual(JSON.parse(checked("MODELS.json")),cycle.state());
  const r = result(spec.config,cycle,rows);
  assert.deepEqual(JSON.parse(checked("RESULTS.json")),r);
  assert.equal(checked("SUMMARY.md").toString(),summary(r));
  const logs = checked("RUN.jsonl").toString().trimEnd().split("\n").map(s=>JSON.parse(s));
  assert.ok(logs.every(e=>e.signature===signature));
  const seen = new Set();
  for (const e of logs.filter(e=>e.event==="stage")) {
    assert.deepEqual(markers.get(e.stage),{state:e.state,completed:e.completed});
    seen.add(e.stage);
  }
  assert.equal(seen.size,markers.size);
  assert.equal(logs.at(-1).event,r.status);
  assert.equal(logs.at(-1).completed,r.completed);
  return r;
}
module.exports = {manifest,checkSeeds,pack,verify,summary};
