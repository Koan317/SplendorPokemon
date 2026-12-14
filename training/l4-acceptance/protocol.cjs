const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path");
const {root,hash} = require("../l4-oracle/protocol.cjs");
const {interval} = require("../../audit/seed-interval.cjs");
const {maxActions,models} = require("./game.cjs");
const reference = require("./v3-reference.json");

// Historical paired schedule, retained for audit and seed exclusion.
function schedule(smoke) {
  const profile = smoke ? "smoke" : "formal", jobs = [], seeds = {};
  for (const [split,count] of [["interference",64],["adjacent",128]]) {
    seeds[split] = Array.from({length:smoke?1:count},(_,i)=>
      parseInt(hash("p5-l4-v3/"+profile+"/"+split+"/"+i).slice(0,8),16));
    for (const seed of seeds[split]) for (const n of [2,3,4]) {
      for (let seat=0;seat<(smoke?1:n);seat++) jobs.push({index:jobs.length,split,seed,n,seat});
    }
  }
  const all = Object.values(seeds).flat();
  assert.equal(new Set(all).size,all.length);
  assert.ok(all.every(s=>s>1000000));
  return {jobs,config:{version:3,profile,seeds,maxActions,floor:{2:.60,3:.45,4:.35},
    ownLower:-.03,bootstrap:{unit:"shuffle",samples:5000,seed:317},
    opponent:"L3",policy:"v2 plus visible trophy denial must persist to the end of the acting turn",
    stopOnInterferenceFailure:!smoke}};
}

function adjacentSchedule(smoke) {
  const {config} = schedule(smoke);
  const seeds = Array.from({length:smoke?1:128},(_,i)=>
    parseInt(hash("p5-l4-frozen-v3/"+config.profile+"/adjacent/"+i).slice(0,8),16));
  assert.equal(new Set(seeds).size,seeds.length);
  assert.ok(seeds.every(s=>s>1000000));
  const jobs = [];
  for (const seed of seeds) for (const n of [2,3,4]) {
    for (let seat=0;seat<(smoke?1:n);seat++) jobs.push({index:jobs.length,split:"adjacent",seed,n,seat});
  }
  const source = fs.readFileSync(require.resolve("./candidate.js"),"utf8").replace(/\r\n/g,"\n");
  assert.equal(hash(source),reference.policySha256,"Expected frozen v3 candidate");
  assert.deepEqual(Object.fromEntries(Object.entries(models).map(([k,v])=>[k,hash(JSON.stringify(v))])),
    reference.snapshots,"Expected frozen v3 models");
  return {jobs,config:{...config,seeds:{adjacent:seeds},reference,stopOnInterferenceFailure:true}};
}

function riskGate(config) {
  const {interference,archiveSha256,originalQuality} = config.reference;
  assert.equal(interference.pairs,576);
  const {passed:originalPassed,...stats} = interference;
  return {...stats,archiveSha256,originalQuality,originalPassed,ownLower:config.ownLower,
    passed:stats.own.ci95[0]>=config.ownLower};
}

// Check prior seed lists and offline manifests without reading past outcomes
// into the scoring policy. Allow an exact, pinned parent for development extensions.
function checkSeeds(config, additional = [], parentSignature = null) {
  const seeds = new Set(Object.values(config.seeds).flat());
  function visit(v) {
    if (Number.isSafeInteger(v)) assert.ok(!seeds.has(v>>>0),"Reused shuffle "+v);
    else if (v && typeof v==="object") for (const child of Object.values(v)) visit(child);
  }
  const otherIsSmoke = config.profile==="formal";
  visit(additional);
  visit(schedule(otherIsSmoke).config.seeds);
  if (config.reference) {
    visit(schedule(!otherIsSmoke).config.seeds);
    visit(adjacentSchedule(otherIsSmoke).config.seeds);
  }
  for (const profile of ["formal","smoke"]) for (const [split,count] of [["adjacent",128],["interference",64]]) {
    for (let i=0;i<(profile==="smoke"?1:count);i++) {
      for (const version of [1,2]) {
        visit(parseInt(hash("p5-l4-v"+version+"/"+profile+"/"+split+"/"+i).slice(0,8),16));
      }
    }
  }
  for (const dir of ["audit","training"]) {
    for (const name of fs.readdirSync(path.join(root,dir),{recursive:true})) {
      if (name.endsWith(".json")) visit(JSON.parse(fs.readFileSync(path.join(root,dir,name))));
    }
  }
  let manifests = 0;
  const offline = path.join(root,"offline-results");
  if (fs.existsSync(offline)) for (const dir of fs.readdirSync(offline)) {
    const file = path.join(offline,dir,"handoff","MANIFEST.json");
    if (!fs.existsSync(file)) continue;
    const saved = JSON.parse(fs.readFileSync(file));
    if (JSON.stringify(saved.spec?.config)===JSON.stringify(config)) continue;
    // Rechecking the parent after the extension must also recognize this pairing.
    const savedConfig = saved.spec?.config;
    if (config.profile==="development" && savedConfig?.profile==="development" &&
        ((parentSignature && saved.signature===parentSignature) ||
          savedConfig.reference?.configSha256===hash(JSON.stringify(config)))) {
      assert.equal(hash(JSON.stringify(saved.spec)),saved.signature);
      assert.deepEqual(saved.spec.config.seeds,config.seeds);
      continue;
    }
    visit(saved);
    manifests++;
  }
  return {manifests,shuffles:seeds.size};
}

function report({jobs,config},rows) {
  let prev = -1;
  for (const {job} of rows) {
    assert.ok(job.index>prev && jobs[job.index]);
    assert.deepEqual(job,jobs[job.index]);
    prev = job.index;
  }
  const pairs = rows.filter(r=>r.job.split==="interference");
  const ready = pairs.length===jobs.filter(j=>j.split==="interference").length;
  const gate = config.reference ? riskGate(config) :
    (ready && config.stopOnInterferenceFailure ? intervention(config,pairs) : null);
  const stopped = gate && !gate.passed;
  if (!ready || stopped) assert.equal(rows.length,pairs.length,"Unexpected adjacent jobs before gate");
  const complete = stopped || rows.length===jobs.length;
  const lines = rows.flatMap(r=>r.off?[r.on,r.off]:[r.on]);
  const result = {profile:config.profile,status:complete?"complete":"paused",quality:"NOT RUN",
    completed:rows.length,planned:jobs.length,games:lines.length};
  if (gate) result.interference = gate;
  if (!complete) return result;
  if (stopped && config.reference) return {...result,quality:"FAIL",reason:"自身风险超限，跳过相邻实力复验"};
  const ms = rows.flatMap(r=>r.on.ms).sort((a,b)=>a-b);
  result.performance = {decisions:ms.length,p50p95p99Ms:[.5,.95,.99].map(q=>ms[Math.ceil(ms.length*q)-1]),
    maxProcessRssKiB:Math.max(...rows.map(r=>r.peakRssKiB)),
    maxMoves:Math.max(...lines.map(r=>r.moves.length)),fallbacks:0,illegal:0};
  result.refillDecisions = rows.reduce((sum,r)=>sum+r.on.refillDecisions,0);
  if (config.profile==="smoke") return result;
  if (stopped) return {...result,quality:"FAIL",reason:"干扰未通过，跳过相邻实力复验"};
  result.adjacent = adjacentResults(config,rows.filter(r=>!r.off));
  result.quality = Object.values(result.adjacent).every(v=>v.passed) && gate.passed?"PASS":"FAIL";
  return result;
}

function adjacentResults(config,rows,sizes=[2,3,4]) {
  const mean = values=>values.reduce((a,b)=>a+b,0)/values.length;
  const adjacent = {};
  for (const n of sizes) {
    const group = rows.filter(r=>r.job.n===n);
    assert.equal(group.length,n*config.seeds.adjacent.length);
    const wins = line=>Number(line.on.winner===line.job.seat);
    const counts = config.seeds.adjacent.map(seed=>group.filter(r=>r.job.seed===seed)
      .reduce((sum,r)=>sum+wins(r),0));
    const rate = mean(counts)/n, ci95 = interval(counts).map(x=>x/n);
    adjacent[n] = {wins:counts.reduce((a,b)=>a+b,0),games:group.length,rate,ci95,
      bySeat:Array.from({length:n},(_,i)=>mean(group.filter(r=>r.job.seat===i).map(wins))),
      passed:rate>=config.floor[n] && ci95[0]>1/n};
  }
  return adjacent;
}

function intervention(config,pairs) {
  // Integer weights avoid rounding a zero net change into an apparent gain.
  function delta(target) {
    const values = config.seeds.interference.map(seed=>{
      let net = 0;
      for (const {job,on,off} of pairs) {
        if (job.seed!==seed || !on.changes.length) continue;
        const seat = target ? on.changes[0].target : job.seat;
        net+=(Number(on.winner===seat)-Number(off.winner===seat))*(12/job.n);
      }
      return net;
    });
    return {mean:values.reduce((a,b)=>a+b,0)/values.length/36,ci95:interval(values).map(x=>x/36)};
  }
  const own = delta(false), target = delta(true);
  return {pairs:pairs.length,changed:pairs.filter(r=>r.on.changes.length).length,
    ties:pairs.reduce((s,r)=>s+r.on.ties,0),own,target,
    passed:own.mean>=0 && own.ci95[0]>=config.ownLower && target.mean<0};
}

function summary(r) {
  const lines = ["# P5 L4 验收",r.profile+" · "+r.status+" · "+r.completed+"/"+r.planned+
    " 项 · "+r.games+" 局 · 实力 "+r.quality];
  if (!r.interference || r.status!=="complete" || r.profile==="smoke") return lines.join("\n")+"\n";
  const fmt = x=>(100*x).toFixed(2);
  const describe = (v,ci)=>fmt(v)+" ["+ci.map(fmt).join(", ")+"]";
  lines.push("",r.reason || "相邻胜率及逐项 95% 区间，单位为百分比。");
  for (const [n,v] of Object.entries(r.adjacent??{})) {
    lines.push("- "+n+" 人 "+v.wins+"/"+v.games+" · "+describe(v.rate,v.ci95)+(v.passed?" PASS":" FAIL"));
  }
  const {pairs,changed,own,target,passed} = r.interference;
  if (r.interference.archiveSha256) lines.push("",
    "复用 v3 的配对证据，原裁定 "+r.interference.originalQuality+" 保留。以下配对不计入本次局数。",
    "仅按自身 95% 区间下界 ≥ "+fmt(r.interference.ownLower)+" 个百分点判断风险。两项点估计仅供观察。",
    "原包 SHA-256 `"+r.interference.archiveSha256+"`");
  lines.push("","干扰改选 "+changed+"/"+pairs+" 对，开启减关闭，单位为百分点。"+(passed?" PASS":" FAIL"),
    "- 自身 "+describe(own.mean,own.ci95),"- 目标 "+describe(target.mean,target.ci95));
  if (r.performance) lines.push("","开启干扰的 L4 共 "+r.performance.decisions+" 次决策，其中 "+r.refillDecisions+" 次推断未知补牌。");
  lines.push("","仅验收离线候选，不自动部署。","");
  return lines.join("\n");
}
module.exports = {schedule,adjacentSchedule,adjacentResults,checkSeeds,report,summary};
