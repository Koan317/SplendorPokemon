const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path");
const {root,hash} = require("../l4-oracle/protocol.cjs");
const {createRunner} = require("../acceptance-runner.cjs");
const {adjacentResults} = require("../l4-acceptance/protocol.cjs");
const {progress,judgeTable} = require("../ai-calibration/run.cjs");
const original = require("./run.cjs");
const {models} = require("./game.cjs");
const reference = require("./three-reference.json");
const digest = value=>hash(JSON.stringify(value));

function verifyReference(parent) {
  // Extracted from the verified first development archive, in its original seed order.
  assert.equal(digest(reference),"49be77a45ef3a9236aeb1809a3fa55ef08b80fd670157657c462630047068b33");
  assert.equal(digest(parent),reference.configSha256,"Original L3 schedule changed");
  assert.deepEqual(Object.fromEntries(Object.entries(models).map(([k,v])=>[k,digest(v)])),reference.snapshots);
}

function verifySources() {
  const files = fs.readdirSync(root).filter(f=>/^game\..+\.(cjs|js)$/.test(f));
  files.push("cards.json","trainers.json","training/l3-adjust/candidate.js","training/l3-adjust/game.cjs",
    "training/l4-acceptance/candidate.js","training/ai-calibration/game.cjs");
  const sources = files.sort().map(f=>[f,hash(fs.readFileSync(path.join(root,f),"utf8").replace(/\r\n/g,"\n"))]);
  assert.equal(digest(sources),reference.policySha256,"Game or candidate differs from the original run");
}

function schedule(smoke) {
  const parent = original.schedule(false).config;
  verifyReference(parent);
  const adjacent = smoke ? [parseInt(hash("l3-three-v1/smoke").slice(0,8),16)] : parent.seeds.adjacent;
  const shares = smoke ? [70] : [65,70,75];
  const jobs = [];
  for (const seed of adjacent) for (let seat=0;seat<(smoke?1:3);seat++) for (const percent of shares) {
    for (const [high,masked] of [[3,false],[3,true],[4,false]]) {
      jobs.push({index:jobs.length,seed,n:3,seat,percent,high,masked});
    }
  }
  return {jobs,config:{...parent,profile:smoke?"smoke":"development",seeds:{adjacent},shares,reference,
    policy:"Three seats only, percent L2 in L3 action scores",
    selection:"Fixed 2/4 seats at 80/60. Smallest eligible spread then lower share. Check equal-weight gain."}};
}

function checkSeeds(config) {
  const smoke = config.profile==="smoke";
  const excluded = smoke ? original.schedule(true).config.seeds : schedule(true).config.seeds;
  return original.checkSeeds(config,[excluded],smoke ? null : reference.signature);
}

function report(stage,rows) {
  const r = progress(stage,rows);
  if (r.status!=="complete" || r.profile==="smoke") return r;
  const {config} = stage;
  r.reused = {archiveSha256:reference.archiveSha256,baseline:reference.baseline,frozen:reference.frozen};
  r.candidates = config.shares.map(percent=>{
    const active = rows.filter(r=>!r.job.masked && r.job.percent===percent);
    const pairs = [reference.baseline];
    for (const high of [3,4]) {
      const stats = adjacentResults(config,active.filter(r=>r.job.high===high),[3])[3];
      pairs.push({high,...stats});
    }
    const table = judgeTable(config,3,pairs);
    return {percent,tables:[{...table,percent,visibility:original.visibility(config,rows,3,percent)}]};
  });
  r.recommendation = original.selection(r.candidates,reference.frozen);
  return r;
}

function summary(r) {
  return original.summary(r).replace("# L3 调档开发集",
    "# L3 三人桌开发补测\n\n沿用首轮双人 80%、四人 60% 和三人 L2 对 L1 的 121/144。仅统计本次新增局数。\n");
}

const runner = createRunner({entry:module,worker:require.resolve("./game.cjs"),name:"l3-three",verifySources,
  description:"只补测三人桌 65%、70%、75%，共 1296 局。",schedule,checkSeeds,report,summary});
if (require.main===module) runner.main(process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1;});
module.exports = {schedule,checkSeeds,report,summary,verifySources};
