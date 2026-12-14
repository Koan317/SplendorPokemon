// Apply the approved spread limit to the exact, previously replayed v2 archive.
// Preserve the original report and every other gate. Never launch games here.
const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path");
const {execFileSync} = require("node:child_process");
const {createHash} = require("node:crypto");
const {publishedModelPaths} = require("./simulation.cjs");

function judgeTable(config,n,pairs) {
  const wins = pairs.map(p=>p.wins);
  const spread = (Math.max(...wins)-Math.min(...wins))/pairs[0].games;
  const uniform = spread<=config.maxSpread;
  return {n,pairs,spread,uniform,passed:uniform && pairs.every(p=>p.passed)};
}

function gates(config,{tables,visibility,prediction,latency}) {
  const {model,chance} = prediction;
  return {strength:tables.every(t=>t.pairs.every(p=>p.passed)),uniform:tables.every(t=>t.uniform),
    visibility:visibility.tables.every(t=>t.changed>0) && visibility.gain>=0,
    prediction:model.loss<chance.loss && model.brier<chance.brier && model.ece<=config.eceMax,
    latency:latency.p95Ms<=config.p95MaxMs};
}

const maxSpread = .20;
const archiveSha256 = "9a8ead5e97f8f5554c260f582714abe9e7129c26457b25344b75871be4567c61";

function review(archive=path.resolve(__dirname,"../../SplendorPokemon-archives/offline-returns.zip")) {
  const member = "ai-calibration-formal-v2/RETURN.tar.gz";
  const input =
    execFileSync("tar",["-xOf",archive,member],{maxBuffer:16*1024*1024});
  assert.equal(createHash("sha256").update(input).digest("hex"),archiveSha256);
  const read = name=>JSON.parse(execFileSync("tar",["-xOzf","-","./"+name],{input}));
  const {spec:{config,snapshots}} = read("MANIFEST.json");
  const {cards,...l4} = publishedModelPaths[3];
  const paths = {l2:publishedModelPaths[1],l3:publishedModelPaths[2],...l4};
  assert.deepEqual(Object.keys(paths).sort(),Object.keys(snapshots).sort());
  for (const [key,file] of Object.entries(paths)) {
    const model = require("../"+file);
    assert.equal(createHash("sha256").update(JSON.stringify(model)).digest("hex"),snapshots[key],file);
  }
  const original = read("RESULTS.json");
  assert.equal(config.maxSpread,.15);
  assert.deepEqual(config.percentBySize,{2:80,3:75,4:60});
  assert.equal(original.completed,4224);
  assert.equal(original.quality,"FAIL");
  assert.deepEqual(original.tables.map(t=>t.n),[2,3,4]);
  const tables = original.tables.map(({n,pairs})=>{
    assert.deepEqual(pairs.map(p=>p.high),[2,3,4]);
    for (const p of pairs) {
      assert.equal(p.games,n*128);
      assert.equal(p.passed,p.wins/p.games>=config.floor[n] && p.ci95[0]>1/n);
    }
    return judgeTable({maxSpread},n,pairs);
  });
  const checks = gates(config,{...original,tables});
  return {archiveSha256,original:original.quality,maxSpread,
    tables:tables.map(({n,spread,passed})=>({n,spread,passed})),
    checks,quality:Object.values(checks).every(Boolean)?"PASS":"FAIL"};
}

if (require.main===module) {
  const result = review(process.argv[2]);
  console.log(JSON.stringify(result,null,2));
  if (result.quality!=="PASS") process.exitCode = 1;
}
module.exports = {maxSpread,review};
