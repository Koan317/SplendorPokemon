// Apply the approved spread limit to the exact, previously replayed v2 archive.
// Preserve the original report and every other gate. Never launch games here.
const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path");
const {execFileSync} = require("node:child_process");
const {createHash} = require("node:crypto");
const {judgeTable} = require("../training/ai-calibration/run.cjs");
const {gates} = require("../training/l3-adjust/formal.cjs");

const maxSpread = .20;
const archiveSha256 = "9a8ead5e97f8f5554c260f582714abe9e7129c26457b25344b75871be4567c61";

function review() {
  const member = "ai-calibration-formal-v2/RETURN.tar.gz";
  const file = path.resolve(__dirname,"../offline-results",member);
  const archive = path.resolve(__dirname,"../archives/offline-returns.zip");
  const input = fs.existsSync(file) ? fs.readFileSync(file) :
    execFileSync("tar",["-xOf",archive,member],{maxBuffer:16*1024*1024});
  assert.equal(createHash("sha256").update(input).digest("hex"),archiveSha256);
  const read = name=>JSON.parse(execFileSync("tar",["-xOzf","-","./"+name],{input}));
  const {spec:{config}} = read("MANIFEST.json");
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
  const result = review();
  console.log(JSON.stringify(result,null,2));
  if (result.quality!=="PASS") process.exitCode = 1;
}
module.exports = {maxSpread,review};
