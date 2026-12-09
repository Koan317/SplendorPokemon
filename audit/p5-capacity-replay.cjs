const fs=require("node:fs");
const path=require("node:path");
const assert=require("node:assert/strict");
const {isMainThread,parentPort,workerData}=require("node:worker_threads");
const {makeScorer}=require("./p5-capacity-matches.cjs");
const {playOwnMatch}=require("../training/p5-own-match.cjs");
const {runSeedShards}=require("../training/seed-workers.cjs");
const {seeds}=require("../training/p5-capacity-data.cjs");
const archive=require("./p5-capacity-matches.json");

async function replay(seed) {
  const counts={};
  const score=makeScorer("networkAll",e => {
    if (e.rank<4 || !e.changed) return;
    const key=e.referenceId.split(":")[0]+" -> "+e.selectedId.split(":")[0];
    counts[key]=(counts[key]??0)+1;
  });
  const recorded=archive.groups.find(g => g.networkAll.seed===seed).networkAll.games;
  for (const prior of recorded.filter(r => r.n===3)) {
    const {winner,steps}=await playOwnMatch(seed,3,prior.seat,score);
    assert.equal(winner,prior.winner);
    assert.equal(steps,prior.steps);
  }
  assert.equal(Object.values(counts).reduce((a,b) => a+b,0),
    recorded.filter(r => r.n===3).reduce((s,r) => s+r.outside,0));
  return counts;
}

async function main() {
  const groups=await runSeedShards(__filename,seeds.matches);
  const counts={};
  for (const g of groups) for (const [k,v] of Object.entries(g)) counts[k]=(counts[k]??0)+v;
  const report={players:3,policy:"networkAll",games:groups.length*3,counts};
  fs.writeFileSync(path.join(__dirname,"p5-capacity-replay.json"),JSON.stringify(report,null,2)+"\n");
  console.log(Object.entries(counts).sort((a,b) => b[1]-a[1]).slice(0,8));
}
if (!isMainThread) {
  (async () => {
    const groups=[];
    for (const seed of workerData) groups.push(await replay(seed));
    parentPort.postMessage(groups);
  })().catch(error => {throw error;});
} else if (require.main===module) main().catch(error => {console.error(error);process.exitCode=1;});
