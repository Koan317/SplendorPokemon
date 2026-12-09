const fs=require("node:fs");
const path=require("node:path");
const assert=require("node:assert/strict");
const {isMainThread,parentPort,workerData}=require("node:worker_threads");
const sim=require("../game.simulation.cjs");
const {base,paired,incumbent,dir,seeds,hash}=require("../training/p5-capacity-data.cjs");
const {runSeedShards}=require("../training/seed-workers.cjs");
const {playOwnMatch}=require("../training/p5-own-match.cjs");
const {summarizeOwnMatches}=require("./own-match-summary.cjs");
const models=require("../training/p5-capacity/models.json");
const variants=["incumbent","linear3","linearAll","network3","networkAll"];

function makeScorer(name,trace) {
  if (name==="incumbent") return incumbent;
  assert.ok(variants.includes(name));
  return sim.createCapacityScorer(models[name.startsWith("linear") ? "linear" : "network"],
    base,paired,name.endsWith("3") ? 3 : Infinity,trace);
}

async function evaluateSeed(seed) {
  const results={};
  for (const name of variants) {
    const games=[];
    let changed,outside;
    const score=makeScorer(name,e => {changed+=Number(e.changed);outside+=Number(e.rank>=4);});
    for (const n of [2,3,4]) for (let seat=0;seat<n;seat++) {
      changed=0;outside=0;
      games.push({n,...await playOwnMatch(seed,n,seat,score),changed,outside});
    }
    results[name]={seed,games};
  }
  return results;
}

async function main() {
  assert.equal(hash(models),require("../training/p5-capacity/fit.json").modelHash);
  assert.deepEqual(Array.from(sim.capacityFeatures),models.features);
  const source=require("../training/p5-capacity/manifest.json");
  assert.equal(hash(base),source.base);
  assert.equal(hash(paired),source.paired);
  assert.equal(hash(require("../training/p4-paired/l3.json")),source.opponent);
  const groups=await runSeedShards(__filename,seeds.matches);
  const rows=name => groups.map(g => g[name]);
  function compare(name,ref) {
    const reference=ref ? new Map(rows(ref).map(r => [r.seed,r.games])) : undefined;
    return summarizeOwnMatches(rows(name),reference);
  }
  const summary=Object.fromEntries(variants.map(name => [name,compare(name,name==="incumbent" ? null : "incumbent")]));
  const contrasts={};
  for (const [name,ref] of [["linearAll","linear3"],["networkAll","network3"],
    ["network3","linear3"],["networkAll","linearAll"]]) {
    contrasts[name+"-"+ref]=compare(name,ref).map(r => ({n:r.players,gain:r.pairedGain,ci95:r.gainCI95}));
  }
  for (const group of groups) for (const {games} of Object.values(group)) {
    for (const row of games) delete row.predictions;
  }
  const report={split:"development",modelHash:hash(models),summary,contrasts,groups};
  fs.writeFileSync(path.join(__dirname,"p5-capacity-matches.json"),JSON.stringify(report)+"\n");
  console.log(variants.map(name => [name,summary[name].map(r => r.winRate)]));
}
if (require.main===module && !isMainThread) {
  (async () => {
    const groups=[];
    for (const seed of workerData) groups.push(await evaluateSeed(seed));
    parentPort.postMessage(groups);
  })().catch(error => {throw error;});
} else if (require.main===module) main().catch(error => {console.error(error);process.exitCode=1;});
module.exports={variants,makeScorer};
