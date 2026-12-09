const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const {createHash} = require("node:crypto");
const {isMainThread,workerData,parentPort} = require("node:worker_threads");
const sim = require("../game.simulation.cjs");
const {playOwnMatch} = require("./p5-own-match.cjs");
const {runSeedShards} = require("./seed-workers.cjs");
const selected = require("./p5-own/selected.json");
const score = sim.createOwnValueScorer(selected);

// Positive-slope logistic recalibration preserves the order of the legal actions.
function fitCalibration(games) {
  const rows = games.flatMap(g => g.predictions.filter(p => p>0 && p<1)
    .map(p => ({x:Math.log(p/(1-p)),y:Number(g.seat===g.winner)})));
  assert.ok(rows.length && rows.some(r => r.y) && rows.some(r => !r.y));
  let bias = 0, slope = 1;
  for (let step=0;step<600;step++) {
    let b = 0, m = 0;
    for (const {x,y} of rows) {
      const error = y-1/(1+Math.exp(-(bias+slope*x)));
      b += error;
      m += error*x;
    }
    bias += 0.2*b/rows.length;
    slope = Math.max(0.05,slope+0.2*m/rows.length);
  }
  return {bias,slope,rows:rows.length};
}

async function main() {
  const hash = model => createHash("sha256").update(JSON.stringify(model)).digest("hex");
  assert.equal(hash(selected),require("./p5-own/selection.json").modelHash);
  const seeds = require("./p5-own/seeds.json").calibration;
  const groups = await runSeedShards(__filename,seeds);
  const model = {...selected,weights:{}};
  const calibration = {};
  for (const n of [2,3,4]) {
    const fit = fitCalibration(groups.flat().filter(g => g.players===n));
    calibration[n] = fit;
    model.weights[n] = selected.weights[n].map((w,i) => fit.slope*w+(i===0 ? fit.bias : 0));
  }
  const dir = path.join(__dirname,"p5-own");
  fs.writeFileSync(path.join(dir,"l4.json"),JSON.stringify(model,null,2)+"\n");
  fs.writeFileSync(path.join(dir,"calibration.json"),JSON.stringify({games:groups.flat().length,calibration,
    selectedHash:hash(selected),modelHash:hash(model)},null,2)+"\n");
  console.log(calibration);
}
if (!isMainThread) {
  (async () => {
    const groups = [];
    for (const seed of workerData) {
      const games = [];
      for (const n of [2,3,4]) for (let seat=0;seat<n;seat++) {
        games.push({players:n,...await playOwnMatch(seed,n,seat,score)});
      }
      groups.push(games);
    }
    parentPort.postMessage(groups);
  })().catch(error => {throw error;});
} else if (require.main === module) main().catch(error => {console.error(error);process.exitCode=1;});
