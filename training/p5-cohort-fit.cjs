const fs = require("node:fs");
const path = require("node:path");
const {createHash} = require("node:crypto");
const sim = require("../game.simulation.cjs");
const {fitAdvantage} = require("./paired-regression.cjs");
const base = require("./p5-intervention/l4.json");

function readPairs(file) {
  const rows = fs.readFileSync(file,"utf8").trim().split(/\r?\n/).map(JSON.parse);
  return {rows,hash:createHash("sha256").update(rows.map(r => JSON.stringify(r)).join("\n")+"\n").digest("hex")};
}

function estimates(record,weights) {
  const dot = w => record.x.reduce((s,v,i) => s+w[i]*v,0);
  return {own:dot(weights.ownWeights),target:dot(weights.targetWeights)};
}

function fitEffects(rows) {
  const fit = key => fitAdvantage(rows.map(r => ({x:r.x,fullWin:Number(r.alternativeWinner === r[key]),
    blindWin:Number(r.controlWinner === r[key])})));
  return {ownWeights:fit("seat"),targetWeights:fit("target")};
}

function crossFit(rows) {
  return Array.from({length:4},(_,fold) => fitEffects(rows.filter(r => r.seed%4 !== fold)));
}

function diagnose(rows,weightsFor,margin=0,groupKey=key => key) {
  const cohorts = {};
  for (const r of rows) {
    const key = groupKey(sim.interventionCohort(r.n,r.alternativeId,Math.round(r.x[2]*30)));
    const g = cohorts[key] ??= {roots:0,approved:0,harmful:0,beneficial:0,neutral:0,
      predictedOwn:0,predictedTarget:0,own:0,target:0,bySeed:new Map()};
    g.roots++;
    const predicted = estimates(r,weightsFor(r));
    if (predicted.own < margin || predicted.target >= -margin) continue;
    const own = Number(r.alternativeWinner === r.seat)-Number(r.controlWinner === r.seat);
    const target = Number(r.alternativeWinner === r.target)-Number(r.controlWinner === r.target);
    g.approved++;
    if (own < 0 || target > 0) g.harmful++;
    else if (own > 0 || target < 0) g.beneficial++;
    else g.neutral++;
    g.own += own; g.target += target;
    g.predictedOwn += predicted.own; g.predictedTarget += predicted.target;
    const cluster = g.bySeed.get(r.seed) ?? {n:0,own:0,target:0};
    cluster.n++; cluster.own += own; cluster.target += target;
    g.bySeed.set(r.seed,cluster);
  }
  for (const g of Object.values(cohorts)) {
    const clusters = Array.from(g.bySeed.values());
    delete g.bySeed;
    g.seeds = clusters.length;
    // Cluster standard error of the per-intervention mean; multiple roots can share a deck.
    for (const k of ["own","target"]) {
      const mean = g.approved ? g[k]/g.approved : null;
      const ss = clusters.reduce((s,c) => s+(c[k]-c.n*mean)**2,0);
      g[k+"SE"] = g.seeds>1 ? Math.sqrt(ss*g.seeds/(g.seeds-1))/g.approved : null;
    }
  }
  return cohorts;
}

function supported(train,calibration) {
  if (!train || !calibration) return false;
  for (const g of [train,calibration]) {
    if (g.seeds < 12 || g.own <= 0 || g.target >= 0) return false;
  }
  // Give the two independent estimates equal weight and require a one-SE margin.
  return ["own","target"].every(k => {
    const signed = (k === "own" ? 1 : -1)*(train[k]/train.approved+calibration[k]/calibration.approved);
    return signed > Math.hypot(train[k+"SE"],calibration[k+"SE"]);
  });
}

function main() {
  const training = readPairs(path.join(__dirname,"p5-intervention/pairs.jsonl"));
  const calibration = readPairs(path.join(__dirname,"../audit/p5-replay-development.jsonl"));
  const folds = crossFit(training.rows);
  const train = diagnose(training.rows,r => folds[r.seed%4]);
  const development = diagnose(calibration.rows,() => base);
  const supportedCohorts = Object.keys(train).filter(k => supported(train[k],development[k])).sort();
  const dir = path.join(__dirname,"p5-cohort");
  fs.mkdirSync(dir,{recursive:true});
  const report = {trainingSeeds:[53000,53255],developmentSeeds:[55000,55127],trainingHash:training.hash,
    developmentHash:calibration.hash,trainingPairs:training.rows.length,developmentPairs:calibration.rows.length,
    supportedCohorts,train,development};
  fs.writeFileSync(path.join(dir,"fit.json"),JSON.stringify(report,null,2)+"\n");
  console.log(JSON.stringify({supportedCohorts,developmentPairs:calibration.rows.length}));
}
module.exports = {supported,diagnose,fitEffects,crossFit,readPairs};
if (require.main === module) main();
