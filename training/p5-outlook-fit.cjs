const fs = require("node:fs");
const path = require("node:path");
const sim = require("../game.simulation.cjs");
const previous = require("./p5-intervention/l4.json");
const {supported,diagnose,fitEffects,crossFit,readPairs} = require("./p5-cohort-fit.cjs");

function main() {
  const dir = path.join(__dirname,"p5-outlook");
  const train = readPairs(path.join(dir,"train.jsonl"));
  const calibration = readPairs(path.join(dir,"calibration.jsonl"));
  const folds = crossFit(train.rows);
  const weights = fitEffects(train.rows);
  const margins = [0,0.05,0.1];
  const cohortMargins = {};
  const experiments = [];
  for (const margin of margins) {
    const training = diagnose(train.rows,r => folds[r.seed%4],margin);
    const development = diagnose(calibration.rows,() => weights,margin);
    const supportedCohorts = Object.keys(training).filter(k => supported(training[k],development[k])).sort();
    for (const key of supportedCohorts) cohortMargins[key] ??= margin;
    const action = key => key.split("/")[1];
    const trainActions = diagnose(train.rows,r => folds[r.seed%4],margin,action);
    const devActions = diagnose(calibration.rows,() => weights,margin,action);
    const replicatedActions = Object.keys(trainActions).filter(k => supported(trainActions[k],devActions[k]));
    // Pool within the same action only. Keep unseen cells and cells showing repeated harm off.
    for (const [key,a] of Object.entries(training)) {
      const b = development[key];
      if (!replicatedActions.includes(action(key)) || !b || !a.approved || !b.approved) continue;
      if ((a.own < 0 && b.own < 0) || (a.target > 0 && b.target > 0)) continue;
      cohortMargins[key] ??= margin;
    }
    experiments.push({margin,supportedCohorts,replicatedActions,trainActions,devActions,training,development});
  }
  const model = {version:3,difficulty:3,features:sim.outlookFeatures,...weights,cohortMargins,threat:previous.threat};
  fs.writeFileSync(path.join(dir,"l4.json"),JSON.stringify(model,null,2)+"\n");
  fs.writeFileSync(path.join(dir,"fit.json"),JSON.stringify({trainingHash:train.hash,calibrationHash:calibration.hash,
    cohortMargins,experiments},null,2)+"\n");
  console.log(JSON.stringify(cohortMargins));
}
if (require.main === module) main();
