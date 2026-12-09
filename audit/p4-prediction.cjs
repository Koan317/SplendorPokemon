const sim = require("../game.simulation.cjs");
const {samples,generateGame} = require("../training/p4-data.cjs");
const {metrics} = require("../training/p4-fit.cjs");

function measurePredictions(games,model) {
  const score = sim.createValueScorer(model,model.difficulty);
  const estimates = [];
  for (const game of games) {
    for (const sample of samples(game)) {
      if (sample.input.difficulty !== model.difficulty) continue;
      const chosen = score(sample.input).find(a => a.id === sample.chosenId);
      if (!Number.isFinite(chosen?.value)) throw Error("Invalid prediction for "+sample.chosenId);
      estimates.push({label:sample.label,prediction:chosen.value});
    }
  }
  return {samples:estimates.length,...metrics(null,estimates)};
}

async function main() {
  const games = [];
  for (let seed=32000; seed<32016; seed++) {
    for (const n of [2,3,4]) games.push(await generateGame(n,seed));
  }
  console.log(JSON.stringify(measurePredictions(games,require("../training/p4-paired/l3.json"))));
}
module.exports = {measurePredictions};
if (require.main === module) main().catch(error => {console.error(error);process.exitCode=1;});
