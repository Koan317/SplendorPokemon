const fs = require("node:fs");
const path = require("node:path");
const sim = require("../game.simulation.cjs");
const {generateGame} = require("./p4-data.cjs");
const {fit,metrics} = require("./p4-fit.cjs");

async function threatSamples(firstSeed,count) {
  const rows = [];
  for (let seed=firstSeed; seed<firstSeed+count; seed++) {
    for (const n of [2,3,4]) {
      const record = await generateGame(n,seed);
      const game = sim.createSimulation(n,seed);
      for (const id of record.actions) {
        const {input} = sim.prepareDecision(game,3);
        const board = sim.publicCounterfactualBoard(input);
        const ranked = sim.rankPlayers(board);
        for (const p of board.players) {
          rows.push({x:sim.threatFeatures(board,p.index,ranked),label:Number(p.index === record.winner),playerCount:n});
        }
        sim.applyGameAction(game,id);
      }
      if (!game.victoryResolved || sim.rankPlayers(game)[0].index !== record.winner) throw Error("Terminal mismatch");
    }
  }
  return rows;
}

async function main() {
  const train = await threatSamples(51000,40);
  const dev = await threatSamples(52000,12);
  const {model,report} = fit(train,dev,3,sim.threatFeatureNames);
  const dir = path.join(__dirname,"p5-threat");
  fs.mkdirSync(dir,{recursive:true});
  fs.writeFileSync(path.join(dir,"l4.json"),JSON.stringify(model,null,2)+"\n");
  fs.writeFileSync(path.join(dir,"fit.json"),JSON.stringify({trainSeeds:[51000,51039],devSeeds:[52000,52011],
    equalChance:metrics(null,dev),...report},null,2)+"\n");
}
module.exports = {threatSamples};
if (require.main === module) main().catch(error => {console.error(error);process.exitCode=1;});
