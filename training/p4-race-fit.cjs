const fs = require("node:fs");
const path = require("node:path");
const {createHash} = require("node:crypto");
const sim = require("../game.simulation.cjs");
const {generateGame, fingerprint} = require("./p4-data.cjs");
const {rows, fit} = require("./p4-fit.cjs");
const {randomSource,createRandomLegalScorer} = require("./random-legal.cjs");

const scoreL2 = sim.createValueScorer(require("./p4-baseline/l2.json"),1);

async function explorationGame(players, seed) {
  const game = sim.createSimulation(players,seed);
  const explore = randomSource(seed*137+players);
  const random = createRandomLegalScorer(seed*317+players);
  const actions = [];
  const outcome = await sim.runSimulation(game,{levels:Array(players).fill(1),maxActions:1200,
    scorer: input => explore() < 0.25 ? random(input) : scoreL2(input),
    onDecision(input,result) {
      if (result.reason !== "scored") throw Error("Unexpected training fallback");
      actions.push(result.action.id);
    }});
  if (outcome.reason !== "terminal") throw Error("Incomplete exploration game");
  return {id: seed+"-"+players,seed,players,winner:outcome.winner,actions};
}

function raceFingerprint() {
  const source = fs.readFileSync(path.join(__dirname,"../game.race-value.js"),"utf8");
  return createHash("sha256").update(fingerprint()).update(source.replace(/\r\n/g,"\n")).digest("hex");
}

async function dataset(firstSeed, count, generate = generateGame) {
  const games = [];
  for (let seed=firstSeed; seed<firstSeed+count; seed++) {
    for (const n of [2,3,4]) games.push(await generate(n,seed));
  }
  const data = rows({rulesAndFeatures: fingerprint(),games},sim.raceActionRows)[2];
  return {data, manifest: {firstSeed, count, games: games.length, decisions: data.length,
    traces: createHash("sha256").update(JSON.stringify(games)).digest("hex")}};
}

async function main() {
  const train = await dataset(21000,64);
  const exploration = await dataset(22000,64,explorationGame);
  const dev = await dataset(31000,16);
  const {model,report} = fit(train.data.concat(exploration.data),dev.data,2,sim.raceFeatures,2);
  const dir = path.join(__dirname,"p4-race");
  fs.mkdirSync(dir,{recursive:true});
  fs.writeFileSync(path.join(dir,"l3.json"),JSON.stringify(model,null,2)+"\n");
  fs.writeFileSync(path.join(dir,"fit.json"),JSON.stringify({fingerprint:raceFingerprint(),
    splits: {train: train.manifest, exploration: exploration.manifest, development: dev.manifest}, ...report},null,2)+"\n");
}
module.exports = {raceFingerprint};
if (require.main === module) main().catch(error => {console.error(error); process.exitCode = 1;});
