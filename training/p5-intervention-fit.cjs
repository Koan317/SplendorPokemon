const fs = require("node:fs");
const path = require("node:path");
const {createHash} = require("node:crypto");
const sim = require("../game.simulation.cjs");
const {randomSource} = require("./random-legal.cjs");
const {fitAdvantage} = require("./paired-regression.cjs");
const threat = require("./p5-threat/l4.json");
const base = sim.createValueScorer(require("./p4-paired/l3.json"),2);

async function interventionPairs(seed,n) {
  const game = sim.createSimulation(n,seed);
  const random = randomSource(seed*197+n);
  const roots = [];
  let seen = 0, proposal;
  const policy = sim.createInterferenceScorer(threat,base,e => {proposal = e;});
  const check = (input,result) => {if (result.reason !== "scored") throw Error("Unexpected training fallback");};
  const control = await sim.runSimulation(game,{levels:Array(n).fill(3),maxActions:600,onDecision:check,
    scorer(input) {
      proposal = null;
      const scores = policy(input);
      if (!proposal || proposal.baseId === proposal.selectedId) return scores;
      seen++;
      const i = seen <= 8 ? seen-1 : Math.floor(random()*seen);
      if (i<8) roots[i] = {board:JSON.parse(JSON.stringify(game)),step:game.history.length,
        seat:input.observation.seat,proposal,x:sim.interventionFeatures(input,proposal)};
      return scores.map(s => s.value === 2 ? {id:s.id,value:proposal.ownBest} : s);
    }});
  if (control.reason !== "terminal") throw Error("Incomplete reference game");
  const records = [];
  for (const {board,step,seat,proposal:p,x} of roots) {
    if (game.history[step].id !== p.baseId) throw Error("Control branch mismatch");
    sim.applyGameAction(board,p.selectedId);
    const alt = await sim.runSimulation(board,{levels:Array(n).fill(2),scorer:base,maxActions:600-step-1,onDecision:check});
    if (alt.reason !== "terminal") throw Error("Incomplete intervention game");
    records.push({seed,n,step,seat,target:p.target,baseId:p.baseId,alternativeId:p.selectedId,x,
      controlWinner:control.winner,alternativeWinner:alt.winner});
  }
  return records;
}

async function main() {
  const records = [];
  for (let seed=53000; seed<53256; seed++) {
    for (const n of [2,3,4]) records.push(...await interventionPairs(seed,n));
  }
  const fit = key => fitAdvantage(records.map(r => ({x:r.x,fullWin:Number(r.alternativeWinner === r[key]),
    blindWin:Number(r.controlWinner === r[key])})));
  const model = {version:2,difficulty:3,features:sim.interventionFeatureNames,ownWeights:fit("seat"),targetWeights:fit("target"),threat};
  const dir = path.join(__dirname,"p5-intervention");
  fs.mkdirSync(dir,{recursive:true});
  const pairs = records.map(r => JSON.stringify(r)).join("\n")+"\n";
  fs.writeFileSync(path.join(dir,"pairs.jsonl"),pairs);
  fs.writeFileSync(path.join(dir,"l4.json"),JSON.stringify(model,null,2)+"\n");
  fs.writeFileSync(path.join(dir,"fit.json"),JSON.stringify({firstSeed:53000,count:256,controlGames:768,
    pairedRoots:records.length,changedWinners:records.filter(r => r.controlWinner !== r.alternativeWinner).length,
    sha256:createHash("sha256").update(pairs).digest("hex")},null,2)+"\n");
}
module.exports = {interventionPairs};
if (require.main === module) main().catch(error => {console.error(error);process.exitCode=1;});
