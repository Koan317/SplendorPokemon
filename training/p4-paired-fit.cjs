const fs = require("node:fs");
const path = require("node:path");
const {createHash} = require("node:crypto");
const sim = require("../game.simulation.cjs");
const {randomSource} = require("./random-legal.cjs");
const {raceFingerprint} = require("./p4-race-fit.cjs");
const base = require("./p4-race/l3.json");
const level2 = sim.createValueScorer(require("./p4-baseline/l2.json"),1);
const race = sim.createValueScorer(base,2);
const dir = path.join(__dirname,"p4-paired");

function pairedFingerprint() {
  const source = fs.readFileSync(path.join(__dirname,"../game.paired-value.js"),"utf8");
  return createHash("sha256").update(raceFingerprint()).update(source.replace(/\r\n/g,"\n")).digest("hex");
}

async function collectPairs(seed, players) {
  const seat = (seed-23000)%players;
  const game = sim.createSimulation(players,seed);
  const levels = Array(players).fill(1);
  levels[seat] = 2;
  const roots = [];
  let disagreements = 0;
  const pick = randomSource(seed*37+players);
  const continuation = input => input.difficulty === 1 ? level2(input) : race(sim.selfOnlyView(input));
  const reference = await sim.runSimulation(game,{levels,maxActions:600,scorer(input) {
    if (input.difficulty === 1) return level2(input);
    const pair = sim.compareRaceActions(input,base);
    if (pair.x) {
      // Uniform reservoir across disagreements, with a fixed maximum cost per trajectory.
      disagreements++;
      const i = disagreements <= 5 ? disagreements-1 : Math.floor(pick()*disagreements);
      if (i < 5) roots[i] = {board:JSON.parse(JSON.stringify(game)), step:game.history.length, x:pair.x,
        fullId:input.actions[pair.full].id, blindId:input.actions[pair.blind].id};
    }
    return input.actions.map((a,i) => ({id:a.id,value:Number(i === pair.blind)}));
  },onDecision:checkDecision});
  if (reference.reason !== "terminal") throw Error("Reference failed to finish");
  const records = [];
  for (const {board,step,x,fullId,blindId} of roots) {
    if (game.history[step].id !== blindId) throw Error("Reference branch mismatch");
    sim.applyGameAction(board,fullId);
    const branch = await sim.runSimulation(board,{levels,maxActions:600-step-1,scorer:continuation,onDecision:checkDecision});
    if (branch.reason !== "terminal") throw Error("Alternative failed to finish");
    records.push({seed,players,seat,step,fullId,blindId,x,fullWin:Number(branch.winner === seat),
      blindWin:Number(reference.winner === seat)});
  }
  return {disagreements,records};
}

function checkDecision(input,result) {
  if (result.reason !== "scored") throw Error("Scorer fallback at " + input.observation.turn);
}

// Standardized ridge regression on paired differences in terminal wins.
function fitAdvantage(records) {
  const n = records.length, k = sim.pairFeatures.length;
  const mean = Array(k).fill(0), spread = Array(k).fill(0);
  for (const {x} of records) for (let j=1; j<k; j++) mean[j] += x[j]/n;
  for (const {x} of records) for (let j=1; j<k; j++) spread[j] += (x[j]-mean[j])**2/n;
  const scale = spread.map(v => Math.sqrt(v) || 1);
  const data = records.map(r => ({x:r.x.map((v,j) => (v-mean[j])/scale[j]), target:r.fullWin-r.blindWin}));
  const w = Array(k).fill(0);
  for (let epoch=0; epoch<150; epoch++) {
    const gradient = w.map((v,j) => j ? 0.04*v : 0);
    for (const {x,target} of data) {
      const error = x.reduce((s,v,j) => s+v*w[j],0)-target;
      for (let j=0; j<k; j++) gradient[j] += error*x[j]/n;
    }
    for (let j=0; j<k; j++) w[j] -= 0.1*gradient[j];
  }
  const weights = w.map((v,j) => v/scale[j]);
  weights[0] -= mean.reduce((s,v,j) => s+v*weights[j],0);
  return weights;
}

async function main() {
  fs.mkdirSync(dir,{recursive:true});
  const records = [];
  let disagreements = 0;
  for (let seed=23000; seed<23128; seed++) {
    for (const players of [2,3,4]) {
      const group = await collectPairs(seed,players);
      disagreements += group.disagreements;
      records.push(...group.records);
    }
  }
  const model = {version:3,difficulty:2,base,features:sim.pairFeatures,weights:fitAdvantage(records)};
  const pairs = records.map(r => JSON.stringify(r)).join("\n")+"\n";
  fs.writeFileSync(path.join(dir,"pairs.jsonl"),pairs);
  fs.writeFileSync(path.join(dir,"l3.json"),JSON.stringify(model,null,2)+"\n");
  fs.writeFileSync(path.join(dir,"fit.json"),JSON.stringify({fingerprint:pairedFingerprint(),firstSeed:23000,
    count:128,referenceGames:384,disagreements,pairs:records.length,
    extraWins:records.filter(r => r.fullWin>r.blindWin).length,extraLosses:records.filter(r => r.fullWin<r.blindWin).length,
    sha256:createHash("sha256").update(pairs).digest("hex")},null,2)+"\n");
}
module.exports = {collectPairs,fitAdvantage,pairedFingerprint};
if (require.main === module) main().catch(error => {console.error(error);process.exitCode=1;});
