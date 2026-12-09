const fs = require("node:fs");
const path = require("node:path");
const {createHash} = require("node:crypto");
const {generateGame, fingerprint} = require("../training/p4-data.cjs");
const {rows, metrics} = require("../training/p4-fit.cjs");
const {randomSource} = require("../training/random-legal.cjs");
const {evaluateMatches, models: baselineModels} = require("./p4-development.cjs");
const {measurePredictions} = require("./p4-prediction.cjs");
if (process.argv.includes("--race")) throw Error("The unpaired race candidate stopped at development");
const paired = process.argv.includes("--paired");
const family = paired ? "p4-paired" : "p4";
const models = paired ? [baselineModels[0],require("../training/"+family+"/l3.json")] : baselineModels;
const frozen = require("./"+family+"-development.json");
const fit = require("../training/p4-baseline/fit.json");
const firstSeed = paired ? 41000 : 40000, seedCount = 64;

function interval(values) {
  const random = randomSource(317);
  const means = [];
  for (let sample=0; sample<5000; sample++) {
    let sum = 0;
    for (let j=0; j<values.length; j++) sum += values[Math.floor(random()*values.length)];
    means.push(sum/values.length);
  }
  means.sort((a,b) => a-b);
  return [means[124],means[4874]];
}

async function main() {
  if (paired && require("../training/p4-paired/fit.json").fingerprint !== require("../training/p4-paired-fit.cjs").pairedFingerprint()) {
    throw Error("Paired feature fingerprint changed");
  }
  if (fit.rulesAndFeatures !== fingerprint() || models.some((m,i) =>
    createHash("sha256").update(JSON.stringify(m)).digest("hex") !== frozen.modelHashes[i])) {
    throw Error("Frozen evaluation inputs changed");
  }
  const matches = await evaluateMatches("acceptance",firstSeed,seedCount,models);
  const byGroup = new Map();
  const results = matches.groups.map(g => {
    const winsBySeed = Array(seedCount).fill(0);
    for (const game of g.games) {
      if (game.seat === game.winner) winsBySeed[game.seed-firstSeed] += 1/g.players;
    }
    byGroup.set(g.policy+g.opponent+g.players,winsBySeed);
    const winRate = g.wins/g.games.length;
    return {policy: g.policy, opponent: g.opponent, players: g.players, games: g.games.length,
      completed: g.completed, wins: g.wins, winRate, ci95: interval(winsBySeed),
      passesWinGate: g.policy === "L2" ? winRate >= 1/g.players + 0.1 :
        g.policy === "L3" ? winRate > 1/g.players : null};
  });
  const differences = Array.from({length: seedCount}, (_,i) => [2,3,4].reduce((sum,n) =>
    sum + (byGroup.get("L3L2"+n)[i] - byGroup.get("L3maskedL2"+n)[i])/3, 0));
  const gain = differences.reduce((a,b) => a+b,0)/seedCount;

  const games = [];
  for (let seed=firstSeed; seed<firstSeed+seedCount; seed++) {
    for (const n of [2,3,4]) games.push(await generateGame(n,seed));
  }
  const heldOut = rows({rulesAndFeatures: fit.rulesAndFeatures, games});
  const equalChance = metrics(null,heldOut[1]);
  const prediction = models.map(m => {
    const scores = m.version === 3 ? measurePredictions(games,m) : metrics(m.weights, heldOut[m.difficulty]);
    return {difficulty: m.difficulty, ...scores, passes: scores.loss < equalChance.loss &&
      scores.brier < equalChance.brier && scores.ece <= 0.06};
  });
  const pass = models.map((m,i) => {
    const policy = "L" + (m.difficulty+1);
    return {policy, prediction: prediction[i].passes, latency: matches.latency[policy].p95Ms <= 5,
      winRate: results.filter(r => r.policy === policy).every(r => r.passesWinGate),
      ...(policy === "L3" ? {visibilityGain: gain >= 0} : {})};
  });
  const engineering = results.every(g => g.completed === g.games);
  const summary = {results, visibilityGain: {mean: gain, ci95: interval(differences)},
    predictionGames: games.length, predictionSamples: heldOut[1].length, equalChance, prediction,
    engineering, gates: pass, accepted: engineering && pass.every(p => Object.values(p).every(Boolean))};
  // Keep the seat-rotation evidence compact enough to inspect one matchup at a time.
  const file = family+"-acceptance.json";
  fs.writeFileSync(path.join(__dirname,file), JSON.stringify({...matches,summary}) + "\n");
  console.log(JSON.stringify({engineering, gates: pass, accepted: summary.accepted}));
  if (!summary.accepted) process.exitCode = 1;
}
main().catch(error => { console.error(error); process.exitCode = 1; });
