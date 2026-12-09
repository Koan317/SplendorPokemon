const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const {createHash} = require("node:crypto");
const sim = require("../game.simulation.cjs");
const {createRandomLegalScorer} = require("../training/random-legal.cjs");

const modelDir = path.resolve(__dirname, "../training/p4-baseline");
const models = [2,3].map(n => require(path.join(modelDir, "l" + n + ".json")));
const levels = {L1: 0, random: 1, L2: 1, L3: 2, L3masked: 2};

async function play(players, seed, seat, policy, opponent, timings, policies) {
  const game = sim.createSimulation(players, seed);
  const seats = Array.from({length: players}, (_,i) => i === seat ? policy : opponent);
  const random = seats.map((_,i) => createRandomLegalScorer(seed*65537 + players*32 + (i-seat+players)%players));
  const outcome = await sim.runSimulation(game, {levels: seats.map(s => levels[s]), maxActions: 600,
    scorer(input) {
      const i = input.observation.seat;
      const p = seats[i];
      if (p === "random") return random[i](input);
      const start = performance.now();
      const scores = policies[p](input);
      timings[p].push(performance.now()-start);
      return scores;
    },
    onDecision(input, result) {
      if (input.difficulty > 0 && result.reason !== "scored") throw Error("Unexpected fallback " + result.reason);
    },
  });
  return {seed, seat, winner: outcome.winner ?? null, reason: outcome.reason, actions: game.history.length,
    ...(outcome.reason === "terminal" ? {} : {tail: game.history.slice(-12).map(e => e.id)})};
}

async function evaluateMatches(split, firstSeed, seedCount, candidates = models) {
  const [L2,L3] = candidates.map(m => sim.createValueScorer(m, m.difficulty));
  const policies = {L2,L3,L3masked: input => L3(sim.selfOnlyView(input))};
  const groups = [];
  const timings = {L2: [], L3: [], L3masked: []};
  for (const [policy, opponent] of [["L2","L1"],["L2","random"],["L3","L2"],["L3masked","L2"]]) {
    for (const players of [2,3,4]) {
      const games = [];
      for (let seed=firstSeed; seed<firstSeed+seedCount; seed++) {
        for (let seat=0; seat<players; seat++) games.push(await play(players,seed,seat,policy,opponent,timings,policies));
      }
      const completed = games.filter(g => g.reason === "terminal").length;
      groups.push({policy, opponent, players, games, completed, wins: games.filter(g => g.winner === g.seat).length});
    }
  }
  const latency = {};
  for (const [policy, ms] of Object.entries(timings)) {
    ms.sort((a,b) => a-b);
    latency[policy] = {decisions: ms.length, medianMs: ms[Math.ceil(ms.length/2)-1], p95Ms: ms[Math.ceil(ms.length*0.95)-1]};
  }
  const modelHashes = candidates.map(m => createHash("sha256").update(JSON.stringify(m)).digest("hex"));
  return {split, firstSeed, seedCount, maxActions: 600,
    node: process.version, cpu: os.cpus()[0].model, modelHashes, latency, groups};
}

async function main() {
  const paired = process.argv.includes("--paired");
  const race = process.argv.includes("--race");
  const family = paired ? "p4-paired" : race ? "p4-race" : "p4-baseline";
  const candidates = [models[0],require("../training/"+family+"/l3.json")];
  const report = await evaluateMatches("development",paired ? 32000 : race ? 31000 : 30000,paired || race ? 16 : 4,candidates);
  const file = (paired || race ? family : "p4")+"-development.json";
  fs.writeFileSync(path.join(__dirname,file), JSON.stringify(report,null,paired || race ? 0 : 2) + "\n");
  if (report.groups.some(g => g.completed !== g.games.length)) process.exitCode = 1;
}
module.exports = {evaluateMatches, models};
if (require.main === module) main().catch(error => { console.error(error); process.exitCode = 1; });
