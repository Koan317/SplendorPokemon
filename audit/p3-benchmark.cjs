// Development baseline: one all-L1 game and one L1-vs-random game per seat and deck.
const assert = require("node:assert/strict");
const { createHash } = require("node:crypto");
const sim = require("../game.simulation.cjs");

const firstSeed = 12000;
const seedCount = 32;
const maxActions = 1200;

function randomSource(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let value = Math.imul(state ^ (state >>> 15), state | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

function createRandomLegalScorer(seed) {
  const random = randomSource(seed);
  return ({ actions }) => {
    const pick = Math.floor(random() * actions.length);
    return actions.map((action,i) => ({ id: action.id, value: Number(i === pick) }));
  };
}

async function play(players, seed, l1Seat, ruleHits) {
  const game = sim.createSimulation(players, seed);
  const levels = Array.from({length: players}, (_, seat) => l1Seat === null || seat === l1Seat ? 0 : 1);
  // Keep the same random stream for each opposing position relative to L1 as seats rotate.
  const opponents = levels.map((level,seat) => {
    if (level === 0) return null;
    const position = (seat - l1Seat + players) % players;
    return createRandomLegalScorer(Math.imul(seed, 65537) + 32 * players + position);
  });
  const trace = createHash("sha256");
  const outcome = await sim.runSimulation(game, {
    levels, maxActions,
    scorer(input) {
      assert.equal(levels[input.observation.seat], 1, "L1 invoked a scoring policy");
      return opponents[input.observation.seat](input);
    },
    onDecision(input, result) {
      const {seat, turn} = input.observation;
      assert.ok(input.actions.some(action => action.id === result.action.id), "illegal decision");
      if (levels[seat] === 0) {
        assert.equal(result.ruleId, "L1." + result.action.type);
        assert.equal(result.action.id, input.actions[0].id);
        ruleHits[result.ruleId] = (ruleHits[result.ruleId] || 0) + 1;
      } else {
        assert.equal(result.reason, "scored", "random scorer triggered a fallback");
      }
      trace.update(JSON.stringify([turn,seat,result.action.id]) + "\n");
    },
  });
  const row = { winner: outcome.winner ?? null, round: game.turn, actions: game.history.length,
    trace: trace.digest("hex").slice(0,16) };
  if (outcome.reason !== "terminal") {
    row.reason = outcome.reason;
    row.lastActions = game.history.slice(-12).map(e => [e.seat,e.id]);
  }
  return row;
}

// Resample entire deck-seed groups. Seat rotations within a group are paired.
function bootstrap(groups, players) {
  const random = randomSource(317);
  const samples = [];
  for (let i=0; i<5000; i++) {
    let wins = 0;
    for (let j=0; j<groups.length; j++) wins += groups[Math.floor(random() * groups.length)];
    samples.push(wins / (groups.length * players));
  }
  samples.sort((a,b) => a-b);
  return [samples[124],samples[4874]];
}

async function main() {
  const report = { firstSeed, seedCount, maxActions, groups: [], summary: [] };
  let failures = 0;
  for (const players of [2,3,4]) {
    const seatWins = Array(players).fill(0);
    const winsBySeed = [];
    const ruleHits = {};
    let selfComplete = 0, pairedComplete = 0;
    for (let seed=firstSeed; seed<firstSeed+seedCount; seed++) {
      const self = await play(players,seed,null,ruleHits);
      const seats = [];
      let wins = 0;
      if (self.winner !== null) selfComplete++;
      for (let seat=0; seat<players; seat++) {
        const row = await play(players,seed,seat,ruleHits);
        if (row.winner !== null) pairedComplete++;
        if (row.winner === seat) { wins++; seatWins[seat]++; }
        seats.push(row);
      }
      report.groups.push({players,seed,self,seats});
      winsBySeed.push(wins);
    }
    const wins = seatWins.reduce((a,b) => a+b,0);
    failures += seedCount-selfComplete + seedCount*players-pairedComplete;
    report.summary.push({players,selfComplete,pairedComplete,seatWins,ruleHits,wins,
      losses: pairedComplete-wins,
      winRate: pairedComplete === players*seedCount ? wins/pairedComplete : null,
      ci95: pairedComplete === players*seedCount ? bootstrap(winsBySeed,players) : null});
  }
  // Keep each seed and its seat rotations on one line for diffable benchmark evidence.
  console.log(`{
  "firstSeed": ${firstSeed}, "seedCount": ${seedCount}, "maxActions": ${maxActions},
  "groups": [
    ${report.groups.map(group => JSON.stringify(group)).join(",\n    ")}
  ],
  "summary": [
    ${report.summary.map(row => JSON.stringify(row)).join(",\n    ")}
  ]
}`);
  if (failures) process.exitCode = 1;
}
module.exports = { createRandomLegalScorer };
if (require.main === module) main().catch(error => { console.error(error); process.exitCode = 1; });
