// Inspect the archived development cohort without playing games or opening the holdout.
const assert = require("node:assert/strict");
const {createSimulation} = require("../game.simulation.cjs");
const report = require("./p5-outlook-development.json");

const seeds = [...new Set(report.pairs.map(row => row.seed))];
assert.equal(seeds.length, report.count);
const openings = new Set();
const firstCards = new Map();
for (const seed of seeds) {
  const slots = createSimulation(2, seed).market.slotsByLevel;
  openings.add(JSON.stringify(Object.values(slots).flat().map(card => card.id)));
  const card = slots[1][0];
  const entry = firstCards.get(card.id) ?? {name:card.name, count:0};
  entry.count++;
  firstCards.set(card.id, entry);
}
const matches = [2, 3, 4].map(players => {
  const pairs = report.pairs.filter(row => row.players === players);
  for (const seed of seeds) {
    const seats = pairs.filter(row => row.seed === seed).map(row => row.seat).sort();
    assert.deepEqual(seats, Array.from({length:players}, (_, i) => i));
  }
  assert.ok(pairs.every(row => Number.isInteger(row.onWinner) && row.onWinner >= 0 && row.onWinner < players));
  return {players, games:pairs.length, wins:pairs.filter(row => row.onWinner === row.seat).length};
});
console.log(JSON.stringify({seeds:seeds.length, distinctMarkets:openings.size,
  levelOneFirstSlot:[...firstCards.values()], matches}, null, 2));
