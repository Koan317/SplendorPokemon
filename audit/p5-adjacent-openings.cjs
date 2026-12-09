const assert = require("node:assert/strict");
const {createHash} = require("node:crypto");
const {createSimulation} = require("../game.simulation.cjs");
const seeds = require("./p5-adjacent-seeds.json");

function inspectOpenings() {
  assert.equal(seeds.length, 128);
  assert.equal(new Set(seeds).size, seeds.length);
  const markets = new Set();
  const counts = {};
  for (const seed of seeds) {
    assert.ok(Number.isInteger(seed) && seed >= 1_000_000 && seed < 2**32);
    const market = n => Object.values(createSimulation(n,seed).market.slotsByLevel)
      .map(row => Array.from(row,card => card.id));
    const opening = market(2);
    assert.deepEqual(market(3), opening);
    assert.deepEqual(market(4), opening);
    markets.add(JSON.stringify(opening));
    opening.forEach((row,level) => row.forEach((id,slot) => {
      const position = (level+1)+":"+(slot+1);
      const histogram = counts[position] ??= {};
      histogram[id] = (histogram[id] ?? 0)+1;
    }));
  }
  assert.equal(markets.size,seeds.length);
  return {seedHash:createHash("sha256").update(JSON.stringify(seeds)).digest("hex"),
    distinctMarkets:markets.size, counts};
}

if (require.main === module) {
  const report = inspectOpenings();
  console.log("Distinct opening markets:", report.distinctMarkets);
  for (const [position,histogram] of Object.entries(report.counts)) {
    console.log(position,"distinct cards",Object.keys(histogram).length,"largest count",Math.max(...Object.values(histogram)));
  }
}
module.exports = {inspectOpenings};
