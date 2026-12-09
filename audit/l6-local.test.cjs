const test = require("node:test");
const assert = require("node:assert/strict");
const {createHash} = require("node:crypto");
const sim = require("../game.simulation.cjs");
const {play, baseline} = require("../training/l6-pilot.cjs");
const {createTeacher} = require("../training/l6-search.cjs");
const model = require("../training/l6-local/model.json");
const report = require("../training/l6-local/report.json");
const pilot = require("../training/l6-pilot/report.json");

test("separate deck seeds and verify each recorded seat, policy and paired comparison", () => {
  const allSeeds = [...Object.values(pilot.splits).flat(), ...Object.values(report.seeds).flat()];
  assert.equal(new Set(allSeeds).size, allSeeds.length);
  assert.deepEqual(report.groups.map(g => g.seed),report.seeds.matches);
  assert.equal(report.modelHash,createHash("sha256").update(JSON.stringify(model)).digest("hex"));
  for (const {n, gamesPerPolicy, counts, differences} of report.summary) {
    const observed = {baseline:0, pilot:0, refit:0, wider:0};
    for (const group of report.groups) {
      const games = group.games.filter(g => g.n === n);
      assert.deepEqual(games.map(g => g.seat),Array.from({length:n}, (_,i) => i));
      for (const game of games) for (const name of Object.keys(observed)) {
        const {steps,winner} = game[name];
        assert.ok(steps > 0 && steps <= 600 && Number.isInteger(winner) && winner >= 0 && winner < n);
        observed[name] += Number(winner === game.seat);
      }
    }
    assert.equal(gamesPerPolicy,report.groups.length * n);
    assert.deepEqual(counts,observed);
    assert.equal(counts.baseline,report.groups.length);
    for (const {a,b,delta} of differences) assert.equal(delta,(counts[a]-counts[b])/gamesPerPolicy);
  }
});

test("replay one wider-policy game serially and reconcile pilot loss diagnostics", () => {
  const {seed,games} = report.groups[0], row = games[0];
  const teacher = createTeacher(model,4);
  assert.deepEqual(play(row.n,seed,g => g.currentPlayerIndex === row.seat ? teacher(g) : baseline(g)),row.wider);
  const losses = pilot.matches.filter(g => g.n === 4 && g.seat !== g.winner);
  assert.deepEqual(report.replay.map(g => [g.seed,g.seat]),losses.map(g => [g.seed,g.seat]));
  for (const {choices} of report.replay) {
    assert.equal(new Set(choices.map(c => c.id)).size,choices.length);
    assert.ok(choices.every(c => Number.isInteger(c.winner) && c.winner >= 0 && c.winner < 4));
  }
  assert.equal(sim.threatFeatureNames.length,model.weights.length);
});
