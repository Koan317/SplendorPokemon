const test = require("node:test");
const assert = require("node:assert/strict");
const {choose,evaluateSeed,summarize} = require("./l6-teacher-outcomes.cjs");
const manifest = require("../training/l6-public-transfer/fit.json");
const report = require("./l6-teacher-outcomes.json");

test("require strict teacher advantage; tied alternatives follow their legal order",() => {
  const choices = [{index:4},{index:3},{index:1}];
  assert.equal(choose([0.6,0.6,0.4],choices),0);
  assert.equal(choose([0.2,0.6,0.6],choices),2);
});

test("held-out worlds, fixed first moves, seat coverage and terminal wins reconcile",() => {
  const prior = new Set(Object.values(manifest.splits).flat());
  const sources = new Set(report.groups.map(g => g.seed));
  assert.equal(sources.size,64);
  const worlds = new Set();
  for (const {seed,rows} of report.groups) {
    assert.ok(!prior.has(seed));
    assert.equal(new Set(rows.map(r => r.seat)).size,4);
    for (const r of rows.filter(r => r.ids)) {
      for (let i=0;i<8;i++) {
        assert.ok(!worlds.has(r.worldStart+i));
        worlds.add(r.worldStart+i);
      }
      assert.equal(r.referenceId,r.ids[0]);
      assert.equal(r.estimates[r.best],Math.max(...r.estimates));
      assert.equal(Boolean(r.original),r.estimates[r.best] > r.estimates[0]);
      if (!r.original) continue;
      assert.equal(r.fresh.length,4);
      for (const pair of [r.original,...r.fresh]) {
        assert.equal(pair.length,2);
        for (const {winner,steps} of pair) {
          assert.ok(Number.isInteger(winner) && winner>=0 && winner<4);
          assert.ok(Number.isInteger(steps) && steps>r.step && steps<=600);
        }
      }
    }
  }
  assert.deepEqual(report.sources,manifest.sources);
  for (const field of ["original","fresh"]) {
    assert.deepEqual(summarize(report.groups,field),report.summary[field]);
  }
});

test("replay one complete source shuffle including all sampled continuations",async () => {
  const index = report.groups.findIndex(g => g.rows.some(r => r.original));
  const expected = report.groups[index];
  const actual = await evaluateSeed({index,seed:expected.seed});
  assert.deepEqual(JSON.parse(JSON.stringify(actual)),expected);
});
