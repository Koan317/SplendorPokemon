const test = require("node:test");
const assert = require("node:assert/strict");
const sim = require("../game.simulation.cjs");
const {createAdaptiveTeacher, limits} = require("../training/l6-adaptive.cjs");
const {advanceBranch, rankedActions, startBranch} = require("../training/l6-search.cjs");
const {baseline} = require("../training/l6-pilot.cjs");
const model = require("../training/l6-local/model.json");

test("the third shallow line can survive an opponent response and become the final choice", () => {
  const game = sim.createSimulation(2,113);
  for (let i=0;i<12;i++) sim.applyGameAction(game,baseline(game));
  const snapshot = JSON.stringify(game);
  let trace;
  const choose = createAdaptiveTeacher(model,t=>{trace=t;},{recheckThird:true});
  const choice = choose(game);
  const seat = game.currentPlayerIndex;
  const shallow = rankedActions(game).slice(0,trace.width).map(id =>
    advanceBranch(startBranch(game,id),limits.probe,seat,model.weights)).sort((a,b)=>b.value-a.value);
  assert.equal(choice,shallow[2].id);
  assert.ok(shallow[1].value-shallow[2].value <= limits.margin);
  assert.ok(trace.completed && trace.promoted && trace.nodes <= limits.nodes);
  assert.notEqual(choice,createAdaptiveTeacher(model)(game));
  assert.equal(choose(game),choice);
  assert.equal(JSON.stringify(game),snapshot);
});

test("a terminal win on the opening probes skips the review", () => {
  const game = sim.createSimulation(2,703);
  game.players[1].hand.push({...game.market.slotsByLevel[1][0],point:18});
  game.currentPlayerIndex = 1;
  game.endTriggered = true;
  game.endTriggerTurn = game.turn;
  let trace;
  const choose = createAdaptiveTeacher(model,t=>{trace=t;},{recheckThird:true});
  const choice = choose(game);
  assert.ok(sim.enumerateActions(game).some(action=>action.id===choice));
  assert.equal(trace.reviewed,false);
  assert.equal(trace.width,2);
});

test("match seeds are isolated and paired wins reconcile with complete seat rotations", () => {
  const pairs = require("./l6-pruning-pairs.json"), matches = require("./l6-third-matches.json");
  const local = require("../training/l6-local/report.json");
  const allSeeds = [...Object.values(local.seeds).flat(),...Object.values(require("../training/l6-pilot/report.json").splits).flat(),
    ...require("./l6-adaptive-matches.json").groups.map(g=>g.seed),...pairs.ordinarySeeds,...matches.groups.map(g=>g.seed)];
  assert.equal(new Set(allSeeds).size,allSeeds.length);
  assert.equal(matches.modelHash,local.modelHash);
  assert.equal(pairs.rows.filter(r=>r.source==="historical").length,8);
  assert.equal(pairs.rows.filter(r=>r.source==="ordinary").length,pairs.ordinarySeeds.length*2);
  for (const {n,totals,gamesPerVariant} of matches.summary) {
    const wins = {fixed:0,adaptive:0,review:0};
    for (const {games} of matches.groups) {
      const selected = games.filter(g=>g.n===n);
      assert.deepEqual(selected.map(g=>g.seat),Array.from({length:n},(_,i)=>i));
      for (const g of selected) for (const name of Object.keys(wins)) {
        assert.ok(g[name].steps > 0 && g[name].steps<=600);
        assert.ok(g[name].winner >= 0 && g[name].winner < n);
        wins[name] += Number(g.seat===g[name].winner);
      }
    }
    assert.equal(gamesPerVariant,matches.groups.length*n);
    assert.deepEqual(wins,totals);
  }
});
