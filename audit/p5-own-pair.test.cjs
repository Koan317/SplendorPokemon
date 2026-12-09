const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const sim = require("../game.simulation.cjs");
const base = require("../training/p5-own/l4.json");
const {collectGame} = require("../training/p5-own-pairs.cjs");
const seeds = require("../training/p5-own-paired/seeds.json");
const {summarizeOwnMatches} = require("./own-match-summary.cjs");

function policy(weights,mix) {
  const keyed = value => Object.fromEntries([2,3,4].map(n => [n,value]));
  return sim.createOwnPairScorer({version:1,difficulty:3,features:sim.ownPairFeatures,
    weights:keyed(weights),mix:keyed(mix)},base);
}

test("A positive paired advantage can change the best action without changing other legal scores", () => {
  const game = sim.createSimulation(3,seeds.train[0]);
  const view = () => sim.prepareDecision(game,3).input;
  const {scores,options} = sim.ownFinalists(view(),base);
  const first = options[0];
  const other = options.find(o => o.x.some((v,i) => v!==first.x[i]));
  assert.ok(other);
  const weights = other.x.map((v,i) => v-first.x[i]);
  const score = policy(weights,1);
  const result = score(view());
  assert.deepEqual(Array.from(result,r => r.id),Array.from(scores,r => r.id));
  assert.ok(result[other.index].value>result[first.index].value);
  assert.ok(result.every(r => Number.isFinite(r.value) && r.value>=0 && r.value<=1));
  for (const [i,row] of result.entries()) {
    if (!options.some(o => o.index===i)) assert.equal(row.value,scores[i].value);
  }
  for (const deck of Object.values(game.decks)) deck.reverse();
  assert.deepEqual(score(view()),result);
  assert.deepEqual(policy(weights,0)(view()),sim.createOwnValueScorer(base)(view()));
});

test("Paired scoring preserves a resolved win and rejects malformed blend settings", () => {
  const game = sim.createSimulation(2,seeds.train[0]);
  game.currentPlayerIndex=1;
  game.endTriggered=true;
  game.endTriggerTurn=game.turn;
  game.perTurn={primaryAction:"take3",evolved:true};
  game.players[1].hand=[{id:"fixture",point:3,cost:[]}];
  const input = sim.prepareDecision(game,3).input;
  const weights = Array(sim.ownPairFeatures.length).fill(0);
  assert.equal(policy(weights,1)(input).find(r => r.id==="end").value,1);
  assert.throws(() => policy(weights,1.1),/Invalid/);
});

test("Replay restores both terminal labels and the public feature difference at each sampled root", async () => {
  const file = path.join(__dirname,"../training/p5-own-paired/pairs.jsonl");
  const expected = fs.readFileSync(file,"utf8").trim().split(/\r?\n/).map(JSON.parse)
    .filter(r => r.seed===seeds.train[0] && r.n===4);
  assert.ok(expected.length>0);
  assert.deepEqual(JSON.parse(JSON.stringify(await collectGame(seeds.train[0],4,0))),expected);
});

test("Common match summaries reproduce the previous L4 paired wins and seed intervals", () => {
  const prior = require("./p5-adjacent-development.json");
  const report = require("./p5-own-development.json");
  const archive = new Map(prior.groups.map(g => [g.seed,g.games.filter(r => r.high===4)
    .map(r => ({n:r.players,seat:r.seat,winner:r.winner}))]));
  const groups = report.groups.filter(g => archive.has(g.seed)).map(g => ({
    seed:g.seed,games:g.games.map(row => ({...row,predictions:[0.5]}))}));
  const rows = summarizeOwnMatches(groups,archive);
  for (const [i,row] of rows.entries()) {
    for (const field of ["wins","games","ci95","pairedGain","gainCI95"]) {
      assert.deepEqual(row[field],report.shared[i][field]);
    }
  }
});
