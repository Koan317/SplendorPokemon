const test = require("node:test");
const assert = require("node:assert/strict");
const {createHash} = require("node:crypto");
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
  const rows = await collectGame(seeds.train[0],4,0);
  // Digest of all eight matching rows in p5-own-paired/pairs.jsonl at 1901246.
  assert.equal(createHash("sha256").update(JSON.stringify(rows)).digest("hex"),
    "fd70a6e1b4dd4982674efb30212705b33d53c53aaec720b59f871dcae2edbb01");
});

test("Common match summaries reproduce the previous L4 paired wins and seed intervals", () => {
  const {ownWins,summary} = require("./regression-fixtures.json");
  // Only the high seat's win/loss is used. Each shuffle has 2 + 3 + 4 seats.
  function games(bits) {
    assert.match(bits,/^[01]{9}$/);
    let i = 0;
    return [2,3,4].flatMap(n=>Array.from({length:n},(_,seat)=>({
      n,seat,winner:bits[i++]==="1" ? seat : (seat+1)%n,predictions:[.5]
    })));
  }
  assert.equal(ownWins.length,128);
  const archive = new Map(ownWins.map(([before],seed)=>[seed,games(before)]));
  const groups = ownWins.map(([,after],seed)=>({seed,games:games(after)}));
  const rows = summarizeOwnMatches(groups,archive);
  for (const [i,row] of rows.entries()) {
    for (const field of ["wins","games","ci95","pairedGain","gainCI95"]) {
      assert.deepEqual(row[field],summary[i][field]);
    }
  }
});
