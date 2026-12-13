const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path");
const sim = require("../game.simulation.cjs");
const {stateFeatures} = require("../training/l6-search.cjs");
const {initial} = require("../training/l6-routes/learning.cjs");
const {features,names,resources,shortage,expandedInitial} = require("../training/l6-inputs/features.cjs");
const {rankedActions} = require("../training/l6-search.cjs");
const {searchRoot,labelRoot} = require("../training/l6-inputs/search.cjs");
const old = require("../training/l6-value/branches.cjs");

test("same 17-prefix, no initial score change, no hidden-deck input",()=>{
  assert.equal(names.length,54);
  assert.equal(new Set(names).size,names.length);
  const a = initial(), b = expandedInitial(), board = sim.createSimulation(2,441);
  for (const seat of [0,1]) {
    const x = features(board,seat);
    const old = Array.from(stateFeatures(board,seat));
    assert.deepEqual(x.slice(0,17),old);
    assert.deepEqual(b.policy,a.policy);
    assert.equal(sim.valueProbability(a.value,old),sim.valueProbability(b.value,x));
    assert.deepEqual(features({...board,decks:null},seat),x);
  }
  assert.throws(()=>features(sim.createSimulation(3,442),0));
});

test("distance matches official payment for every card across discounts, colors and master supplies",()=>{
  const cards = Object.values(require("../cards.json")).flat();
  const bonus = ball_color=>({reward:{ball_color,number:1}});
  for (const hand of [[],[bonus(5)],[bonus(0),bonus(2),bonus(2),bonus(5)]]) {
    for (const tokens of [[0,0,0,0,0,0],[1,1,1,1,1,1],[3,0,0,1,1,2],[0,2,1,0,3,0],[0,0,0,0,0,5]]) {
      const player = {hand,tokens};
      for (const card of cards) {
        const {distance,demand} = shortage(card,resources(player));
        assert.equal(distance===0,sim.canAfford(player,card));
        for (let i=0;i<6;i++) {
          const more = {hand,tokens:tokens.slice()};
          more.tokens[i]++;
          assert.equal(sim.canAfford(more,card),distance===0 || distance===1 && (i===5 || demand[i]>0));
        }
      }
    }
  }
  const card = {cost:[{ball_color:0,number:1},{ball_color:0,number:2},{ball_color:5,number:1}]};
  assert.deepEqual(shortage(card,[1,0,0,0,0,2]),{distance:1,demand:[1,0,0,0,0]});
  assert.deepEqual(shortage(card,[3,0,0,0,0,0]),{distance:1,demand:[0,0,0,0,0]});
});

test("root perspective, market and personal reserves stay distinct even during opponent turn",()=>{
  const board = sim.createSimulation(2,412);
  const card = {cost:[{ball_color:0,number:1}],point:3};
  board.market.slotsByLevel = {1:[card,null]};
  board.players[1].reserved = [card];
  board.players[1].tokens[0]++;
  const read = seat=>Object.fromEntries(features(board,seat).map((v,i)=>[names[i],v]));
  const own = read(1), other = read(0);
  assert.equal(own["self.held.poke"],.2);
  assert.equal(own["self.reserved.ready"],1/3);
  assert.equal(own["self.market.ready"],1/14);
  assert.equal(other["self.reserved.ready"],0);
  assert.equal(other["self.market.oneAwayBest"],.6);
  assert.equal(other["self.demand.poke"],1/50);
  for (const k of names.filter(n=>n.startsWith("self."))) {
    assert.equal(own[k],other[k.replace("self.","other.")]);
  }
});

test("historical feature differences reproduce on training records only",{
  skip:!fs.existsSync(path.resolve(__dirname,"../offline-results/l6-value-formal-v1/RETURN.tar.gz"))
},()=>{
  const {audit} = require("./l6-inputs-return.cjs");
  const stats = audit();
  assert.deepEqual([stats.held,stats.resolved,stats.remaining,stats.remainingRoots],[138,181,3,2]);
});

test("zero added weights preserve search, terminal payoffs and labels even after an actor change",async()=>{
  const b = sim.createSimulation(2,12345);
  for (const step of [0,86,112]) {
    while (b.history.length<step) sim.applyGameAction(b,rankedActions(b)[0]);
    const ref = old.searchRoot(b,initial()), root = searchRoot(b,expandedInitial());
    assert.equal(root.id,ref.id);
    for (const [i,line] of root.lines.entries()) {
      assert.equal(line.value,ref.lines[i].value);
      assert.deepEqual(line.branch,ref.lines[i].branch);
    }
    if (!step) continue;
    const sample = await labelRoot(root,board=>rankedActions(board)[0]);
    if (step===86) {
      assert.deepEqual(sample.branches.map(z=>z.target),[0,1,1,1]);
      assert.ok(sample.branches.some(z=>z.actor!==sample.seat));
      for (const [i,z] of sample.branches.entries()) {
        assert.deepEqual(z.x,features(root.lines[i].branch,sample.seat));
      }
    } else assert.ok(sample.branches.every(z=>z.x===null && z.prediction===z.target));
  }
});
