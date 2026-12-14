const test = require("node:test");
const assert = require("node:assert/strict");
const sim = require("./simulation.cjs");
const cards = require("../assets/data/cards.json");
const {createL4Scorer,l4RemainingCards,l4VisibleGain,l4EndOfTurn} = require("../src/ai/l4.js");
const models = {
  base:require("../models/l4-base.json"), pair:require("../models/l4-pair.json"),
  capacity:require("../models/l4-capacity.json"), threat:require("../models/l4-threat.json")
};
const l4 = createL4Scorer(sim,models,cards);

test("published L3, paired L4 and four-seat network remain distinct and hidden-order invariant",async()=>{
  const paired = sim.createOwnPairScorer(models.pair,models.base);
  const four = sim.createCapacityScorer(models.capacity.network,models.base,models.pair,Infinity);
  const published = sim.createGameScorer(sim.publishedModelPaths,file=>require("../"+file));
  for (const n of [2,3,4]) {
    const b = sim.createSimulation(n,817258);
    const before = JSON.stringify(b), {input} = sim.prepareDecision(b,3);
    const own = l4(input,{interference:false}), scores = l4(input);
    assert.equal(JSON.stringify(await published(input)),JSON.stringify(scores));
    assert.deepEqual(own,(n===4?four:paired)(input));
    assert.deepEqual(Array.from(scores,r=>r.id),Array.from(input.actions,a=>a.id));
    assert.ok(scores.every(s=>Number.isFinite(s.value)));
    const best = (await sim.decideGameAction(input,l4)).action;
    assert.equal(own.find(s=>s.id===best.id).value,Math.max(...own.map(s=>s.value)));
    assert.equal(JSON.stringify(b),before);
    for (const deck of Object.values(b.decks)) deck.reverse();
    assert.deepEqual(l4(sim.prepareDecision(b,3).input),scores);
    assert.throws(()=>l4(sim.prepareDecision(b,2).input),/L4/);
  }
  assert.throws(()=>createL4Scorer(sim,{...models,threat:{...models.threat,weights:[]}},cards));
});

test("runtime L4 matches the frozen policy through complete games at every table size", async()=>{
  for (const n of [2,3,4]) {
    const board = sim.createSimulation(n,817258);
    const levels = Array(n).fill(2);
    levels[n-1] = 3;
    let checks = 0;
    const result = await sim.runSimulation(board,{levels,maxActions:600,onDecision(input,decision) {
      assert.equal(decision.reason,"scored");
      if (input.difficulty!==3) return;
      const expected = l4(input).reduce((a,b)=>a.value>=b.value?a:b);
      assert.equal(decision.action.id,expected.id);
      checks++;
    }});
    assert.equal(result.reason,"terminal");
    assert.ok(checks>0);
  }
});

test("invalid L4 assets fall back legally, then retry and cache the shared policy",async()=>{
  const {input} = sim.prepareDecision(sim.createSimulation(4,817258),3);
  let attempts = 0;
  const published = sim.createGameScorer(sim.publishedModelPaths,file=>{
    if (file===sim.publishedModelPaths[3].threat && ++attempts===1) return {...models.threat,weights:[]};
    return require("../"+file);
  });
  const fallback = await sim.decideGameAction(input,published);
  assert.equal(fallback.reason,"policy-error");
  assert.equal(fallback.action.id,input.actions[0].id);
  const scores = await Promise.all([published(input),published(input)]);
  assert.equal(attempts,2);
  for (const s of scores) assert.equal(JSON.stringify(s),JSON.stringify(l4(input)));
});

test("unknown pool excludes stacked, reserved, visible and previously revealed cards even on partial history",()=>{
  const card = id=>({id});
  const o = {players:[{hand:[{id:1,stackedCards:[card(2)]}],reserved:[card(3)]}],
    market:{1:[card(4),null]},history:[{revealedCardId:5,baseId:6,cardId:7}],historyComplete:false};
  const pool = l4RemainingCards({1:[1,2,3,4,5,6,7,8].map(card),2:[card(9)]},o);
  assert.deepEqual(pool,{1:[card(8)],2:[card(9)]});
  assert.deepEqual(l4RemainingCards(pool,{...o,history:[{revealedCardId:8}]})[1],[]);
});

test("market tie averages every possible refill for the same target, never sacrifices a unique best",()=>{
  const board = sim.createSimulation(2,83820);
  const card = board.market.slotsByLevel[1][1];
  card.cost = [{ball_color:0,number:1}];
  card.point = 2;
  board.players[1].tokens[0] = 1;
  const input = sim.prepareDecision(board,3).input;
  const before = JSON.stringify(input);
  let unique = false;
  const values = [], api = {...sim,
    createOwnPairScorer:()=>i=>i.actions.map((a,j)=>({id:a.id,value:(j===0 || (!unique && j===1)) ? .5 : .4})),
    threatFeatures(b,seat,ranked) {
      const a = b.history?.[0];
      if (a) {
        const card = b.market.slotsByLevel[a.level][a.slot];
        values.push([seat,a.slot,card.id]);
        return [a.slot===0?1:0];
      }
      return [0];
    },
    valueProbability:(weights,x)=>x[0]
  };
  const score = createL4Scorer(api,models,cards);
  let change;
  const scores = score(input,{trace:e=>change=e});
  assert.equal(change.baseId,input.actions[0].id);
  assert.equal(change.selectedId,input.actions[1].id);
  assert.deepEqual([change.baseGain,change.selectedGain],[2,0]);
  assert.deepEqual([change.baseEndGain,change.selectedEndGain],[2,0]);
  assert.equal(change.refillCases,2*board.decks.lv1.length);
  assert.equal(scores[1].value,2);
  assert.equal(values.length,2*board.decks.lv1.length);
  for (const slot of [0,1]) {
    assert.deepEqual(values.filter(([seat,s])=>seat===1 && slot===s).map(v=>v[2]).sort(),
      Array.from(board.decks.lv1,c=>c.id).sort());
  }
  board.players[1].reserved.push({...card,id:"equivalent"});
  const protectedInput = sim.prepareDecision(board,3).input;
  assert.deepEqual(score(protectedInput),score(protectedInput,{interference:false}));
  unique = true;
  values.length = 0;
  assert.deepEqual(score(input),score(input,{interference:false}));
  assert.equal(values.length,0);
  assert.equal(JSON.stringify(input),before);
});

test("reserving a card already taken by the actor's own evolution gives no extra denial",()=>{
  const b = sim.createSimulation(2,83820);
  const card = b.market.slotsByLevel[1][1];
  card.cost = [{ball_color:0,number:1}];
  card.point = 2;
  b.players[1].tokens[0] = 1;
  b.players[0].hand = [{id:"base",name:"base",point:0,
    evolution:{name:card.name,cost:{ball_color:0,number:0}}}];
  const input = sim.prepareDecision(b,3).input;
  const api = {...sim,createOwnPairScorer:()=>i=>i.actions.map(a=>({id:a.id,value:
    i.observation.perTurn.primaryAction ? Number(a.type==="evolve") :
      Number(a.type==="reserve" && a.level===1 && a.slot<2)})),
    threatFeatures:board=>[Number(board.history?.[0]?.slot===0)],
    valueProbability:(weights,x)=>x[0]};
  const score = createL4Scorer(api,models,cards);
  let e;
  const before = JSON.stringify(b);
  assert.deepEqual(score(input,{trace:event=>e=event}),score(input,{interference:false}));
  assert.deepEqual([e.baseGain,e.selectedGain,e.baseEndGain,e.selectedEndGain],[2,0,0,0]);
  assert.match(e.baseContinuation[0],/^evolve:market:/);
  assert.match(e.selectedContinuation[0],/^evolve:reserved:/);
  assert.equal(e.selectedId,e.baseId);
  assert.equal(JSON.stringify(b),before);
});

test("turn projection handles excess returns and stops on handoff or terminal",()=>{
  const b = sim.createSimulation(2,83823);
  b.players[0].tokens = [3,2,2,2,2,0];
  b.perTurn = {primaryAction:"take3",evolved:true};
  const board = sim.publicCounterfactualBoard(sim.prepareDecision(b,3).input);
  const copy = sim.simulateGameAction(board,"end");
  const tied = input=>input.actions.map(a=>({id:a.id,value:0}));
  const path = l4EndOfTurn(sim,copy,0,tied);
  assert.deepEqual(path,["return:1,0,0,0,0,0","end"]);
  assert.equal(copy.currentPlayerIndex,1);
  assert.deepEqual(l4EndOfTurn(sim,copy,0,tied),[]);
  copy.endTriggered = true;
  copy.endTriggerTurn = copy.turn;
  copy.perTurn = {primaryAction:"buy",evolved:true};
  assert.deepEqual(l4EndOfTurn(sim,copy,1,tied),["end"]);
  assert.ok(copy.victoryResolved);
  assert.deepEqual(l4EndOfTurn(sim,copy,1,tied),[]);
});

test("identical refill probabilities remain tied across different pool sizes",()=>{
  const b = sim.createSimulation(2,83822);
  const base = b.market.slotsByLevel[2][0];
  base.cost = [{ball_color:0,number:1}];
  base.point = 2;
  b.players[1].tokens[0] = 1;
  b.history = [...b.decks.lv1.slice(10),...b.decks.lv2.slice(20)].map(c=>({revealedCardId:c.id}));
  const {input} = sim.prepareDecision(b,3);
  const api = {...sim,createOwnPairScorer:()=>i=>i.actions.map(a=>({id:a.id,
    value:Number(a.type==="reserve" && a.slot===0 && a.level<=2)})),
    valueProbability:()=>0.3732500623158963};
  const score = createL4Scorer(api,models,cards);
  let event;
  assert.deepEqual(score(input,{trace:e=>event=e}),score(input,{interference:false}));
  assert.equal(event.refillCases,30);
  assert.equal(event.baseAfter,event.after);
  assert.equal(event.selectedId,event.baseId);
});

test("visible opportunity uses net evolution points and respects the last round",()=>{
  const board = sim.createSimulation(3,83824);
  const player = board.players[0];
  player.hand = [{id:"base",name:"base",point:2,evolution:{name:"next",cost:{ball_color:0,number:0}}}];
  player.reserved = [{id:"evolved",name:"next",point:5,cost:[{ball_color:1,number:2}]}];
  board.currentPlayerIndex = 1;
  assert.equal(l4VisibleGain(sim,board,0),3);
  board.endTriggered = true;
  assert.equal(l4VisibleGain(sim,board,0),0);
});

const model = require("../models/l4-base.json");
const score = sim.createOwnValueScorer(model);

test("L4 own scorer uses only the acting seat's public view and scores each legal action", () => {
  for (const n of [2,3,4]) {
    const game = sim.createSimulation(n,1386143);
    const before = JSON.stringify(game);
    const {input} = sim.prepareDecision(game,3);
    const scores = score(input);
    assert.deepEqual(Array.from(scores,r => r.id),Array.from(input.actions,a => a.id));
    assert.ok(scores.every(r => Number.isFinite(r.value) && r.value>=0 && r.value<=1));
    assert.equal(JSON.stringify(game),before);
    for (const deck of Object.values(game.decks)) deck.reverse();
    assert.deepEqual(score(sim.prepareDecision(game,3).input),scores);
    assert.throws(() => score(sim.prepareDecision(game,2).input),/L4/);
  }
});

test("Terminal projection uses the actual winner, including a tie decided by seat order", () => {
  const game = sim.createSimulation(2,1187613);
  game.currentPlayerIndex = 1;
  game.endTriggered = true;
  game.endTriggerTurn = game.turn;
  game.perTurn = {primaryAction:"take3",evolved:true};
  for (const point of [0,1]) {
    game.players[1].hand = [{id:"fixture",point,cost:[]}];
    game.players[0].hand = [{id:"tie",point:0,cost:[]}];
    const {input} = sim.prepareDecision(game,3);
    const winner = sim.rankPlayers(sim.simulateGameAction(game,"end"))[0].index;
    assert.equal(score(input).find(s => s.id==="end").value,Number(winner===1));
    assert.equal(winner,point);
  }
});

test("Single-weight tie follows legal order and a malformed player-specific model is rejected", async () => {
  const zero = Object.fromEntries([2,3,4].map(n => [n,Array(model.features.length).fill(0)]));
  const input = sim.prepareDecision(sim.createSimulation(4,3847165),3).input;
  const result = await sim.scoreDecision(input,sim.createOwnValueScorer({...model,weights:zero}));
  assert.equal(result.reason,"scored");
  assert.equal(result.action.id,input.actions[0].id);
  assert.throws(() => sim.createOwnValueScorer({...model,weights:{...zero,3:[NaN]}}),/Invalid/);
});
