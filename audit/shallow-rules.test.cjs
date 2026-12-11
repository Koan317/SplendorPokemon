const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const os = require("node:os");
const {execFileSync} = require("node:child_process");
const {gunzipSync} = require("node:zlib");
const sim = require("../game.simulation.cjs");
const {vision,pickRule,scoreActions,gap,costVector} = require("../training/shallow-rules/policy.cjs");
const {plan} = require("../training/shallow-rules/run.cjs");

test("development uses four paired policies, three tables and every seat exactly once per shuffle",() => {
  const {tasks,identity} = plan(false);
  assert.equal(tasks.length,1152);
  assert.equal(new Set(tasks.map(t => t.job.seed)).size,32);
  assert.equal(new Set(tasks.map(({job:j}) => [j.seed,j.seat,j.n,j.category].join("/"))).size,1152);
  assert.ok(tasks.every(({job:j}) => j.seat>=0 && j.seat<j.n && j.opponent==="L3" && j.split==="development"));
  for (const model of Object.values(identity.models)) assert.match(model.sha256,/^[a-f0-9]{64}$/);
});

test("R1 aliases production L1; rule observations and decisions are insensitive to the hidden deck",async () => {
  const board = sim.createSimulation(2,317);
  for (const rule of Object.keys(vision)) {
    const level = vision[rule],{input} = sim.prepareDecision(board,level);
    const pick = await pickRule(rule,input);
    assert.ok(input.actions.some(a => a.id === pick.id));
    if (rule === "R1") assert.equal(pick.id,(await sim.decideGameAction(input)).action.id);
    const copy = structuredClone(board);
    for (const deck of Object.values(copy.decks)) deck.reverse();
    if (rule !== "R4") copy.players[1].tokens.fill(3);
    const changed = sim.prepareDecision(copy,level).input;
    assert.deepEqual(input,changed);assert.deepEqual(pick,await pickRule(rule,changed));
  }
});

test("R4 breaks only own ties for a publicly affordable market card",async () => {
  const board = sim.createSimulation(2,317);
  const self = board.players[0], rival = board.players[1];
  self.tokens=[2,2,0,0,0,0];rival.tokens=[0,2,0,0,0,0];
  const card = (id,color,point) => ({id,name:id,point,cost:[{ball_color:color,number:2}],
    reward:{ball_color:3,number:1}});
  board.market.slotsByLevel = {1:[card("a",0,1),card("b",1,1)]};
  const input = () => sim.prepareDecision(board,2).input;
  assert.equal((await pickRule("R3",sim.prepareDecision(board,1).input)).target,"a");
  assert.equal((await pickRule("R4",input())).target,"b");
  board.market.slotsByLevel[1][0].point = 2;
  assert.equal((await pickRule("R4",input())).target,"a");
  const scores = scoreActions("R4",input());
  assert.ok(scores.every(s => s.own.every(Number.isFinite)));
});

test("wild supply is counted only once across explicit purple and colored costs",() => {
  const cost = costVector([{ball_color:5,number:2},{ball_color:1,number:3}]);
  assert.equal(gap(cost,[0,1,0,0,0,2],[0,0,0,0,0,1]),1);
});

test("evolution uses net trophies and the base payment; forced returns stay legal",async () => {
  const board = sim.createSimulation(2,7);
  const player = board.players[0];
  const target = {id:"target",name:"B",point:3,reward:{ball_color:0,number:1},
    cost:[{ball_color:2,number:5}]};
  player.hand = [{id:"base",name:"A",point:1,reward:{ball_color:1,number:1},
    evolution:{name:"B",cost:{ball_color:1,number:2}}}];
  player.tokens = [0,0,0,0,0,1];
  board.market.slotsByLevel = {1:[target]};
  const decide = () => pickRule("R3",sim.prepareDecision(board,1).input);
  const evolve = await decide();
  assert.equal(evolve.reason,"evolve");assert.equal(evolve.own[1],2);assert.equal(evolve.own[3],-1);
  sim.applyGameAction(board,evolve.id);
  player.tokens = [3,3,3,2,0,0];board.perTurn.returning = true;
  const giveBack = await decide();assert.equal(giveBack.reason,"return");
  sim.applyGameAction(board,giveBack.id);assert.equal(player.tokens.reduce((a,b) => a+b),10);
});

test("two-game smoke resumes checkpoints; archived moves reproduce official winners",t => {
  const out = fs.mkdtempSync(path.join(os.tmpdir(),"shallow-rules-"));
  t.after(() => fs.rmSync(out,{force:true,recursive:true}));
  const run = (...args) => execFileSync(process.execPath,[require.resolve("../training/shallow-rules/run.cjs"),
    "--smoke","--workers","1","--out",out,...args]);
  const read = name => fs.readFileSync(path.join(out,"handoff",name));
  run("--max-jobs","1");assert.equal(JSON.parse(read("RESULTS.json")).status,"paused");
  const first = fs.readFileSync(path.join(out,"checkpoints","0.json"));
  run();assert.deepEqual(first,fs.readFileSync(path.join(out,"checkpoints","0.json")));
  const results = JSON.parse(read("RESULTS.json"));
  assert.equal(results.completed,2);assert.equal(results.status,"complete");
  for (const row of gunzipSync(read("POSITIONS.jsonl.gz")).toString().trim().split("\n").map(JSON.parse)) {
    const game = sim.createSimulation(row.n,row.seed);
    for (const id of row.moves) sim.applyGameAction(game,id);
    assert.ok(game.victoryResolved);assert.equal(sim.rankPlayers(game)[0].index,row.winner);
    assert.ok(row.choices.length && row.choices.every(c => c.us>=0 && c.own.every(Number.isFinite)));
  }
  assert.ok(fs.existsSync(path.join(out,"RETURN.tar.gz")));
});
