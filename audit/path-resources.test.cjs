const test = require("node:test"), assert = require("node:assert/strict");
const {execFileSync} = require("node:child_process");
const fs = require("node:fs"), os = require("node:os"), path = require("node:path");
const {gunzipSync} = require("node:zlib");
const sim = require("../game.simulation.cjs");
const {root,hash} = require("../training/l4-oracle/protocol.cjs");
const {stateKey} = require("../training/development-path/search.cjs");
const {trace} = require("../training/path-study/search.cjs");
const {replay,pairs,enumerate,continuation,reorder} = require("../training/path-resources/resources.cjs");
const {alternative,live,middle} = require("../training/path-resources/switch.cjs");
const {plan} = require("../training/path-resources/run.cjs");
const {summarize,summary} = require("../training/path-resources/report.cjs");

test("first purchase always uses the same entity and turn, including reserved payments",()=>{
  const b = sim.createSimulation(2,317);
  const [c,a] = b.market.slotsByLevel[1];
  const {options,merged} = enumerate(b,a.id,3,c.id);
  assert.ok(merged>0 && options.length>0);
  assert.deepEqual(new Set(options.map(x=>x.kind)),new Set(["take","hold","other"]));
  assert.ok(options.some(x=>x.spent[5]===1));
  assert.equal(enumerate(b,c.id,3,a.id).options.length,0);
  for (const x of options) {
    const paid = replay(b,x.moves), before = replay(b,x.moves.slice(0,-1));
    assert.equal(paid.turn,3);
    assert.deepEqual(Array.from(paid.players[0].hand,t=>t.id),[a.id]);
    assert.equal(hash(stateKey(paid)),x.state);
    assert.deepEqual(Array.from(paid.players[0].tokens),x.left);
    assert.deepEqual(x.left.map((n,i)=>n+x.spent[i]),Array.from(before.players[0].tokens));
  }
  assert.equal(b.turn,1);
  assert.equal(b.players[0].hand.length,0);
});

test("a pure order change must reproduce the position and respect take-two supply",()=>{
  const b = sim.createSimulation(2,317);
  const buy = "buy:market:1:1:"+b.market.slotsByLevel[1][1].id;
  const valid = {moves:["take3:0,1,2","end","take3:1,2,3","end",buy]};
  const alt = reorder(b,valid);
  assert.ok(alt);
  assert.notDeepEqual(alt,valid.moves);
  assert.equal(stateKey(replay(b,alt)),stateKey(replay(b,valid.moves)));
  assert.equal(reorder(b,{moves:["take2:1","end","take3:0,1,2","end",buy]}),null);
});

test("pair controls use componentwise abundance, fixed count for color, and separate reservation arms",()=>{
  const row = (left,fit,kind="take")=>({left,fit,kind,total:left.reduce((x,y)=>x+y)});
  const a = row([2,0],3), b = row([0,2],6), c = row([1,0],2);
  const h = row([0,1],2,"hold"), o = row([0,0],0,"other");
  assert.deepEqual(pairs([a,b,c,h,o]),{amount:[a,c],colors:[b,a],hold:[h,b],other:[o,b]});
  assert.equal(pairs([b,c]).amount,null);
  assert.equal(pairs([a,c]).colors,null);
  assert.equal(pairs([a,c]).hold,null);
});

test("a purchase and same-turn evolution count as one turn, zero node budget stays unknown",async()=>{
  const b = sim.createSimulation(2,317);
  for (const d of Object.values(b.decks)) d.length = 0;
  for (const slots of Object.values(b.market.slotsByLevel)) slots.fill(null);
  b.tokenPool.fill(0);
  const card = (id,point)=>({id,name:id,point,cost:[],level:1,reward:{ball_color:0,number:1}});
  const base = {...card("base",16),evolution:{name:"next",cost:{ball_color:0,number:1}}};
  b.market.slotsByLevel[1][0] = base;
  b.market.slotsByLevel[1][1] = card("next",18);
  const prefix = [sim.enumerateActions(b).find(a=>a.cardId==="base").id];
  const budget = {width:2,nodes:5,endTurn:1,seconds:10};
  const result = await continuation(b,prefix,budget);
  assert.equal(result.beam.turns,1);
  assert.equal(result.rule.turns,1);
  const empty = await continuation(b,prefix,{...budget,nodes:0});
  assert.equal(empty.beam.stop,"nodes");
  assert.equal(empty.beam.turns,null);
});

test("switches use public evidence, retain affordable and reserved originals and stop at round six",()=>{
  const target = {level:1,id:"target",point:0,cost:[{ball_color:0,number:2}]};
  const other = {level:1,id:"other",point:1,cost:[{ball_color:1,number:1}]};
  const p = {isSelf:true,tokens:[0,0,0,0,0,0],hand:[],reserved:[]};
  const o = {turn:1,market:{1:[target,other]},players:[p],perTurn:{}};
  const pick = ()=>alternative({observation:o},"target");
  assert.equal(pick(),null);
  o.turn = 2;
  assert.equal(pick().reason,"closer");
  p.tokens[1] = 1;
  assert.equal(pick().reason,"ready");
  p.tokens[0] = 2;
  assert.equal(pick(),null);
  o.market[1][0] = null;
  assert.equal(pick().reason,"removed");
  p.reserved = [target];
  assert.equal(pick(),null);
  p.reserved = [];
  o.turn = 7;
  assert.equal(pick(),null);
});

test("shared targets and unchanged paths do not inflate sample size; missing midgame is not a loss",()=>{
  const r = {seed:317,seat:0,cheap:"a",useful:"a",results:{a:{winner:0,original:0,change:null,diverged:false}}};
  const stats = summarize("live",[r,{...r,seat:1}]);
  assert.equal(stats.unique,2);
  assert.equal(stats.cheap.gain.seeds,1);
  assert.equal(stats.useful.gain.mean,0);
  const missing = middle({job:{seed:317},prior:{missing:true}});
  assert.equal(summarize("middle",[missing]).all.saved,null);
});

const archive = path.join(root,"offline-results","path-study-v1","RETURN.tar.gz");
test("four-task smoke resumes and replays matched prefixes, the historical case, midgame and public duels",
  {skip:!fs.existsSync(archive)},async t=>{
    const out = fs.mkdtempSync(path.join(os.tmpdir(),"resources-"));
    t.after(()=>fs.rmSync(out,{force:true,recursive:true}));
    const read = n=>fs.readFileSync(path.join(out,"handoff",n));
    const run = (...args)=>execFileSync(process.execPath,[require.resolve("../training/path-resources/run.cjs"),
      "--smoke","--workers","2","--out",out,...args]);
    run("--max-jobs","1");
    const checkpoint = fs.readFileSync(path.join(out,"checkpoints","0.json"));
    assert.equal(JSON.parse(read("RESULTS.json")).status,"paused");
    run();
    assert.deepEqual(fs.readFileSync(path.join(out,"checkpoints","0.json")),checkpoint);
    const result = JSON.parse(read("RESULTS.json"));
    assert.deepEqual([result.status,result.profile,result.completed],["complete","smoke",4]);
    assert.ok(fs.existsSync(path.join(out,"RETURN.tar.gz")));
    assert.equal(plan(false).tasks.length,113);
    const tasks = plan(true).tasks;
    const rows = gunzipSync(read("POSITIONS.jsonl.gz")).toString().trimEnd().split("\n").map(JSON.parse);
    assert.doesNotMatch(summary("complete","",rows,4,result.stats,false),/undefined|NaN/);
    const [opening,sample,mid,duels] = rows;
    const b = sim.createSimulation(2,opening.seed);
    assert.ok(opening.states.length);
    for (const p of opening.prefixes) {
      for (const method of ["beam","rule"]) {
        const tail = opening.states[p.index][method];
        const check = trace(b,[...p.moves,...tail.moves],opening.target);
        assert.equal(check.first.turn,opening.turn);
        assert.equal(check.turns,tail.turns);
      }
    }
    assert.deepEqual(sample.paths.map(p=>p.left.reduce((a,b)=>a+b)),[3,0]);
    assert.ok(!mid.skip);
    const pivot = replay(sim.createSimulation(2,mid.seed),[...tasks[2].prior.prefix,...mid.moves]);
    for (const arm of [mid.keep,mid.replace]) assert.equal(trace(pivot,arm.moves).turns,arm.turns);
    assert.deepEqual(await live(tasks[3]),duels);
    for (const d of Object.values(duels.results)) {
      const g = sim.createSimulation(2,duels.seed);
      for (const id of d.moves) sim.applyGameAction(g,id);
      assert.ok(g.victoryResolved);
      assert.equal(sim.rankPlayers(g)[0].index,d.winner);
    }
  });
