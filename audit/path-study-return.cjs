// Verify the recorded routes without running another search or drawing new deals.
const fs = require("node:fs"), path = require("node:path"), assert = require("node:assert/strict");
const {execFileSync} = require("node:child_process");
const {gunzipSync} = require("node:zlib");
const sim = require("../game.simulation.cjs");
const {root,hash} = require("../training/l4-oracle/protocol.cjs");
const {plan} = require("../training/path-study/run.cjs");
const {summarize,summary} = require("../training/path-study/report.cjs");
const {trace} = require("../training/path-study/search.cjs");
const {opening,reverse} = require("../training/path-study/targets.cjs");
const {choose} = require("../training/path-study/worker.cjs");
const {advance,points} = require("../training/development-path/search.cjs");
const {baseline} = require("../training/l6-pilot.cjs");
const {estimate} = require("../training/l6-diagnostic/statistics.cjs");
const archiveHash = "0a2fe77cd50943b57582e50c686b3f4e58ea4b5a66e2ac9fe2912b3cc463f478";

function readBatch() {
  const file = path.join(root,"offline-results","path-study-v1","RETURN.tar.gz");
  assert.equal(hash(fs.readFileSync(file)),archiveHash);
  const read = name=>execFileSync("tar",["-xOzf",file,"./"+name],{maxBuffer:24*2**20});
  const {config,sources,node,models,signature} = JSON.parse(read("MANIFEST.json"));
  const result = JSON.parse(read("RESULTS.json")), raw = read("POSITIONS.jsonl.gz");
  assert.equal(hash(JSON.stringify({config,sources,node,models})),signature);
  for (const [name,digest] of Object.entries(sources)) {
    assert.equal(hash(fs.readFileSync(path.join(root,name))),digest,name);
  }
  assert.deepEqual([result.signature,result.status,result.profile,result.planned,result.completed,result.positionsSha256],
    [signature,"complete","formal",128,128,hash(raw)]);
  assert.deepEqual(config,plan(false).identity.config);
  const rows = gunzipSync(raw).toString().trimEnd().split("\n").map(JSON.parse);
  assert.equal(rows.length,config.jobs.length);
  for (const [index,job] of config.jobs.entries()) {
    for (const [key,x] of Object.entries(job)) assert.equal(rows[index][key],x);
  }
  for (const split of ["opening","middle","duels"]) {
    assert.deepEqual(summarize(split,rows.filter(r=>r.split===split)),result.stats[split]);
  }
  assert.equal(summary("complete","",rows,128,result.stats,false).trimEnd(),read("SUMMARY.md").toString().trimEnd());
  return rows;
}

async function replay(rows) {
  const total = {searches:0,nodes:0,soloSteps:0,duels:0,duelSteps:0,planned:0,ordinary:0,guided:0};
  function route(b,line,target=null) {
    const {stop,nodes,ms,...evidence} = line;
    assert.deepEqual(trace(b,evidence.moves,target),evidence);
    assert.equal(stop,"reached");
    total.searches++;
    total.nodes+=nodes;
    total.soloSteps+=line.moves.length;
  }
  for (const r of rows) {
    let b = sim.createSimulation(2,r.seed);
    const goals = opening(b.market.slotsByLevel);
    if (r.split==="opening") {
      // Initial market arrays are created in the simulation's VM realm.
      assert.deepEqual(structuredClone(goals),r.goals);
      assert.equal(r.target,r.slot===null?null:goals.targets[r.slot].id);
      route(b,r.route,r.target);
    } else if (r.split==="middle") {
      assert.deepEqual(trace(b,r.reference.moves),r.reference);
      total.soloSteps+=r.reference.moves.length;
      let mid = null;
      for (const [i,id] of r.reference.moves.entries()) {
        const p = b.perTurn, score = points(b,0);
        if (!mid && score>=6 && score<12 && !p.primaryAction && !p.evolved && !p.returning) {
          mid = b;
          assert.deepEqual(r.prefix,r.reference.moves.slice(0,i));
        }
        assert.equal(await choose(sim.prepareDecision(b,2).input,null),id);
        b = advance(b,id);
      }
      assert.equal(!mid,r.missing);
      if (!mid) continue;
      assert.deepEqual([mid.turn,points(mid,0),reverse(mid,0)],[r.turn,r.trophies,r.plan]);
      route(mid,r.base);
      route(mid,r.guided);
      const realized = l=>r.plan.items.filter(t=>l.acquisitions.some(a=>a.id===t.id && a.base===t.base)).map(t=>t.id);
      assert.deepEqual(realized(r.guided),r.realized);
      total.planned+=r.plan.items.length;
      total.ordinary+=realized(r.base).length;
      total.guided+=r.realized.length;
    } else {
      assert.deepEqual([r.cheap,r.useful],[goals.cheap,goals.useful]);
      assert.deepEqual(new Set(Object.keys(r.games)),new Set(["free",r.cheap,r.useful]));
      for (const [key,game] of Object.entries(r.games)) {
        b = sim.createSimulation(2,r.seed);
        const target = key==="free"?null:key;
        let first = null, stolen = null, reached = null;
        for (const id of game.moves) {
          const mine = b.currentPlayerIndex===r.seat;
          assert.equal(mine ? await choose(sim.prepareDecision(b,2).input,target) : baseline(b),id);
          const e = sim.applyGameAction(b,id);
          if (!mine && target && !first && !stolen && e.turn<=6 && e.cardId===target) stolen = {turn:e.turn,type:e.type};
          if (mine && !first && e.type==="buy") first = {id:e.cardId,turn:e.turn};
          if (!reached && points(b,r.seat)>=18) reached = e.turn;
        }
        assert.ok(b.victoryResolved);
        assert.deepEqual({target,first,stolen,reached,winner:sim.rankPlayers(b)[0].index,moves:game.moves},game);
        total.duels++;
        total.duelSteps+=game.moves.length;
      }
    }
  }
  return total;
}

function diagnose(rows) {
  // Pool existing legal witnesses with identical first-card IDs. This is a
  // retrospective sensitivity check, not an additional search or validation.
  const paired = rows.filter(r=>r.split==="middle").map(({seed,reference})=>{
    const starts = rows.filter(r=>r.split==="opening" && r.seed===seed);
    const free = starts.find(x=>x.target===null).route;
    const forced = starts.filter(x=>x.target!==null);
    const same = forced.find(x=>x.target===free.first.id)?.route;
    const times = forced.map(({route,target})=>Math.min(route.turns,...[free,reference]
      .filter(x=>x.turns!==null && x.first.id===target).map(x=>x.turns)));
    return {seed,level:free.first.level,sameDelta:same ? same.turns-free.turns : null,
      improved:forced.filter((x,i)=>x.route.turns>times[i]).length,spread:Math.max(...times)-Math.min(...times)};
  });
  return {secondLevel:paired.filter(p=>p.level===2).length,matched:paired.filter(p=>p.sameDelta!==null),
    improved:paired.reduce((s,p)=>s+p.improved,0),pooledSpread:estimate(paired,p=>p.spread)};
}
async function main() {
  const rows = readBatch();
  console.log(JSON.stringify({replay:await replay(rows),diagnostics:diagnose(rows)},null,2));
}
if (require.main===module) main().catch(e=>{console.error(e);process.exitCode=1;});
module.exports = {readBatch,replay,diagnose};
