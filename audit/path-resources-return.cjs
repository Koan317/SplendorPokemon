// Read-only batch 20 review. Replay stored moves without expanding any search.
const fs = require("node:fs"), path = require("node:path"), assert = require("node:assert/strict");
const {execFileSync} = require("node:child_process");
const {gunzipSync} = require("node:zlib");
const sim = require("../game.simulation.cjs");
const {root,hash} = require("../training/l4-oracle/protocol.cjs");
const {plan} = require("../training/path-resources/run.cjs");
const {summarize,summary} = require("../training/path-resources/report.cjs");
const {replay} = require("../training/path-resources/resources.cjs");
const {alternative} = require("../training/path-resources/switch.cjs");
const {advance,stateKey,points} = require("../training/development-path/search.cjs");
const {trace} = require("../training/path-study/search.cjs");
const {reverse} = require("../training/path-study/targets.cjs");
const {choose} = require("../training/path-study/worker.cjs");
const {baseline} = require("../training/l6-pilot.cjs");
const {estimate} = require("../training/l6-diagnostic/statistics.cjs");

function readBatch() {
  const file = path.join(root,"offline-results","path-resources-v1","RETURN.tar.gz");
  assert.equal(hash(fs.readFileSync(file)),"538c3bdf08c7aecf446ea0078036524e12160c916bb241d53ae4d86e6ea7f11e");
  const read = name=>execFileSync("tar",["-xOzf",file,"./"+name],{maxBuffer:24*2**20});
  const {config,sources,node,models,signature} = JSON.parse(read("MANIFEST.json"));
  const result = JSON.parse(read("RESULTS.json")), raw = read("POSITIONS.jsonl.gz");
  assert.equal(hash(JSON.stringify({config,sources,node,models})),signature);
  for (const [name,digest] of Object.entries(sources)) {
    assert.equal(hash(fs.readFileSync(path.join(root,name))),digest,name);
  }
  const {tasks,identity} = plan(false);
  assert.deepEqual(config,identity.config);
  assert.deepEqual([result.signature,result.status,result.profile,result.planned,result.completed,result.positionsSha256],
    [signature,"complete","formal",113,113,hash(raw)]);
  const rows = gunzipSync(raw).toString().trimEnd().split("\n").map(JSON.parse);
  assert.equal(rows.length,tasks.length);
  for (const [i,t] of tasks.entries()) for (const [k,v] of Object.entries(t.job)) assert.equal(rows[i][k],v);
  for (const split of ["resources","example","middle","live"]) {
    assert.deepEqual(summarize(split,rows.filter(r=>r.split===split)),result.stats[split]);
  }
  assert.equal(summary("complete","",rows,113,result.stats,false).trimEnd(),read("SUMMARY.md").toString().trimEnd());
  return {tasks,rows};
}

async function checkTails(b,record,total) {
  for (const key of ["beam","rule"]) {
    const tail = record[key], starts = new Set();
    let g = b, repeated = false;
    for (const id of tail.moves) {
      assert.ok(points(g,0)<18 && g.turn<=36 && !g.victoryResolved);
      if (key==="rule") {
        assert.equal(await choose(sim.prepareDecision(g,2).input,null),id);
        if (!g.perTurn.primaryAction && !g.perTurn.evolved && !g.perTurn.returning) {
          // Ignore round number only to detect recurrence, never for route legality.
          const position = stateKey({...g,turn:0});
          if (starts.has(position)) repeated = true;
          starts.add(position);
        }
      }
      g = advance(g,id);
    }
    const reached = points(g,0)>=18;
    assert.equal(tail.turns,reached ? g.turn : null);
    assert.equal(tail.stop,reached ? "reached" : "horizon");
    if (!reached) {
      assert.equal(g.turn,37);
      total.repeatedAtCutoff+=Number(repeated);
    }
    total.tails++;
    total.tailSteps+=tail.moves.length;
  }
}

async function verify(rows,tasks) {
  const total = {prefixes:0,reordered:0,tails:0,tailSteps:0,repeatedAtCutoff:0,middle:0,live:0,
    changedTarget:0,changedMoves:0,liveSteps:0};
  for (const r of rows) {
    const b = sim.createSimulation(2,r.seed), task = tasks[r.index], old = task.prior;
    if (r.split==="resources") {
      assert.deepEqual(r.prefixes[r.anchor].moves,task.original);
      if (task.free) assert.deepEqual(r.prefixes[r.comparisons.archive[0]].moves,task.free);
      for (const p of r.prefixes) {
        const before = replay(b,p.moves.slice(0,-1)), paid = advance(before,p.moves.at(-1));
        assert.equal(paid.turn,r.turn);
        assert.deepEqual(Array.from(paid.players[0].hand,c=>c.id),[r.target]);
        assert.deepEqual(Array.from(paid.players[0].tokens),p.left);
        assert.deepEqual(Array.from(before.players[0].tokens),p.left.map((x,i)=>x+p.spent[i]));
        assert.equal(hash(stateKey(paid)),p.state);
        assert.equal(hash(JSON.stringify(paid.market)),p.market);
        assert.equal(r.prefixes[r.states[p.index].prefix].state,p.state);
        if (p.reordered) {
          assert.deepEqual(p.reordered.slice().sort(),p.moves.slice().sort());
          assert.notDeepEqual(p.reordered,p.moves);
          assert.equal(stateKey(replay(b,p.reordered)),stateKey(paid));
          total.reordered++;
        }
        total.prefixes++;
      }
      for (const state of r.states) await checkTails(replay(b,r.prefixes[state.prefix].moves),state,total);
    } else if (r.split==="example") {
      for (const [i,p] of r.paths.entries()) {
        assert.deepEqual(p.moves,task.lines[i]);
        const g = replay(b,p.moves);
        assert.deepEqual([g.turn,Array.from(g.players[0].tokens),Array.from(g.players[0].hand,c=>c.id)],[6,p.left,p.hand]);
        await checkTails(g,p,total);
      }
    } else if (r.split==="middle") {
      if (r.skip) { assert.ok(old.missing); continue; }
      assert.deepEqual(r.moves,old.guided.moves.slice(0,r.moves.length));
      const pivot = replay(b,[...old.prefix,...r.moves]);
      assert.deepEqual(reverse(pivot,0),r.updated);
      for (const line of [r.keep,r.replace]) {
        const {stop,nodes,ms,hits,...evidence} = line;
        assert.deepEqual(trace(pivot,line.moves),evidence);
        total.middle++;
      }
    } else {
      assert.deepEqual(new Set(Object.keys(r.results)),new Set([old.cheap,old.useful]));
      for (const [target,d] of Object.entries(r.results)) {
        const g = sim.createSimulation(2,r.seed);
        let change = null;
        for (const [step,id] of d.moves.entries()) {
          if (g.currentPlayerIndex===r.seat) {
            const {input} = sim.prepareDecision(g,2);
            const option = !change && alternative(input,target);
            if (option) change = {...option,step};
            assert.equal(await choose(input,change?.next??target),id);
          } else assert.equal(baseline(g),id);
          sim.applyGameAction(g,id);
        }
        assert.ok(g.victoryResolved);
        assert.deepEqual(change,d.change);
        assert.equal(sim.rankPlayers(g)[0].index,d.winner);
        assert.equal(old.games[target].winner,d.original);
        assert.equal(d.diverged,JSON.stringify(d.moves)!==JSON.stringify(old.games[target].moves));
        total.live++;
        total.changedTarget+=Number(!!change);
        total.changedMoves+=Number(d.diverged);
        total.liveSteps+=d.moves.length;
      }
    }
  }
  return total;
}

function diagnose(rows) {
  const paired = rows.filter(r=>r.split==="resources" && r.comparisons.hold && r.comparisons.other).map(r=>{
    const [hold,other] = ["hold","other"].map(k=>r.prefixes[r.comparisons[k][0]]);
    assert.deepEqual(hold.left,other.left);
    const a = r.states[hold.index], b = r.states[other.index];
    return {seed:r.seed,beam:a.beam.turns-b.beam.turns,
      rule:a.rule.turns && b.rule.turns ? a.rule.turns-b.rule.turns : null};
  });
  return {otherVsHold:{beam:estimate(paired,r=>r.beam),rule:estimate(paired,r=>r.rule)}};
}
async function main() {
  const {rows,tasks} = readBatch();
  console.log(JSON.stringify({replay:await verify(rows,tasks),extra:diagnose(rows)},null,2));
}
if (require.main===module) main().catch(e=>{console.error(e);process.exitCode=1;});
module.exports = {readBatch,verify,diagnose};
