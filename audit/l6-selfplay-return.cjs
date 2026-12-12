// Read-only audit of batch 26. Only follow recorded actions, never search or play new games.
const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path");
const {execFileSync} = require("node:child_process");
const {gunzipSync} = require("node:zlib");
const {hash,root} = require("../training/l4-oracle/protocol.cjs");
const {settings} = require("../training/l6-selfplay/run.cjs");
const {verify} = require("../training/l6-selfplay/archive.cjs");
const {replay} = require("../training/l6-selfplay/worker.cjs");
const {randomSource} = require("../training/random-legal.cjs");
const {distribution} = require("../training/l6-routes/learning.cjs");
const {winner} = require("../training/l6-routes/replan.cjs");
const sim = require("../game.simulation.cjs");

function readBatch() {
  const {opt:{out},cfg} = settings([]), file = path.join(out,"RETURN.tar.gz");
  assert.equal(hash(fs.readFileSync(file)),"e599d654737de8aeb4738edeee023527049f5b42e8b5a1abfc88e3cd101577bd");
  assert.equal(verify(out),"complete");
  const read = name=>execFileSync("tar",["-xOzf",file,"./"+name],{maxBuffer:32*2**20});
  const m = JSON.parse(read("MANIFEST.json")), result = JSON.parse(read("RESULTS.json"));
  const models = JSON.parse(read("MODELS.json"));
  for (const [k,v] of Object.entries(cfg)) assert.equal(m.config[k],v);
  for (const [name,digest] of Object.entries(m.sources)) {
    let bytes = fs.readFileSync(path.join(root,name));
    // The shared driver gained batch 27 options. Check the original bytes
    // against the pinned batch 26 revision when those modules have changed.
    if (name.startsWith("training/l6-selfplay/") && hash(bytes)!==digest) {
      bytes = execFileSync("git",["show","e751080bee9f96d11d629a6a84286be3384a7c32:"+name],{cwd:root});
    }
    assert.equal(hash(bytes),digest,name);
  }
  for (const {file,sha256} of Object.values(m.models)) assert.equal(m.sources[file],sha256);
  const rows = gunzipSync(read("POSITIONS.jsonl.gz")).toString().trimEnd().split("\n").map(JSON.parse);
  const logs = read("RUN.jsonl").toString().trimEnd().split("\n").map(JSON.parse);
  const saved = logs.filter(e=>e.event==="saved").map(e=>e.index).sort((a,b)=>a-b);
  assert.deepEqual(saved,rows.map(r=>r.index));
  assert.equal(logs.length,saved.length+Object.keys(result.finished).length+2);
  assert.equal(logs.at(-1).done,rows.length);
  assert.equal(result.holdout,null);
  assert.deepEqual(models.promoted,[models.snapshots[0].hash]);
  const dir = path.join(out,"checkpoints");
  if (fs.existsSync(dir)) {
    assert.equal(fs.readdirSync(dir).length,rows.length);
    for (const row of rows) {
      const cp = JSON.parse(fs.readFileSync(path.join(dir,row.index+".json")));
      assert.equal(cp.digest,hash(m.signature+JSON.stringify(row)));
      assert.deepEqual(cp.row,row);
    }
  }
  return {rows,models};
}

function auditTraining(row,model,stats) {
  const board = sim.createSimulation(2,row.seed), next = randomSource(row.rng);
  stats.games++;
  stats.wins+=Number(row.winner===row.seat);
  let i = 0;
  for (const [step,id] of row.moves.entries()) {
    if (board.currentPlayerIndex===row.seat || row.opponent==="mirror") {
      const legal = Array.from(sim.enumerateActions(board),a=>a.id);
      if (legal.length>1) {
        const trace = row.traces[i++], choices = distribution(board,model);
        assert.deepEqual([trace.step,trace.seat],[step,board.currentPlayerIndex]);
        assert.deepEqual(trace.legal.map(j=>row.dictionary[j]),legal);
        assert.deepEqual(choices.map(c=>c.id),legal);
        let u = next();
        const sampled = choices.find(c=>(u-=c.p)<0) ?? choices.at(-1);
        assert.equal(id,sampled.id);
        assert.equal(trace.p,sampled.p);
        const first = choices.reduce((a,b)=>b.logit>a.logit?b:a);
        stats.choices++;
        stats.top+=Number(id===first.id);
        stats.uniform+=1/choices.length;
        stats.topMass+=first.p;
      }
    }
    sim.applyGameAction(board,id);
  }
  assert.equal(i,row.traces.length);
  assert.equal(winner(board),row.winner);
}

function audit() {
  const {rows,models} = readBatch();
  const weights = new Map(models.snapshots.map(s=>[s.hash,s.model]));
  const training = {}, dev = {pairs:0,lines:0,distinct:0,changedSearch:0};
  let moves = 0;
  for (const row of rows) {
    if (row.kind==="train") {
      const group = row.opponent==="mirror"?"mirror":row.opponent==="history"?"history":"fixed";
      const stats = training[group] ??= {games:0,wins:0,choices:0,top:0,uniform:0,topMass:0};
      auditTraining(row,weights.get(row.parent),stats);
      moves+=row.moves.length;
    } else {
      assert.equal(row.kind,"dev");
      const {initial,parent,frozen,initialSearch,searched} = row.results;
      assert.deepEqual(initial,parent);
      assert.deepEqual(initialSearch.moves,frozen.moves);
      dev.pairs++;
      dev.changedSearch+=Number(JSON.stringify(searched.moves)!==JSON.stringify(initialSearch.moves));
      const seen = new Map();
      for (const line of Object.values(row.results)) {
        dev.lines++;
        const key = JSON.stringify(line.moves);
        if (seen.has(key)) assert.equal(line.winner,seen.get(key));
        else {
          replay(row,line);
          seen.set(key,line.winner);
          moves+=line.moves.length;
          dev.distinct++;
        }
      }
    }
    if ((row.index+1)%512===0) console.log(row.index+1,"/",rows.length);
  }
  console.log({training,dev,moves});
}
if (require.main===module) audit();
module.exports = {readBatch};
