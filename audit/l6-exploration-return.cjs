// Batch 27: follow archived moves only. No new continuation, search or optimizer step.
const fs = require("node:fs"), path = require("node:path"), assert = require("node:assert/strict");
const {execFileSync} = require("node:child_process");
const {gunzipSync} = require("node:zlib");
const {root,hash} = require("../training/l4-oracle/protocol.cjs");
const {settings,reference} = require("../training/l6-exploration/run.cjs");
const {verify} = require("../training/l6-selfplay/archive.cjs");
const {replay} = require("../training/l6-selfplay/worker.cjs");
const {distribution,gradient,initial} = require("../training/l6-routes/learning.cjs");
const {stateFeatures} = require("../training/l6-search.cjs");
const {randomSource} = require("../training/random-legal.cjs");
const {winner} = require("../training/l6-routes/replan.cjs");
const sim = require("../game.simulation.cjs");

function readBatch() {
  const {opt:{out},cfg} = settings([]), file = path.join(out,"RETURN.tar.gz");
  assert.equal(hash(fs.readFileSync(file)),"d93bbf4512238f06bb1c1c67f58cd199e766b43a10c9520eb1ef383cfc7cc9bd");
  assert.equal(verify(out),"complete");
  const read = name=>execFileSync("tar",["-xOzf",file,"./"+name],{maxBuffer:32*2**20});
  const m = JSON.parse(read("MANIFEST.json")), result = JSON.parse(read("RESULTS.json"));
  const models = JSON.parse(read("MODELS.json"));
  cfg.reference = reference(cfg).labels;
  for (const [k,v] of Object.entries(cfg)) assert.deepEqual(m.config[k],v);
  for (const [name,digest] of Object.entries(m.sources)) assert.equal(hash(fs.readFileSync(path.join(root,name))),digest,name);
  for (const {file,sha256} of Object.values(m.models)) assert.equal(m.sources[file],sha256);
  const rows = gunzipSync(read("POSITIONS.jsonl.gz")).toString().trimEnd().split("\n").map(JSON.parse);
  const logs = read("RUN.jsonl").toString().trimEnd().split("\n").map(JSON.parse);
  assert.deepEqual(logs.filter(e=>e.event==="saved").map(e=>e.index).sort((a,b)=>a-b),rows.map(r=>r.index));
  assert.equal(logs.length,rows.length+Object.keys(result.finished).length+2);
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

function checkTraining(row,model) {
  const b = sim.createSimulation(2,row.seed), next = randomSource(row.rng);
  const sum = initial();
  sum.value.fill(0);
  let i = 0;
  for (const [step,id] of row.moves.entries()) {
    const seat = b.currentPlayerIndex;
    if (seat===row.seat || row.opponent==="mirror") {
      const legal = Array.from(sim.enumerateActions(b),a=>a.id);
      if (legal.length>1) {
        const t = row.traces[i++], choices = distribution(b,model);
        assert.deepEqual([step,seat],[t.step,t.seat]);
        assert.deepEqual(t.legal.map(j=>row.dictionary[j]),legal);
        assert.deepEqual(choices.map(c=>c.id),legal);
        const first = choices.reduce((a,c)=>c.logit>a.logit?c:a);
        const q = c=>(1-row.mix)*c.p+(c===first?row.mix:0);
        let u = next();
        const c = choices.find(a=>(u-=q(a))<0) ?? choices.at(-1);
        assert.deepEqual([first.id,c.id,c.p,q(c)],[t.first,id,t.original,t.p]);
        const x = Array.from(stateFeatures(b,seat));
        const error = (Number(row.winner===seat)-sim.valueProbability(model.value,x))/row.traces.length;
        const scale = (1-row.mix)*c.p/q(c);
        gradient(choices,c).forEach((g,j)=>sum.policy[j]+=error*(g*scale));
        x.forEach((v,j)=>sum.value[j]+=error*v);
      }
    }
    sim.applyGameAction(b,id);
  }
  assert.equal(winner(b),row.winner);
  assert.equal(i,row.traces.length);
  assert.deepEqual(sum,row.gradient);
}

function audit() {
  const {rows,models} = readBatch();
  const snapshots = new Map(models.snapshots.map(s=>[s.hash,s.model]));
  const stats = {training:0,decisions:0,pairs:0,lines:0,distinct:0,actions:0,searchChanges:0};
  for (const r of rows) {
    if (r.kind==="train") {
      checkTraining(r,snapshots.get(r.parent));
      stats.training++;
      stats.decisions+=r.traces.length;
      stats.actions+=r.moves.length;
    } else {
      assert.equal(r.kind,"dev");
      const {initial,parent,frozen,initialSearch,searched} = r.results;
      assert.deepEqual(initial,parent);
      assert.deepEqual(initialSearch.moves,frozen.moves);
      stats.pairs++;
      stats.searchChanges+=Number(JSON.stringify(searched.moves)!==JSON.stringify(initialSearch.moves));
      const seen = new Map();
      for (const line of Object.values(r.results)) {
        stats.lines++;
        const key = JSON.stringify(line.moves);
        if (seen.has(key)) assert.equal(line.winner,seen.get(key));
        else {
          replay(r,line);
          seen.set(key,line.winner);
          stats.actions+=line.moves.length;
          stats.distinct++;
        }
      }
    }
    if ((r.index+1)%512===0) console.log(r.index+1,"/",rows.length);
  }
  console.log(stats);
}
if (require.main===module) audit();
module.exports = {readBatch};
