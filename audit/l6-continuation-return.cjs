// Read-only analysis of the verified batch. No unplayed moves are generated.
const fs = require("node:fs"), path = require("node:path"), assert = require("node:assert/strict");
const {execFileSync} = require("node:child_process");
const {gunzipSync} = require("node:zlib");
const {root,hash} = require("../training/l4-oracle/protocol.cjs");
const {development,evaluate,summary} = require("../training/l6-continuation/report.cjs");
const {fresh} = require("../training/l6-continuation/run.cjs");
const {archiveHash,readBatch} = require("./l6-routes-return.cjs");
const digest = "c32b4f9372d8f5de850534e1bc234ba2df1dffd973848ef9d36d5d26413de903";

function readVerified() {
  const file = path.join(root,"offline-results","l6-continuation-v1","RETURN.tar.gz");
  assert.equal(hash(fs.readFileSync(file)),digest);
  const read = name=>execFileSync("tar",["-xOzf",file,"./"+name],{maxBuffer:24*2**20});
  const {config,sources,node,models,signature} = JSON.parse(read("MANIFEST.json"));
  const result = JSON.parse(read("RESULTS.json")), raw = read("POSITIONS.jsonl.gz");
  assert.equal(hash(JSON.stringify({config,sources,node,models})),signature);
  for (const [name,d] of Object.entries(sources)) assert.equal(hash(fs.readFileSync(path.join(root,name))),d,name);
  assert.deepEqual([result.signature,result.status,result.profile,result.planned,result.completed,result.positionsSha256],
    [signature,"complete","formal",384,384,hash(raw)]);
  assert.equal(config.archiveHash,archiveHash);
  const jobs = readBatch().filter(r=>r.split==="planning").map(({index,seed,n,seat,opponent})=>
    ({index,seed,n,seat,opponent,split:"development"}));
  for (const job of fresh(false)) jobs.push({index:jobs.length,...job});
  assert.deepEqual(config.jobs,jobs);
  const rows = gunzipSync(raw).toString().trimEnd().split("\n").map(JSON.parse);
  assert.equal(rows.length,jobs.length);
  for (const [i,job] of jobs.entries()) {
    for (const [k,v] of Object.entries(job)) assert.equal(rows[i][k],v);
  }
  const stats = {development:development(rows.filter(r=>r.split==="development"))};
  assert.equal(stats.development.selected,"joint");
  for (const split of ["replication","transfer"]) {
    stats[split] = evaluate(rows.filter(r=>r.split===split),stats.development.selected);
  }
  assert.deepEqual(result.stats,stats);
  assert.equal(summary("complete","",rows,384,stats,false).trimEnd(),read("SUMMARY.md").toString().trimEnd());
  return rows;
}

function diagnose(rows) {
  const out = {};
  for (const r of rows) {
    if (r.missing) continue;
    const key = r.split+"-"+r.opponent;
    const g = out[key] ??= {games:0,first:0,firstWon:0,ever:0,everWon:0,switched:0};
    const {moves,choices,winner} = r.results.joint;
    const replies = new Set();
    const projected = choices.map(({ref,id,step})=>{
      const d = r.forecasts[ref];
      assert.equal(moves[step],id);
      assert.equal(d.step,step);
      replies.add(d.reply);
      return d.options.find(o=>o.id===id).winner===r.seat;
    });
    assert.equal(choices[0].step,0);
    g.games++;
    g.switched+=Number(replies.size>1);
    if (projected[0]) { g.first++; g.firstWon+=Number(winner===r.seat); }
    if (projected.some(Boolean)) { g.ever++; g.everWon+=Number(winner===r.seat); }
  }
  return out;
}
if (require.main===module) console.log(JSON.stringify(diagnose(readVerified()),null,2));
module.exports = {readVerified,diagnose};
