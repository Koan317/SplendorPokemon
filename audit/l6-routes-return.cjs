// Read-only audit of batch 17. No new continuations or policy updates.
const fs = require("node:fs"), path = require("node:path"), assert = require("node:assert/strict");
const {execFileSync} = require("node:child_process");
const {gunzipSync} = require("node:zlib");
const {root,hash} = require("../training/l4-oracle/protocol.cjs");
const {schedule} = require("../training/l6-routes/run.cjs");
const {planning,panel} = require("../training/l6-routes/report.cjs");
const {baseline} = require("../training/l6-pilot.cjs");
const sim = require("../game.simulation.cjs");
const archiveHash = "edc6ca42f33f7c387a5938d283e18953eff70c846716f5f24546e57c5b0fdc12";

function readBatch() {
  const file = path.join(root,"offline-results","l6-routes-v1","RETURN.tar.gz");
  assert.equal(hash(fs.readFileSync(file)),archiveHash,"Expected verified batch 17");
  const read = name=>execFileSync("tar",["-xOzf",file,"./"+name],{maxBuffer:24*2**20});
  const m = JSON.parse(read("MANIFEST.json")), result = JSON.parse(read("RESULTS.json"));
  const raw = read("POSITIONS.jsonl.gz");
  const {config,sources,node,models} = m;
  assert.equal(hash(JSON.stringify({config,sources,node,models})),m.signature);
  for (const [name,digest] of Object.entries(sources)) {
    assert.equal(hash(fs.readFileSync(path.join(root,name))),digest,name);
  }
  assert.deepEqual([result.signature,result.status,result.profile,result.completed,result.positionsSha256],
    [m.signature,"complete","formal",320,hash(raw)]);
  assert.deepEqual(config.jobs,schedule(false));
  const rows = gunzipSync(raw).toString().trimEnd().split("\n").map(JSON.parse);
  assert.equal(rows.length,config.jobs.length);
  for (const [i,job] of config.jobs.entries()) {
    for (const [key,x] of Object.entries(job)) {
      assert.equal(key==="search"?Boolean(rows[i][key]):rows[i][key],x);
    }
  }
  for (const split of ["planning","panel1","panel2"]) {
    const subset = rows.filter(r=>r.split===split);
    const stats = split==="planning" ? planning(subset) : panel(subset);
    for (const [k,v] of Object.entries(stats)) assert.deepEqual(result.stats[split][k],v);
  }
  return rows;
}

function diagnose(rows) {
  const out = {};
  for (const opponent of ["L3","L4"]) {
    const s = {decisions:0,mismatches:0,prefixesWithMismatch:0,corrected:0,keptFalseWin:0,
      noPredictedWin:0,wrongSubstitute:0,sharedAlternative:0,forecastWins:0,realized:0,
      frozenOnly:0,frozenFirstInsufficient:0};
    for (const r of rows.filter(r=>r.split==="planning" && r.opponent===opponent)) {
      const b = sim.createSimulation(2,r.seed), seat = r.seat;
      let mismatch = false;
      for (const id of r.prefix) {
        if (b.currentPlayerIndex!==seat && sim.enumerateActions(b).length>1) {
          s.decisions++;
          if (baseline(b)!==id) { mismatch = true; s.mismatches++; }
        }
        sim.applyGameAction(b,id);
      }
      s.prefixesWithMismatch+=Number(mismatch);
      assert.equal(hash(JSON.stringify(b)),r.fingerprint);
      const actual = r.actual ?? r.first.lines;
      const wins = lines=>new Set(lines.filter(l=>l.winner===seat).map(l=>l.moves[0]));
      const expected = wins(r.first.lines), observed = wins(actual);
      assert.equal(observed.has(r.first.original),r.base===seat);
      assert.equal(observed.has(r.first.id),r.once===seat);
      if (expected.has(r.first.id)) {
        s.forecastWins++;
        if (observed.has(r.first.id)) s.realized++;
      }
      if (r.base!==seat && observed.size) {
        if ([...observed].some(id=>expected.has(id))) s.sharedAlternative++;
        if (r.once===seat) s.corrected++;
        else if (expected.has(r.first.original)) s.keptFalseWin++;
        else if (!expected.size) s.noPredictedWin++;
        else s.wrongSubstitute++;
      }
      if (r.frozen10.winner===seat && r.dynamic.winner!==seat) {
        s.frozenOnly++;
        if (!observed.has(r.frozen10.moves[0])) s.frozenFirstInsufficient++;
      }
    }
    out[opponent] = s;
  }
  for (const split of ["panel1","panel2"]) {
    const pairs = rows.filter(r=>r.split===split);
    out[split] = {changed:pairs.filter(r=>r.next.moves.some((id,i)=>r.base.moves[i]!==id)).length,
      flipped:pairs.filter(r=>r.next.winner!==r.base.winner).length};
  }
  return out;
}
if (require.main===module) console.log(JSON.stringify(diagnose(readBatch()),null,2));
module.exports = {readBatch,archiveHash};
