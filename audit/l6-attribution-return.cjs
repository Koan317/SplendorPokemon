// Read only the pinned return. No search or new decisions are generated here.
const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path");
const {execFileSync} = require("node:child_process");
const {gunzipSync} = require("node:zlib");
const {hash} = require("../training/l4-oracle/protocol.cjs");
const {settings,prepare} = require("../training/l6-attribution/run.cjs");
const {plan} = require("../training/l6-experiment/plan.cjs");
const {identity,verify} = require("../training/l6-experiment/archive.cjs");
const sim = require("../game.simulation.cjs");

function audit() {
  const opt = settings(["--full"]), tar = path.join(opt.out,"RETURN.tar.gz");
  assert.equal(hash(fs.readFileSync(tar)),"1b073fe5091b629887fbd4a0c8ad028b9ef006a033a4678641d53c544d88dd0b");
  const {config,models,controls} = prepare(opt);
  const stage = plan(config,models);
  const result = verify(tar,identity(stage).signature);
  assert.deepEqual([result.status,result.completed,result.quality],["complete",512,"NOT RUN"]);
  const bytes = execFileSync("tar",["-xOzf",tar,"./POSITIONS.jsonl.gz"],{maxBuffer:32*2**20});
  const rows = gunzipSync(bytes).toString().trimEnd().split("\n").map(JSON.parse);
  const names = ["base","rank","leaf","both"];
  for (const {round,pooled} of result.rounds) {
    const group = rows.filter(r=>r.round===round);
    assert.equal(group.length,256);
    const wins = [0,0,0,0], changed = new Set(), flipped = new Set();
    let actions = 0;
    for (const r of group) {
      const {base,both} = r.results;
      assert.deepEqual({base,both},controls[r.index]);
      // Deterministic opponents must agree while the move history is identical.
      const replies = new Map();
      for (const [i,name] of names.entries()) {
        const line = r.results[name], board = sim.createSimulation(2,r.seed);
        wins[i]+=Number(line.winner===r.seat);
        actions+=line.moves.length;
        assert.ok([0,1].includes(line.winner));
        let prefix = "", timed = 0;
        for (const id of line.moves) {
          if (board.currentPlayerIndex!==r.seat) {
            if (replies.has(prefix)) assert.equal(replies.get(prefix),id);
            else replies.set(prefix,id);
          } else if (sim.enumerateActions(board).length>1) timed++;
          sim.applyGameAction(board,id);
          prefix+=JSON.stringify(id)+"\n";
        }
        assert.equal(timed,line.ms.length);
        if (JSON.stringify(line.moves)!==JSON.stringify(base.moves)) changed.add(r.index);
        if (line.winner!==base.winner) flipped.add(r.index);
      }
    }
    const [b,r,l,t] = wins, m = pooled.measures;
    const net = {rankOnly:r-b,leafOnly:l-b,interaction:t-r-l+b,total:t-b,
      rankAverage:(r-b+t-l)/2,leafAverage:(l-b+t-r)/2,difference:r-l};
    for (const [k,v] of Object.entries(net)) {
      assert.equal(m[k].mean*group.length,v);
      assert.equal(m[k].seeds,32);
    }
    console.log({round,wins,net,actions,anyMoveChange:changed.size,anyWinnerChange:flipped.size});
  }
}
if (require.main===module) audit();
