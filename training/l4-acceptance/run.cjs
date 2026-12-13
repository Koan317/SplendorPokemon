const assert = require("node:assert/strict");
const {createRunner} = require("../acceptance-runner.cjs");
const {adjacentSchedule,checkSeeds,report,summary} = require("./protocol.cjs");

const runner = createRunner({
  entry:module,worker:require.resolve("./game.cjs"),name:"l4-adjacent",
  description:"冻结 v3，仅复验 L4 对 L3，共 1152 局。",
  schedule:adjacentSchedule,checkSeeds,report,summary,
  preflight(stage,rows) {
    assert.ok(report(stage,rows).interference.passed,"Frozen L4 exceeds own risk limit");
  }
});
if (require.main===module) runner.main(process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1;});
module.exports = runner;
