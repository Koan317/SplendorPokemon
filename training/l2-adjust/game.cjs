const {parentPort} = require("node:worker_threads");
const sim = require("../../game.simulation.cjs");
const calibration = require("../ai-calibration/game.cjs");
const frozen = require("../l3-adjust/game.cjs");
const {createAdjustedL2} = require("./candidate.js");

const original = sim.createValueScorer(calibration.models.l2,1);

function scorerFor(job) {
  // L3's private auxiliary scorer must stay at full precision.
  const other = frozen.scorerFor(job);
  const playingL2 = createAdjustedL2(original,job.stepBP);
  return input=>input.difficulty===1 ? playingL2(input) : other(input);
}

if (require.main===module && parentPort) parentPort.on("message",async job=>{
  try { parentPort.postMessage({row:await calibration.evaluate(job,scorerFor(job))}); }
  catch (error) { parentPort.postMessage({error:error.stack}); }
});
module.exports = {models:calibration.models,validate:calibration.validate,scorerFor};
