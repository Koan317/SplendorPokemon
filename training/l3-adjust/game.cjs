const {parentPort} = require("node:worker_threads");
const sim = require("../../game.simulation.cjs");
const calibration = require("../ai-calibration/game.cjs");
const {createAdjustedL3} = require("./candidate.js");

const scoreL2 = sim.createValueScorer(calibration.models.l2,1);
const scoreL3 = sim.createValueScorer(calibration.models.l3,2);
const published = sim.createGameScorer(sim.publishedModelPaths,file=>require("../../"+file));

function scorerFor(job) {
  const score = createAdjustedL3(scoreL3,scoreL2,job.percent);
  return input=>input.difficulty===2 ? score(job.masked ? sim.selfOnlyView(input) : input) : published(input);
}

if (require.main===module && parentPort) parentPort.on("message",async job=>{
  try { parentPort.postMessage({row:await calibration.evaluate(job,scorerFor(job))}); }
  catch (error) { parentPort.postMessage({error:error.stack}); }
});
module.exports = {models:calibration.models,validate:calibration.validate,scorerFor};
