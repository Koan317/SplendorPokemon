// Round the playing L2's probability estimate, never the selector's comparison.
// A basis point is 1/10000. Zero keeps the unmodified model as the control.
const l2StepsBP = Object.freeze([0,25,50,100,200,400]);
function createAdjustedL2(scoreL2,stepBP) {
  if (!l2StepsBP.includes(stepBP)) throw new RangeError("Invalid L2 step");
  return input=>{
    if (input.difficulty!==1) throw new RangeError("Expected L2 input");
    const scores = scoreL2(input);
    if (!stepBP || input.observation.playerCount===4) return scores;
    if (scores.length!==input.actions.length) throw new RangeError("Missing action scores");
    const bins = 10000/stepBP;
    return scores.map(({id,value},i)=>{
      if (id!==input.actions[i].id || !Number.isFinite(value) || value<0 || value>1) {
        throw new RangeError("Invalid action scores");
      }
      return {id,value:Math.round(value*bins)/bins};
    });
  };
}

if (typeof module!=="undefined") module.exports = {createAdjustedL2,l2StepsBP};
