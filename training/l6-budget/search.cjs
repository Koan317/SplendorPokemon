const assert=require("node:assert/strict");
const sim=require("../../game.simulation.cjs");
const {rankedActions,startBranch,advanceBranch}=require("../l6-search.cjs");
const {weights}=require("../l6-local/model.json");

const limits=Object.freeze({width:4,frozen:10,perCandidate:20,forkBefore:10});

function linear(line,depth,seat) {
  advanceBranch(line,depth,seat,weights);
  return {value:line.value,nodes:line.depth,fork:null};
}

function opponentLine(game,id) {
  const seat=game.currentPlayerIndex,line=startBranch(game,id);
  // Share the actual prefix. A same-seat evolution or forced return is not an
  // opponent choice. Split once, at the first genuine opposing choice.
  while (!line.branch.victoryResolved && line.depth<limits.forkBefore) {
    const actions=rankedActions(line.branch);
    if (line.branch.currentPlayerIndex!==seat && actions.length>=2) {
      const prefix=line.depth,remaining=limits.perCandidate-prefix;
      const alt=startBranch(line.branch,actions[1]);
      alt.depth=prefix+1;
      sim.applyGameAction(line.branch,actions[0]);
      line.depth++;
      advanceBranch(line,prefix+Math.ceil(remaining/2),seat,weights);
      advanceBranch(alt,limits.perCandidate-line.depth+prefix,seat,weights);
      // Reassign unused alternate budget only when its terminal result is exact.
      if (alt.branch.victoryResolved && !line.branch.victoryResolved)
        advanceBranch(line,limits.perCandidate-alt.depth+prefix,seat,weights);
      return {value:Math.min(line.value,alt.value),nodes:line.depth+alt.depth-prefix,
        fork:{prefix,choices:[actions[0],actions[1]],depths:[line.depth,alt.depth],values:[line.value,alt.value]}};
    }
    sim.applyGameAction(line.branch,actions[0]);line.depth++;
  }
  return linear(line,limits.perCandidate,seat);
}

function decision(game,policy) {
  assert.equal(game.players.length,2);
  assert.ok(["fork","linear","frozen"].includes(policy));
  const ids=Array.from(rankedActions(game)).slice(0,limits.width);
  assert.ok(ids.length);
  if(ids.length===1) return {id:ids[0],nodes:0,cap:0,forks:0,lines:[]};
  const depth=policy==="frozen"?limits.frozen:limits.perCandidate;
  const lines=ids.map(id=>({id,...(policy==="fork"?opponentLine(game,id):linear(startBranch(game,id),depth,game.currentPlayerIndex))}));
  assert.ok(lines.every(l=>l.nodes<=depth && Number.isFinite(l.value)));
  const best=lines.reduce((a,b)=>a.value>=b.value?a:b);
  return {id:best.id,nodes:lines.reduce((s,l)=>s+l.nodes,0),cap:depth*ids.length,
    forks:lines.filter(l=>l.fork!==null).length,lines};
}
module.exports={decision,limits};
