const assert=require("node:assert/strict");
const sim=require("../../game.simulation.cjs");
const {decision}=require("../l6-budget/search.cjs");
const {rankedActions}=require("../l6-search.cjs");
const {mcts,fixed,cpuUs,payoff,rolloutAction}=require("./search.cjs");
const {randomSource}=require("../random-legal.cjs");

function timed(fn) {
  const start=cpuUs(),wall=performance.now();
  const value=fn();
  return {...value,cpu:cpuUs()-start,ms:performance.now()-wall};
}
function frozen(board) {
  const {id,nodes,lines}=decision(board,"frozen");
  return {id,stats:{actions:nodes,copies:lines.length},legal:sim.enumerateActions(board).length};
}
function choose(board,arm,budget,seed,captureLeaf) {
  if(arm==="frozen") return timed(()=>frozen(board));
  const tree=timed(()=>mcts(board,budget,seed,captureLeaf));
  if(arm==="mcts") return tree;
  assert.equal(arm,"fixed");
  const result=timed(()=>fixed(board,tree.cpu,seed));
  return {...result,targetUs:tree.cpu};
}
function outcome(root,id,seat) {
  const board=sim.simulateGameAction(root,id);
  while(!board.victoryResolved && board.history.length<600)
    sim.applyGameAction(board,rankedActions(board)[0]);
  assert.ok(board.victoryResolved,"Diagnostic continuation did not finish");
  return Number(sim.rankPlayers(board)[0].index===seat);
}
function probe(board,tree,rng) {
  const seat=board.currentPlayerIndex,baseline=frozen(board).id;
  const treeY=outcome(board,tree.id,seat);
  const leaf=tree.lastLeaf;
  const cutoff={terminal:!!leaf.victoryResolved,step:leaf.history.length,seat,
    predicted:payoff(leaf)[seat],rng:(rng^0x87132da5)>>>0};
  const random=randomSource(cutoff.rng);
  while(!leaf.victoryResolved && leaf.history.length<600)
    sim.applyGameAction(leaf,rolloutAction(leaf,random));
  assert.ok(leaf.victoryResolved,"Leaf audit continuation did not finish");
  cutoff.y=Number(sim.rankPlayers(leaf)[0].index===seat);
  return {step:board.history.length,turn:board.turn,seat,baseline,id:tree.id,treeY,
    baselineY:tree.id===baseline?treeY:outcome(board,baseline,seat),
    legal:tree.legal,children:tree.children,cutoff};
}
function play({job,budget,prefix=[]},progress) {
  const board=sim.createSimulation(2,job.seed);
  for(const id of prefix) sim.applyGameAction(board,id);
  const seats=[...job.pair];
  if(job.seat===1) seats.reverse();
  const moves=[];
  let audit=null;
  while(!board.victoryResolved && board.history.length<600) {
    const seat=board.currentPlayerIndex,arm=seats[seat];
    const rng=(job.seed^Math.imul(board.history.length+1,0x9e3779b1))>>>0;
    const planned=!audit && arm==="mcts" && job.pair[1]==="frozen" && board.turn===job.round;
    const d=choose(board,arm,budget,rng,planned);
    if(planned && d.legal>1) audit=probe(board,d,rng);
    moves.push({id:d.id,seat,rng,cpu:d.cpu,ms:d.ms,targetUs:d.targetUs,legal:d.legal,...d.stats});
    sim.applyGameAction(board,d.id);
    if(moves.length%8===0) progress?.(1);
  }
  assert.ok(board.victoryResolved,"Game reached 600 actions without an official winner");
  return {...job,budget,prefix,seats,winner:sim.rankPlayers(board)[0].index,moves,audit};
}
module.exports={play,frozen};
