const assert = require("node:assert/strict");
const sim = require("../../game.simulation.cjs");
const {rankedActions,stateFeatures} = require("../l6-search.cjs");
const {weights} = require("../l6-local/model.json");
const {randomSource} = require("../random-legal.cjs");

const settings = Object.freeze({exploration:Math.SQRT2, rolloutSteps:8, explorationRate:0.15, rolloutWidth:3});
function cpuUs() {
  const {user,system} = process.threadCpuUsage();
  return user+system;
}
function payoff(board) {
  if (board.victoryResolved) {
    const first = Number(sim.rankPlayers(board)[0].index===0);
    return [first,1-first];
  }
  const p = [0,1].map(s=>sim.valueProbability(weights,stateFeatures(board,s)));
  const first = (p[0]+(1-p[1]))/2;
  return [first,1-first];
}
function rolloutAction(board,random) {
  const actions=rankedActions(board);
  if(actions.length>1 && random()<settings.explorationRate)
    return actions[Math.floor(random()*Math.min(actions.length,settings.rolloutWidth))];
  return actions[0];
}
function rollout(board,random,stats) {
  for (let i=0;i<settings.rolloutSteps && !board.victoryResolved;i++) {
    sim.applyGameAction(board,rolloutAction(board,random));
    stats.actions++;
  }
  if (board.victoryResolved) stats.terminal++;
  return payoff(board);
}
function node(id) {
  return {id,visits:0,sums:[0,0],children:[],actions:null};
}
function maximum(items,score) {
  let best,high=-Infinity;
  for (const item of items) {
    const value=score(item);
    if (value>high) { high=value; best=item; }
  }
  return best;
}
function select(parent,seat) {
  const log = Math.log(parent.visits);
  return maximum(parent.children,c=>c.sums[seat]/c.visits+settings.exploration*Math.sqrt(log/c.visits));
}
function backup(path,values) {
  for (const n of path) {
    n.visits++;
    n.sums[0]+=values[0]; n.sums[1]+=values[1];
  }
}
function init(board) {
  assert.equal(board.players.length,2);
  assert.ok(!board.victoryResolved);
  return {actions:0,copies:0,expanded:0,terminal:0,visits:0,maxDepth:0};
}
function mcts(game,budget,seed,captureLeaf=false) {
  assert.ok(Number.isInteger(budget) && budget>0);
  const stats=init(game),random=randomSource(seed),root=node(null);
  root.actions=rankedActions(game);
  if (root.actions.length===1) return {id:root.actions[0],stats,children:[],legal:1};
  let lastLeaf;
  for (let i=0;i<budget;i++) {
    let board=game,current=root;
    const path=[root];
    while (!board.victoryResolved) {
      current.actions ??= rankedActions(board);
      const expand=current.children.length<current.actions.length;
      const child=expand?node(current.actions[current.children.length]):select(current,board.currentPlayerIndex);
      if (expand) { current.children.push(child); stats.expanded++; }
      if (current===root) {
        board=sim.simulateGameAction(game,child.id);
        stats.copies++;
      } else sim.applyGameAction(board,child.id);
      stats.actions++;
      path.push(child); current=child;
      if (expand) break;
    }
    stats.maxDepth=Math.max(stats.maxDepth,path.length-1);
    backup(path,rollout(board,random,stats));
    if(captureLeaf && i===budget-1) lastLeaf=board;
  }
  stats.visits=root.visits;
  const maxVisits=Math.max(...root.children.map(c=>c.visits));
  const best=maximum(root.children.filter(c=>c.visits===maxVisits),c=>c.sums[game.currentPlayerIndex]/c.visits);
  const children=root.children.map(c=>({id:c.id,visits:c.visits,mean:c.sums.map(s=>s/c.visits)}));
  return {id:best.id,stats,children,legal:root.actions.length,lastLeaf};
}

// Flat control: same real decks, rollout, leaf and action ordering. Only the
// root gets branches. The measured allowance includes ordering the root.
function fixed(game,targetUs,seed,replayCount) {
  const start=cpuUs(),stats=init(game),random=randomSource(seed);
  const ids=rankedActions(game),seat=game.currentPlayerIndex;
  if (ids.length===1) return {id:ids[0],stats,legal:1};
  const counts=ids.map(()=>0),sums=ids.map(()=>0);
  do {
    const i=stats.visits%ids.length,board=sim.simulateGameAction(game,ids[i]);
    stats.copies++; stats.actions++;
    const values=rollout(board,random,stats);
    counts[i]++; sums[i]+=values[seat]; stats.visits++;
  } while (replayCount===undefined ? cpuUs()-start<targetUs : stats.visits<replayCount);
  const used=Math.min(ids.length,stats.visits);
  const best=maximum(Array.from({length:used},(_,i)=>i),i=>sums[i]/counts[i]);
  return {id:ids[best],stats,legal:ids.length};
}
module.exports={settings,mcts,fixed,payoff,rolloutAction,backup,select,cpuUs};
