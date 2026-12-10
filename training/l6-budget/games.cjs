const assert=require("node:assert/strict");
const sim=require("../../game.simulation.cjs");
const {decision}=require("./search.cjs");
const pairs=[["fork","linear"],["fork","frozen"],["linear","frozen"]];

function play(seed,seats,prefix=[]) {
  const board=sim.createSimulation(2,seed);
  for(const id of prefix) sim.applyGameAction(board,id);
  assert.ok(!board.victoryResolved);
  const moves=[];
  while (!board.victoryResolved && board.history.length<600) {
    const seat=board.currentPlayerIndex,policy=seats[seat],start=performance.now();
    const {id,nodes,cap,forks}=decision(board,policy);
    const ms=performance.now()-start;
    moves.push({id,seat,nodes,cap,forks,ms});
    sim.applyGameAction(board,id);
  }
  assert.ok(board.victoryResolved,"Incomplete game at seed "+seed);
  return {seats,moves,winner:sim.rankPlayers(board)[0].index};
}
function matches({job,prefix=[]},progress) {
  const games=[];
  // Rotate order to avoid a fixed pairing always paying the warm-up overhead.
  for(let i=0;i<pairs.length;i++) {
    const pair=pairs[(job.index+i)%pairs.length];
    for(let j=0;j<2;j++) {
      games.push(play(job.seed,(job.index+j)%2?[...pair].reverse():[...pair],prefix));
      progress?.(1);
    }
  }
  return {...job,prefix,games};
}
function timing({job,sources}) {
  const samples=[];
  for(const [i,{seed,prefix,moves}] of sources.entries()) {
    const board=sim.createSimulation(2,seed);
    for(const id of prefix) sim.applyGameAction(board,id);
    const rounds=new Set(job.rounds);
    for(const {id} of moves) {
      if(rounds.has(board.turn) && sim.enumerateActions(board).length>=2) {
        rounds.delete(board.turn);
        const row={seed,turn:board.turn,step:board.history.length,seat:board.currentPlayerIndex,arms:{}};
        for(let rep=-1;rep<job.repeats;rep++) {
          for(let j=0;j<2;j++) {
            const arm=(i+j+rep+1)%2?"fork":"linear",start=performance.now();
            const d=decision(board,arm),ms=performance.now()-start;
            const sample=row.arms[arm]??={id:d.id,nodes:d.nodes,cap:d.cap,lines:d.lines,ms:[]};
            assert.equal(d.id,sample.id);
            if(rep>=0) sample.ms.push(ms);
          }
        }
        assert.equal(row.arms.fork.cap,row.arms.linear.cap);
        assert.equal(row.arms[row.seat===0?"fork":"linear"].id,id,"Timing replay diverged from the recorded game");
        samples.push(row);
      }
      sim.applyGameAction(board,id);
      if(!rounds.size) break;
    }
  }
  return {...job,samples};
}
module.exports={pairs,play,matches,timing};
