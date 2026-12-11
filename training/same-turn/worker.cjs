const assert = require("node:assert/strict");
const {isMainThread,parentPort} = require("node:worker_threads");
const sim = require("../../game.simulation.cjs");
const {pickRule} = require("../shallow-rules/policy.cjs");
const {baseline} = require("../l6-pilot.cjs");
const {advance,points} = require("../development-path/search.cjs");
const {hash} = require("../l4-oracle/protocol.cjs");
const {decide} = require("./policy.cjs");

function checkWitness(board,line) {
  const copy = structuredClone(board), seat = copy.currentPlayerIndex, turn = copy.turn;
  for (const id of line) {
    assert.equal(copy.currentPlayerIndex,seat);assert.equal(copy.turn,turn);
    sim.applyGameAction(copy,id);
  }
  assert.ok(points(copy,seat)>=18);
}

async function review(job,prior) {
  let board = sim.createSimulation(2,job.seed);
  for (const id of prior.prefix) sim.applyGameAction(board,id);
  assert.equal(hash(JSON.stringify(board)),prior.fingerprint);
  const choices = [];
  for (const a of prior.result.actions) {
    const choice = await decide(sim.prepareDecision(board,2).input);
    assert.equal(choice.original,a.action.id);
    if (choice.line) checkWitness(board,choice.line);
    if (job.seed===1170979880 && a.step===6) {
      assert.notEqual(choice.id,choice.original);
      assert.ok(choice.line,"Known visible same-turn finish missed");
    }
    choices.push({...choice,step:a.step,priorLoss:a.lower});
    board = advance(board,choice.original);
  }
  return {...job,choices};
}

async function play(job,candidate) {
  const board = sim.createSimulation(job.n,job.seed), moves = [], changes = [];
  let first18=null,promisedRound=null;
  while (!board.victoryResolved && moves.length<600) {
    const seat=board.currentPlayerIndex,turn=board.turn;
    let id;
    if (seat===job.seat) {
      const {input}=sim.prepareDecision(board,2);
      if (candidate) {
        const choice=await decide(input);
        id=choice.id;
        if (choice.line) {
          checkWitness(board,choice.line);
          if (first18===null) promisedRound=turn;
        }
        if (id!==choice.original) changes.push({step:moves.length,turn,...choice});
      } else id=(await pickRule("R4",input)).id;
    } else id=baseline(board);
    sim.applyGameAction(board,id);moves.push(id);
    if (first18===null && seat===job.seat && points(board,seat)>=18) first18=turn;
    if (promisedRound!==null && (board.currentPlayerIndex!==job.seat || board.victoryResolved)) {
      assert.equal(first18,promisedRound,"Promised visible finish missed");promisedRound=null;
    }
  }
  assert.ok(board.victoryResolved,"600 actions without an official winner");
  return {winner:sim.rankPlayers(board)[0].index,first18,lastTurn:board.turn,moves,changes};
}
async function evaluate({job,prior}) {
  if (job.split==="cases") return review(job,prior);
  return {...job,original:await play(job,false),candidate:await play(job,true)};
}
if (!isMainThread && require.main===module) parentPort.on("message",async task=>{
  try {parentPort.postMessage({row:await evaluate(task)});}
  catch(error) {parentPort.postMessage({error:error.stack});}
});
module.exports={evaluate};
