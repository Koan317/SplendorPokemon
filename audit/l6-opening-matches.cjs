const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const {isMainThread,parentPort,workerData} = require("node:worker_threads");
const sim = require("../game.simulation.cjs");
const {baseline,play} = require("../training/l6-pilot.cjs");
const {createTeacher} = require("../training/l6-search.cjs");
const {opening,createOpeningTeacher} = require("../training/l6-opening.cjs");
const {runSeedShards} = require("../training/seed-workers.cjs");
const {freshSeeds} = require("./l6-pruning-pairs.cjs");
const {interval} = require("./seed-interval.cjs");
const model = require("../training/l6-local/model.json");

function evaluateSeed(seed) {
  const games = [];
  for (const n of [2,3,4]) for (let seat=0;seat<n;seat++) {
    const row = {n,seat};
    for (const name of ["fixed","market","preview"]) {
      let prior, example, lost = 0, decisions = 0;
      const choose = name==="fixed" ? createTeacher(model,4) : createOpeningTeacher(model,plan=>{
        decisions++;
        if (prior && prior.target!==plan.target) {
          const event = current.history.slice(prior.step).find(e=>e.seat!==seat &&
            ["buy","reserve"].includes(e.type) && e.cardId===prior.target);
          if (event) {
            lost++;
            example ??= {from:prior.target,anticipated:prior.backup,to:plan.target,takenBy:event.type,turn:current.turn};
          }
        }
        prior = {...plan,step:current.history.length};
      },name==="preview" ? opening.preview : 0);
      let current;
      row[name] = {...play(n,seed,game=>{
        current=game;
        return game.currentPlayerIndex===seat ? choose(game) : baseline(game);
      }),decisions,lost,example};
    }
    games.push(row);
  }
  return {seed,games};
}

// Count paths, allowing only forced end transitions between actual choices.
function openingPaths(game,depth) {
  const actions = sim.enumerateActions(game);
  if (actions.length===1 && actions[0].type==="end") return openingPaths(sim.simulateGameAction(game,"end"),depth);
  if (depth===1) return actions.length;
  return actions.reduce((sum,a)=>sum+openingPaths(sim.simulateGameAction(game,a.id),depth-1),0);
}

async function main() {
  const seeds = freshSeeds(1260906,48,[...require("./l6-lower-ranks.json").seeds,
    ...require("./l6-third-matches.json").groups.map(g=>g.seed),...require("./l6-pruning-pairs.json").ordinarySeeds]);
  const groups = await runSeedShards(__filename,seeds,Math.min(24,os.availableParallelism()));
  const summary = [2,3,4].map(n=>{
    const wins = {};
    for (const name of ["fixed","market","preview"]) wins[name] = groups.map(({games})=>
      games.filter(g=>g.n===n && g[name].winner===g.seat).length);
    const totals = Object.fromEntries(Object.entries(wins).map(([k,v])=>[k,v.reduce((a,b)=>a+b,0)]));
    const ci = ref=>interval(wins.preview.map((w,i)=>(w-wins[ref][i])/n));
    return {n,gamesPerVariant:n*seeds.length,totals,vsFixedCI:ci("fixed"),vsMarketCI:ci("market")};
  });
  const game = sim.createSimulation(2,113);
  const paths = [1,2,3].map(d=>openingPaths(game,d));
  const file = path.join(__dirname,"l6-opening-matches.json");
  fs.writeFileSync(file+"."+process.pid,JSON.stringify({opening,tree:{players:2,seed:113,paths},summary,groups})+"\n");
  fs.renameSync(file+"."+process.pid,file);
  console.log(JSON.stringify({summary,paths}));
}
if (require.main===module) {
  if (isMainThread) main().catch(error=>{console.error(error);process.exitCode=1;});
  else parentPort.postMessage(workerData.map(evaluateSeed));
}
