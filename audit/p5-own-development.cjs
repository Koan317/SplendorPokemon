const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const {createHash} = require("node:crypto");
const {isMainThread,workerData,parentPort} = require("node:worker_threads");
const sim = require("../game.simulation.cjs");
const {metrics} = require("../training/p4-fit.cjs");
const {interval} = require("./seed-interval.cjs");
const {runSeedShards} = require("../training/seed-workers.cjs");
const {playOwnMatch} = require("../training/p5-own-match.cjs");
const model = require("../training/p5-own/l4.json");
const score = sim.createOwnValueScorer(model);

async function evaluateSeed(seed) {
  const games = [];
  for (const n of [2,3,4]) {
    for (let seat=0;seat<n;seat++) games.push({n,...await playOwnMatch(seed,n,seat,score)});
  }
  return {seed,games};
}

function summarize(groups,archive) {
  return [2,3,4].map(n => {
    const rates = [], deltas = [], samples = [];
    let wins = 0;
    for (const {seed,games} of groups) {
      const selected = games.filter(g => g.n === n);
      assert.deepEqual(selected.map(g => g.seat),Array.from({length:n},(_,i) => i));
      const groupWins = selected.filter(g => g.winner === g.seat).length;
      wins += groupWins;
      rates.push(groupWins/n);
      for (const g of selected) for (const prediction of g.predictions) {
        samples.push({prediction,label:Number(g.winner === g.seat),playerCount:n});
      }
      if (archive) {
        const old = archive.get(seed).filter(g => g.players === n && g.high === 4);
        assert.deepEqual(old.map(g => g.seat),selected.map(g => g.seat));
        deltas.push((groupWins-old.filter(g => g.winner===g.seat).length)/n);
      }
    }
    const games = groups.length*n;
    return {players:n,wins,games,winRate:wins/games,ci95:interval(rates),
      ...(archive && {pairedGain:deltas.reduce((a,b) => a+b,0)/groups.length,gainCI95:interval(deltas)}),
      predictions:samples.length,metrics:metrics(null,samples),
      equalChance:metrics(null,samples.map(({label,playerCount}) => ({label,playerCount})))};
  });
}

async function main() {
  const prior = require("./p5-adjacent-development.json");
  const archive = new Map(prior.groups.map(g => [g.seed,g.games]));
  const shared = require("./p5-adjacent-seeds.json");
  const fresh = require("./p5-own-fresh-seeds.json");
  const seeds = [...shared,...fresh];
  const all = [...seeds,...Object.values(require("../training/p5-own/seeds.json")).flat()];
  assert.equal(new Set(all).size,all.length);
  const hash = value => createHash("sha256").update(JSON.stringify(value)).digest("hex");
  assert.equal(hash(require("../training/p4-paired/l3.json")),prior.modelHashes[1]);
  assert.equal(hash(model),require("../training/p5-own/calibration.json").modelHash);
  const groups = await runSeedShards(__filename,seeds);
  assert.deepEqual(groups.map(g => g.seed),seeds);
  const report = {modelHash:hash(model),opponentHash:prior.modelHashes[1],maxActions:600,
    shared:summarize(groups.slice(0,shared.length),archive),fresh:summarize(groups.slice(shared.length)),
    groups:groups.map(g => ({seed:g.seed,games:g.games.map(({predictions,...game}) => game)}))};
  fs.writeFileSync(path.join(__dirname,"p5-own-development.json"),JSON.stringify(report)+"\n");
  for (const split of ["shared","fresh"]) console.log(split,report[split].map(r => [r.players,r.wins,r.games,r.ci95]));
}
if (!isMainThread) {
  (async () => {
    const groups = [];
    for (const seed of workerData) groups.push(await evaluateSeed(seed));
    parentPort.postMessage(groups);
  })().catch(error => {throw error;});
} else if (require.main === module) main().catch(error => {console.error(error);process.exitCode=1;});
