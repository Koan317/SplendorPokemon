const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const assert = require("node:assert/strict");
const {isMainThread,parentPort,workerData} = require("node:worker_threads");
const {gzipSync} = require("node:zlib");
const sim = require("../game.simulation.cjs");
const {randomSource} = require("./random-legal.cjs");
const {runSeedShards} = require("./seed-workers.cjs");
const {reference,shortlist,labelPosition,adjustedValues,trainingPhase,student} = require("./l6-public-student.cjs");
const {fit} = require("./p5-capacity-fit.cjs");
const {playOwnMatch} = require("./p5-own-match.cjs");
const {base,paired,hash} = require("./p5-capacity-data.cjs");
const {interval} = require("../audit/seed-interval.cjs");
const {freshSeeds} = require("../audit/l6-pruning-pairs.cjs");
const opponent = require("./p4-paired/l3.json");
const l3 = sim.createValueScorer(opponent,2);
const dir = path.join(__dirname,"l6-public-transfer");
const mean = values => values.reduce((a,b) => a+b,0)/values.length;

async function collect({seed,index}) {
  const rows = [];
  for (const n of [2,3,4]) {
    const seat = index % n;
    const game = sim.createSimulation(n,seed);
    const levels = Array(n).fill(2);
    levels[seat] = 3;
    const random = randomSource(seed ^ (n << 24));
    const stages = new Map();
    const outcome = await sim.runSimulation(game,{levels,maxActions:600,scorer(input) {
      if (input.difficulty === 2) return l3(input);
      if (trainingPhase(input)) {
        const stage = game.turn <= 3 ? "opening" : game.turn <= 12 ? "middle" : "late";
        const bin = stages.get(stage) || {seen:0};
        if (random() < 1 / ++bin.seen) Object.assign(bin,{input,step:game.history.length});
        stages.set(stage,bin);
      }
      return reference(input);
    },onDecision:(_,r) => assert.equal(r.reason,"scored")});
    assert.equal(outcome.reason,"terminal");
    for (const [stage,{input,step}] of stages) {
      const {choices} = shortlist(input);
      if (choices.length < 2) continue;
      assert.equal(choices[0].id,game.history[step].id);
      const worlds = Array.from({length:4},() => Math.floor(random()*2**32));
      const values = labelPosition(input,choices,worlds);
      assert.ok(values.flat().every(v => Number.isFinite(v) && v >= 0 && v <= 1));
      rows.push({seed,n,seat,step,stage,worlds,choices,values});
    }
  }
  return rows;
}

function pairs(rows,n) {
  return rows.filter(r => r.n === n).flatMap(({choices,values}) => choices.slice(1).map((other,i) => ({
    first:choices[0].x,other:other.x,gap:mean(values.map(world => world[i+1]-world[0]))
  })));
}

function teacherAgreement(rows,weights) {
  let changed = 0, better = 0, worse = 0, totalGain = 0;
  for (const {choices,values} of rows) {
    const scores = adjustedValues(choices,weights);
    const selected = choices.reduce((best,c,i) => scores[i] > scores[best] ||
      (scores[i] === scores[best] && c.index < choices[best].index) ? i : best,0);
    const gain = mean(values.map(world => world[selected]-world[0]));
    changed += Number(selected !== 0);
    better += Number(gain > 0);
    worse += Number(gain < 0);
    totalGain += gain;
  }
  return {positions:rows.length,changed,better,worse,meanTeacherGain:totalGain/rows.length};
}

async function matches({seed,model,restrictPhase}) {
  const games = [];
  for (const n of [2,3,4]) for (let seat=0;seat<n;seat++) {
    let changes = 0;
    const candidate = student(model,changed => {changes += Number(changed);},restrictPhase);
    const before = await playOwnMatch(seed,n,seat,reference);
    const after = await playOwnMatch(seed,n,seat,candidate);
    games.push({n,seat,before:before.winner,after:after.winner,steps:[before.steps,after.steps],changes});
  }
  return {seed,games};
}

function summarize(groups,n) {
  const games = groups.flatMap(group => group.games.filter(g => g.n === n));
  const wins = (rows,variant) => rows.filter(g => g[variant] === g.seat).length;
  const delta = groups.map(group => {
    const rows = group.games.filter(g => g.n === n);
    return (wins(rows,"after")-wins(rows,"before"))/n;
  });
  return {games:games.length, before:wins(games,"before"),after:wins(games,"after"),
    gain:mean(delta),ci95:interval(delta),bySeat:Array.from({length:n},(_,i) => {
      const rows = games.filter(g => g.seat === i);
      return [wins(rows,"before"),wins(rows,"after")];
    }),gained:games.filter(g => g.before !== g.seat && g.after === g.seat).length,
    lost:games.filter(g => g.before === g.seat && g.after !== g.seat).length,
    changes:games.reduce((sum,g) => sum+g.changes,0),maxSteps:Math.max(...games.flatMap(g => g.steps))};
}

async function main() {
  fs.mkdirSync(dir,{recursive:true});
  const workers = Math.min(24,os.availableParallelism());
  const exclude = ["./p5-own/seeds.json","./p5-own-paired/seeds.json","./p5-capacity/seeds.json",
    "../audit/p5-own-fresh-seeds.json","../audit/p5-adjacent-seeds.json"].flatMap(file => Object.values(require(file)).flat());
  const seeds = freshSeeds(0x6104cafe,192,exclude);
  const splits = {train:seeds.slice(0,48),validation:seeds.slice(48,64),
    unrestricted:seeds.slice(64,128),matches:seeds.slice(128)};
  const data = (await runSeedShards(__filename,seeds.slice(0,64).map((seed,index) => ({seed,index})),workers)).flat();
  const select = split => data.filter(r => splits[split].includes(r.seed));
  const model = {}, diagnosis = {};
  for (const n of [2,3,4]) {
    const train = pairs(select("train"),n), valid = pairs(select("validation"),n);
    const fitted = fit(train,valid,"linear",r => r.gap);
    model[n] = fitted.model;
    diagnosis[n] = {trainPairs:train.length,validationPairs:valid.length,epoch:fitted.report.bestEpoch,
      validationMSE:fitted.report.bestLoss,zeroGapMSE:mean(valid.map(r => r.gap**2)),
      teacherAgreement:teacherAgreement(select("validation").filter(r => r.n === n),model[n])};
  }
  const save = (name,value) => fs.writeFileSync(path.join(dir,name),JSON.stringify(value)+"\n");
  fs.writeFileSync(path.join(dir,"positions.json.gz"),gzipSync(JSON.stringify(data)));
  save("model.json",model);
  const sources = {base:hash(base),paired:hash(paired),fourPlayer:hash(require("./p5-capacity/models.json")),
    teacher:hash(require("./l6-local/model.json")),opponent:hash(opponent)};
  save("fit.json",{splits,sources,modelHash:hash(model),dataHash:hash(data),diagnosis});
  console.log("Frozen student",hash(model),"positions",data.length);
  for (const split of ["unrestricted","matches"]) {
    const jobs = splits[split].map(seed => ({seed,model,restrictPhase:split === "matches"}));
    const groups = await runSeedShards(__filename,jobs,workers);
    const summary = Object.fromEntries([2,3,4].map(n => [n,summarize(groups,n)]));
    save(split+".json",{modelHash:hash(model),summary,groups});
    console.log(split,JSON.stringify(summary));
  }
}
if (require.main === module) {
  if (isMainThread) main().catch(error => {console.error(error);process.exitCode=1;});
  else (async () => {
    const results = [];
    for (const job of workerData) results.push(await (job.model ? matches(job) : collect(job)));
    parentPort.postMessage(results);
  })().catch(error => {throw error;});
}
