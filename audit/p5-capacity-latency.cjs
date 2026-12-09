const fs=require("node:fs");
const path=require("node:path");
const os=require("node:os");
const assert=require("node:assert/strict");
const sim=require("../game.simulation.cjs");
const {variants,makeScorer}=require("./p5-capacity-matches.cjs");
const {incumbent,seeds}=require("../training/p5-capacity-data.cjs");
const l3=sim.createValueScorer(require("../training/p4-paired/l3.json"),2);

async function snapshots() {
  const views=[];
  for (const [i,seed] of seeds.probe.slice(0,8).entries()) for (const n of [2,3,4]) {
    const game=sim.createSimulation(n,seed);
    const levels=Array(n).fill(2);
    levels[i%n]=3;
    const taken=new Set();
    const result=await sim.runSimulation(game,{levels,maxActions:600,scorer(input) {
      if (input.difficulty===2) return l3(input);
      const phase=game.turn<=3 ? "opening" : game.turn<=12 ? "middle" : "late";
      if (input.actions.length>=4 && !taken.has(phase)) {
        views.push(input);
        taken.add(phase);
      }
      return incumbent(input);
    }});
    assert.equal(result.reason,"terminal");
  }
  return views;
}

async function main() {
  const views=await snapshots();
  const scoring=variants.map(name => makeScorer(name));
  const samples=Object.fromEntries(variants.map(name => [name,[]]));
  for (const score of scoring) for (const view of views) score(view);
  for (let rep=0;rep<5;rep++) for (const view of views) for (let j=0;j<variants.length;j++) {
    const i=(rep+j)%variants.length;
    const start=performance.now();
    scoring[i](view);
    samples[variants[i]].push(performance.now()-start);
  }
  const latency={};
  for (const [name,values] of Object.entries(samples)) {
    values.sort((a,b) => a-b);
    latency[name]={calls:values.length,median:values[Math.ceil(values.length*0.5)-1],
      p95:values[Math.ceil(values.length*0.95)-1]};
  }
  const report={node:process.version,cpu:os.cpus()[0].model,views:views.length,latency};
  fs.writeFileSync(path.join(__dirname,"p5-capacity-latency.json"),JSON.stringify(report,null,2)+"\n");
  console.log(report);
}
main().catch(error => {console.error(error);process.exitCode=1;});
