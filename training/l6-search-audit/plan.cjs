const assert=require("node:assert/strict");
const {manifest,hash}=require("../l4-oracle/protocol.cjs");
const corpus=require("../../audit/l6-endgame.json");
const provenance=require("../l6-endgame-student/report.json");
const model=require("../l6-local/model.json");

const readiness={mixedSeeds:20,rescueSeeds:5,spoilSeeds:5};
function plan(smoke) {
  const base=manifest(smoke);
  assert.equal(hash(JSON.stringify(corpus)),provenance.sourceHash);
  assert.equal(hash(JSON.stringify(model)),corpus.modelHash);
  const known=new Set(provenance.priorTrainingSeeds);
  assert.ok(corpus.games.every(g=>known.has(g.seed)));
  const games=smoke?[
    corpus.games.find(g=>g.l6Seat!==null && g.positions.some(p=>p.phase==="final"&&p.visited<100)),
    corpus.games.find(g=>g.l6Seat===null && g.positions.some(p=>p.phase==="preceding") && g.positions.every(p=>p.visited<500))
  ]:corpus.games;
  const earlierLimits={nodes:smoke?8:12000,depth:smoke?2:24,entryPlies:3,extraRound:true};
  const tasks=games.map((game,index)=>({job:{index,split:"inventory",n:2,seed:game.seed,l6Seat:game.l6Seat},
    game,profileSteps:[],earlierLimits,extendEarlier:game.l6Seat===null && game.positions.some(p=>p.phase==="preceding")}));
  // Choose profiling roots without using proof labels, estimates or baseline picks.
  for (const phase of smoke?["final","earlier"]:["final","trigger","preceding","earlier"]) {
    const candidates=tasks.flatMap(t=>{
      const steps=phase==="earlier" && t.extendEarlier?["earlier"]:t.game.positions.filter(p=>p.phase===phase).map(p=>p.step);
      return steps.map(step=>({t,step,key:hash([phase,t.job.seed,t.job.l6Seat,step].join("/"))}));
    }).sort((a,b)=>a.key.localeCompare(b.key));
    const selected=new Set();
    for (const {t,step} of candidates) {
      if (selected.has(t.job.seed)) continue;
      t.profileSteps.push(step); selected.add(t.job.seed);
      if (selected.size===(smoke?1:8)) break;
    }
  }
  const config={profile:smoke?"smoke":"formal",sourceDigest:provenance.sourceHash,readiness,earlierLimits,archiveLimits:corpus.limits,
    selection:"All positions from the archived two-seat prior-training trajectories. Never consume a fresh acceptance seed.",
    profileSelection:"Lowest SHA256(phase/seed/L6seat/step) with distinct seeds per phase; at most 8 per phase.",
    earlier:"Same seat as preceding, first multi-action pre-primary decision one round earlier, if reached. See earlierLimits.",
    jobs:tasks.map(t=>({...t.job,profileSteps:t.profileSteps,extendEarlier:t.extendEarlier}))};
  const file="training/l6-local/model.json";
  const models={l3:base.models.l3,l6:{file,sha256:base.sources[file]}};
  const identity={config,sources:base.sources,models,node:base.node};
  return {tasks,identity:{...identity,signature:hash(JSON.stringify(identity)),hardware:base.hardware,commit:base.commit}};
}
module.exports={plan,readiness};
