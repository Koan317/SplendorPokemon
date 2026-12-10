const assert=require("node:assert/strict");
const sim=require("../../game.simulation.cjs");
const {reference,sampleWorld}=require("../l6-public-student.cjs");
const {inspectDecks}=require("../l6-diagnostic/position.cjs");
const {finish}=require("../l4-oracle/position.cjs");
const {randomSource}=require("../random-legal.cjs");
const l3=sim.createValueScorer(require("../p4-paired/l3.json"),2);

async function fixedReview(job,progress) {
  const {seat,seed,round,k,phase}=job, levels=[2,2,2];
  levels[seat]=3;
  const board=sim.createSimulation(3,seed);
  const random=randomSource(seed^Math.imul(seat+12,0x9e3779b9));
  let fixed,control,seen=0;
  const end=await sim.runSimulation(board,{levels,maxActions:600,scorer(input) {
    if(input.difficulty!==3) return l3(input);
    const here=board.turn<=3?0:board.turn<=12?1:2;
    const takeFixed=board.turn===round&&!fixed;
    const takeControl=here===phase && input.actions.length>1 && random()<1/++seen;
    if(takeFixed||takeControl) {
      const location={input,decks:structuredClone(board.decks),step:board.history.length};
      if(takeFixed) fixed=location;
      if(takeControl) control=location;
    }
    return reference(input);
  },onDecision:(_,r)=>assert.equal(r.reason,"scored")});
  assert.equal(end.reason,"terminal");
  async function measure(location) {
    if(!location) return {status:"unreached"};
    const {input,step,decks}=location;
    const ids=Array.from(input.actions,a=>a.id);
    const order=Array.from(reference(input)).sort((a,b)=>b.value-a.value).map(r=>ids.indexOf(r.id));
    const anchor=order[0];
    assert.equal(ids[anchor],board.history[step].id);
    const actual=sim.createSimulation(3,seed);
    for(const ev of input.observation.history) assert.deepEqual(JSON.stringify(sim.applyGameAction(actual,ev.id)),JSON.stringify(ev));
    assert.deepEqual(JSON.stringify(actual.decks),JSON.stringify(decks));
    const decksAudit={};
    function sample(i) {
      const w=sampleWorld(input,job.worldStart+i), digest=inspectDecks(actual,w,input);
      for(const [tier,t] of Object.entries(digest)) {
        const bucket=decksAudit[tier] ||= {expected:t.expected,actual:t.actual,actualId:t.actualId,remaining:t.remaining,lower:0,draws:0,topCounts:{}};
        bucket.lower+=t.sampled;bucket.draws++;
        bucket.topCounts[t.sampledId]=(bucket.topCounts[t.sampledId]||0)+1;
      }
      return w;
    }
    if(ids.length===1) {
      for(let i=0;i<2*k;i++) sample(i);
      return {status:"forced",step,ids,actualGain:0,sampledGain:0,decksAudit};
    }
    const search=[],wins=ids.map(()=>0);
    for(let i=0;i<k;i++) {
      const w=sample(i),results=[];
      for(const [col,id] of ids.entries()) {
        const outcome=await finish(w,id,seat,levels);
        results.push(outcome);wins[col]+=Number(outcome[0]===seat);
      }
      search.push(results);progress?.(1);
    }
    const chosen=order.reduce((a,b)=>wins[a]>=wins[b]?a:b);
    async function pair(w) {
      const base=await finish(w,ids[anchor],seat,levels);
      return [base,chosen===anchor?base:await finish(w,ids[chosen],seat,levels)];
    }
    const validation=[];
    for(let i=k;i<2*k;i++) {validation.push(await pair(sample(i)));progress?.(1);}
    const original=await pair(actual);
    assert.deepEqual(original[0],[end.winner,board.history.length]);
    const gain=p=>Number(p[1][0]===seat)-Number(p[0][0]===seat);
    return {status:"compared",step,ids,anchor,chosen,search,validation,original,decksAudit,
      actualGain:gain(original),sampledGain:validation.reduce((sum,p)=>sum+gain(p),0)/k};
  }
  const primary=await measure(fixed);
  const reservoir=fixed && control && fixed.step===control.step ? primary : await measure(control);
  return {...job,endRound:board.turn,sourceWinner:end.winner,seen,primary,reservoir};
}
module.exports={fixedReview};
