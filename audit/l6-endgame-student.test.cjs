const test=require("node:test");
const assert=require("node:assert/strict");
const {createHash}=require("node:crypto");
const sim=require("../game.simulation.cjs");
const {features,actionRows,createEndgameStudent}=require("../training/l6-endgame-policy.cjs");
const {fit}=require("../training/l6-endgame-fit.cjs");
const {createTeacher}=require("../training/l6-search.cjs");
const model=require("../training/l6-endgame-student/model.json");
const report=require("../training/l6-endgame-student/report.json");

test("unknown outcomes contribute no gradient even with extreme features",()=>{
  const rows=[1,0].map(label=>({label,x:features.map((_,i)=>i===0 ? label : 0)}));
  const p={eligible:true,mixed:true,rows};
  const reference=fit([p]);
  const unknown={label:null,x:features.map(()=>1000000)};
  assert.deepEqual(fit([{...p,rows:[unknown,...rows]}]),reference);
  assert.ok(reference.weights[0]>0 && reference.weights.every(Number.isFinite));
});

test("entire deck seeds are isolated and endgame accuracy and match results reconcile",()=>{
  const splits=[report.priorTrainingSeeds,...Object.values(report.splits)].flat();
  assert.equal(new Set(splits).size,splits.length);
  assert.equal(report.modelHash,createHash("sha256").update(JSON.stringify(model)).digest("hex"));
  for (const [result,seeds] of [[report.training,[...report.priorTrainingSeeds,...report.splits.extraTrain]],
    [report.test,report.splits.test]]) {
    const allowed=new Set(seeds);
    assert.ok(result.positions.every(p=>allowed.has(p.seed)));
    const mixed=result.positions.filter(p=>p.mixed);
    assert.equal(result.mixed,mixed.length);
    for (const [name,key] of [["reference","referenceLabel"],["student","label"]]) {
      assert.deepEqual(result[name],[1,0,null].map(label=>mixed.filter(p=>p[key]===label).length));
    }
  }
  assert.deepEqual(report.duel.games.map(g=>g.seed),report.splits.matches);
  let wins=0;
  for (const {games} of report.duel.games) {
    assert.deepEqual(games.map(g=>g.seat),[0,1]);
    for (const g of games) {
      assert.ok(g.steps>0 && g.steps<=600 && [0,1].includes(g.winner));
      wins+=Number(g.winner===g.seat);
    }
  }
  assert.equal(wins,report.duel.wins);
});

test("saved weights replay the training mistakes legally with no oracle or mutation, and preserve the opening",()=>{
  const oracle=require("./l6-endgame.json");
  const student=createEndgameStudent(model), fixed=createTeacher(require("../training/l6-local/model.json"),4);
  const opening=sim.createSimulation(2,113);
  assert.equal(actionRows(opening).length,0);
  assert.equal(student(opening),fixed(opening));
  for (const seed of [934397336,849258677]) {
    const p=report.training.positions.find(p=>p.seed===seed && p.phase==="preceding");
    const record=oracle.games.find(g=>g.seed===seed);
    const board=sim.createSimulation(2,seed);
    for (const id of record.trajectory.slice(0,p.step)) sim.applyGameAction(board,id);
    const before=JSON.stringify(board);
    const rows=actionRows(board);
    assert.deepEqual(rows.map(r=>r.id),Array.from(sim.enumerateActions(board),a=>a.id));
    assert.ok(rows.every(r=>r.x.length===features.length && r.x.every(Number.isFinite)));
    assert.equal(student(board),p.id);
    assert.equal(JSON.stringify(board),before);
  }
});
