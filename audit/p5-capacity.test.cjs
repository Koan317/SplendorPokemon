const test=require("node:test");
const assert=require("node:assert/strict");
const sim=require("../game.simulation.cjs");
const {createHash}=require("node:crypto");
const {base,paired,incumbent,seeds,collectGame}=require("../training/p5-capacity-data.cjs");

test("Enlarged action rows preserve frozen L4 ordering, public visibility and terminal decisions", () => {
  for (const n of [2,3,4]) {
    const game=sim.createSimulation(n,seeds.train[0]);
    const view=() => sim.prepareDecision(game,3).input;
    const before=JSON.stringify(game);
    const all=sim.capacityChoices(view(),base,paired,Infinity);
    assert.deepEqual(all.scores,incumbent(view()));
    assert.equal(all.options.length,view().actions.length);
    const short=sim.capacityChoices(view(),base,paired,3);
    assert.deepEqual(short.options,all.options.slice(0,3));
    assert.equal(all.anchor.id,short.anchor.id);
    assert.equal(JSON.stringify(game),before);
    for (const deck of Object.values(game.decks)) deck.reverse();
    assert.deepEqual(sim.capacityChoices(view(),base,paired,Infinity),all);
    game.currentPlayerIndex=n-1;
    game.endTriggered=true;
    game.endTriggerTurn=game.turn;
    game.perTurn={primaryAction:"take3",evolved:true};
    game.players[n-1].hand=[{id:"fixture",point:3,cost:[]}];
    assert.equal(sim.capacityChoices(view(),base,paired,Infinity).scores.find(s => s.id==="end").value,1);
  }
});

test("Both utility functions can promote a move beyond third place only when admitted", () => {
  const input=sim.prepareDecision(sim.createSimulation(3,seeds.train[0]),3).input;
  const {options,scores}=sim.capacityChoices(input,base,paired,Infinity);
  const size=sim.capacityFeatures.length;
  for (const kind of ["linear","network"]) {
    let found=false;
    for (let feature=0;feature<size && !found;feature++) for (const sign of [-1,1]) {
      const weights=Array(size).fill(0);
      weights[feature]=sign;
      const m={kind,mean:Array(size).fill(0),scale:Array(size).fill(1),weights};
      if (kind==="network") Object.assign(m,{hidden:Array.from({length:8},() => weights),
        output:Array(8).fill(0.25),bias:Array(8).fill(0)});
      const models={2:m,3:m,4:m};
      const decision=scope => sim.createCapacityScorer(models,base,paired,scope)(input);
      const chosen=decision(Infinity).reduce((a,b) => b.value>a.value ? b : a);
      if (options.find(o => o.id===chosen.id).rank<=3) continue;
      const short=decision(3);
      assert.deepEqual(short.map(s => s.id),scores.map(s => s.id));
      assert.equal(short.find(s => s.id===chosen.id).value,scores.find(s => s.id===chosen.id).value);
      found=true;
      break;
    }
    assert.ok(found,kind);
  }
});

test("Independent coverage probe replays the reference and the alternative terminal labels", async () => {
  const seed=seeds.probe[0];
  const rows=await collectGame(seed,3,0);
  assert.ok(rows.some(r => r.rank>=4));
  // All 12 reference rows for this seed, from the frozen probe in 1901246.
  assert.equal(createHash("sha256").update(JSON.stringify(rows)).digest("hex"),
    "2b79158768af1853683919b2aa97a31cb1304821ff28e0f2a553a4bd0bfc43e9");
});
