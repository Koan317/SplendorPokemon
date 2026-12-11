const sim = require("../../game.simulation.cjs");
const {pickRule} = require("../shallow-rules/policy.cjs");
const {points} = require("../development-path/search.cjs");

// Return a legal, visible witness. An exhausted placeholder deck leaves a market
// slot empty after removal; no newly revealed card can enter this certificate.
function witness(board,first) {
  if (["return","end","skip"].includes(first.type)) return null;
  const seat = board.currentPlayerIndex;
  const next = sim.simulateGameAction(board,first.id);
  if (points(next,seat)>=18) return [first.id];
  if (next.currentPlayerIndex!==seat || next.victoryResolved) return null;
  for (const second of sim.enumerateActions(next)) {
    if (second.type!=="buy" && second.type!=="evolve") continue;
    const player = next.players[seat];
    const card = second.source==="reserved" ? player.reserved[second.slot] : next.market.slotsByLevel[second.level][second.slot];
    const base = player.hand.find(c=>c.id===second.baseId);
    if (points(next,seat)+card.point-(base?.point ?? 0)<18) continue;
    return [first.id,second.id];
  }
  return null;
}

async function decide(input) {
  const base = await pickRule("R4",input);
  const o = input.observation, self = o.players.find(p=>p.isSelf);
  const unchanged = {id:base.id,original:base.id,line:null};
  if (self.trophies>=18 || o.perTurn.returning) return unchanged;
  const visible = [...Object.values(o.market).flat().filter(Boolean),...self.reserved];
  const maxPoints = Math.max(0,...visible.map(c=>c.point));
  const slots = Number(!o.perTurn.primaryAction)+Number(!o.perTurn.evolved);
  if (self.trophies+slots*maxPoints<18) return unchanged;
  // Both projections contain the same public players and market. The shared
  // constructor requires the L4 difficulty tag; the supplied observation stays R4's.
  const board = sim.publicCounterfactualBoard({...input,difficulty:3});
  const baseAction = input.actions.find(a=>a.id===base.id);
  const baseLine = witness(board,baseAction);
  if (baseLine) return {...unchanged,line:baseLine};
  const lines = new Map();
  for (const a of input.actions) {
    if (a.id===base.id) continue;
    const line = witness(board,a);
    if (line) lines.set(a.id,line);
  }
  if (!lines.size) return unchanged;
  const allowed = input.actions.filter(a=>lines.has(a.id));
  const pick = await pickRule("R4",{...input,actions:allowed});
  return {id:pick.id,original:base.id,line:lines.get(pick.id)};
}
module.exports = {decide};
