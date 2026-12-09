// Evaluate the acting seat after each legal action, using only the supplied L4 view.
const OWN_FEATURES = ["bias","round","seat","pointLead","discountLead","earlyDiscountLead",
  "colorBreadth","tokenStock","wild","overflow","bestCapture","captureBreadth",
  "bestReserved","evolutionAccess","leadNearFinish","stackLead","reserveCount"];

function projectOwnAction(board, action) {
  const seat = board.currentPlayerIndex;
  const p = board.players[seat];
  const players = board.players.slice();
  players[seat] = {...p,hand:p.hand.slice(),reserved:p.reserved.slice(),tokens:p.tokens.slice()};
  const slots = {...board.market.slotsByLevel};
  if (action.source === "market") slots[action.level] = slots[action.level].slice();
  const next = {...board,players,tokenPool:board.tokenPool.slice(),perTurn:{...board.perTurn},
    market:{slotsByLevel:slots},decks:{},history:[]};
  applyGameAction(next,action.id);
  return next;
}

function ownOpportunities(player,market,discount) {
  let best = 0, second = 0, third = 0, reserved = 0, evolution = 0;
  for (const card of [...market,...player.reserved]) {
    let missing = 0, concentrated = 0;
    for (const cost of card.cost) {
      const color = cost.ball_color;
      const short = color === 5 ? cost.number : Math.max(0,cost.number-player.tokens[color]-discount[color]);
      missing += short;
      concentrated = Math.max(concentrated,short);
    }
    const wild = player.tokens[5]+discount[5];
    const distance = Math.max(0,(missing-wild)/3,(concentrated-wild)/2);
    const reward = card.reward?.number || 0;
    const value = (card.point+reward)/(1+distance)**2;
    if (value > best) { third=second; second=best; best=value; }
    else if (value > second) { third=second; second=value; }
    else third=Math.max(third,value);
    if (player.reserved.includes(card)) reserved=Math.max(reserved,value);
    for (const base of player.hand) {
      if (base.evolution?.name !== card.name) continue;
      const cost = base.evolution.cost;
      const normal = cost.ball_color === 5 ? 0 : player.tokens[cost.ball_color]+discount[cost.ball_color];
      const shortage = Math.max(0,cost.number-normal-wild);
      evolution = Math.max(evolution,(card.point-base.point+reward)/(1+shortage));
    }
  }
  return [best/5,(second+third)/10,reserved/5,evolution/5];
}

function ownActionRows(input) {
  const board = publicCounterfactualBoard(input);
  const seat = board.currentPlayerIndex;
  const rivals = board.players.filter((_,i) => i !== seat);
  const rivalPoints = Math.max(...rivals.map(totalTrophiesOfPlayer));
  const sum = values => values.reduce((a,b) => a+b,0);
  const rivalDiscount = Math.max(...rivals.map(p => sum(rewardBonusesOfPlayer(p))));
  const rivalStacks = Math.max(...rivals.map(penaltyHandCount));
  return input.actions.map(action => {
    const next = projectOwnAction(board,action);
    const player = next.players[seat];
    const discount = rewardBonusesOfPlayer(player);
    const points = totalTrophiesOfPlayer(player);
    const pointLead = (points-rivalPoints)/18;
    const discountLead = (sum(discount)-rivalDiscount)/10;
    const urgency = Math.min(1,Math.max(points,rivalPoints)/18);
    const stock = totalTokensOfPlayer(player);
    const access = ownOpportunities(player,Object.values(next.market.slotsByLevel).flat().filter(Boolean),discount);
    const x = [1,board.turn/30,seat/(board.players.length-1),pointLead,discountLead,
      (1-urgency)*discountLead,discount.filter(v => v>0).length/5,Math.min(stock,10)/10,
      player.tokens[5]/5,Math.max(0,stock-10)/3,...access,urgency*pointLead,
      (penaltyHandCount(player)-rivalStacks)/5,player.reserved.length/3];
    return {id:action.id,x,terminalWin:next.victoryResolved ? Number(rankPlayers(next)[0].index===seat) : null};
  });
}

function createOwnValueScorer(model) {
  if (model?.version !== 1 || model.difficulty !== 3 || JSON.stringify(model.features) !== JSON.stringify(OWN_FEATURES) ||
      ![2,3,4].every(n => Array.isArray(model.weights?.[n]) && model.weights[n].length === OWN_FEATURES.length &&
        model.weights[n].every(Number.isFinite))) throw new RangeError("Invalid L4 own value model");
  const weights = Object.fromEntries([2,3,4].map(n => [n,model.weights[n].slice()]));
  return input => ownActionRows(input).map(row => ({id:row.id,
    value:row.terminalWin ?? valueProbability(weights[input.observation.playerCount],row.x)}));
}
