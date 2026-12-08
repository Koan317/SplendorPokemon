// ========== 6) 规则工具 ==========
function currentPlayer(){ return state.players[state.currentPlayerIndex]; }

function totalTokensOfPlayer(p){
  return p.tokens.reduce((a,b)=>a+b,0);
}

function rewardBonusesOfPlayer(p){
  const bonus = [0,0,0,0,0,0];
  p.hand.forEach(card => {
    if (!card) return;
    const r = card.reward;
    if (r && r.ball_color >= 0 && r.ball_color < bonus.length){
      bonus[r.ball_color] += Number(r.number) || 0;
    }
  });
  return bonus;
}

function getStackedCards(card){
  return card?.underCards || card?.stackedCards || card?.consumedCards || [];
}

function flattenHandCards(p, includeStacked = false){
  const collected = [];
  function collect(card){
    if (!card) return;
    collected.push(card);
    if (includeStacked){
      getStackedCards(card).forEach(collect);
    }
  }
  p.hand.forEach(collect);
  return collected;
}

function totalTrophiesOfPlayer(p){
  return flattenHandCards(p).reduce((sum, c)=>sum + (c.point > 0 ? c.point : 0), 0);
}

function penaltyHandCount(p){
  return Math.max(0, flattenHandCards(p, true).length - flattenHandCards(p, false).length);
}

function trophyCardCount(p){
  return flattenHandCards(p, false).length;
}

function canTakeTwoSame(color){
  return state.tokenPool[color] >= 4;
}

function canAfford(p, card){
  // 紫色大师球可当万能：支付时先用对应色，不够再用紫；奖励视为永久折扣
  const need = [0,0,0,0,0,0];
  for (const item of card.cost){
    if (item.ball_color >= 0 && item.ball_color <= 5){
      need[item.ball_color] += item.number;
    }
  }

  const bonus = rewardBonusesOfPlayer(p);
  const tokens = [...p.tokens];
  let purplePool = tokens[5] + bonus[5];

  for (let c=0;c<5;c++){
    let required = need[c];
    const useBonus = Math.min(bonus[c], required);
    required -= useBonus;

    const useToken = Math.min(tokens[c], required);
    tokens[c] -= useToken;
    required -= useToken;

    if (required > 0){
      purplePool -= required;
      if (purplePool < 0) return false;
    }
  }

  const purpleCost = need[5];
  purplePool -= purpleCost;

  return purplePool >= 0;
}

function payCost(p, card){
  // 按 canAfford 假设可支付
  const { spentTokens } = calculateCardPayment(p, card);
  if (!spentTokens) return;
  spentTokens.forEach((count, color) => {
    if (count > 0){
      p.tokens[color] -= count;
      state.tokenPool[color] += count;
    }
  });
}

function simulatePayCost(p, card){
  return calculateCardPayment(p, card);
}

function calculateCardPayment(p, card){
  if (!card?.cost) return { spentTokens: [0,0,0,0,0,0], masterAsWildcard: false };
  const need = [0,0,0,0,0,0];
  for (const item of card.cost){
    if (item.ball_color >= 0 && item.ball_color <= 5){
      need[item.ball_color] += item.number;
    }
  }

  const bonus = rewardBonusesOfPlayer(p);
  const spent = [0,0,0,0,0,0];
  const tokens = [...p.tokens];
  let purpleBonus = bonus[5];
  let purpleTokens = tokens[5];
  let usedPurpleForColors = false;

  for (let c=0;c<5;c++){
    let required = need[c];
    const useBonus = Math.min(bonus[c], required);
    required -= useBonus;

    const useToken = Math.min(tokens[c], required);
    tokens[c] -= useToken;
    spent[c] += useToken;
    required -= useToken;

    if (required > 0){
      const usePurpleBonus = Math.min(purpleBonus, required);
      purpleBonus -= usePurpleBonus;
      required -= usePurpleBonus;

      const usePurpleToken = Math.min(purpleTokens, required);
      purpleTokens -= usePurpleToken;
      spent[5] += usePurpleToken;
      if (usePurpleToken > 0) usedPurpleForColors = true;
      required -= usePurpleToken;
    }
  }

  let purpleRequired = need[5];
  const usePurpleBonus = Math.min(purpleBonus, purpleRequired);
  purpleBonus -= usePurpleBonus;
  purpleRequired -= usePurpleBonus;

  if (purpleRequired > 0){
    const usePurpleToken = Math.min(purpleTokens, purpleRequired);
    purpleTokens -= usePurpleToken;
    spent[5] += usePurpleToken;
  }

  const masterAsWildcard = usedPurpleForColors;

  return { spentTokens: spent, masterAsWildcard };
}

function canAffordEvolution(p, card){
  const evoCost = card?.evolution?.cost;
  if (!evoCost || evoCost.ball_color === undefined || evoCost.number === undefined) return false;
  const color = evoCost.ball_color;
  const need = evoCost.number;
  if (color < 0 || color >= p.tokens.length) return false;
  const bonus = rewardBonusesOfPlayer(p);

  if (color === Ball.master_ball){
    const purplePool = p.tokens[Ball.master_ball] + bonus[Ball.master_ball];
    return purplePool >= need;
  }

  let remaining = need;
  const useBonus = Math.min(bonus[color], remaining);
  remaining -= useBonus;

  const useTokens = Math.min(p.tokens[color], remaining);
  remaining -= useTokens;

  if (remaining <= 0) return true;

  const purplePool = p.tokens[Ball.master_ball] + bonus[Ball.master_ball];
  return purplePool >= remaining;
}

function payEvolutionCost(p, card){
  const { spentTokens } = calculateEvolutionPayment(p, card);
  if (!spentTokens) return;
  spentTokens.forEach((count, color) => {
    if (count > 0){
      p.tokens[color] -= count;
      state.tokenPool[color] += count;
    }
  });
}

function simulatePayEvolutionCost(p, card){
  return calculateEvolutionPayment(p, card);
}

function calculateEvolutionPayment(p, card){
  const evoCost = card?.evolution?.cost;
  if (!evoCost) return { spentTokens: [0,0,0,0,0,0], masterAsWildcard: false };
  const color = evoCost.ball_color;
  let remaining = evoCost.number;
  const bonus = rewardBonusesOfPlayer(p);
  const spent = [0,0,0,0,0,0];
  const tokens = [...p.tokens];
  let masterAsWildcard = false;

  if (color !== Ball.master_ball){
    const useBonus = Math.min(bonus[color], remaining);
    remaining -= useBonus;

    const spendColor = Math.min(tokens[color], remaining);
    tokens[color] -= spendColor;
    spent[color] += spendColor;
    remaining -= spendColor;
  }

  if (remaining > 0){
    const spendPurpleBonus = Math.min(bonus[Ball.master_ball], remaining);
    remaining -= spendPurpleBonus;
  }

  if (remaining > 0){
    const spendPurple = Math.min(tokens[Ball.master_ball], remaining);
    tokens[Ball.master_ball] -= spendPurple;
    spent[Ball.master_ball] += spendPurple;
    if (color !== Ball.master_ball && spendPurple > 0) masterAsWildcard = true;
  }

  return { spentTokens: spent, masterAsWildcard };
}

function isRareOrLegend(card){
  return card?.level >= 4;
}

function isAiPlayer(playerIndex){
  const player = state.players[playerIndex];
  return getPlayerAiLevel(player, playerIndex) !== DISABLED_AI_LEVEL;
}

function shouldConfirmMasterBallForBuy(playerIndex, card){
  if (!card) return false;
  if (isAiPlayer(playerIndex)) return false;
  const p = state.players[playerIndex];
  if (!p) return false;
  const { spentTokens, masterAsWildcard } = simulatePayCost(p, card);
  const spentMaster = spentTokens[Ball.master_ball];

  if (isRareOrLegend(card)) return spentMaster >= 2 && masterAsWildcard;

  if (masterAsWildcard && spentMaster > 0) return true;
  return spentTokens[Ball.master_ball] > 0 && needsMasterAsWildcardForCard(p, card);
}

function shouldConfirmMasterBallForEvolution(playerIndex, card){
  if (!card) return false;
  if (isAiPlayer(playerIndex)) return false;
  const evoCost = card?.evolution?.cost;
  if (!evoCost) return false;
  if (evoCost.ball_color === Ball.master_ball) return false;
  const p = state.players[playerIndex];
  if (!p) return false;
  const { spentTokens, masterAsWildcard } = simulatePayEvolutionCost(p, card);
  if (masterAsWildcard && spentTokens[Ball.master_ball] > 0) return true;
  return spentTokens[Ball.master_ball] > 0 && needsMasterAsWildcardForEvolution(p, card);
}

function needsMasterAsWildcardForCard(p, card){
  const need = [0,0,0,0,0];
  for (const item of card.cost || []){
    if (item.ball_color >= 0 && item.ball_color <= 4){
      need[item.ball_color] += item.number;
    }
  }
  const bonus = rewardBonusesOfPlayer(p);
  for (let c=0;c<5;c++){
    let required = need[c];
    required -= Math.min(bonus[c], required);
    required -= Math.min(p.tokens[c], required);
    if (required > 0) return true;
  }
  return false;
}

function needsMasterAsWildcardForEvolution(p, card){
  const evoCost = card?.evolution?.cost;
  if (!evoCost || evoCost.ball_color === undefined || evoCost.number === undefined) return false;
  if (evoCost.ball_color === Ball.master_ball) return false;

  const color = evoCost.ball_color;
  const bonus = rewardBonusesOfPlayer(p);
  let required = evoCost.number;
  required -= Math.min(bonus[color], required);
  required -= Math.min(p.tokens[color], required);
  return required > 0;
}

function cleanStackData(card){
  if (!card) return card;
  const clone = { ...card };
  delete clone.stackedCards;
  delete clone.underCards;
  delete clone.consumedCards;
  return clone;
}

function replaceWithEvolution(player, baseCard, evolvedTemplate){
  const idx = player.hand.findIndex(c => c.id === baseCard.id);
  if (idx < 0) return;

  const existingStack = getStackedCards(baseCard);
  const stack = [...existingStack.map(cleanStackData), cleanStackData(baseCard)];
  const evolved = { ...evolvedTemplate, stackedCards: stack };

  player.hand.splice(idx, 1, evolved);
  return evolved;
}

function canReserveAnyCard(p){
  if (!p) return false;
  if (p.reserved.length >= 3){
    return state.tokenPool[Ball.master_ball] > 0;
  }
  return hasReservableMarketCard();
}

function canBuyAnyCard(p){
  if (!p) return false;
  if (p.reserved.some(card => card && canAfford(p, card))) return true;
  return marketCardsByLevels().some(({ card }) => card && canAfford(p, card));
}

function canEvolveAnyCard(p){
  if (!p) return false;
  const candidates = [
    ...marketCardsByLevels().map(({ card }) => card),
    ...p.reserved,
  ];
  for (const marketCard of candidates){
    if (!marketCard) continue;
    const bases = p.hand.filter(c => c?.evolution?.name === marketCard.name);
    if (!bases.length) continue;
    if (bases.some(c => canAffordEvolution(p, c))) return true;
  }
  return false;
}

function getActionAvailability(){
  const player = currentPlayer();
  const hasDifferent = BALL_KEYS.some((_, idx) => idx !== Ball.master_ball && state.tokenPool[idx] > 0);
  const hasSame = BALL_KEYS.some((_, idx) => idx !== Ball.master_ball && canTakeTwoSame(idx));
  const reserveAvailable = canReserveAnyCard(player);
  const buyAvailable = canBuyAnyCard(player);
  const evolveAvailable = !state.perTurn?.evolved && canEvolveAnyCard(player);

  return {
    take3: hasDifferent,
    take2: hasSame,
    reserve: reserveAvailable,
    buy: buyAvailable,
    evolve: evolveAvailable,
    endTurn: !!state.perTurn.primaryAction || state.victoryResolved,
  };
}

function canCurrentPlayerBuyCardNow(card){
  const player = currentPlayer();
  if (!player || !card) return false;
  if (state.victoryResolved) return false;
  if (hasTakenPrimaryAction()) return false;
  return canAfford(player, card);
}

function canCurrentPlayerBuyReservedCard(card, ownerIndex){
  if (ownerIndex !== state.currentPlayerIndex) return false;
  return canCurrentPlayerBuyCardNow(card);
}

function canCurrentPlayerEvolveCard(card){
  const player = currentPlayer();
  if (!player || !card?.evolution) return false;
  if (state.victoryResolved || state.perTurn?.evolved) return false;
  if (!canAffordEvolution(player, card)) return false;

  const targetName = card.evolution.name;
  if (!targetName) return false;

  const candidates = [
    ...marketCardsByLevels().map(({ card }) => card),
    ...player.reserved,
  ];

  return candidates.some(c => c?.name === targetName);
}
