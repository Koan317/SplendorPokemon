// Run from the repository with node tests/browser.cjs; CHROME_PATH can select Chromium.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const http = require("node:http");
const os = require("node:os");
const path = require("node:path");
const { execFile } = require("node:child_process");
const { promisify } = require("node:util");
const { pathToFileURL } = require("node:url");
const sim = require("./simulation.cjs");
const root = path.resolve(__dirname, "..");

function snapshot(g) {
  return JSON.stringify([g.turn, g.currentPlayerIndex, g.perTurn, g.endTriggered, g.endTriggerTurn,
    g.victoryResolved, g.tokenPool, g.market, g.decks, g.history, g.historyComplete,
    g.players.map(p => [p.hand,p.reserved,p.tokens,p.aiLevel])]);
}

async function browserScenario(fixture, expected, modelCases, fullGame) {
  const waitFor = async (check, label) => {
    for (let i=0; i<300; i++) {
      if (check()) return;
      await new Promise(resolve => setTimeout(resolve, 20));
    }
    throw Error(label + " seat=" + state.currentPlayerIndex + " round=" + state.turn + " terminal=" + state.victoryResolved + " actions=" + state.history.map(e => e.id));
  };
  const verify = (condition, label) => { if (!condition) throw Error(label); };
  const click = selector => {
    const element = document.querySelector(selector);
    verify(element && !element.disabled, selector);
    element.click();
  };
  const checkStep = async i => {
    await waitFor(() => !pendingAnimation && state.history.length === i+1, "step " + i);
    verify(snapshot(state) === expected[i], "engine parity step " + i);
  };
  try {
    await waitFor(() => !el.playerCountModal.classList.contains("hidden"), "boot");
    el.playerCount.value = "2";
    click("#btnConfirmPlayerCount");
    await waitFor(() => document.querySelectorAll(".player").length === 2, "new game");
    await waitFor(() => document.querySelectorAll(".market-img").length===14 &&
      [...document.querySelectorAll(".market-img,.token-chip img")].every(img=>img.naturalWidth>0), "board art");
    click("#btnAiInfo");
    verify(!el.aiInfoModal.classList.contains("hidden"),"AI help");
    click("#btnCloseAiInfo");
    click(".hand-zone");
    verify(!el.handModal.classList.contains("hidden"),"hand");
    click("#btnCloseHandModal");
    click("#btnCheat");
    click('.cheat-token-row[data-color="0"] .up');
    verify(state.players[0].tokens[0]===1 && state.tokenPool[0]===3,"adjust token");
    click('.cheat-token-row[data-color="0"] .down');
    click("#btnCloseCheat");
    verify(state.players[0].tokens[0]===0 && state.tokenPool[0]===4,"restore token");
    const active = state, before = snapshot(state);
    for (const raw of ["{",JSON.stringify({...makeSavePayload(),currentPlayerIndex:4})]) {
      localStorage.setItem(STORAGE_KEY,raw);
      click("#btnLoad");
      verify(state===active && snapshot(state)===before && ui.errorMessage.includes("损坏"),"reject damaged save");
    }
    click("#btnResetStorage");
    click("#btnLoad");
    verify(!localStorage.getItem(STORAGE_KEY) && ui.errorMessage.includes("没有找到"),"clear save");
    const {getItem,setItem} = Storage.prototype;
    try {
      Storage.prototype.getItem = Storage.prototype.setItem = ()=>{throw Error("storage unavailable");};
      click("#btnLoad");
      verify(ui.errorMessage.includes("读档失败"),"blocked read");
      click("#btnNew");
      click("#btnSaveAndNew");
      verify(ui.errorMessage.includes("存档失败") && el.playerCountModal.classList.contains("hidden") &&
        state===active && snapshot(state)===before,"blocked write keeps original game");
    } finally {
      Object.assign(Storage.prototype,{getItem,setItem});
    }
    click("#btnNew");
    click("#btnSaveAndNew");
    el.playerCount.value = "3";
    click("#btnConfirmPlayerCount");
    await waitFor(()=>state.players.length===3,"three-player game");
    const ai = document.querySelector(".ai-select");
    ai.value = "-1";
    ai.dispatchEvent(new Event("change"));
    verify(state.players[1].aiLevel===-1,"disable AI");
    for (const c of [0,1,2]) click('.token-chip[data-color="'+c+'"]');
    click("#actTake3");
    await waitFor(()=>!pendingAnimation && state.history[0]?.id==="take3:0,1,2","take three");
    click("#actEndTurn");
    await waitFor(()=>!pendingAnimation && state.currentPlayerIndex===1,"manual handoff");
    const card = state.market.slotsByLevel[1][0];
    click('.market-card[data-card-id="'+card.id+'"]');
    click("#actReserve");
    await waitFor(()=>!pendingAnimation && state.players[1].reserved[0]?.id===card.id,"reserve");
    verify(state.players[1].tokens[5]===1 && state.market.slotsByLevel[1][0].id!==card.id,"reserve replacement");
    click("#btnLoad");
    verify(snapshot(state)===before,"saved game after restart");
    applySavePayload(fixture);
    click('.reserve-zone [data-card-id="base"]');
    click("#actBuy");
    click("#btnConfirmMasterBallNo");
    verify(state.history.length === 0, "cancel payment");
    click("#actBuy");
    click("#btnConfirmMasterBallYes");
    await checkStep(0);
    click('.market-card[data-card-id="next"]');
    click("#actEvolve");
    await checkStep(1);
    click("#actEndTurn");
    await checkStep(2);
    click('.token-chip[data-color="0"]');
    click("#actTake2");
    await checkStep(3);
    click("#actEndTurn");
    await checkStep(4);
    click("#btnSave");
    click("#btnLoad");
    verify(ui.tokenReturn?.required === 1, "restore pending return");
    click('.token-return-chip[data-color="0"]');
    click("#btnConfirmTokenReturn");
    await checkStep(5);
    click("#actEndTurn");
    await checkStep(6);
    verify(!el.victoryModal.classList.contains("hidden"), "victory dialog");
    const ended = state.sessionEndedAt;
    applySavePayload(makeSavePayload());
    verify(ended && state.sessionEndedAt===ended && !el.victoryModal.classList.contains("hidden") &&
      el.victoryWinnerName.textContent.includes(rankPlayers(state)[0].player.name),"restore victory and clock");
    click("#btnVictoryConfirm");
    el.playerCount.value = "4";
    click("#btnConfirmPlayerCount");
    await waitFor(()=>state.players.length===4 && !state.victoryResolved && !state.sessionEndedAt,"restart after victory");

    // Legacy save has no history or revision. A stale scheduled AI must not touch the loaded human board.
    const old = JSON.parse(JSON.stringify(fixture));
    delete old.history;
    delete old.historyComplete;
    old.currentPlayerIndex = 1;
    old.players[1].aiLevel = 4;
    old.market.slotsByLevel[1][0].point = 0;
    const legacyCard = old.market.slotsByLevel[2][0];
    legacyCard.src = legacyCard.src.replace("assets/cards/","card_image/");
    applySavePayload(old);
    applySavePayload(fixture);
    await new Promise(resolve => setTimeout(resolve, 700));
    verify(state.revision === 0 && state.currentPlayerIndex === 0, "old scheduled action");
    applySavePayload(old);
    const restoredImage = document.querySelector('.market-card[data-card-id="'+legacyCard.id+'"] img');
    verify(restoredImage?.getAttribute("src") === legacyCard.src.replace("card_image/","assets/cards/"), "legacy art");
    verify(state.historyComplete === false, "legacy history mask");
    const selector = document.querySelector(".ai-select");
    verify(Array.from(selector.options, o => o.value).join(",") === "-1,0,1,2,3", "four AI levels plus off");
    verify(selector.value === "3" && state.players[1].aiLevel === 3 && makeSavePayload().players[1].aiLevel === 3, "legacy L5 to L4");
    await waitFor(() => state.turn === 2 && state.currentPlayerIndex === 0, "AI handoff");
    verify(lastAiDecision.reason === "scored", "migrated L4 model");

    // Recreate P0-04 with normal market sizes, a full reserve and real cards.
    await newGame(2);
    const stuck = makeSavePayload();
    const actor = stuck.players[1];
    stuck.currentPlayerIndex = 1;
    stuck.tokenPool = [0,0,0,0,0,5];
    actor.tokens = [4,4,2,0,0,0];
    stuck.players[0].tokens = [0,0,2,4,4,0];
    for (const level of [1,2,3,4,5]) {
      const key = levelKey(level);
      const cards = [...stuck.market.slotsByLevel[level], ...stuck.decks[key]];
      const costly = cards.filter(c => !canAfford(actor,c));
      const slots = costly.splice(0,level < 4 ? 4 : 1);
      verify(slots.length === (level < 4 ? 4 : 1), "market size");
      if (level === 3) actor.reserved = costly.slice(0,3);
      stuck.market.slotsByLevel[level] = slots;
      stuck.decks[key] = cards.filter(c => !slots.includes(c) && !actor.reserved.includes(c));
    }
    applySavePayload(stuck);
    await waitFor(() => state.turn === 2 && state.currentPlayerIndex === 0, "P0-04 released");
    verify(state.history.map(e => e.type).join(",") === "reserveMaster,end,return,end", "P0-04 actions");
    verify(lastAiDecision.seat === 1 && lastAiDecision.ruleId === "L1.end" &&
      lastAiDecision.actionId === "end", "L1 browser decision trace");
    for (const {board, actionId, scores} of modelCases) {
      applySavePayload(board);
      const {input} = prepareDecision(state,board.players[0].aiLevel);
      const actual = await scoreBrowserAction(input);
      verify(actual.length===scores.length,"published score count");
      for (const [i,s] of scores.entries()) {
        // Chrome and Node can differ in the last bits of Math.exp. The action ID below must match exactly.
        verify(actual[i].id===s.id && Math.abs(actual[i].value-s.value)<=1e-14,
          "published L"+(input.difficulty+1)+" n="+board.players.length+" "+s.id+" expected "+s.value+
          " got "+actual[i].id+" "+actual[i].value);
      }
      await waitFor(() => state.currentPlayerIndex === 1, "model handoff");
      verify(state.history[0].id === actionId && lastAiDecision.reason === "scored", "published policy");
    }
    // Keep the normal scheduler, animations, returns and end-of-round handling.
    applySavePayload(fullGame.start);
    for (let i=0;i<fullGame.moves.length;i++) {
      await waitFor(()=>state.history.length>i,"full game step "+i);
      verify(state.history[i].id===fullGame.moves[i],"full game move "+i);
      verify(["first-legal","scored"].includes(lastAiDecision.reason),"full game policy "+i);
    }
    await waitFor(()=>!pendingAnimation && !el.victoryModal.classList.contains("hidden"),"full game victory");
    verify(snapshot(state)===fullGame.end && rankPlayers(state)[0].index===fullGame.winner,"full game parity");
    document.body.dataset.p2 = "PASS";
  } catch (error) {
    document.body.dataset.p2 = "FAIL " + error.message;
  }
}

async function main() {
  const g = sim.createSimulation(2,317);
  g.players[1].aiLevel = -1;
  g.players[0].tokens = [1,0,0,0,0,1];
  g.players[1].tokens = [0,3,3,3,0,0];
  g.players[0].reserved = [{ id:"base", name:"base", point:18, cost:[{ball_color:0, number:2}],
    reward:{ball_color:1,number:1}, evolution:{name:"next",cost:{ball_color:1,number:1}} }];
  g.market.slotsByLevel[1][0] = {id:"next", name:"next", level:1, point:18, cost:[]};
  const fixture = JSON.stringify(g);
  const expected = [];
  for (const id of ["buy:reserved:0:0:base","evolve:market:1:0:next","end","take2:0","end","return:1,0,0,0,0,0","end"]) {
    sim.applyGameAction(g,id);
    expected.push(snapshot(g));
  }
  const release = process.argv[2]==="--release" ? path.resolve(process.argv[3]) : null;
  const html = fs.readFileSync(path.join(release || root,"index.html"),"utf8");
  const modelCases = [];
  for (const [level,n] of [[1,2],[2,2],[2,3],[2,4],[3,4]]) {
    const board = sim.createSimulation(n,30000);
    board.players[0].aiLevel = level;
    board.players[1].aiLevel = -1;
    const {input} = sim.prepareDecision(board,level);
    const policy = sim.runtimeScorer;
    const decision = await sim.scoreDecision(input,policy);
    assert.equal(decision.reason,"scored");
    modelCases.push({board, actionId: decision.action.id, scores:await policy(input)});
  }
  const board = sim.createSimulation(4,317);
  const levels = [3,0,1,2];
  board.players.forEach((p,i)=>p.aiLevel=levels[i]);
  const start = sim.makeSavePayload(board);
  const result = await sim.runSimulation(board,{levels,maxActions:600});
  assert.equal(result.reason,"terminal");
  const fullGame = {start,moves:board.history.map(e=>e.id),end:snapshot(board),winner:result.winner};
  const script = snapshot.toString() + "\n(" + browserScenario.toString() + ")(" + fixture + "," +
    JSON.stringify(expected) + "," + JSON.stringify(modelCases) + ","+JSON.stringify(fullGame)+");";
  const page = html.replace("</body>", '<script src="probe.js"></script></body>');
  const assets = new Set([...html.matchAll(/<script src="([^"]+)"/g)].map(m => m[1]));
  for (const card of Object.values(require("../assets/data/cards.json")).flat()) assets.add(card.src);
  for (const [,file] of fs.readFileSync(path.join(root,"styles.css"),"utf8").matchAll(/url\(['"]?([^'")]+)['"]?\)/g)) assets.add(file);
  for (const file of fs.readdirSync(path.join(root,"assets/tokens"))) assets.add("assets/tokens/"+file);
  for (const file of ["assets/data/cards.json","assets/data/trainers.json","styles.css"]) assets.add(file);
  for (const paths of Object.values(sim.publishedModelPaths)) {
    for (const file of typeof paths==="string" ? [paths] : Object.values(paths)) assets.add(file);
  }
  const server = http.createServer((req,res) => {
    const file = decodeURIComponent(new URL(req.url,"http://localhost").pathname.slice(1));
    if (file === "index.html") { res.setHeader("Content-Type","text/html; charset=utf-8"); res.end(page); }
    else if (file === "probe.js") { res.setHeader("Content-Type","text/javascript"); res.end(script); }
    else if (assets.has(file)) {
      res.setHeader("Content-Type", file.endsWith(".png") ? "image/png" :
        file.endsWith(".js") ? "text/javascript" : file.endsWith(".css") ? "text/css" : "application/json");
      res.end(fs.readFileSync(path.join(root,file)));
    } else { res.writeHead(404); res.end(); }
  });
  const temp = path.resolve(os.tmpdir());
  const profile = fs.mkdtempSync(path.join(temp, "splendor-p2-"));
  try {
    const chrome = process.env.CHROME_PATH || "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
    const browse = (url,ms)=>promisify(execFile)(chrome, ["--headless","--disable-gpu","--disable-extensions",
      "--disable-background-networking","--no-first-run","--user-data-dir="+profile,"--virtual-time-budget="+ms,
      "--dump-dom",url], {timeout:60000,maxBuffer:4e6});
    let url;
    if (release) {
      // Check the unmodified ZIP entry first. Run the fixture on a sibling page in the disposable extraction.
      const local = file=>pathToFileURL(path.join(release,file)).href;
      const initial = await browse(local("index.html"),2000);
      assert.match(initial.stdout,/id="playerCountModal" class="modal"/);
      fs.writeFileSync(path.join(release,"probe.js"),script,{flag:"wx"});
      fs.writeFileSync(path.join(release,"probe.html"),page,{flag:"wx"});
      url = local("probe.html");
    } else {
      await new Promise(resolve => server.listen(0,"127.0.0.1",resolve));
      url = "http://127.0.0.1:"+server.address().port+"/index.html";
    }
    const {stdout} = await browse(url,300000);
    assert.equal(stdout.match(/<body[^>]*data-p2="([^"]*)"/)?.[1], "PASS");
    console.log("PASS | Chrome: 2/3/4 seats, art, dialogs, storage failures, seven engine transitions, victory restore, stale AI, legacy L5 to L4 handoff, P0-04 and " +
      modelCases.length + " published model handoff(s), full game parity over "+fullGame.moves.length+" actions.");
  } finally {
    if (server.listening) server.close();
    if (path.dirname(profile) === temp && path.basename(profile).startsWith("splendor-p2-")) {
      fs.rmSync(profile,{recursive:true,force:true,maxRetries:3});
    }
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
