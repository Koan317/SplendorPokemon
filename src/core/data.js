// ========== 4) 卡牌数据：真实 cards ==========
let cardLibraryData = null;
let cardLibraryPromise = null;
let lastLoadError = null;

let trainersPromise = null;
let trainersData = null;

// The portable build embeds only the published JSON assets for file:// play.
async function loadGameJson(file, options){
  const bundled = globalThis.SPLENDOR_ASSETS;
  if (bundled) {
    if (!Object.hasOwn(bundled,file)) throw new Error("缺少游戏数据 " + file);
    return bundled[file];
  }
  const response = await fetch(file,options);
  if (!response.ok) throw new Error(file + " 加载失败（" + response.status + "）");
  return response.json();
}

function loadCardLibrary(){
  if (!cardLibraryPromise){
    cardLibraryPromise = loadGameJson("assets/data/cards.json", { cache: "no-store" })
      .catch(err => {
        // 失败后允许重新尝试加载
        cardLibraryPromise = null;
        const isFileProtocol = window.location.protocol === "file:";
        if (isFileProtocol){
          lastLoadError = "无法在 file:// 下加载 assets/data/cards.json，请在本地服务器上打开";
        } else {
          lastLoadError = err?.message || "Failed to fetch";
        }
        throw err;
      });
  }
  return cardLibraryPromise.then(lib => {
    cardLibraryData = lib;
    return lib;
  });
}

function loadTrainers(){
  if (!trainersPromise){
    trainersPromise = loadGameJson("assets/data/trainers.json", {cache:"no-store"})
    .then(data => {
      trainersData = data;
      return data;
    })
    .catch(err => {
      trainersPromise = null;

      if (window.location.protocol === "file:"){
        lastLoadError = "无法在 file:// 下加载 assets/data/trainers.json，请使用本地服务器";
      } else {
        lastLoadError = err?.message || "Failed to fetch assets/data/trainers.json";
      }
      throw err;
    });
  }
  return trainersPromise;
}

function normalizeCard(raw, level, random = Math.random){
  return {
    ...JSON.parse(JSON.stringify(raw)),
    id: raw.md5 || raw.id || `${level}-${random().toString(16).slice(2)}`,
    level: raw.level ?? level,
  };
}

function buildDecksFromLibrary(lib, random = Math.random){
  return {
    lv1: shuffle((lib.level_1 || []).map(c => normalizeCard(c, 1, random)), random),
    lv2: shuffle((lib.level_2 || []).map(c => normalizeCard(c, 2, random)), random),
    lv3: shuffle((lib.level_3 || []).map(c => normalizeCard(c, 3, random)), random),
    rare: shuffle((lib.rare || []).map(c => normalizeCard(c, 4, random)), random),
    legend: shuffle((lib.legend || []).map(c => normalizeCard(c, 5, random)), random),
  };
}
