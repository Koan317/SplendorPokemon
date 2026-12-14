// ========== 1) 枚举：精灵球 ==========
const Ball = Object.freeze({
  poke_ball: 0,
  heal_ball: 1,
  great_ball: 2,
  quick_ball: 3,
  ultra_ball: 4,
  master_ball: 5,
});

const BALL_KEYS = [
  "poke_ball",
  "heal_ball",
  "great_ball",
  "quick_ball",
  "ultra_ball",
  "master_ball",
];
const BALL_NAMES = ["精灵球", "治愈球", "超级球", "先机球", "高级球", "大师球"];
const BALL_IMAGES = [
  "assets/tokens/精灵球.png",
  "assets/tokens/治愈球.png",
  "assets/tokens/超级球.png",
  "assets/tokens/先机球.png",
  "assets/tokens/高级球.png",
  "assets/tokens/大师球.png",
];
const STORAGE_KEY = "pokemon_splendor_save_v1";

const DISABLED_AI_LEVEL = -1;
const DEFAULT_AI_LEVEL = 0;
const AI_LEVEL_OPTIONS = [
  { value: DISABLED_AI_LEVEL, label: "关闭" },
  { value: 0, label: "入门" },
  { value: 1, label: "简单" },
  { value: 2, label: "标准" },
  { value: 3, label: "进阶" },
];
const MAX_AI_LEVEL = AI_LEVEL_OPTIONS[AI_LEVEL_OPTIONS.length - 1].value;
const AI_DELAY_MS = 320;
