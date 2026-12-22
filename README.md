# SplendorPokemon · 璀璨宝石

[English](#english) · [中文](#中文)　|　[AI portfolio (PDF)](SplendorPokemon-AI-Portfolio-EN.pdf) · [AI 作品集（PDF）](SplendorPokemon-AI-Portfolio-ZH.pdf)

## English

SplendorPokemon uses a board game to test how a small AI makes decisions with limited information. Should it take tokens or reserve a card another player might want? It has to choose without seeing the next card in the deck.

Play with **2 to 4 players** on one device. You can mix human players and four levels of AI. The game runs offline in a browser. The interface is in Chinese.

### Quick start

- **From source on Windows** — Install Python 3.11 and double-click `start.bat`. You can also run `python tools/release.py --serve` from the project folder. This starts a local server and opens [the game](http://localhost:8000/index.html). Press Ctrl+C to stop it. If port 8000 is busy, use the offline package. The script leaves other programs running.
- **From the offline package** — Extract all of `SplendorPokemon.zip`. Open `SplendorPokemon/index.html` in a recent version of Chrome. Keep the files together. You do not need Python, Node.js or a model download.
- **To resume a saved game** — Use the same browser profile and address. The local server and the offline file have separate saves. Moving the folder, using private browsing or clearing browser data can make a save unavailable.

### How to play

A human plays in the first seat. For each other seat, pick an AI level or select **关闭** (Off) to let another person play. You can change these settings during the game.

On your turn, take tokens, catch a Pokémon or reserve a card. You can also evolve once before or after your main move if you meet the requirements. When a player reaches 18 trophies, finish the round. The player with the most trophies wins. Break ties by the number of cards underneath other cards, then by the number of face-up cards. Higher counts win. If the tie remains, the earlier seat wins.

| Level | How it chooses a move |
|---|---|
| L1 · Starter (入门) | Checks move types in a fixed order and picks the first legal move of the preferred type. |
| L2 · Easy (简单) | Scores every legal move using its own cards, tokens and the face-up market. |
| L3 · Standard (标准) | Adds the other players’ public cards and move history. It blends its scores with L2 scores based on the number of players. |
| L4 · Advanced (进阶) | Uses public information to estimate which cards might appear next. It considers blocking a rival only when its best moves give it the same estimated chance of winning. |

L2 to L4 pick the first move with the highest score. The [English portfolio](SplendorPokemon-AI-Portfolio-EN.pdf) shows how the four levels chose different moves from the same 26 options. It also covers training and the results of 3,456 games.

### Build and test

The build uses only the Python standard library. Tests use Node.js and Chrome. Set `CHROME_PATH` to specify the browser executable. The project was tested on Windows with Python 3.11, Node.js 26.15 and Chrome 159.

```powershell
python tools/release.py
python tools/release.py --check
node tests/browser.cjs
$tests = Get-ChildItem tests -Filter '*.test.cjs' | Select-Object -ExpandProperty FullName
node --test $tests
```

- The build creates `dist/SplendorPokemon.zip` and its `.sha256` checksum. The package includes the page, styles, script, 101 images and a player guide. The script includes the card data, trainer data and six AI models.
- `--check` verifies the checksum and each file. It extracts the package into a temporary folder and uses a separate Chrome profile to test offline startup, controls, error recovery and a full four-player game. The browser test runs the same checks against the source over HTTP.
- The generated `dist/` folder stays out of Git. Playing, building and running the regular tests do not require training data. Reviewing the archived results also requires the local archive and the system `tar` command.

### Project structure

| Folder | Contents |
|---|---|
| [src/core](src/core) | Game state, rules, scoring and saves |
| [src/ai](src/ai) | Information each AI can see, four decision strategies and [model loading](src/ai/policy.js) |
| [src/ui](src/ui) | Controls, rendering, animations and AI turns |
| [assets](assets) | Card images, tokens, card data and trainers |
| [models](models) | Six models used by the game |
| [tests](tests) | Rules, AI, full games and browser tests |
| [tools](tools) | Local preview, build and package checks |
| [docs](docs) | [Player guide](docs/PLAY.txt), [AI design and test criteria](docs/AI_REFACTOR_PLAN.md) and [release notes and archives](docs/AI_HANDOFF.md) in Chinese |

This project is for local use. Check permissions for the artwork before distributing the game.

---

## 中文

SplendorPokemon 借用桌游规则，测试小型 AI 如何在信息有限时做决策。下一张牌还没翻开，AI 该拿标记，还是先保留一张对手也想要的牌？

支持 **2～4 人**在同一设备上轮流游玩，可混合真人和四档 AI。游戏在浏览器中离线运行，界面为中文。

### 快速开始

- **在 Windows 上从源码启动**　安装 Python 3.11，双击 `start.bat`。也可以在项目根目录运行 `python tools/release.py --serve`。脚本会启动本机服务并打开[游戏页面](http://localhost:8000/index.html)。按 Ctrl+C 退出。若 8000 端口被占用，请使用离线发布包。脚本不会关闭其他程序。
- **使用离线发布包**　完整解压 `SplendorPokemon.zip`，用新版 Chrome 打开 `SplendorPokemon/index.html`。请保留同目录下的其他文件。无需安装 Python、Node.js 或下载模型。
- **继续旧存档**　使用与之前相同的浏览器配置和地址。本机服务和直接打开的离线网页各自保存进度。移动文件夹、使用隐私模式或清除浏览器数据可能导致存档不可用。

### 玩法与难度

第一席由真人操作。其他座位可选择 AI 难度，或选择**关闭**让真人接管。对局中也能更改这些设置。

每回合选择一个主要行动，可以拿标记、捕捉宝可梦或保留卡牌。满足条件时，还可在主要行动之前或之后进化一次。有人达到 18 个奖杯后，打完本轮再结算。奖杯最多者获胜。平局时依次比较叠放底牌和正面牌数量，数量多者优先。仍相同则靠前座位获胜。

| 难度 | 决策方式 |
|---|---|
| L1 · 入门 | 按固定优先级检查动作类型，在优先类型中选第一个合法动作。 |
| L2 · 简单 | 根据自己的牌、标记和市场上的公开牌，给每个合法动作打分。 |
| L3 · 标准 | 加入对手的公开牌和行动记录，按对局人数混合自身和 L2 的评分。 |
| L4 · 进阶 | 根据公开信息推断补牌。只有自身估计胜率完全并列最高时，才考虑干扰对手。 |

L2 至 L4 都选择评分最高的动作，完全同分时取排序靠前的一项。[中文作品集](SplendorPokemon-AI-Portfolio-ZH.pdf)展示了四档 AI 如何从相同的 26 个合法动作中做出不同选择，并介绍了训练过程和 3,456 局的测试结果。

### 构建和验证

构建仅使用 Python 标准库。测试使用 Node.js 和 Chrome。可通过 `CHROME_PATH` 指定浏览器可执行文件。已在 Windows 上使用 Python 3.11、Node.js 26.15 和 Chrome 159 验证。

```powershell
python tools/release.py
python tools/release.py --check
node tests/browser.cjs
$tests = Get-ChildItem tests -Filter '*.test.cjs' | Select-Object -ExpandProperty FullName
node --test $tests
```

- 构建生成 `dist/SplendorPokemon.zip` 及同名 `.sha256` 校验文件。发布包包含页面、样式、脚本、101 张图片和玩家说明。卡牌数据、训练家数据和六个 AI 模型已打入脚本。
- `--check` 核对摘要和每个文件，在临时目录解压后用独立的 Chrome 配置验证离线启动、页面交互、故障恢复及完整四人对局。源码浏览器测试通过 HTTP 执行相同检查。
- 本地生成的 `dist/` 不纳入 Git。游玩、构建和常规测试都不依赖训练资料。复核历史标定结果还需本机归档和系统的 `tar` 命令。

### 项目结构

| 目录 | 内容 |
|---|---|
| [src/core](src/core) | 对局状态、规则引擎、结算和存档 |
| [src/ai](src/ai) | 视野过滤、四档决策和[模型加载](src/ai/policy.js) |
| [src/ui](src/ui) | 操作、渲染、动画和 AI 回合调度 |
| [assets](assets) | 卡图、标记、卡牌与训练家数据 |
| [models](models) | 游戏使用的六个模型 |
| [tests](tests) | 规则、AI、完整对局和浏览器回归 |
| [tools](tools) | 本机预览、打包和验包 |
| [docs](docs) | [游玩规则](docs/PLAY.txt)、[AI 设计与验收标准](docs/AI_REFACTOR_PLAN.md)、[交付记录和历史归档](docs/AI_HANDOFF.md) |

本项目供本地使用。公开分发游戏前需另行确认素材授权。

[Back to English](#english)
