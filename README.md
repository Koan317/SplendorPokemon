# 璀璨宝石 · SplendorPokemon

支持 2～4 人在同一设备上轮流游玩。可混合真人和四档 AI，决策在本机完成。

## 开始游戏

**已有发布包**　完整解压 `SplendorPokemon.zip`，进入同名目录，用新版 Chrome 打开 `index.html`。无需安装运行环境。不要从压缩包内单独拖出网页。

**已有源码**　在 Windows 上安装 Python 3.11，双击 `start.bat`。也可在仓库根目录执行 `python tools/release.py --serve`。服务仅监听本机，使用 [localhost:8000](http://localhost:8000/index.html)。按 Ctrl+C 退出。端口占用时请使用离线发布包，启动脚本不会关闭其他程序。

**沿用旧存档**　使用与之前相同的浏览器、用户配置和网址。直接打开文件与旧版 HTTP 页面的存储相互独立。换目录、使用隐私模式或清除浏览器数据可能导致存档不可用。详见[游玩说明](docs/PLAY.txt)。

## 玩法与难度

第一席由真人操作。其他座位可随时更改难度，选择“关闭”可让真人接管。每回合选择一个主要行动，满足条件时还可进化一次。有人达到 18 个奖杯后打完本轮，依次比较奖杯、叠放底牌和正面牌数量，仍相同则靠前座位获胜。

| 难度 | 行为 |
|---|---|
| 入门 L1 | 按固定规则选取靠前的合法动作 |
| 简单 L2 | 根据自身资源、手牌和市场评估所有合法动作 |
| 标准 L3 | 加入公开对手信息和行动记录，按人数混合原 L2 评分 |
| 进阶 L4 | 根据公开信息推断补牌，仅在自身估计胜率并列最优时考虑干扰 |

## 构建和验证

构建仅使用 Python 标准库。测试使用 Node.js 和 Chrome，复核历史标定还需系统的 tar。已验证 Windows、Python 3.11、Node.js 26.15 和 Chrome 159。可通过 `CHROME_PATH` 指定浏览器可执行文件。

```powershell
python tools/release.py
python tools/release.py --check
node tests/browser.cjs
$tests = Get-ChildItem tests -Filter '*.test.cjs' | Select-Object -ExpandProperty FullName
node --test $tests
```

- 构建生成 `dist/SplendorPokemon.zip` 及同名 `.sha256` 校验文件。发布包只含游戏页面、样式、脚本、101 张图片及玩家说明。卡牌、训练家和六个正式模型随脚本加载。
- `--check` 核对摘要和每个文件，在临时目录解压后用独立的 Chrome 配置验证离线启动、页面交互、故障恢复及完整四人对局。源码 HTTP 回归使用同一组对局与操作。

## 项目结构

| 目录 | 内容 |
|---|---|
| [src/core](src/core) | 对局状态、规则引擎、结算和存档 |
| [src/ai](src/ai) | 视野过滤、四档决策和[模型加载](src/ai/policy.js) |
| [src/ui](src/ui) | 操作、渲染、动画和 AI 回合调度 |
| [assets](assets) | 卡图、标记、卡牌与训练家数据 |
| [models](models) | 六个正式模型 |
| [tests](tests) | 规则、AI、完整对局和浏览器回归 |
| [tools](tools) | 本机预览、打包和验包 |
| [docs](docs) | [游玩规则](docs/PLAY.txt)、[AI 设计与验收标准](docs/AI_REFACTOR_PLAN.md)、[交付记录和历史归档](docs/AI_HANDOFF.md) |

本地生成的 `dist/` 不纳入 Git。游玩、构建和常规测试都不依赖训练资料。公开分发前需另行确认素材授权。
