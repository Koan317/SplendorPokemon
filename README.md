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

构建仅使用 Python 标准库。测试使用 Node.js、Chrome 和系统的 tar。已验证 Windows、Python 3.11、Node.js 26.15 和 Chrome 159。可通过 `CHROME_PATH` 指定浏览器可执行文件。

```powershell
python tools/release.py
python tools/release.py --check
node audit/p2-browser.cjs
$tests = Get-ChildItem audit -Filter '*.test.cjs' | Select-Object -ExpandProperty FullName
node --test $tests
```

- 构建生成 `dist/SplendorPokemon.zip` 及同名 `.sha256` 校验文件。发布包只含游戏页面、样式、脚本、101 张图片及玩家说明。卡牌、训练家和六个正式模型随脚本加载。
- `--check` 核对摘要和每个文件，在临时目录解压后用独立的 Chrome 配置验证离线启动、页面交互、故障恢复及完整四人对局。源码 HTTP 回归使用同一组对局与操作。
- 如保留了本机 `archives/offline-returns.zip`，可执行 `node audit/ai-calibration-v2.cjs` 直接复查 v2 实力裁定。也支持原目录的回传包。常规测试、构建和游玩无需此归档。

## 维护与归档

| 路径 | 用途 |
|---|---|
| `index.html`、`game.*.js`、`styles.css` | 浏览器入口、共享规则、界面与策略加载 |
| `game.simulation.cjs`、`audit/` | 无界面对局、回放、工程与验收检查 |
| `training/` | 正式模型、L3 和 L4 评分脚本、训练和验收工具 |
| `tools/release.py` | 离线打包、校验和本机预览 |
| `archives/`、`dist/` | 本机源码快照和最终回传归档、发布包及校验文件，均不纳入 Git |

正式模型路径见 [game.policy.js](game.policy.js)。[L3](training/l3-adjust/candidate.js) 和 [L4](training/l4-acceptance/candidate.js) 评分脚本同样属于运行依赖。不要直接用未验收的训练输出覆盖正式模型。

训练样本、断点和批量对局报告已从工作目录清除。常规回归使用[精简样例](audit/regression-fixtures.json)和原始样本摘要。部分历史训练、分析程序需要前序产物，复查时请在独立目录使用[训练记录清理前的版本](https://github.com/Koan317/SplendorPokemon/tree/19012463fb38db4d30578963b8a52a5094b42eee)或各批指定的原提交。

[交付与验收记录](docs/AI_HANDOFF.md) · [技术方案](docs/AI_REFACTOR_PLAN.md) · [清理前的研究资料和历史工具](https://github.com/Koan317/SplendorPokemon/tree/f72a7a8a28403c7ed8c8a71cbf6aec47853567ef)

本仓库的交付范围为本地使用。公开分发前需另行确认素材授权。
