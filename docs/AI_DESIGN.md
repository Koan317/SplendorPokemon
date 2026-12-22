# AI design and evaluation · AI 设计与评测

[English](#english) · [中文](#中文) · [README](../README.md)

## English

The four AI levels share one [rules engine](../src/core/engine.js). The browser and the [simulator](../tests/simulation.cjs) use the same legal moves and the same [six models](../models). The models run offline. No level can read the hidden deck order.

L4 is the highest level. Older saves map the former Master setting to L4. L5 and its three-round search were cancelled. The experimental L6 search is frozen at `679dd7e` for offline reference only. Further work is limited to specific issues in the released game.

### How a move is chosen

1. **List legal moves.** The engine gives each move a stable ID and lists it once. A player can skip only if no action is available. The same rules apply to human and AI players.
2. **Limit the view.** The [decision code](../src/ai/decision.js) builds a read-only copy of what the level can see. Move descriptions, order and cached data must respect the same limits.
3. **Choose a move.** L1 follows rules. L2 to L4 return one finite score per legal move in the same ID order. A score must beat the current best to replace it, so the first move wins an exact tie.
4. **Check the turn.** The [turn handler](../src/ui/ai-turn.js) checks the game, revision, seat and move before play. It discards cancelled decisions and retries stale ones if the AI still has the turn. Missing models, timeouts and invalid scores trigger a recorded fallback to the first legal move.

| Level | What it sees and how it chooses |
|---|---|
| [L1 · Starter](../src/ai/l1.js) | Sees its own cards and legal targets. A fixed sequence of if-else rules gives forced moves priority, then picks the first move of the preferred type. |
| [L2 · Easy](../src/ai/value-model.js) | Adds the full face-up market. Scores each move using its own cards and resources. |
| [L3 · Standard](../src/ai/l3.js) | Adds opponents’ public cards, reserves and move history. It blends two scores for each move. The [L2 share](../src/ai/policy.js) is 80% for two players, 75% for three and 60% for four. The L2 model gets only its own view. |
| [L4 · Advanced](../src/ai/l4.js) | Uses the same public information as L3. It estimates possible refills from unseen cards in the same tier. It can block a rival only if several moves tie for its best estimated chance of winning. |

L4 [selects the rival](../src/ai/interference.js) with the highest estimated chance of winning. A tie follows the official ranking. To switch moves, the block must reduce the rival’s best visible trophy gain both right after the move and at the end of L4’s turn.

The game allows one evolution before or after the main move. If several base cards qualify, the first affordable one applies. A player with full reserves may still take a Master Ball alone when eligible. At 18 trophies, players finish the round. The [ranking](../src/core/endgame.js) compares trophies, cards underneath other cards, then face-up cards. Higher counts win. The earlier seat breaks a final tie. Training labels the winner 1 and all other seats 0.

### Results and limits

In each game, one higher-level AI faced the level below it in all other seats. Each table size used 128 new shuffles shared across the three matchups. The higher level played once in every seat for each shuffle. The table shows its win rates over **3,456 games**.

| Players | Games per matchup | Target | L2 vs L1 | L3 vs L2 | L4 vs L3 | Spread in percentage points |
|---|---:|---:|---:|---:|---:|---:|
| 2 | 256 | 60% | 95.70% | 78.91% | 80.86% | 16.80 |
| 3 | 384 | 45% | 85.68% | 66.67% | 78.39% | 19.01 |
| 4 | 512 | 35% | 72.85% | 73.24% | 73.83% | 0.98 |

- **Strength.** All nine matchups met their targets. Each 95% confidence interval had a lower bound above an equal share of wins (1/2, 1/3 or 1/4). Resampling kept all seats from a shuffle together.
- **Spacing.** The spread is the highest win rate in a row minus the lowest, before rounding. The two- and three-player rows failed the original 15-point limit. The limit changed to 20 after the results were known. The same games passed the revised limit. No fresh test was run.
- **L3 information test.** The full evaluation also included 576 games with opponent information and history hidden and 192 prediction checks, for 4,224 games in total. Against L2, L3 gained 32.77 percentage points over its restricted version in 576 matched pairs. Each table size carried equal weight. The 95th percentile for 32,398 L3 scoring calls was 3.16 ms on the test machine.
- **L4 blocking test.** In a separate [576-pair test](https://github.com/Koan317/SplendorPokemon/blob/d379f3309817485059bc9670c1ebfd1976685a17/docs/AI_P5_L4_ACCEPTANCE.md), blocking changed the choice in just two pairs. L4’s win rate changed by −0.17 percentage points (95% interval −0.52 to 0.00). The target’s rate rose by 0.17 points. The original test failed. The revised risk limit accepts a lower bound of at least −3 points. Meeting this limit does not establish that blocking helps.

### Retesting a change

Keep engineering tests separate from strength tests. Freeze the candidate before testing on new shuffles. Keep training, tuning and test games separate. A strategy change needs new evidence. Never tune on the final test games or add games to reach a target. The [full test protocol](https://github.com/Koan317/SplendorPokemon/blob/f9daf444216507c6b54e52ea369c4f7028a78a9c/docs/AI_REFACTOR_PLAN.md) covers reproducibility, performance records and earlier decisions.

For blocking, use the same L4 version with the feature on and off. Rotate all seats across 64 new shuffles per table size. Give each size equal weight and group results by shuffle. Fix the target at the first changed move. Count unchanged pairs as zero. Report both players’ win rate changes, intervals and the number of changed pairs.

### Verification

The [test commands](../README.md#build-and-test) cover 45 regression tests and Chrome checks for source and packaged builds. With seed 317, the two-, three- and four-player runs took 140, 151 and 176 moves. The [browser replay](../tests/browser.cjs) matched all 176 moves of the four-player simulation.

To check the archived evaluation, run `node tests/calibration.cjs <path-to-offline-returns.zip>` with the original archive and system `tar`. The [checker](../tests/calibration.cjs) verifies the archive member, six model fingerprints and recorded metrics. It runs no games. The archive is optional for building, playing and running regression tests.

---

## 中文

四档 AI 共用[规则引擎](../src/core/engine.js)。浏览器和[无界面模拟器](../tests/simulation.cjs)使用相同的合法动作和[六个模型](../models)。模型在本机离线运行，所有难度都看不到真实牌序。

L4 是最高档，旧存档的“大师”座位按 L4 恢复。L5 和三整轮预测已取消。实验版 L6 搜索冻结于 `679dd7e`，仅供离线参考。后续工作以正式版的具体验收缺口为限。

### 一步决策如何完成

1. **列出合法动作。** 引擎按固定顺序列出动作，每个动作都有唯一且稳定的 ID。只有完全无行动时才允许跳过。真人与 AI 遵循同一套规则。
2. **限定可见信息。** [决策入口](../src/ai/decision.js)按等级生成只读的局面副本。动作描述、候选顺序和缓存同样不得泄露隐藏信息。
3. **选择动作。** L1 按规则选择。L2 至 L4 按 ID 顺序为每个合法动作返回一个有限实数。只有更高的分数才能替换当前最佳项，完全同分时取前。
4. **复核回合。** [回合调度](../src/ui/ai-turn.js)在执行前检查对局、版本、座位和合法性。取消时丢弃旧结果。决策过期且仍轮到 AI 时重新枚举。模型缺失、超时或评分无效时，记录原因并回退到第一个合法动作。

| 难度 | 可见信息与决策方式 |
|---|---|
| [L1 入门](../src/ai/l1.js) | 可见自己的牌和当前可操作目标。纯 if-else 规则优先处理强制动作，再按类型优先级取首个合法项。 |
| [L2 简单](../src/ai/value-model.js) | 增加全部公开市场牌，结合自己的牌和资源给每个动作评分。 |
| [L3 标准](../src/ai/l3.js) | 增加对手的公开手牌、保留牌面和行动历史。逐动作混合两个模型的评分，双人、三人、四人局的 [L2 权重](../src/ai/policy.js)分别为 80%、75%、60%。辅助模型只接收 L2 视野。 |
| [L4 进阶](../src/ai/l4.js) | 与 L3 共享相同的公开信息。从同层未见牌中推断补牌。只有自身估计胜率完全并列最高时，才考虑干扰。 |

L4 [选择目标对手](../src/ai/interference.js)时，取估计胜率最高者，同分按正式排名。改选干扰动作的必要条件是，目标对手可见的最高奖杯增量在动作执行后和本方回合结束时都下降。

每回合最多进化一次，可在主要行动前或后进行。多张底牌符合条件时取首张可支付者。保留位已满时，符合条件仍可单独领取大师球。有人达到 18 个奖杯后打完本轮。[结算](../src/core/endgame.js)依次比较奖杯、叠放底牌和正面牌数量，数量多者优先，仍同分则靠前座位获胜。训练时唯一赢家标记为 1，其他座位为 0。

### 实测结果与限制

每局一名高档 AI 对阵其余相邻低档 AI。每种人数使用 128 次全新洗牌，三组对局共用相同洗牌。每次让高档 AI 轮流坐遍全部座位。下表列出 **3,456 局**中高档 AI 的胜率。

| 人数 | 每组局数 | 最低胜率 | L2 对 L1 | L3 对 L2 | L4 对 L3 | 极差（百分点） |
|---|---:|---:|---:|---:|---:|---:|
| 2 | 256 | 60% | 95.70% | 78.91% | 80.86% | 16.80 |
| 3 | 384 | 45% | 85.68% | 66.67% | 78.39% | 19.01 |
| 4 | 512 | 35% | 72.85% | 73.24% | 73.83% | 0.98 |

- **相邻实力。** 九组分别达标。各组 95% 置信区间下界均严格高于均势胜率（1/2、1/3 或 1/4）。计算区间时按洗牌整组重采样，保留同次洗牌下的全部座位。
- **难度间距。** 极差为同一行最高与最低胜率之差，用未舍入值计算。双人和三人局未通过原定的 15 个百分点上限。看到结果后上限调整为 20 个百分点，复核同一批对局通过，未另做独立测试。
- **L3 视野对照。** 完整标定另含 576 局屏蔽对手信息和行动记录的对照，以及 192 局预测检查，共 4,224 局。在对阵 L2 的 576 对匹配对局中，三种桌型等权平均后，L3 开放视野时的胜率比屏蔽时高 32.77 个百分点。测试机上 32,398 次 L3 评分的耗时第 95 百分位为 3.16 毫秒。
- **L4 干扰对照。** 另一组[干扰专项的 576 对对局](https://github.com/Koan317/SplendorPokemon/blob/d379f3309817485059bc9670c1ebfd1976685a17/docs/AI_P5_L4_ACCEPTANCE.md)中，只有两对改变选择。自身胜率差为 −0.17 个百分点（95% 区间 −0.52 至 0.00），目标对手胜率上升 0.17 个百分点。原标准下未通过。现行风险要求为区间下界至少 −3 个百分点，达到要求不能证明干扰有收益。

### 策略变更后的复验

工程正确性和模型实力分别验收。训练、开发与测试按洗牌隔离。锁定候选后用新洗牌测试，策略改变后须重新取证。不使用正式测试结果调参，也不追加对局追求达标。[完整验收方案](https://github.com/Koan317/SplendorPokemon/blob/f9daf444216507c6b54e52ea369c4f7028a78a9c/docs/AI_REFACTOR_PLAN.md)保留复现要求、性能记录和历史决策。

干扰专项使用同一版 L4，比较开启与关闭干扰的差值。每种人数使用 64 次新洗牌，轮换全部座位，三种人数等权，按洗牌聚类。首次改选时锁定目标对手，无改选配对记零。报告双方胜率差、区间和改选对数。

### 验证方法

[测试命令](../README.md#构建和验证)覆盖 45 项回归测试，以及源码和发布包的 Chrome 检查。固定种子 317 的双人、三人、四人局分别走完 140、151、176 步。[浏览器回放](../tests/browser.cjs)的四人局与模拟器的 176 步逐一吻合。

如持有原始归档，可用系统 `tar` 和 `node tests/calibration.cjs <归档文件路径>` 复核 `offline-returns.zip`。[复核脚本](../tests/calibration.cjs)检查归档内的回传包、六个模型指纹和已有指标，不启动对局。构建、游玩和常规回归不需要归档。

[Back to English](#english)
