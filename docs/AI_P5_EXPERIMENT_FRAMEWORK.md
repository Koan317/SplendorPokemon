# P5 第 3 项 · 双人离线实验框架

本项落实[工作流盘点](AI_P5_WORKFLOW_AUDIT.md)中的复用需求和[第 11.4 节双轨标准](AI_REFACTOR_PLAN.md#114-p5-离线-l6-双轨验收)。入口为 [run.cjs](../training/l6-experiment/run.cjs) 的库函数。第 26、27 批保留原脚本、指纹和原裁定。没有新增正式实验命令，也未调整正式游戏或跨代学习方式。

## 一次调用的边界

`await run(options, models, {out, workers, maxJobs, signal})` 完成一次参数更新或一个配对评测。每个单元使用专属目录。不同路线的父代不同时分别调用。批次入口负责预先锁定实验设计、选择快照、维护跨批种子清单和总预算。框架不会自行挑选候选、启动下一轮或消耗独立洗牌。

| 输入 | 用途 |
|---|---|
| 共用 | `profile` 为 smoke 或 formal，`excludedSeeds` 显式列出禁用的洗牌。校验无符号 32 位种子，拒绝单元内重复洗牌与禁用项。框架无法发现调用方漏列的历史种子。 |
| train | `games` 逐局给 seed、rng、seat、opponent，`mix` 控制首选混合。传入 parent，遇 history 时再提供 history。镜像对局双方产生样本。沿用既有逐局梯度和按批更新，结果中保存候选及其摘要。 |
| dev | `tracks` 可含 direct、search 或两者。提供 parent、candidate、seeds、opponents。每种洗牌轮换两座，所有方案面对相同对手。搜索轨显式提供 `search.width` 和 `search.depth`，候选与父代共用，另算候选直推对初始的保护条件。 |
| holdout | 每个单元限定一轨，`locked` 必须匹配传入 candidate 的模型摘要。直推对初始直推。搜索对同参数初始搜索和冻结十步，分别报告并统计两对照走法相同的任务数。 |

[配置](../training/l6-experiment/plan.cjs)固定双人、正式终局、最多 600 个动作、L3 续局及既有统计方法。冻结十步从基准模块读取宽度和深度。当前固定对手支持 L3、双人 L4 候选、R4+ 和冻结 L6。[共用对局循环](../training/l6-experiment/game.cjs)等待异步动作，逐局记录行动、赢家和多选决策耗时。全部路线当次实测。相同走法不增加统计样本量。

[报告](../training/l6-experiment/report.cjs)按洗牌整组重采样 5,000 次，记录配对胜率差、区间、挽回和丢胜及对手、座位分项。开发只输出各轨晋级结果，完整的 formal 独立验收才输出质量 PASS 或 FAIL。冒烟、暂停和训练的独立质量状态均为 NOT RUN。

## 断点和核验

- `maxJobs` 限制本次新增任务数，传入 AbortSignal 可中断。恢复时使用同一目录、配置和输入模型。逐项校验配置、模型、决策依赖、工具和 Node 版本。记录 Git 提交或读取失败原因、硬件、恢复进度。重新回放已存任务，按原赛程顺序更新参数。
- [归档](../training/l6-experiment/archive.cjs)在 out 下生成 `RETURN.tar.gz`，含 MANIFEST.json、MODELS.json、POSITIONS.jsonl.gz、RUN.jsonl、RESULTS.json 和 SUMMARY.md。恢复时旧包存为 `RETURN.tar.gz.previous`。保留 identity.json 和 checkpoints 供本机续跑。
- `verify(tar, expectedSignature)` 可直接读取回传包。对照另存的运行签名，校验文件摘要，重建赛程，回放合法动作与正式赢家，依据存档梯度重建更新或根据逐局胜负重算报告。省略预期签名时只核验包内一致性。此步骤不重新推理、求梯度或验证计时精度。

## 工程证据

Node v26.15.0 运行 `node --test audit/l6-experiment.test.cjs audit/l6-exploration.test.cjs audit/l6-selfplay.test.cjs`，26/26 通过，0 跳过。新 9 项使用极小冒烟和合成胜负，原套件另读取本机第 26 批归档核对历史配对。未运行正式模拟、筛选、训练或验收。

- 0 和 0.8 混合的逐局动作、采样记录、梯度和更新与旧实现一致，覆盖镜像、历史、四种固定对手及 R4+ 的两个座位。四候选十步配置下，父代和候选的直推与搜索行动序列分别对齐旧实现。
- 合成胜负验证两轨可独立晋级、+3 和两种 −5 边界。独立验收验证 +5 边界、任一搜索对照未达标即失败、净差 +6 但区间下界为零仍失败。
- 训练暂停及恢复、双座开发和锁定搜索的冒烟包均可重算，篡改断点、变更配置、模型或预期签名会被拒绝。
