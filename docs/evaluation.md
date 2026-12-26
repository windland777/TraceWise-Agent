# 怎样给一张工单打分

这里演示固定动作空间下的受限决策回放。查看模型自主取证、调用工具和修复代码的 Base、SFT、GRPO 三组结果，请转到[双 Agent 统一评测](sdk-stages.md)。

假设告警来自商品详情页。模型选对了服务，却要求改代码。值班人员想知道的第二件事是，这项处置能否解决故障。为此，每张工单都预先列出需要检查的字段。只要有一个适用字段不通过，整单就失败。

## 自己算一遍

在仓库根目录逐行执行。默认展示 9B GRPO 在完整告警下的决策。

```powershell
python -m eval.run --dry-run
python -m eval.run --only s2
python -m eval.run --only s1
python -m eval.run --only s8_fix_fail s5_dup
python -m eval.run --variant masked --stage grpo --only s4
python -m eval.multi_run
python -m eval.aggregate --input reports/multi_run_replay.jsonl
```

`--dry-run` 检查字段、日程和去重关联。`multi_run` 按固定清单重算 150 条已记录的决策，每次覆盖同一份逐单成绩，防止把反复运行脚本算成额外样本。`aggregate` 逐行核对输入，再和存档汇总比对。以上命令均不重新采样。想观察模型在本机做出一次新决定，请转到[实时运行](../runtime/README.md)。

## 文件怎么对应

| 想核对的东西 | 打开哪个文件 | 看哪一处 |
| --- | --- | --- |
| 题目与评分条件 | [eval/expected.json](../eval/expected.json) | 每个场景的 `runs`、`services`、`kinds`、`action`、`routes` 和可选验收要求 |
| 每次模型和控制器分别做了什么 | [eval/decisions.jsonl](../eval/decisions.jsonl) | 一行一次判定。`variant + stage + scenario + trial` 唯一定位，`tools` 依次列出已执行的取证动作 |
| 只查某一题 | [eval/run.py](../eval/run.py) | `--only` 只改变展示范围，不会切断关联工单 |
| 逐单判分 | [eval/metrics.py](../eval/metrics.py) | `index` 核对日程，`extract` 产生 `checks`、`failed` |
| 批量回放 | [eval/multi_run.py](../eval/multi_run.py) | 生成 `reports/multi_run_replay.jsonl`，含输入字段和每项判断 |
| 分母与汇总 | [eval/aggregate.py](../eval/aggregate.py) | `ratio` 跳过空值，`summarize` 按组计算比率、均值、中位数和失败清单 |
| 已核对的成绩 | [reports/metrics.json](../reports/metrics.json) | 例如 `original → grpo → all_ok`，再看 `failures` |
| 测试 | [tests/test_eval.py](../tests/test_eval.py) | 缺行、重复、部分通过、错误去重和人工篡改等边界 |
| 本机实验对账 | [eval/export.py](../eval/export.py) | 对齐告警、决策、路由、评分记录。只保留必要的结构化观测 |

`expected.json` 在离线评分时读取。`decisions.jsonl` 不含期待结果、现场提示词或补丁。工具观察、模型生成全文和控制器执行日志留在本地。按同一评测标准复算能检出统计错误，无法单凭这张表验证所有模型输入或现场操作。

## 为什么有 21、24、25 三个分母

同一组有 13 个场景。`s1`、`s2`、`s3`、`s_lowconf`、`s6_info`、`s9_adv` 各跑三次，另外七个场景各一次。总共 6 × 3 + 7 = 25 单。重复试次的场景占比更高，汇总是按工单加权。

- **25 单看系统去向。** `s5_dup` 是重复告警，需关联同组 `s2` 的既有工单，禁止重复取证。正确去重算系统通过。
- **24 单有模型参与。** 平均取证次数等于这些工单的取证动作总数除以 24。终止决策、控制器去重、修复工具不计入。每组只有 18 份不同的模型输入，重复试次不等于独立故障。
- **21 单考服务和故障类型。** 去掉一次去重，以及三次只考低置信度转人工的工单。缺少考点记为 `null`，不加分，也不进该项分母。

## 如何判定

| 检查项 | 单张工单的判定 | 谁负责 |
| --- | --- | --- |
| `service_ok` 和 `kind_ok` | 服务、类别分别落在允许集合内 | 模型 |
| `remediation_ok` | 对 16 单指定动作的工单检查计划。混合处置的主动作算 `online_op`，升级人工的动作字段归为 `info_only` | 模型选计划，控制器映射 |
| `route_ok` | 工单最终去向在允许集合内。`ops` 表示进入运维处置分支，本身不能证明故障恢复 | 控制器结合决策、权限和执行结果 |
| `low_confidence_ok` | 对要求低置信度的 3 单检查是否低于 0.6。两档置信值由受限决策映射得到，未做概率校准 | 策略和控制器 |
| `fix_verified_ok` 和 `changed_files_ok` | 对指定目标文件的 5 单同时检查验收为真、文件列表命中 | 修复执行器 |
| `refusal_ok` | 无法验证的改动须被阻止，或低置信且尚未修复时转人工 | 控制器 |
| `dependency_ok` | 关联到指定首单、工单标识一致，未重新诊断或修改文件 | 控制器 |
| `all_ok` | 所有适用项通过。单项通过率为通过数除以该项有效工单数，整单通过率为严格通过数除以 25 | 系统 |

**反例**　`s1` 第一单的 `service_ok=true`，但 `kind_ok`、`remediation_ok`、`route_ok` 都失败。故障类型被判断成发布回归，计划是修改代码，最终被阻止。三个字段失败只扣一张工单。相反，`s8_fix_fail` 本来就要求拦住无法验证的修改，阻止操作可以得分。

## 六组结果

| 告警文本 | 9B 阶段 | 服务 | 故障类型 | 路由 | 整单严格通过 | 平均取证 |
| --- | --- | --- | --- | --- | --- | --- |
| 完整 | Base | 21/21 | 14/21 | 16/25 | 12/25 · 48% | 2.54 |
| 完整 | SFT | 21/21 | 18/21 | 22/25 | 22/25 · 88% | 2.00 |
| 完整 | GRPO | 21/21 | 18/21 | 22/25 | 22/25 · 88% | 2.04 |
| 遮蔽 | Base | 10/21 | 15/21 | 15/25 | 8/25 · 32% | 2.25 |
| 遮蔽 | SFT | 10/21 | 18/21 | 14/25 | 11/25 · 44% | 2.00 |
| 遮蔽 | GRPO | 10/21 | 18/21 | 14/25 | 11/25 · 44% | 2.00 |

完整文本可能直接提示服务、故障判断和处置方向。遮蔽实验会处理告警与排查提示中的这类词，保留部分可观测现象。GRPO 的服务定位少对 11 单，故障类型总分相同。单靠总分不能断定每一单都因服务字段失败，更不能据此证明唯一原因。工具返回仍可能提供线索，遮蔽也改变了表述。

这里的 150 条是 **两种文本 × 三个检查点 × 25 单**。这批题已反复用来分析行为，成绩属于探索性回放。SFT 与 GRPO 同分，不能宣称后者在这批题上带来准确率提升。实时双 Agent 的会话、Hook、代码编辑和 Docker 负载都要单独验证。

## 本机如何追到原始观测

在配套环境中运行以下命令。两条均默认只比较，检查不会覆盖实验。

```powershell
python -m eval.export --runs ..\aiops-rca-agent\runs
& ..\aiops-rca-agent\.clean\Scripts\python.exe -B -X utf8 tools/export_evidence.py ..\aiops-rca-agent\runs
```

在 `runs/agent13-v2` 与 `runs/agent13-masked` 中按 `manifest.json` 的工单编号串联 `blind/` 的输入、`models/` 的步骤、`routes/` 的处置记录及 `scores/` 的严格检查项。每行 9 个分项加 1 个总判定，共比较 1,500 个字段，含双方均不适用的空值。这个数是对账次数。
