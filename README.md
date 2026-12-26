# TraceWise Agent

**面向微服务故障诊断与受限修复的双 Agent 系统**

推荐服务在持续负载下意外退出。值班人员首先要确定它为什么退出，然后才能决定该重启服务、检查依赖，还是修改代码。TraceWise 把这件事交给两个独立的模型会话。诊断 Agent 调查运行现场，修复 Agent 在隔离目录提出补丁。控制器检查工具权限，并用测试和运行数据验收结果。

**[从一条告警开始学](docs/guide.md)**　·　[离线互动课](docs/learn.html)　·　[逐单检查评测](docs/evaluation.md)　·　[在本机运行双 Agent](runtime/README.md)

## 第一次打开项目

最简单的方式是下载仓库后双击 `docs/learn.html`。不用安装依赖，可以拖动滑块观察内存增长、切换工单查看得分，再点击“显示代码字段”对照源码。

在仓库根目录打开终端，用 Python 3.10 或更高版本执行。以下命令只读取随仓库提供的实验记录，使用标准库，可断网运行。

```powershell
python demo.py
python demo.py --stages
python -m eval.run --stage base --only s1 s2
```

第一条看推荐服务为什么退出，诊断会话查了什么，补丁通过了哪些测试。第二条看 [9B 双 Agent 三阶段实测](docs/sdk-stages.md)，包括模型单、控制器去重和工具执行。第三条单独回放 9B 基座在两类告警上的受限决策。商品服务名称选对了，为什么整单仍未通过？从输出的 `kind_ok` 可以追到[具体判分逻辑](eval/metrics.py)。

## 飞书诊断卡片

执行 `python demo.py --card` 即可把随库的推荐服务告警生成本地预览。打开 `runs/card-preview/s4/feishu-card.html`，同目录的 JSON 是飞书卡片内容。加 `--run <工单目录>` 可读取已有的 `report.json`，回放会标明来源，原记录保持不变。

双 Agent 和 S4 实机运行完成后会自动在各自目录生成卡片。橙色表示待人工复核，绿色表示隔离验证通过，尚未发布。默认只预览，不向群里发消息。

如需推送，在当前终端设置 [飞书群自定义机器人](https://open.feishu.cn/document/client-docs/bot-v3/add-custom-bot?lang=zh-CN) 的 `FEISHU_WEBHOOK_URL`。启用签名校验时另设 `FEISHU_SECRET`。在 `runtime/dual_agent.py` 或 `runtime/s4_live.py` 启动命令末尾加 `--send-feishu`，每单发送一张。也可以用 `python demo.py --card --send-feishu` 发送一张注明回放的演示卡片。发送前确认群聊与卡片内容，勿将密钥写进仓库。

实机报告中的 `feishu.status` 记录通知结果。只有机器人接口返回成功才记录为 `accepted`，不代表群成员已读。通知失败不影响诊断或补丁验收结果。

## 一张工单怎么走

```mermaid
flowchart LR
    A[告警] --> B{控制器去重}
    B -->|已处理| C[关联已有工单]
    B -->|新工单| D[诊断 Agent]
    D <--> E[指标 · 进程 · 变更]
    E --> P[证据压缩与每轮预算]
    Q[开发集候选与验证结果] --> R{匹配且通过准入}
    R -->|可选历史建议| P
    P --> D
    D <-->|按需查询| F[(Milvus 工单记忆)]
    D --> G{权限与证据检查}
    G -->|证据不足| H[人工复核]
    G -->|获准的动作| I[隔离服务处置与复查]
    G -->|需要改代码| J[修复 Agent]
    J --> K[隔离编辑与测试]
    K --> L[独立回归与容器验证]
    L --> M[记录结果]
    M --> N[飞书卡片 · 默认本地预览]
    M -->|合格工单| F
```

三阶段实验把同一条广告告警在同一控制器进程内投递两次，校验第二次是否跳过模型和工具。单张工单的独立进程之间不共享去重状态。

两个会话共用本机 Qwen3.5-9B。Claude Agent SDK 组织工具调用，`PreToolUse` 在执行前检查角色、参数和顺序。能修改哪些文件由本单授权决定。实时实验只操作隔离的演练服务。

在本机也可以[选择 1.7B 诊断模型](runtime/README.md#可选的-17b-诊断模型)，由小模型按步选择现场证据、判断服务和处置方向。代码修复仍由独立的 9B 会话处理。该选项需要同级 TraceWise-RL 项目，默认运行不依赖它。

## 模型每轮真正读到了什么

普通工单和 S4 都在 SDK 发起本机推理前检查上下文。诊断侧压缩长观测，按现场证据检索候选 Skill。修复侧使用独立会话，只压缩冗长的测试清单。默认每轮 2,048 个输入 token。当前候选未通过准入，命中时会留下记录，不会进入默认提示。S4 固定内存手册与按需查询的 Milvus 历史工单分别管理。

运行 `python demo.py --context` 看四组结果。运行 `python demo.py --run runs/skill-eval-20261224-010119-459160/candidate/s2` 可在本机核对逐轮输入和注入状态。[实机命令与评分说明](runtime/README.md#4-核对上下文和-skill-是否进入模型)

## 如何阅读实验结果

| 问题 | 可以核对的结果 | 从哪里开始 |
| --- | --- | --- |
| 9B 三组权重接入同一套双 Agent 后表现如何 | 首轮 13 类受控场景，Base、SFT-v9、GRPO-step15 分别严格通过 9/25、19/25、16/25。指定修复验收分别为 3/5、1/5、1/5。SFT 与 GRPO 的分差来自重复的 S9，单独补测时该题结果反转 | [统一评测](docs/sdk-stages.md) · `python demo.py --stages` |
| 推荐服务的内存增长能否受控 | 独立探针各调用 5,000 次，历史记录增量从 5,000 降到 999 条。Docker 修复容器实测 524,895 次内部调用，期间未发生 OOM | [单次实测采样](reports/s4.json) · `python demo.py` |
| 同样的告警换一种写法会怎样 | 9B 基座的受限决策回放中，整单通过数从完整文本的 12/25 降至遮蔽文本的 8/25。样本包含重复输入及控制器去重 | [逐单判分](docs/evaluation.md) · `python -m eval.run --stage base --variant masked` |
| 压缩和检索是否总能提高准确率 | 1.7B 独立实验在 132 个上下文上减少 31.6% 输入 token。验证集上 Skill 组仅 6/24，低于同预算无检索的 8/24，候选未启用 | [实验解读](docs/guide.md) · `python -m insights` |
| 接入 9B 会话后有何变化 | 两单录制观测，四组实际推理。自动组与基线均通过 1/2，累计输入 5,589 → 5,314，工具执行 7 → 8 次。隔离候选组注入 7 轮，未增加通过数 | [分组与失败记录](reports/agent_context.json) · `python demo.py --context` |

**双 Agent 实时运行按每一单的事件、补丁和回归报告验收。** 受限决策回放只衡量模型与控制器在固定场景中的选择。历史对照表包含多个模型阶段，核对本页时请选择 `base`。一次容器实验不能推出生产成功率。

## 从哪里读代码

| 目录 | 建议先看的函数或文件 |
| --- | --- |
| `runtime/` | `s4_live.py` 的 `demo` 串起告警、诊断、修复、验收。再看 `dual_hooks.py` 和 `dual_memory.py` |
| `runtime/dual_context.py` | `Context.generate` 负责每轮预算，`dual_observation.py` 选证据，`dual_skills.py` 判断准入，`skill_eval.py` 跑配对实验 |
| `eval/` | `expected.json` 定义判分标准，`metrics.py` 的 `extract` 检查单张工单，`aggregate.py` 汇总 |
| `insights/` | `context.pack` 为证据分配预算，`skills.admission` 决定经验能否启用 |
| `reports/` | 脱敏后的容器采样、评测成绩、上下文计数、候选经验验证结果 |
| `tests/` | 用 `python -m unittest discover -s tests -v` 验证离线逻辑 |

实时推理还需要本机模型、控制器和演练服务。先按[环境检查](runtime/README.md)确认资源。权重、个人配置、授权依赖、服务工作目录及完整日志均留在本机。
