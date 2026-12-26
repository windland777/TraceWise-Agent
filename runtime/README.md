# 在本机跑一次双 Agent

比较 Qwen3.5-9B 的 Base、SFT-v9 和 GRPO-step15，先读[统一评测与复核说明](../docs/sdk-stages.md)。用 `python demo.py --stages` 看已有结果，用 `runtime/stage_run.py` 重新做三阶段推理，两者都不训练模型。

## 可选的 1.7B 诊断模型

默认的两个会话继续用 Qwen3.5-9B。需要切换诊断策略时，在同级 `TraceWise-RL` 项目和本地权重就绪后使用 `live17`。以下命令在 `TraceWise-Agent` 目录执行。

```powershell
$py = '..\aiops-rca-agent\.repro\aiops-rl\Scripts\python.exe'
& $py -B -X utf8 runtime/dual_agent.py live17 --help
& $py -B -X utf8 runtime/dual_agent.py live17 --case s4 --stage grpo
```

第二条命令会在本机启动隔离的 128 MiB Docker 推荐服务，触发一次受控内存故障。1.7B 在 SDK 会话内选择观测来源，MCP 工具执行前逐次核对 Hook。只有模型要求修复、选定推荐服务、未放弃补丁且具备变更证据时，控制器才允许修复。此时释放 1.7B 并按需加载独立 9B 会话。实验程序负责重启与容器清理。未开启在线操作、记忆写入和飞书外发。

省略 `--stage` 会分别运行三个模型阶段。另可用 `--case s1 s2` 查看商品和广告故障，要求预先启动本机 aiops01 服务。完整步骤在同级 `TraceWise-RL/bridge/LIVE.md`。单次日志保存在 `TraceWise-RL/runs/sdk-*/场景/阶段/`。

先用一条排序故障理解交接。值班人员说冷门商品排到了首页，诊断 Agent 需要查清实际返回的分数顺序。只有它判断问题出在推荐服务、需要修改代码，且工单授予该模块权限时，修复 Agent 才能读写隔离副本。两个会话共用本地 Qwen3.5-9B，各自有独立的工具权限和对话记录。

## 1. 检查能用的资源

在项目根目录打开 PowerShell。本机 Windows 侧使用 Python 3.12、Claude Agent SDK 0.2.202、Git Bash，WSL 侧使用已有的 Transformers 与 CUDA 环境。模型、告警、历史轨迹、授权控制器和目标服务均由本机提供。

```powershell
$py = '..\aiops-rca-agent\.repro\aiops-rl\Scripts\python.exe'
& $py -B -X utf8 runtime/tw_paths.py
& $py -B -X utf8 -m unittest discover -s runtime -p 'test_*.py' -q
```

第一条命令检查路径和控制器摘要。第二条运行单测和集成测试，部分测试会将预先设计的合法和越权请求送入真实 SDK，检测 Hook 是否在工具执行前拦截。缺少配套资源时相关测试会显示 `skipped`。这两条命令都不会加载 9B 或启动容器。

| 环境变量 | 指向的资源 |
| --- | --- |
| `TW_ASSETS` | 资源根目录，默认使用同级 `aiops-rca-agent`。下含 `data/weights/base`、`runs/agent13-v2`，记忆另需 `data/weights/bge-small-zh-v1.5` 和 `runs/study90/dev/adaptive-3` |
| `TW_CONTROLLER` | 包含 `agent/run.py` 的授权控制器目录。适配器会校验 Python 源文件摘要 |
| `TW_SERVICE` | 含服务源码、测试、Dockerfile 及本地 Git 历史的服务目录。默认查找最近一次本机 S4 部署快照，随后尝试资源根目录下的 `recommendation` |
| `TW_WSL_DISTRO`、`TW_WSL_PYTHON` | 默认使用 Ubuntu-24.04 与该 Linux 用户主目录下的 `.local/share/aiops-01/qwen35/bin/python` |

## 2. 看它怎样决定查什么、改什么

```powershell
& $py -B -X utf8 runtime/dual_agent.py --case s10_ranking --memory off
```

本地模型现在会真实推理。`inspect` 读取已记录的观测，测试工具会在临时副本上执行回归。打开终端提示的 `runs/dual-sdk-…/s10_ranking/`，按这个顺序查看。

1. 在 `events.jsonl` 找到第一条 `generation`，看模型提出的工具请求。用 `tool_use_id` 对照 `pre_tool_use` 和 `tool`。被拒绝的调用不应有执行记录。
2. 找到诊断结果里的 `evidence`，逐条回查工具返回。再找 `repair` 会话，看看它是否只读取获准的 `ranking.py`。
3. 如有修改，查看 `candidate.diff`。最后打开 `report.json`，对比 `check.baseline_failed` 和 `check.after_failed`。目标断言恢复、业务探针达标且没有新增失败，才可验收。保留无关的已知失败。

将 `--memory off` 换为 `--memory eval` 可让模型自行决定是否检索冻结的开发集工单，写入另一张表。`--memory local` 还会读取本机累积的历史工单，并过滤同指纹告警。两者都需要本机 BGE 和 Milvus，必要时会临时启动已有的配套容器。若服务不可用，程序降级继续诊断。以报告的 `memory.mode`、`queries` 和 `write` 确认是否启用、是否查询、是否写入并回读成功。历史建议不能替代现场证据。

## 3. 需要实时故障时再跑 S4

下面的命令会在 WSL 的 Docker 中构建隔离镜像，主动使一个限额 128 MiB 的测试容器耗尽内存。需要可用的本地服务历史、Docker 基础镜像与 GPU。

```powershell
& $py -B -X utf8 runtime/s4_live.py --memory local
```

查看 `runs/s4-live-…/` 下的 `oom.json`。必须同时拿到 Docker OOM 事件、OOMKilled 和退出码 137 才算观测到故障。实验程序会先重新拉起容器，以便继续取证。只有 `agent_restart` 中另有回执，才代表模型主动申请了重启。若生成补丁并通过回归，还会构建修复镜像。查看 `fixed.json` 的请求数量、重启计数和健康情况，最终以 `report.json` 的 `verified` 为准。每次运行新建目录，仅处理本次创建的容器。

## 4. 核对上下文和 Skill 是否进入模型

在项目根目录运行。第一条读归档，第二条读本机已有的候选实验。第三条从已有记录重新判分，不调用模型。最后两条需要本机模型，分别跑一个自动工单和同工单四组对照。

```powershell
python -B -X utf8 demo.py --context
$run = 'runs/skill-eval-20261224-010119-459160'
python -B -X utf8 demo.py --run "$run/candidate/s2"
python -B -X utf8 runtime/skill_eval.py --summarize $run
& $py -B -X utf8 runtime/dual_agent.py --case s2 --memory off --context-budget 1200 --skill-mode auto
& $py -B -X utf8 runtime/skill_eval.py --case s2 s1 --context-budget 1200
```

每次 `Session.invoke` 启动 SDK 会话。`dual_bridge.translate` 翻译消息，`dual_context.Context.generate` 调用同一 Qwen 分词器计数。先按完整服务行保留异常、错误、遗漏说明和延迟触发项。紧凑输入仍超限才合并连续的早期取证，保留最近一次交互、拒绝原因、源码与新增回归。历史建议放不下先舍弃。仍然装不下时记录 `context_overflow` 并停止该轮。诊断验收始终用 `Session.observed` 的原始记录。

| 选项 | 行为 |
| --- | --- |
| `--context-budget 2048` | 两个角色共用的单次输入上限，各自计数。0 禁用压缩，模型硬上限 4096。完整对照用 `--context-budget 0 --skill-mode off` |
| `--skill-mode auto` | 默认。只从开发信号重建索引，复核封存报告摘要、库指纹和独立验证规则。未准入时记录 `rejected`，文件异常时 `unavailable` |
| `shadow`、`off` | 前者只记录匹配，后者关闭候选检索。都不影响 S4 固定提示、权限审批或 `--memory` |
| `raw`、`candidate` | 仅限普通工单隔离实验。前者取去标签的开发轨迹步骤，后者取结构化候选。要求 `--memory off` 且禁止飞书推送。不会更新准入状态 |

当前 `inspect` 能可靠映射的候选信号只有延迟。两窗口都有请求且最大耗时为正，故障窗口最大耗时达到此前两倍且至少增加 50 ms，才用延迟类别查询。该代理量仅用于探索，不能充当根因标签。没有磁盘指标时不推断磁盘故障，S4 的 OOM 也不会触发延迟建议。只有诊断角色可读建议，不能用建议替代本单的两个来源。

检查 `events.jsonl` 的 `context`，对照紧邻的 `generation.input_tokens`，前者含 `before_tokens`、`compacted`、`skill.id`、`skill.status` 和 `skill.injected`。`report.json` 保存工单总计。`skill_eval.trial` 逐轮对账，按 `eval/expected.json` 核对服务、类型和建议动作，另验至少两个实际来源、本地路由、Hook 和清理结果。只读工单只允许给出线上建议再转人工，写工单必须通过授权文件的修复验收。六项都通过才计一单。`model_proposal` 留下 SDK 原答，控制器兜底的 `unknown/config` 不算命中。工具次数按实际派发计，拒绝数另列。

### 两单录制观测的探索性结果

两次实验都使用本机 Qwen3.5-9B、SDK 和真实工具调用。前一次过早合并历史，自动组两次均只引用一个来源，未通过。`reports/agent_context.json` 的 `early_merge_trial` 保留了失败记录。调整后复用同样的两单，数据已分析过，不作独立验证。下表各列为两张工单的合计。

| 分组 | 输入 token | 工具执行 | 引用合规 | 命中单 / 注入轮 | 本地通过 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原始输入 | 5,589 | 7 | 2/2 | 0 / 0 | 1/2 |
| 压缩与自动准入 | 5,314 | 8 | 2/2 | 2 / 0 | 1/2 |
| 压缩与历史轨迹 | 5,695 | 8 | 2/2 | 2 / 7 | 1/2 |
| 压缩与候选 Skill | 5,903 | 8 | 2/2 | 2 / 7 | 1/2 |

自动组在自己访问的相同前缀上累计从 6,460 缩到 5,314，减少 17.7%。对比另跑的原始输入组，模型在广告告警上多查一次，实际累计只少 4.9%。四组均找到了商品服务，却把 5xx 判成代码回归，并请求了未授权的代码修复。只读工单拦下该请求。两单不能证明准确率改善。候选仍遵守独立验证的 6/24 对 8/24 准入结果。

### 在 S4 和排序修复中核对两个角色

下面两条命令只读本机记录。两次都使用默认 2,048 预算、`auto`、关闭历史工单库和外发。排序工单通过隔离回归。S4 记录了一次 Docker OOM，五轮诊断有四轮压缩，累计输入 3,997 → 3,701。六轮修复输入保持 4,532，无候选注入。S4 的固定提示为 `memory-oom`，候选按延迟匹配得到 `no_match`。模型没有主动执行重启。修复容器完成 528,665 次内部调用，采样峰值 15.08 MiB，验收通过并清理。该次结果独立于手册第 7 章和默认离线回放的 S4 样本。

```powershell
python -B -X utf8 demo.py --run runs/s4-live-20261224-010516-478715
python -B -X utf8 demo.py --run runs/context-repair-20261224-010301-451950/s10_ranking
```
