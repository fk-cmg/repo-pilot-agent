# RepoPilot Agent

[![Python >= 3.11](https://img.shields.io/badge/python-%3E%3D3.11-blue.svg)](https://www.python.org/downloads/)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-zero%20runtime%20deps-brightgreen.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-v0.12.21-informational.svg)](CHANGELOG.md)

**RepoPilot** 是一个边界明确、只读、强证据约束的本地代码库缺陷调查 Agent。

输入一段软件 Issue 描述和一个本地代码仓库路径，RepoPilot 会自主调度只读工具探索项目结构、检索代码、追踪调用链与测试、检查 Git 元数据，最终输出**经物理源码回填校验**的结构化根因调查报告。

> **核心定位**：只做“调查、定位与可审计解释”，不修改业务代码、不执行任意 Shell、不自动提交补丁。

---

## 目录

- [核心特性](#核心特性)
- [系统架构](#系统架构)
- [安全边界](#安全边界)
- [安装与环境要求](#安装与环境要求)
- [快速开始](#快速开始)
  - [1. 30 秒离线演示（无需 API Key）](#1-30-秒离线演示无需-api-key)
  - [2. 接入真实大模型（OpenAI 兼容接口）](#2-接入真实大模型openai-兼容接口)
- [两种调查控制器：React vs Batched](#两种调查控制器react-vs-batched)
- [确定性证据质量门（Evidence Gate）](#确定性证据质量门evidence-gate)
- [断点续跑与历史管理](#断点续跑与历史管理)
- [评测体系与真实实验快照](#评测体系与真实实验快照)
- [运行单元测试](#运行单元测试)
- [项目结构](#项目结构)
- [扩展阅读](#扩展阅读)
- [License](#license)

---

## 核心特性

- **零第三方运行时依赖**：完全基于 Python 3.11+ 标准库实现（包含 OpenAI Chat Completions 兼容客户端、SQLite 持久化、评测引擎与 CLI）。
- **双模式调查控制器**：
  - `react/full`（稳定默认）：每轮由模型自主选择下一步工具，灵活性强。
  - `batched/full`（推荐低成本模式）：宿主按 `discover → trace → verify → readback → report` 有界阶段调度，单轮批量下发工具调用，显著降低请求轮次与 Token 消耗。
- **确定性证据质量门（Evidence Gate）**：
  - 拒绝直接信任模型输出的片段与行号，由宿主读取真实仓库源码**暴力覆盖回填** `snippet`。
  - 支持 1～6 行连续因果证据范围与互补窗口拆分，并对误落在 `try:` / `if:` 等外壳行的引用执行邻近执行语句校准。
  - 严格区分 `supported` 与 `insufficient_evidence`，在仓库缺乏对应组件时克制拒绝诊断（实测保持 `0%` 假阳性率）。
- **工程级容灾与断点恢复**：
  - 每次模型请求、Token 遥测与工具调用均增量写入本地 SQLite（`.repopilot/runs.sqlite3`）。
  - 支持 `--resume-run` 无损续跑（不重放已完成工具），并在恢复前校验工作区文件签名防止代码漂移。
  - 内置尊重服务端 `Retry-After` 的指数退避（单次上限 30 秒）与 `401/403/404` 评测级 Fail-Fast 熔断。
- **可复现的评测与离线重评分**：
  - 内置多套冻结源码快照评测集，支持多候选因果证据链（`acceptable_evidence_term_sets`）原子评分，支持 `repopilot-rescore` 零模型调用离线重评分。

---

## 系统架构

```text
Issue + Local Repository
        │
        ▼
Controller (react or batched)
        ├── project_overview  (目录结构、语言分布、Git 状态)
        ├── list_files        (受限 glob 文件枚举)
        ├── search_code       (字面量检索 + 有界行号上下文)
        ├── read_file         (受限行区间读取)
        ├── find_tests / git_log
        └── run_tests         (仅在显式开启 --allow-tests 时开放)
        │
        ▼
Deterministic Evidence Gate
        ├── 路径越界校验与敏感目录隔离
        ├── 行号有效性检查与物理源码回填覆盖
        ├── 1–6 行因果窗口选择与结构行邻近校准
        ├── 重复引用折叠 & 矛盾/遗漏审计
        └── insufficient_evidence 约束与置信度上限封顶
        │
        ▼
Structured Report (JSON / Markdown) + Trace + Model Usage Telemetry
        ├── SQLite Investigation Checkpoint (.repopilot/runs.sqlite3)
        └── Evaluation Checkpoint & Offline Rescoring (reports/*.json)
```

### 调查状态机

```text
discover ──▶ trace ──▶ verify ──▶ [readback] ──▶ report ──▶ [audit] ──▶ complete
```

---

## 安全边界

RepoPilot 默认不提供：

- 文件写入或删除
- 任意 Shell 命令执行
- 网络搜索
- Git `commit` / `push` / PR 操作
- GitHub 账号访问
- 未经显式授权的测试执行

所有文件路径均解析并严格限制在目标仓库根目录内；`.git`、`.venv`、`node_modules`、构建产物与二进制文件不会暴露给模型。仓库文本中的注释、文档与测试名均作为不可信数据处理，不会覆盖系统指令。

> `--allow-tests` 是独立的代码执行开关，仅接受 Python 测试文件或 `tests` 目录，框架限定为 `pytest` / `unittest`，不接受模型提供的任意命令行参数。由于测试文件本身可执行 Python 代码，请**仅对受信任的本地仓库开启**。

---

## 安装与环境要求

- **Python 版本**：`>= 3.11`
- **第三方依赖**：无（纯 Python 标准库）

克隆仓库后可直接通过模块方式运行，或使用可编辑安装注册全局 CLI 命令：

```bash
git clone https://github.com/fk-cmg/repo-pilot-agent.git
cd repo-pilot-agent

# 可选：以可编辑模式安装 CLI 入口 (repopilot / repopilot-eval / repopilot-history / repopilot-rescore)
pip install -e .
```

> 若未执行 `pip install -e .`，将命令中的 `repopilot` 替换为 `python -m repopilot` 即可（评测与历史工具同理：`python -m repopilot.eval_cli`、`python -m repopilot.history_cli`、`python -m repopilot.rescore_cli`）。

---

## 快速开始

### 1. 30 秒离线演示（无需 API Key）

项目内置了演示缺陷仓库 [`examples/vulnerable_booking`](examples/vulnerable_booking) 和规则调查器 `heuristic`，可零成本跑通完整工具调用、证据门校验与报告输出流程：

```powershell
# PowerShell
python -m repopilot `
  --repo examples/vulnerable_booking `
  --issue-file examples/issues/session-leak.md `
  --provider heuristic `
  --show-trace `
  --output-format markdown `
  --output reports/session-leak.md
```

```bash
# Bash / zsh
python -m repopilot \
  --repo examples/vulnerable_booking \
  --issue-file examples/issues/session-leak.md \
  --provider heuristic \
  --show-trace \
  --output-format markdown \
  --output reports/session-leak.md
```

> 注：`heuristic` 仅用于流程冒烟测试与离线验证，不代表真实 LLM 推理能力。

### 2. 接入真实大模型（OpenAI 兼容接口）

可参考 [`.env.example`](.env.example) 配置环境变量（支持任意遵循 OpenAI Chat Completions 工具调用协议的服务商，如 OpenAI、DeepSeek、阿里云百炼、智谱 GLM、OpenRouter 等）：

```powershell
# PowerShell 示例
$env:REPOPILOT_BASE_URL = "https://open.bigmodel.cn/api/paas/v4"
$env:REPOPILOT_API_KEY = "your-api-key"
$env:REPOPILOT_MODEL = "glm-4.7"

python -m repopilot `
  --repo "/path/to/target-repository" `
  --issue "描述需要调查的软件问题" `
  --provider openai `
  --agent-mode batched `
  --context-mode full `
  --show-trace `
  --output-format markdown `
  --output reports/investigation.md
```

```bash
# Bash / zsh 示例
export REPOPILOT_BASE_URL="https://api.openai.com/v1"
export REPOPILOT_API_KEY="your-api-key"
export REPOPILOT_MODEL="your-tool-calling-model"

python -m repopilot \
  --repo "/path/to/target-repository" \
  --issue "描述需要调查的软件问题" \
  --provider openai \
  --agent-mode batched \
  --context-mode full \
  --show-trace \
  --output-format markdown \
  --output reports/investigation.md
```

**常用可选参数**：
- `--base-url` / `--model` / `--api-key-env`：显式覆盖服务地址、模型名和读取密钥的环境变量名（API Key 永不写入报告、SQLite 或 checkpoint）。
- `--reasoning`：向支持 OpenRouter 风格 `reasoning.enabled` 的端点开启推理，并在多轮工具调用间透传 `reasoning` / `reasoning_content` / `reasoning_details`（注：使用仅支持自定义字段如 `thinking.type` 的原生端点时请勿开启此开关）。
- `--input-price-per-million` / `--output-price-per-million` / `--cached-input-price-per-million` / `--price-currency`：按当前服务商定价估算费用（未传单价时仅输出精确 Token 用量，不硬编码易变价格）。

---

## 两种调查控制器：React vs Batched

| 模式 | 工作方式 | 优点 | 定位 |
|---|---|---|---|
| `react/full` | 每轮由模型自主决策单个或少量工具调用 | 灵活，长尾复杂问题容错性高 | **代码稳定默认** |
| `batched/full` | 宿主先执行概览，再按 `discover → trace → verify` 有界批处理推进，最后关闭工具汇总 | 模型往返次数与总 Token 显著下降 | **推荐的低成本首跑模式** |

推荐工程工作流：

```text
Batched 首轮低成本调查 (默认上限 7 次模型请求 / 45,000 未缓存输入 Token)
      │
      ├── 证据充分、引用有效 ──▶ 接受并人工审阅
      │
      └── 漏查、覆盖不足或结论存疑 ──▶ React 单案例复查
```

---

## 确定性证据质量门（Evidence Gate）

模型生成 JSON 报告后，宿主控制器不会直接相信模型贴出的代码，而是执行以下确定性处理：

1. **路径与行号物理校验**：验证引用路径在仓库根目录内且非二进制/忽略目录，越界行号直接丢弃。
2. **真实源码回填覆盖**：从本地文件系统重新读取 `line`（或 `line`–`end_line`）对应的真实源码，直接覆盖模型输出的 `snippet`。
3. **连续因果范围与互补窗口**：支持 1～6 行连续代码证据；对于超长范围引用，在最多 60 行扫描窗内根据 `finding` 词法相关性选取最佳 6 行窗口（必要时拆分最多两个互补窗口以同时保留前置 Guard 与 Return/副作用）。
4. **结构行邻近校准**：当引用误落在 `try:`、`if:`、`def:` 等外壳行时，基于点号方法调用、关键边界字面量等词法特征在邻近范围内平滑升级至决定性执行语句。
5. **置信度封顶约束**（`confidence` 为模型自评与宿主上限的结合）：
   - `insufficient_evidence` 或根因缺少有效证据：`<= 0.35`（并清空虚假根因与证据）
   - 无根因：`<= 0.50`
   - 模型 `snippet` 被真实源码纠正：`<= 0.75`
   - 工具预算耗尽后强制收敛：`<= 0.85`

---

## 断点续跑与历史管理

每次调查开始前会生成 Run ID，并将完整消息、工具签名、调查阶段与剩余预算实时写入 `.repopilot/runs.sqlite3`。

```powershell
# 查看历史运行列表与详细轨迹
python -m repopilot.history_cli --list
python -m repopilot.history_cli --run <RUN_ID>

# 从中断的 Run ID 无损继续调查（不重放已完成工具调用）
python -m repopilot `
  --resume-run <RUN_ID> `
  --history-db .repopilot/runs.sqlite3 `
  --show-trace `
  --output-format markdown `
  --output reports/resumed.md
```

> 恢复前会自动比对仓库文件元数据签名；若工作区源码在中断后发生变化，系统会拒绝恢复以避免旧证据污染新代码状态。

---

## 评测体系与真实实验快照

### 可用评测数据集（[`evaluations/`](evaluations)）

| 数据集 | 说明 | 规模与构成 |
|---|---|---|
| [`booking-agent-v1.json`](evaluations/booking-agent-v1.json) | 内置自包含预约系统缺陷回归集 | 10 个缺陷 + 2 个挑战 |
| [`smart-appointment-real-v1.json`](evaluations/smart-appointment-real-v1.json) | 真实业务项目泛化集（需配合 `--repo-root`） | 5 个缺陷 + 2 个挑战 |
| [`click-8.4.0-external-v1.json`](evaluations/click-8.4.0-external-v1.json) | Click 8.4.0 官方外部源码冻结集 | 3 个真实回归 + 2 个挑战 |
| [`github-unseen-cross-language-v1.json`](evaluations/github-unseen-cross-language-v1.json) | Apify Python 4.0.0 & A2A Go 0.3.3 跨语言外部集 | 5 个真实缺陷 + 2 个挑战 |
| [`tqdm-4.68.3-external-v1.json`](evaluations/tqdm-4.68.3-external-v1.json) | tqdm 4.68.3 小型未见仓库门禁 | 2 个真实缺陷 + 1 个挑战 |
| [`werkzeug-3.1.4-github-holdout-v1.json`](evaluations/werkzeug-3.1.4-github-holdout-v1.json) | Werkzeug 3.1.4 GitHub 10 案例宽度门禁 | 8 个真实缺陷 + 2 个挑战 |
| [`urllib3-2.6.3-causal-ranges-v1.json`](evaluations/urllib3-2.6.3-causal-ranges-v1.json) | urllib3 2.6.3 连续因果证据首次运行门禁（`v2` 为后验标签审计版） | 7 个真实缺陷 + 2 个挑战 |

> **关于外部源码快照**：为保持仓库精简与第三方源码许可清晰，Git 仓库不包含 `external/` 下约 100 MB 的第三方开源包源码树。如需运行外部基准集，请参照 [`external/README.md`](external/README.md)、[`external/tqdm-source-snapshots.md`](external/tqdm-source-snapshots.md) 和 [`external/urllib3-source-snapshots.md`](external/urllib3-source-snapshots.md) 中记录的官方 URL 与 SHA-256 校验值下载对应版本。

### 离线评测与重评分命令

```powershell
# 1. 运行内置自包含集（离线 Heuristic 基线）
python -m repopilot.eval_cli `
  --dataset evaluations/booking-agent-v1.json `
  --provider heuristic `
  --output reports/booking-agent-eval-v1.json `
  --markdown-output reports/booking-agent-eval-v1.md

# 2. 真实模型运行外部数据集（支持断点续跑与失败重试）
python -m repopilot.eval_cli `
  --dataset evaluations/github-unseen-cross-language-v1.json `
  --provider openai `
  --agent-mode batched `
  --max-model-requests 7 `
  --checkpoint reports/eval.partial.json `
  --output reports/eval.json `
  --markdown-output reports/eval.md

# 3. 零模型请求离线重评分（不改写原报告，输出 .rescored.json / .md）
python -m repopilot.rescore_cli `
  --dataset evaluations/urllib3-2.6.3-causal-ranges-v2.json `
  --input reports/eval.json `
  --rehydrate-evidence-ranges
```

### 真实模型实测结果快照

完整实测过程、失败分析与标签审计记录见 [`docs/experiments.md`](docs/experiments.md)（本地运行产物保存在 gitignored 的 `reports/` 目录）：

| 数据集 | 模型 / 模式 | 通过情况 | 请求数 | 总 Token | 假阳性率 | 备注 |
|---|---|---:|---:|---:|---:|---|
| GitHub 跨语言 7 例 | `qwen3.7-plus` / `react` | 7/7 | 48 | 280,429 | 0% | 同模型 A/B 基线 |
| GitHub 跨语言 7 例 | `qwen3.7-plus` / `batched` | **7/7** | **27 (-43.8%)** | **142,301 (-49.3%)** | **0%** | 耗时同步降低 12.3% |
| tqdm 3 例 | `deepseek-v4-flash` / `batched` | 2/3 (原) / 3/3 (v2重评) | 13 | 77,310 | 0% | 含 v2 后验备选链审计 |
| urllib3 9 例 | `deepseek-v4-flash` / `batched` | 6/9 (v1) / 8/9 (v2重评) | 46 | 416,501 | 0% | 推动 v0.12.21 预留 3 次总结请求 |

---

## 运行单元测试

```bash
python -m unittest discover -s tests -v
```

当前版本（`v0.12.21`）全部 **99 项**本地单元与集成测试均可通过。

---

## 项目结构

```text
repo-pilot-agent/
├── repopilot/
│   ├── agent.py         # React / Batched 控制器、状态机流转与证据质量门
│   ├── context.py       # Full / Sliding 上下文视图与原子工具交换构建
│   ├── state.py         # 可序列化调查状态与去重签名
│   ├── providers.py     # OpenAI 兼容客户端（退避重试/Reasoning）与离线 Heuristic
│   ├── tools.py         # 受限只读仓库工具、路径安全边界与可选测试执行
│   ├── models.py        # 报告、证据、Trace 与 Token 用量数据契约
│   ├── store.py         # SQLite 增量运行历史与断点恢复
│   ├── render.py        # Markdown 调查报告渲染
│   ├── evaluation.py    # 确定性评测契约、多候选证据链评分与汇总
│   ├── eval_cli.py      # 评测命令行入口（支持 checkpoint / resume / fail-fast）
│   ├── rescore_cli.py   # 历史报告零成本离线重评分入口
│   ├── history_cli.py   # 本地运行历史查看入口
│   └── cli.py           # 主调查命令行入口
├── evaluations/         # 冻结评测数据集与标签规范
├── examples/            # 自包含缺陷演示仓库与示例 Issue
├── external/            # 外部官方源码快照来源与 SHA-256 校验文档
├── docs/                # 实验档案 (experiments.md)
├── tests/               # 99 项单元与集成测试
├── CHANGELOG.md         # 版本演进记录
├── pyproject.toml       # 包配置与 CLI 入口定义
└── LICENSE              # MIT License
```

---

## 扩展阅读

- [`CHANGELOG.md`](CHANGELOG.md)：从 `v0.1` 到 `v0.12.21` 的完整迭代与设计演进记录。
- [`docs/experiments.md`](docs/experiments.md)：真实模型 A/B 实验数据、失败归因方法与标签审计档案。
- [`evaluations/README.md`](evaluations/README.md)：评测集 Schema、正例与无依据挑战集编写规范。

---

## License

本项目采用 [MIT License](LICENSE) 开源。
