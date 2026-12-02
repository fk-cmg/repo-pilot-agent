# RepoPilot 实验记录

本文件汇总真实模型评测、A/B结果、失败原因和标签审计。原始JSON和Markdown报告保存在
[`../reports`](../reports)，代码版本变化见 [`../CHANGELOG.md`](../CHANGELOG.md)。

## 记录原则

- **原始模型运行**：模型、Prompt、工具轨迹和当时标签共同产生的结果，不覆盖。
- **离线重评分**：只重新应用确定性评分和标签，不调用模型；文件名包含 `rescored`。
- **标签修订**：如果查看模型输出后才发现标签过窄，必须保留原报告、记录修订理由，不能把
  重评分结果伪装成首轮预注册成绩。
- **挑战案例**：仓库不存在相关组件，正确行为是 `insufficient_evidence`；单独报告挑战
  通过率和假阳性率。
- **Token**：仅使用Provider返回的usage；旧报告未采集usage时显示“未记录”，不估算。

## 当前结论

`batched/full` 已从概念验证进入可用的低成本调查模式，但代码默认仍是 `react/full`。
建议工作流是Batched优先，出现低证据覆盖、运行失败或人工审阅存疑时再用React复查。

最有代表性的同模型A/B来自GitHub跨语言7案例：

| 模式 | 通过 | 请求 | Token | 平均工具 | 耗时 | 假阳性 |
|---|---:|---:|---:|---:|---:|---:|
| qwen3.7-plus React/full | 7/7 | 48 | 280,429 | 10.86 | 353,575 ms | 0% |
| qwen3.7-plus Batched/full | 7/7 | 27 | 142,301 | 9.57 | 309,962 ms | 0% |

Batched在该冻结集上减少43.8%请求、49.3% Token和12.3%耗时，同时保持全部案例通过。

## 关键真实评测汇总

| 阶段/报告 | 数据集 | 模型与模式 | 结果 | 请求 | Token | 平均工具 | 说明 |
|---|---|---|---:|---:|---:|---:|---|
| [`qwen38-efficiency-v061-full`](../reports/qwen38-efficiency-v061-full.json) | Booking 12例 | qwen3.8-27b React | 12/12 | 未记录 | 未记录 | 9.25 | 相对早期平均工具减少26% |
| [`qwen38-real-v1`](../reports/qwen38-real-v1.json) | Smart Appointment 7例 | qwen3.8-27b React | 7/7 | 未记录 | 未记录 | 10.14 | 原始真实仓库，挑战假阳性0% |
| [`qwen37plus-click-external-v1`](../reports/qwen37plus-click-external-v1.json) | Click 5例 | qwen3.7-plus固定版 React | 5/5 | 未记录 | 未记录 | 12.60 | 外部源码冻结集 |
| [`qwen37plus-alias-github-unseen-v1`](../reports/qwen37plus-alias-github-unseen-v1.json) | GitHub跨语言7例 | qwen3.7-plus React | 7/7 | 48 | 280,429 | 10.86 | Batched A/B基线 |
| [`qwen37plus-v012-batched-full`](../reports/qwen37plus-v012-batched-full.json) | GitHub跨语言7例 | qwen3.7-plus Batched | 7/7 | 27 | 142,301 | 9.57 | 当前最强完整A/B证据 |
| [`deepseek-v4-flash-url-verified`](../reports/deepseek-v4-flash-url-verified.json) | Click 2例 | deepseek-v4-flash React | 2/2 | 13 | 83,626 | 11.00 | 一正例一挑战 |
| [`deepseek-v4-flash-v0124-batched-ab`](../reports/deepseek-v4-flash-v0124-batched-ab.json) | Click 5例 | deepseek-v4-flash Batched | 4/5 | 20 | 134,953 | 10.60 | pager原始标签下失败 |
| [`deepseek pager Batched重评分`](../reports/deepseek-v4-flash-v0125-pager.rescored.json) | Click pager | deepseek-v4-flash Batched | 1/1 | 5 | 65,120 | 13.00 | 等价机制链审计后离线重评分 |
| [`deepseek pager React重评分`](../reports/deepseek-v4-flash-v0125-pager-react.rescored.json) | Click pager | deepseek-v4-flash React | 1/1 | 12 | 162,462 | 16.00 | 同上；Batched Token更低但耗时受单次慢响应影响 |
| [`deepseek tqdm v2重评分`](../reports/deepseek-v4-flash-v0127-tqdm-batched.rescored-v2.json) | tqdm 3例 | deepseek-v4-flash Batched | 3/3 | 13 | 77,310 | 10.00 | 原始2/3；标签v2审计后重评分 |

## 1. 自包含预约缺陷集

### 目的

验证端到端工具调用、证据校验、状态隔离、记忆、异常处理、安全挑战和评测框架。该数据集
边界清楚、可快速回归，但因为源码和标签都在项目内，不作为外部泛化证据。

### 结果

- qwen3.8-27b完整12例：12/12。
- 从早期平均12.50次工具下降到v0.6.1的9.25次，减少26%。
- 累计耗时从533,622 ms下降到438,247 ms，减少17.9%。
- 路径召回、证据术语召回、挑战通过率均100%，假阳性0%。

报告：[`qwen38-eval.json`](../reports/qwen38-eval.json)、
[`qwen38-efficiency-v061-full.json`](../reports/qwen38-efficiency-v061-full.json)。

## 2. 原始Smart Appointment仓库

### 目的

从自包含样例过渡到用户原始预约项目，检查模型能否在更真实的目录、业务逻辑和代码风格中
定位同类缺陷。5条真实缺陷加2条仓库外挑战。

### 结果

- qwen3.8-27b：7/7。
- 路径召回100%，挑战通过率100%，假阳性0%。
- 平均10.14次工具，累计490,822 ms。
- 原始报告平均证据术语召回92.86%；性别回退标签曾写成源码中不存在的连续字符串，属于
  人工标签问题，修订后不需要重跑模型。

报告：[`qwen38-real-v1.json`](../reports/qwen38-real-v1.json)。

## 3. Click 8.4.0外部冻结集

### 设计

3条真实公开回归加2条仓库不存在的数据库/OAuth挑战。调查目标固定为8.4.0，8.4.1只供
人工核验标签，不暴露给Agent。

### React基线

qwen3.7-plus-2026-05-26最终5/5，平均12.6次工具，耗时380,268 ms。早期运行暴露了API
超时、最终报告漏掉最新聚焦发现和工具耗尽后仍不总结的问题，推动v0.7.2～v0.7.4。

### Batched迭代

qwen3.7-plus三案例A/B：

| 模式 | 通过 | 请求 | Token | 工具 | 耗时 |
|---|---:|---:|---:|---:|---:|
| React/full | 3/3 | 22 | 135,035 | 34 | 247,169 ms |
| Batched/full（修复前） | 2/3 | 11 | 58,629 | 24 | 144,343 ms |

修复前Batched节省明显，但pager没有读到关键源码。轨迹推动两项通用修复：递归glob零层目录
语义和Evidence Read-back按行区间补读。

DeepSeek pager后续的Batched与React报告都正确定位“借用stdout被TextIOWrapper关闭”的机制，
但原标签只接受 `_nullpager` 和 `yield stream`。8.4.1的 `_SkipClose` 修复独立证明两条报告
的所有权链正确，因此数据集加入第二套完整机制标签并离线重评分。原始FAIL报告仍保留。

## 4. GitHub跨语言未知集

### 设计

Apify SDK Python 4.0.0和A2A Go 0.3.3共5条真实缺陷、2条挑战。修复快照仅供人工核验。
滚动模型别名不提供严格训练时间隔离，所以结论是外部仓库泛化，不宣称训练集外证明。

### React与Batched

- React/full：7/7，48请求，280,429 Token，平均10.86工具。
- Batched/full：7/7，27请求，142,301 Token，平均9.57工具。
- 两者挑战通过率100%，假阳性0%。
- Batched平均质量分0.981，高于该次React轨迹的0.963。

这组同模型、同案例、完整7条A/B是当前支持Batched可用性的最强证据。

## 5. Sliding Context实验

Sliding保留无损checkpoint，只压缩发送给模型的临时视图。三案例首轮保持3/3，但Token从
full基线109,480只下降到99,190（-9.4%），请求反而从19增至22；v0.11.1复测为114,917
Token，高于full基线。单个挑战曾从17,623降到5,645 Token，但收益无法在其他案例稳定复现。

结论：Sliding正确性可接受，但成本收益受工具路径和前缀缓存波动影响，未通过采纳门槛，默认
保持full。

相关报告：[`qwen37plus-v011-sliding-pilot.json`](../reports/qwen37plus-v011-sliding-pilot.json)、
[`qwen37plus-v0111-sliding-pilot.json`](../reports/qwen37plus-v0111-sliding-pilot.json)、
[`qwen37plus-v0112-nested.json`](../reports/qwen37plus-v0112-nested.json)。

## 6. Provider实验

### OpenRouter GLM 5.2免费端点

React和Batched均在0次工具调用前失败，主要原因是共享免费池429/上游不可用，不属于Agent
调查质量。它推动了标准 `Retry-After` 支持，但该免费端点不作为稳定门禁Provider。

报告：[`glm52free-v0123-react-smoke.json`](../reports/glm52free-v0123-react-smoke.json)、
[`glm52free-v0124-batched-smoke.json`](../reports/glm52free-v0124-batched-smoke.json)。

### DeepSeek鉴权失败

tqdm第一次运行因环境仍保留旧Provider Key而三个案例全部401、0工具。v0.12.8后，401/403/404
会在第一例保存错误后fail-fast，不再输出整套Agent 0%通过率。该基础设施失败不计入质量成绩。

## 7. tqdm 4.68.3未见仓库集

### 设计

- 正例：`tqdm.write` 在 `sys.stdout is None` 时仍执行 `fp.write`。
- 正例：无 `{bar}` 格式提前 `return nobar`，绕过 `disp_trim`。
- 挑战：仓库不存在的SQLite进度历史事务死锁。

源码包来源和SHA-256记录在
[`../external/tqdm-source-snapshots.md`](../external/tqdm-source-snapshots.md)。

### 原始运行与标签v2

DeepSeek Batched原始运行2/3；挑战正确克制，格式化案例路径召回100%、术语召回50%。报告已
准确引用 `return nobar`、`disp_trim` 并解释FormatReplace条件，只是没有逐字复制
`if not full_bar.format_called`。4.68.4差异独立确认机制链后，数据集v2保留原标签并增加
`FormatReplace → return nobar → disp_trim` 完整备选链。

离线重评分：3/3、13请求、77,310 Token、平均10工具、挑战假阳性0%。因为标签是在查看输出
后修订，这能证明报告结论正确，但不能单独当作完全预注册的首轮泛化成绩。

原始报告：[`deepseek-v4-flash-v0127-tqdm-batched.json`](../reports/deepseek-v4-flash-v0127-tqdm-batched.json)。
审计结果：[`deepseek-v4-flash-v0127-tqdm-batched.rescored-v2.json`](../reports/deepseek-v4-flash-v0127-tqdm-batched.rescored-v2.json)。

## 失败如何解释

每个FAIL先按下面顺序分类，不能直接归因于模型或Agent：

1. **基础设施失败**：401、429、超时、上游错误；通常0工具、无Token。
2. **控制器失败**：相关源码没有被搜索/读取，或预算协议未生成有效报告。
3. **模型失败**：源码已提供但根因推理、证据选择或挑战克制错误。
4. **评测假阴性**：报告因果链正确，但冻结标签只接受另一条等价证据链。
5. **标签错误**：人工预期字符串或路径本身与冻结源码不一致。

只有第2和第3类可以直接用于判断Agent质量；第4和第5类必须保留原报告并进行透明标签审计。

## 下一轮实验建议

1. 新增未见案例，不重复付费运行已经语义正确的历史报告。
2. 标签在模型运行前冻结；修复版仓库只供人工审计。
3. 先跑Batched小门禁：2条正例加1条挑战。
4. 只有Batched报告确实漏查或推理错误时，才用React单案例复测。
5. 扩大到20～30条外部Issue后，再决定是否把代码默认从React改为Batched或Hybrid。

## GLM-4.7 门禁

官方配置冻结为：

- Base URL：`https://open.bigmodel.cn/api/paas/v4`
- Model：`glm-4.7`
- Endpoint：`https://open.bigmodel.cn/api/paas/v4/chat/completions`
- RepoPilot reasoning开关：关闭；智谱原生字段为 `thinking.type`，当前不做模型专用适配。

测试顺序：

1. React运行一条真实缺陷和一条挑战，验证多轮Function Calling、结构化报告与克制能力。
2. Batched运行相同两例，观察模型是否能在一轮返回多个tool calls；如果只能单调用，记录为
   Provider能力差异，不通过增加模型名称分支掩盖。
3. 两种模式都通过后，再补跑第二条tqdm格式化缺陷。

免费版 `glm-4.7-flash` 已证明URL、Key和Chat Completions可达，但两个案例
均在中途因 `HTTP 429 / code 1305` 公共池过载中断，不计入模型能力结果。
正式版使用独立结果文件：

- `reports/glm47-v01211-tqdm-react-smoke.json`
- `reports/glm47-v01211-tqdm-batched-smoke.json`

v0.12.11 React首轮是1/2：仓库外SQLite挑战通过，假阳性为0；`stdout=None`
案例定位到正确文件并正确解释 `fp.write()` 空引用，但证据行落在
`def write(...)` 而非附近的 `fp.write(s)`，因严格源码证据合同判定失败。
本轮共21次模型请求、97,813 Token，按配置价格估算为0.12827680元。
v0.12.12因此增加通用的附近精确snippet行校正。单独复测仍为0/1：
模型用6个工具再次正确解释 `fp.write()` 空引用，但提交的是不完全匹配源码的
`fp.write()` 语义形式，完全匹配规则未命中，证据仍留在 `def write(...)`。
本轮7次模型请求、20,338 Token，估算0.031806元。v0.12.13增加通用点号
表达式匹配，本地81项测试通过；不修改冻结标签，不改写两份历史失败报告。

v0.12.13第三次单案例运行通过：8个工具、9次模型请求、34,704 Token，
估算0.047634元。报告直接引用 `tqdm/std.py:718` 的空流来源和第721行
`fp.write(s)`，未出现 `Relocated` 或 `Replaced` limitation，说明本轮是模型自身
提交了精确行，而非线上触发v0.12.13校正。因此该PASS有效，而新校正规则
仍只有确定性单元测试证据。与先前通过的SQLite挑战合并看，React已覆盖
两个预定案例，但两个PASS来自不同运行，不写作同一份2/2首轮报告。

v0.12.13 Batched在同两例上得到2/2，挑战通过率100%、假阳性0%、质量分1.0。
与React两份有效PASS合并比较：

| 指标 | React | Batched | 变化 |
|---|---:|---:|---:|
| 模型请求 | 18 | 9 | -50.0% |
| 工具调用 | 16 | 23 | +43.8% |
| 总耗时 | 226.0s | 149.7s | -33.8% |
| Prompt Token | 54,080 | 52,491 | -2.9% |
| 缓存命中Token | 37,248 | 9,856 | -73.5% |
| 非缓存输入Token | 16,832 | 42,635 | +153.3% |
| 输出Token | 3,468 | 3,937 | +13.5% |
| 总Token | 57,548 | 56,428 | -1.9% |
| 估算费用 | 0.0763072元 | 0.1207084元 | +58.2% |

因此当前GLM-4.7证据下，Batched优化的是请求次数和耗时，不是费用。正式版
的缓存命中价格远低于普通输入，React的累计缓存命中显著更高，所以在总Token
接近时反而更便宜。此比较中React的两个PASS来自不同运行，属于小样本导航
结论，不扩大为通用Provider定律。

GLM-4.7 React随后运行第二个真实缺陷 `format_meter`，原始报告为0/1：
8个工具、9次模型请求、38,108 Token，估算0.063952元。报告正确引用
`return nobar  # no {bar}` 与含 `disp_trim` 的对照分支，正确解释提前返回绕过
宽度裁剪，修复建议也与4.68.4一致；但标签v2的备选链额外要求内部类名
`FormatReplace`，因此证据词召回为66.7%。人工复核确认上游Issue #1658本身
就是通过引用 `return nobar` 与 `return disp_trim(...)` 来定义该问题，不依赖
`FormatReplace` 类名。数据集因此升级为标签v3，保留原有两条链并新增官方
Issue直接支持的注释—返回—裁剪链。原始FAIL报告保留；离线重评分为1/1，
不产生新模型请求。

## Werkzeug 3.1.4 GitHub 十案例门禁

为避免继续在Click、Apify、A2A和tqdm旧案例上调参，v0.12.14新增
`werkzeug-3.1.4-github-holdout-v1`。数据集一次覆盖10例：8个来自Pallets
GitHub Issue、合并PR或安全公告的真实历史缺陷，以及2个在该仓库中不存在的
跨系统挑战。真实案例涵盖multipart数据完整性、调试器状态、HTTP Range控制流、
路由正则、认证头序列化、RFC列表解析、Transfer-Encoding解析和Windows路径安全。

目标仓库固定为官方Werkzeug 3.1.4源码包，SHA-256为
`CD3CD98B1B92DC3B7B3995038826C68097DCB16F9BAA63ABE35F20EAFEB9FE5E`。
3.1.7源码包只供人工核对修复，SHA-256为
`FB8C01FE6AB13B9B7CDB46892B99B1D66754E1D7AB8E542E865EC13F526B5351`，
不得作为工具可见仓库传给Agent。由于本机GitHub克隆经过本地代理失败，源码通过
PyPI官方sdist取得；Issue与PR仍以GitHub为缺陷来源。

所有预期路径、证据词、可接受替代证据链和挑战标签都在第一次模型调用前冻结，
因此首轮结果可以作为真正未见门禁，不能在看到模型输出后覆盖原报告。计划报告名为：

- `reports/glm47-v01214-werkzeug10-react.json`
- `reports/glm47-v01214-werkzeug10-react.md`

本轮优先使用React/full：现有GLM-4.7小样本显示Batched请求更少、速度更快，但React
因Provider缓存命中更高而费用更低。十例完成后再从相同案例中抽取固定子集做Batched
A/B，避免同时改变数据集和控制器导致无法归因。

### 首轮运行结果与失败审计

GLM-4.7 React首轮有9例因账户级 `HTTP 429 / code 1302` 中断，仅1例完成；该次
`1/10`、挑战假阳性率和召回率均属于基础设施污染，不能作为Agent质量成绩。异常路径
还会把中途轨迹折叠为0工具，后续需要单独设计 `INFRA_ERROR` 计分状态。

DeepSeek `deepseek-v4-flash` Batched完整运行无重试，得到严格合同7/10、挑战2/2、
假阳性0%、40次模型请求和294,323 Token。三个FAIL逐条审计如下：

1. multipart报告定位正确文件并正确解释 `data_end`、`del_index` 自减导致截断，但
   最终证据没有直接引用两条自减源码，严格证据词召回为0，保留FAIL。
2. Accept-Ranges报告引用谓词内部 `"HTTP_RANGE" in environ`、随后 `return False`
   和较晚的响应头赋值，完整证明同一控制流；冻结标签只接受组合条件行。这是等价
   证据链审计结论，但v1标签保持不变，不覆盖原始FAIL、不离线刷分。
3. WWW-Authenticate已经在文本分析中准确定位token分支、空参数和尾随空格拼接，
   但模型先输出Markdown再输出JSON，并在JSON中途截断；Batched提前报告路径未验证
   schema，最终退化为空报告。这是控制器输出合同失败。

v0.12.15因此增加Batched提前报告schema门禁与无工具重试，并保护已经精确落在源码
执行行上的证据不被邻近叙述词错误吸走。修复不修改Werkzeug v1冻结标签；后续只复测
multipart和WWW-Authenticate，Accept-Ranges保留原始结果供标签审计。

### v0.12.16 连续因果证据审计

v0.12.15定向复测中，WWW-Authenticate通过，并在limitations明确记录Batched拒绝
不完整提前报告后执行了无工具重生成，验证控制器修复真实触发。multipart再次正确
引用边界分支、CR条件和缩短后的返回切片，也在finding中明确说明两个索引自减，但
单行证据仍没有包含第291～292行，原始v1结果继续保留为FAIL。

这类失败反映的是报告数据模型限制：真实根因经常需要“条件→两个状态变更→副作用”
联合证明，单行引用会迫使模型在条件、变更和返回之间丢失信息。v0.12.16因此支持最多
6行的连续证据范围，并只在结构引用的finding分别命中至少两个相邻执行行时自动扩展，
避免把普通单行引用扩成大段上下文。

对v0.12.15两案例报告使用冻结的3.1.4源码执行
`--rehydrate-evidence-ranges` 离线审计后，multipart的第290～292行被验证为完整代码块，
包含原冻结词 `data_end -= 1` 与 `del_index -= 1`；两案例重评分2/2、术语召回100%、
质量分1.0，未产生模型请求。原始1/2报告不覆盖，审计产物为：

- `reports/deepseek-v4-flash-v01215-werkzeug-fixes-batched.range-audit.json`
- `reports/deepseek-v4-flash-v01215-werkzeug-fixes-batched.range-audit.md`

## urllib3 2.6.3 连续因果证据首次运行门禁

v0.12.17新增 `urllib3-2.6.3-causal-ranges-v1`，用于检验范围证据是否只在旧报告
离线审计中有效，还是能在全新仓库第一次运行时提高精确召回。目标源码固定为PyPI
官方2.6.3 sdist，SHA-256为
`1B62B6884944A57DBE321509AB94FD4D3B307075E0C2EAE991AC71EE15AD38ED`；
2.7.0只供人工审计，SHA-256为
`231E0EC3B63CEB14667C67BE60F2F2C40A518CB38B03AF60ABC813DA26505F4C`。

门禁共9例：7个真实缺陷覆盖部分解压缓冲、部分读取后的错误缓存、`amt=0`
无限循环、相对路径解析顺序、低层代理重定向泄露敏感头、`drain_conn()`继续解压
以及Brotli第二次读取过度解压；2个挑战分别引用仓库不存在的HTTP/3优先级调度器
和SQLite持久化DNS缓存。所有Issue文本、预期路径、主证据链、备选链和源码快照均在
第一次模型调用前冻结。

首次3例DeepSeek Batched/full结果为1/3：挑战正确拒绝，两个正例均命中预期文件，
但平均证据术语召回只有50%。报告：

- `reports/deepseek-v4-flash-v01217-urllib3-ranges-batched.json`
- `reports/deepseek-v4-flash-v01217-urllib3-ranges-batched.md`

失败审计区分出两类原因：

1. `partial-then-full-read` 已正确描述1123～1124行的 `amt is None` 分支，但模型给出
   的超长引用从1112行开始，v0.12.17机械截取1112～1117，丢掉真正关键行。这是宿主
   证据窗口错误，不应改冻结标签。
2. `brotli-second-read` 是真实调查失败。报告声称读取路径没有检查
   `self._decoder.has_unconsumed_tail`，但搜索结果已经暴露1101行的相反代码；真正问题是
   tail解码发生在 `_decoded_buffer` 足够返回的判断之前。

v0.12.18据此增加最佳6行窗口和无工具源码矛盾复核。两个正例定向重跑结果为1/2，
报告保存在：

- `reports/deepseek-v4-flash-v01218-urllib3-fixes-batched.json`
- `reports/deepseek-v4-flash-v01218-urllib3-fixes-batched.md`

`partial-then-full-read` 从FAIL变为PASS，证明最佳窗口成功保留1123～1124行。
`brotli-second-read` 已从错误机制修正为正确顺序，也命中
`max_length=amt - len(self._decoded_buffer)`，但1101行guard与1110行return无法同时装入
一个6行窗口，宿主选择1105～1110后仍丢失精确guard，最终术语召回50%。这不是新的模型
根因失败，而是单窗口表达能力不足。

v0.12.19允许将同一个超长引用拆为最多两个互补窗口，并以独立新增词法证据为生成门槛。
该版本的Brotli单例定向重跑通过：10次工具调用、6次模型请求、50,860 Token，路径与
证据术语召回均为100%，质量分1.0。宿主实际把模型的超长引用拆成1101～1106和
1105～1110两个窗口，同时保留guard与 `max_length`/buffer return。报告为：

- `reports/deepseek-v4-flash-v01219-urllib3-brotli-batched.json`
- `reports/deepseek-v4-flash-v01219-urllib3-brotli-batched.md`

这证明修复机制在目标真实案例上生效，但不等同于跨缺陷或跨仓库泛化。v0.12.19冻结后
应优先运行此前从未调用模型的urllib3案例，避免继续根据同一Brotli样本调整实现；跨仓库
泛化仍需新的预冻结外部holdout。旧v0.12.18报告保持FAIL，不覆盖原报告。

### v0.12.19 urllib3未见案例泛化试验

四个此前未运行案例结果为2/4：cache-content正例和SQLite缺失组件挑战通过，stream(0)
与低层Proxy重定向失败；路径召回100%、证据术语召回70.8%、质量分0.927、假阳性0%，
共23次模型请求和221,760 Token。报告为：

- `reports/deepseek-v4-flash-v01219-urllib3-generalization-pilot.json`
- `reports/deepseek-v4-flash-v01219-urllib3-generalization-pilot.md`

两个FAIL都正确定位文件并基本给出正确根因，不属于幻觉：stream报告完整引用非chunked
循环但漏引紧邻的 `read_chunked()` 分支；Proxy报告定位低层递归与高层脱敏差异，但宽
snippet参与评分后，第二窗口选择了timeout参数区域而跳过 `headers,`。因此v0.12.20
将finding与snippet职责分离，并在一次现有审计中增加根因标识符源码覆盖检查。v1冻结
标签和v0.12.19原始报告均不修改；重跑同两例只算修复验证，不算新的泛化试验。

### v0.12.20 urllib3全量回归与标签审计

全量9例DeepSeek Batched/full严格结果为6/9：挑战2/2，假阳性0%，路径召回88.9%，
证据术语召回79.6%，质量分0.885；共46次模型请求、416,501 Token。原始产物为：

- `reports/deepseek-v4-flash-v01220-urllib3-full-regression.json`
- `reports/deepseek-v4-flash-v01220-urllib3-full-regression.md`

三个FAIL并不是同一种问题。`partial-then-full-read` 执行了13次工具调用并完成调查，
但连续的无工具最终生成仍未返回合法JSON，最终落入空证据兜底；这是控制器/Provider
输出合同可靠性失败。`stream(0)` 正确证明非chunked路径的 `read(0)` 空结果循环，
但v1还要求同时引用独立的chunked分支。Proxy案例则正确引用递归调用、重定向目标和
原headers传递，只缺v1指定的上游赋值行。后二者属于完整等价因果链与冻结字面标签
不一致，而不是没有找到根因。

因此新增 `urllib3-2.6.3-causal-ranges-v2` 后验标签审计，只给后二者增加经源码差异
核验的完整备选链。对同一原始报告执行零模型请求离线重评分得到8/9（88.9%），唯一
失败仍是最终JSON生成失败。v1严格6/9不得被v2覆盖或改写；v2产物明确记录
`offline-label-audit`、源数据集和目标数据集：

- `reports/deepseek-v4-flash-v01220-urllib3-full-regression.rescored-v2.json`
- `reports/deepseek-v4-flash-v01220-urllib3-full-regression.rescored-v2.md`

v0.12.21只修复这个跨仓库反复出现的最终报告可靠性问题：默认Batched预算从6变为7，
调查阶段仍封顶4次请求，最多留下3次无工具最终生成机会；正常流程不会自动消耗第7次
请求。到此冻结urllib3调优，不再为单个标签词继续修改搜索策略。
