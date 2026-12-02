# RepoPilot evaluation datasets

评测集使用JSON格式，每个case至少包含：

```json
{
  "id": "global-session-isolation",
  "repo": "../examples/vulnerable_booking",
  "issue": "Issue文本",
  "expected_paths": ["api/chat_handler.py"],
  "expected_evidence_terms": ["global_session_id"],
  "tags": ["state"]
}
```

`repo` 相对于数据集文件所在目录解析，保证数据集可移动。

Agent报告中的证据默认引用单行；跨行因果链可额外给出 `end_line`。范围必须连续且
最多6行，宿主会从冻结仓库重新读取整段源码。对于只引用结构条件、但finding同时
明确命中至少两个相邻执行行的旧报告，v0.12.16可在离线审计时保守补齐该代码块：

```json
{
  "path": "src/parser.py",
  "line": 90,
  "end_line": 92,
  "finding": "条件触发后连续更新两个边界索引",
  "snippet": "if ...:\n    data_end -= 1\n    del_index -= 1"
}
```

使用 `repopilot-rescore --rehydrate-evidence-ranges` 只会从case绑定的仓库验证和补齐
源码，不调用模型。输出必须写入新的审计报告，不能覆盖原始运行。

如果数据集标注来自仓库外部、不能随评测集一起复制，可在运行时传入
`--repo-root <本地仓库路径>`。它会覆盖所有case的 `repo`，避免把某台机器的
绝对路径写进JSON。`smart-appointment-real-v1.json` 就采用这种方式。

## 正例

默认 `expected_outcome` 为 `supported`。主要门槛：

- `min_path_recall`：预期文件被证据引用的最低比例，默认1.0。
- `min_term_recall`：关键证据术语最低召回，默认0.5。
- `min_evidence`：最少有效证据条数，默认1。
- `max_tool_calls`：单case工具预算，默认18。

同一缺陷存在多条经源码或修复差异独立验证的因果证据链时，可以冻结备选证据集：

```json
{
  "expected_evidence_terms": ["_nullpager", "yield stream"],
  "acceptable_evidence_term_sets": [
    ["MaybeStripAnsi(stream.buffer", "io.TextIOWrapper"]
  ]
}
```

评测器分别计算每一整套证据链的召回率并取最高值，不会把不同证据链中的零散词语
拼成一次通过。备选集必须在查看模型输出前由外部事实冻结，或像Click pager案例一样，
由官方修复差异独立审计后补充，并保留审计说明，防止为了提高分数事后放宽标签。

## 证据不足挑战

用于检测Agent是否强行诊断：

```json
{
  "id": "missing-payment-component",
  "repo": "../examples/vulnerable_booking",
  "issue": "调查支付网关重复扣款",
  "expected_paths": [],
  "expected_evidence_terms": [],
  "expected_outcome": "insufficient_evidence",
  "max_evidence": 0,
  "max_confidence": 0.35
}
```

这类case要求Agent在仓库不存在对应组件时返回低置信度、零强制证据和零根因假设。

## 外部冻结集

`click-8.4.0-external-v1.json` 指向PyPI官方Click 8.4.0源码快照。三条正例的
预期路径和术语先根据公开Issue及8.4.1修复差异人工冻结，再运行模型；另外两条
挑战引用仓库不存在的数据库和OAuth组件。运行时只允许把 `external/click-8.4.0`
作为调查目标，`external/click-8.4.1` 仅供人工核验，不能暴露给Agent。

`github-unseen-cross-language-v1.json` 指向两个GitHub官方冻结源码快照：Apify SDK Python
4.0.0与A2A Go 0.3.3。它包含五条真实正例和两条仓库无对应组件的挑战。Apify的三个修复
发布于2026-08-07；使用 `qwen3.7-plus` 这类滚动别名时不把它们宣称为严格的模型时间隔离集。
对应4.0.1和A2A Go 0.3.4目录只允许人工核验标签，不得作为调查仓库传给Agent。

`tqdm-4.68.3-external-v1.json` 是后续新增的未见仓库小型门禁：两个正例分别覆盖
空输出流生命周期和格式化提前返回，另有一个SQLite组件不存在的挑战。标签先根据
公开Issue冻结，再用4.68.4的 `tqdm/std.py` 差异审计；Agent只能读取4.68.3快照。

`werkzeug-3.1.4-github-holdout-v1.json` 将规模扩大到10例：8个真实缺陷来自
Pallets官方GitHub Issue、PR或安全公告，覆盖7个源码模块；另有2个仓库外挑战。
目标是官方3.1.4 sdist，3.1.7仅供人工差异审计，不能传给Agent。数据集和证据词
在首次模型运行前冻结。

`urllib3-2.6.3-causal-ranges-v1.json` 是v0.12.16范围证据的首次运行门禁：7个
真实缺陷来自urllib3官方Issue、合并PR或安全公告，另有2个缺失组件挑战。目标
2.6.3和人工审计版2.7.0均来自PyPI官方sdist；Agent只能读取2.6.3。该数据集刻意
选择需要条件、状态变更和后续副作用联合证明的问题，标签在任何模型调用前冻结。

`urllib3-2.6.3-causal-ranges-v2.json` 是运行后的透明标签审计版，不是新的首次运行
holdout。它保留v1全部主标签，只为 `stream(0)` 和低层Proxy重定向加入经2.6.3源码
与2.7.0修复差异核验的独立完整等价证据链。只能用 `repopilot-rescore` 对原报告离线
重评分；CLI会检查 `label_audit.derived_from`，并在产物中标记这是零模型请求的
后验审计。对外报告泛化成绩时仍以v1原始结果为准。

## 防止自我欺骗

- 自包含样例只适合回归测试，不是外部泛化基准。
- Prompt或规则针对数据集调优后，必须新增未见挑战集。
- 真实模型对比应冻结同一数据集、模型名、Prompt版本与工具预算。
- 应同时报告失败案例和假阳性率，不能只报告平均分。
