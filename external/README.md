# External evaluation snapshots

`click-8.4.0` 是RepoPilot外部泛化评测的唯一调查目标，来自PyPI官方源码包：

- 包：`click-8.4.0.tar.gz`
- SHA-256：`638F1338FE1235C8F4E008E4A8A254FB5C5FBDCBB40ECE3C9142EBB78E792973`
- 上游：https://github.com/pallets/click

`click-8.4.1` 只供人工核验修复差异，不得作为 `--repo-root` 传给RepoPilot：

- 包：`click-8.4.1.tar.gz`
- SHA-256：`918B5633EDDF6B41C32D4F454BF0DE810065C74E3F7DBF8EE5452F8BE88D3E96`

正例来自Click 8.4.1变更记录关联的公开Issue，并以两个源码快照的实际差异确认路径和关键证据。评测JSON不会把修复后代码或答案发送给模型。

## GitHub跨语言未知集

`apify-sdk-python-4.0.0` 是Python调查目标，来自GitHub官方codeload固定标签：

- 包：`apify-sdk-python-v4.0.0.zip`
- SHA-256：`82D073D806E845DABD95C1A5D2D4A24C057E8DA33E840F76E3E25314EBECDBFA`
- 上游：https://github.com/apify/apify-sdk-python

`apify-sdk-python-4.0.1` 只供人工核验2026-08-07发布的修复差异，不能作为调查目标：

- 包：`apify-sdk-python-v4.0.1.zip`
- SHA-256：`3C7D9495521A39C3B054079ACB30A51B6AC7813FBE1F7D73ED392F05C0E1EB0E`

三条Apify正例标记为 `recent-upstream-fix`。使用 `qwen3.7-plus` 这类可能滚动更新的模型别名时，
不能仅依据名称把它们宣称为模型发布日期之后的严格时间隔离样本。

`a2a-go-0.3.3` 是Go调查目标，同样来自GitHub官方codeload固定标签：

- 包：`a2a-go-v0.3.3.zip`
- SHA-256：`5ED06C8627CFEE59401E312701118328ABB4ED52BDD7A4F07635D43BB315EEBA`
- 上游：https://github.com/a2aproject/a2a-go

`a2a-go-0.3.4` 只供人工核验修复差异，不能作为调查目标：

- 包：`a2a-go-v0.3.4.zip`
- SHA-256：`6CFD9055DC286EBB65EC59A0BB0ABCFED5851BA03C8A2B203E2BE8D8313D248D`

`github-unseen-cross-language-v1.json` 只把4.0.0与0.3.3目录传给RepoPilot；修复版本、公开PR链接、
预期路径和证据术语仅由评测器在模型返回报告后用于评分。
