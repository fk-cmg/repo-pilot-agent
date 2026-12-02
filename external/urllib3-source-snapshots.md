# urllib3 source snapshots

RepoPilot的urllib3外部门禁使用PyPI官方source distribution，不使用当前滚动分支。

| 用途 | 版本 | 文件 | SHA-256 |
|---|---|---|---|
| Agent调查目标 | 2.6.3 | `source-archives/urllib3-2.6.3.tar.gz` | `1B62B6884944A57DBE321509AB94FD4D3B307075E0C2EAE991AC71EE15AD38ED` |
| 人工修复审计 | 2.7.0 | `source-archives/urllib3-2.7.0.tar.gz` | `231E0EC3B63CEB14667C67BE60F2F2C40A518CB38B03AF60ABC813DA26505F4C` |

官方文件地址：

- <https://files.pythonhosted.org/packages/c7/24/5f1b3bdffd70275f6661c76461e25f024d5a38a46f04aaca912426a2b1d3/urllib3-2.6.3.tar.gz>
- <https://files.pythonhosted.org/packages/53/0c/06f8b233b8fd13b9e5ee11424ef85419ba0d8ba0b3138bf360be2ff56953/urllib3-2.7.0.tar.gz>

`external/urllib3-2.7.0`只能由人工用于差异审计，不能通过 `--repo-root` 或数据集case
传给RepoPilot。模型运行只允许读取 `external/urllib3-2.6.3`。
