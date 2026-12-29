# MCP 协议集成与 Tool Calling 可靠性工程

> 文档编号：KB-TOOL-09 | 更新日期：2026-07 | 适用范围：多工具与跨生态 Agent

## 1. MCP（Model Context Protocol）的价值与接入坑点
MCP 通过标准化 `streamable_http` / `stdio` 协议将外部数据源与工具能力解耦，但生产环境直接动态挂接大量 MCP 工具存在三类高频风险：
- **工具名冲突**：MCP Server 暴露的工具名与本地内置工具（如 `web_search`）重名导致覆盖或路由歧义；
- **Schema 上下文膨胀**：一次性绑定超过 30 个工具的完整 JSON Schema 会白白吞掉 4K–8K 输入 Tokens 并显著拉低工具选择准确率；
- **冷启动/断连拖垮主循环**：单个远程 MCP Server 超时无响应会阻塞整个 `get_all_tools()`。

## 2. 工具幻觉与优雅兜底机制
开源框架（包括原生 `open_deep_research` 的 `researcher_tools`）常见致命缺陷是直接执行 `tools_by_name[tool_name]`：当模型在长上下文压力下幻觉出未注册工具名（或拼错大小写）时，直接抛出未捕获 `KeyError` 导致整轮子图崩溃。
生产级 `ToolCallingManager` 规范：
1. **白名单校验 + 结构化错误回传**：未命中工具表时绝不抛致命异常，而是返回携带当前可用工具名列表的结构化 `ToolMessage(status="TOOL_UNAVAILABLE")`，让模型在下一轮自我纠正；
2. **参数 Schema 预校验与单轮同参去重**：同一对话轮次内连续调用完全相同的只读工具参数时直接复用首次成功结果，防止模型陷入死循环；
3. **动态提示词与工具集对齐**：System Prompt 中提到的工具名必须与实际绑定工具集合自动同步，避免“Prompt 提了某工具但运行时未注册”导致的工具声明漂移（Tool Declaration Drift）。
