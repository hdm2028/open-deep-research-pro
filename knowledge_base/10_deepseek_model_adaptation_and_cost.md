# DeepSeek 系列模型在多 Agent 系统中的适配与成本优化

> 文档编号：KB-LLM-10 | 更新日期：2026-09 | 适用范围：低成本高性价比 Agent 落地

## 1. 模型选型与分层路由策略
在多 Agent 深度研究管线中，不同节点对推理深度、结构化输出稳定性与吞吐延迟的需求截然不同：
- **Planning / 最终报告合成（高逻辑密度）**：可使用 `deepseek-chat`（V3 系列，64K–128K 上下文，原生支持 JSON Mode 与稳定 Function Calling）或按需开启 `deepseek-reasoner`（R1 推理模式，适合复杂多跳冲突综合）；
- **网页摘要与研究笔记压缩（高吞吐低成本）**：统一路由至 `deepseek-chat`，配合严格 `max_tokens` 限制与输入预截断，单次 30 题全量深度研究评测总 API 费用可控制在人民币 **10–25 元** 以内。

## 2. 适配 Open Deep Research 时的 4 个关键坑点
1. **API Key 与 Provider 映射缺失**：原生 `utils.py` 的 `get_api_key_for_model` 仅识别 `openai:` / `anthropic:` / `google`，必须扩展识别 `deepseek:` 并读取 `DEEPSEEK_API_KEY` 与可选 `DEEPSEEK_BASE_URL`；
2. **上下文窗口表缺失导致截断失败**：原生 `MODEL_TOKEN_LIMITS` 未录入 DeepSeek 模型上下文长度（`deepseek:deepseek-chat`: 65536 / 131072），触发 `is_token_limit_exceeded` 时无法计算安全截断阈值；
3. **Structured Output 兼容模式**：部分 OpenAI 兼容网关不支持 `response_format=json_schema` 严格模式，使用 `with_structured_output(..., method="function_calling")` 或 JSON Object + Pydantic 校验重试更稳定；
4. **Context Caching（前缀缓存）最大化利用**：DeepSeek API 对命中缓存的重复前缀输入按极低折扣计费。保持 System Prompt、固定工具定义与常驻核心画像在消息数组最前端且字节级稳定，可将多轮 ReAct 循环的输入费用再压低 40%–60%。
