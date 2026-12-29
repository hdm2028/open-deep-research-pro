# 长程 Agent 的 Context Engineering 与 Token 预算治理

> 文档编号：KB-CTX-03 | 更新日期：2026-08 | 适用范围：Deep Research 与多轮复杂任务

## 1. 长程任务中的四类上下文退化（Context Rot）
当多 Agent 调研超过 5 轮工具调用、累计上下文突破 40K–80K Tokens 时，即使未触发模型硬上限，也会出现四类显著退化：
1. **上下文毒化（Context Poisoning）**：早期错误搜索结果或幻觉中间结论留在历史消息中，被后续子 Agent 当作既定事实反复引用；
2. **上下文干扰（Context Distraction）**：大量未清洗网页 HTML/导航栏噪声稀释核心证据，注意力分散导致指令遵循率下降；
3. **上下文冲突（Context Confusion）**：不同来源的版本/时间信息并存且缺乏时效标注，模型在综合时首尾矛盾；
4. **重复冗余膨胀（Redundant Bloat）**：多个并行 Subagent 独立发出语义高度重合的搜索词，同一网页被多次抓取并重复塞入上下文。

## 2. 渐进式披露（Progressive Disclosure）与分层压缩
参考生产级 Skill 与长程研究框架经验，上下文组装遵循三层渐进原则：
- **索引层（摘要/目录）**：常驻在 Supervisor 视角，仅保留各子任务的精炼发现与证据 ID 列表（< 2K tokens）；
- **正文层（结构化笔记）**：每个 Researcher 结束前必须执行 `compress_research`，剥离原始抓取噪声，仅保留带 `[E#]` 出处的结构化论断；
- **原文层（Evidence Store）**：完整网页或文档切片不直接常驻对话流，仅在引用校验或按需钻取时按 `evidence_id` 查表读取。

## 3. Token 预算控制器（BudgetController）与信息增益早停
仅靠固定最大迭代次数（如 `max_react_tool_calls = 10`）存在明显浪费：简单问题会过度搜索，复杂问题又可能在关键证据刚出现时被硬截断。
推荐实现动态预算与早停机制：
- **双轨预算**：同时跟踪 `total_tokens_used / max_token_budget` 与 `tool_calls_used / max_tool_budget`，剩余预算低于 15% 时强制进入收敛压缩；
- **信息增益早停（Information Gain Early Stopping）**：计算每轮搜索的 `new_unique_evidence_count`（扣除已入池 URL 与内容指纹重复后的净增证据数）。当连续 2 轮净增有效证据 `< 1`（或边际增益 `< 10%`）时立即触发早停，实测可减少 25%–40% 的长尾无效检索 Token。
