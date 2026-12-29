# 全局证据池（Evidence Store）与引用防幻觉校验机制

> 文档编号：KB-VER-04 | 更新日期：2026-08 | 适用范围：深度研究报告生成

## 1. 为什么常规 Deep Research 存在“引用幻觉”
传统多 Agent 调研流程中，每个子 Agent 各自维护局部 URL 列表，压缩阶段由 LLM 用自由文本重编号（如 `[1]`, `[2]`），汇总到总写手 `final_report_generation` 时极易出现三类引用幻觉：
- **编号漂移（ID Drift）**：不同子 Agent 都生成了 `[1]`，合并时映射错位；
- **URL 捏造/截断（Fabricated URL）**：模型在重写长链接时篡改查询参数或拼造不存在的路径；
- **无据断言（Unsupported Claim）**：正文给某句话挂了真实存在的 `[3]`，但 `[3]` 原文根本没有支持该数字或结论。

## 2. 全局 Evidence Store 设计
为每次研究运行（`run_id`）维护单一可信证据注册表（Single Source of Truth）：
- **规范化去重**：URL 去除跟踪参数（`utm_*`, `ref`, `spm`）并统一协议/尾斜杠；对正文计算归一化文本哈希（SimHash / SHA-256），相同或高度重复内容自动复用已有 `evidence_id`；
- **统一全局编号**：无论来自本地私有知识库（`source_type="local_kb"`）还是联网搜索（`source_type="web"`），一律按入池顺序分配全局唯一不可变编号 `E1, E2, ..., En`；
- **来源元数据留痕**：每条记录保存 `evidence_id`, `source_type`, `title`, `uri`, `snippet`, `content_hash`, `retrieved_by_query`, `timestamp`。

## 3. 两阶段引用审计（Programmatic + Judge）
在最终报告生成后执行低成本自动审计：
1. **程序化硬校验（0 Token 成本）**：正则扫描正文全部 `[E\d+]` 引用标签与参考列表，计算：
   - **Valid Citation Rate（合法引用率）**：引用 ID 均真实存在于 Evidence Store 且参考列表 URI 与入池记录完全一致的比例；
   - **Hallucinated Citation Count（幻觉引用数）**：引用不存在 ID、未声明来源或篡改 URL 的次数。
2. **证据忠实度校验（LLM-as-a-Judge）**：随机抽样或全量抽取带 `[E#]` 的关键数值/结论句，回查 Evidence Store 对应原文判断 `SUPPORTED / PARTIAL / CONTRADICTED`。若硬校验发现幻觉引用，触发最多 1 次定向修复重写。
