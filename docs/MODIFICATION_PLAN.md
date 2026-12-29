# Open Deep Research 深度魔改开发方案（2 周极速冲刺版）

> **项目仓库**：`/Users/sujing/.gemini/antigravity/scratch/open-deep-research-pro`  
> **上游基座**：`langchain-ai/open_deep_research` (v0.0.16)  
> **主力模型**：DeepSeek API (`deepseek-chat` / `deepseek-reasoner`)  
> **目标**：2 周内交付生产级「多 Agent 长程深度研究引擎」+ 完整 `Baseline vs 魔改版` 对比评测报告，直接用于 GitHub 开源与简历项目升级。

---

## 一、原版源码 6 大真实工程痛点（逐行审计结果）

| # | 原版源码位置 | 暴露的真实缺陷 | 对应魔改模块 |
|---|---|---|---|
| 1 | `src/open_deep_research/utils.py#L884-L905` & `configuration.py#L13-L19` | 未适配 `deepseek:` API Key 与 Token 上限表；`SearchAPI` 仅支持付费 Tavily/OpenAI/Anthropic，无免费搜索与本地知识库入口 | **基础底座**：DeepSeek + DuckDuckGo/ArXiv + 本地混合检索 |
| 2 | `src/open_deep_research/deep_researcher.py#L315-L327` | `supervisor_tools` 存在 `if is_token_limit_exceeded(...) or True:`，**任意单个子 Agent 异常都会直接吞掉其他成功子任务并强行终止研究** | **模块三**：子任务隔离容错 + 局部重试 |
| 3 | `src/open_deep_research/deep_researcher.py#L510-L517` | `researcher_tools` 直接索引 `tools_by_name[tool_call["name"]]`，模型幻觉未注册工具名会直接抛出 `KeyError` 崩掉子图 | **模块三**：工具调用防御与结构化错误回传 |
| 4 | `src/open_deep_research/utils.py#L72-L81` | 仅在单次 `tavily_search` 内做 URL 去重，跨轮次、跨并行子 Agent 无全局证据池；最终报告缺少程序化引用真实性校验 | **模块一**：全局 Evidence Store + 程序化 Citation 强校验 |
| 5 | `src/open_deep_research/deep_researcher.py#L283-L299` | 仅靠死板步数硬截断，无真实 Token 预算统计、无跨子 Agent 语义查询去重、无“新增证据信息增益不足即早停”机制 | **模块二**：Query 语义去重 + BudgetController + 信息增益早停 |
| 6 | `src/open_deep_research/deep_researcher.py#L718` | 编译图未绑定持久化 Checkpointer，无工具级幂等缓存、无 FastAPI/SSE 断连续传，长任务断连或失败重试会丢进度并重复扣费 | **模块三**：SQLite Checkpointer + 工具幂等缓存 + FastAPI/SSE 服务化 |

---

## 二、4 大核心魔改模块架构设计

### 模块一：多源混合检索 + 全局证据池（Evidence Store）
* **新建目录**：`src/open_deep_research/retrieval/`
  * `local_hybrid.py`：面向 `knowledge_base/` 实现 **Dense（轻量中文/双语向量）+ BM25（`rank_bm25`）+ RRF 融合 + 可选 Cross-Encoder Rerank**，内置同池消融评测脚本（`Dense vs BM25 vs Hybrid vs Rerank`）。
  * `web_search.py`：新增免费免 Key 的 **DuckDuckGo + ArXiv** 异步搜索适配器，与 Tavily 共用统一返回 Schema。
  * `evidence_store.py`：全局证据池（按规范化 URL + SimHash/内容哈希去重），为每条入池证据分配唯一编号 `E1, E2, ...`，持久化到当前 `run_id` 上下文。
* **引用防幻觉校验**：`src/open_deep_research/verification/citation_checker.py`
  * 在 `final_report_generation` 输出后，正则提取所有 `[E#]` / URL 引用，程序化校验：① 编号是否存在于 Evidence Store；② 关键论断与对应证据的覆盖率；输出结构化 `citation_audit` 指标（支持超标时触发 1 次定向修正）。

### 模块二：长程 Context 治理与动态早停（Context Engineering）
* **新建目录**：`src/open_deep_research/context/`
  * `query_dedup.py`：跨并行 Researcher 的 **Query 去重缓存**（词法 Jaccard + Embedding 余弦相似度双门槛），命中高度相似查询时直接返回已有证据摘要，阻止重复搜索。
  * `budget_controller.py`：全局 **Token & Tool Call 预算控制器**，追踪每次 LLM 调用的真实 `prompt_tokens` / `completion_tokens`；实现 **信息增益早停（Information Gain Early Stopping）**：若连续 2 轮搜索新增有效去重证据数 `< min_new_evidence` 或剩余预算不足 15%，主动触发提前收敛进入 `compress_research`。

### 模块三：生产级服务化、断点续跑与工具幂等（Backend Engineering）
* **新建目录**：`src/open_deep_research/runtime/` & `src/open_deep_research/server/`
  * `idempotent_cache.py`：基于 SQLite 的**工具调用级幂等缓存**（Key = `run_id + tool_name + canonical_json(args)`），同一长任务节点异常重试时直接命中本地缓存，零重复外部搜索扣费。
  * `concurrency.py`：`asyncio.Semaphore` 精细化并发限流 + 指数退避重试 + `asyncio.gather(..., return_exceptions=True)` 彻底修复原版单子任务异常连坐全局的 Bug。
  * `app.py`（FastAPI + SSE）：提供 `POST /v1/research/runs`（提交/恢复任务）、`GET /v1/research/runs/{thread_id}/stream`（SSE 流式进度与断连续传）、`GET /v1/research/runs/{thread_id}/report`（报告与 Citation 审计结果），底层接入 `langgraph-checkpoint-sqlite` 实现跨重启持久化。

### 模块四：端到端对比评测框架（Baseline vs 魔改版）
* **评测集**：`eval/eval_dataset.json`（30 题：10 本地多跳技术对比 + 10 本地与联网混合研究 + 10 开放联网前沿调研）。
* **评测脚本**：`eval/run_benchmark.py`
  * **程序化硬指标**：引用合法率（Valid Citation Rate）、URL/证据幻觉率、重复查询率、平均 Token 消耗、平均端到端耗时、异常恢复成功率。
  * **LLM-as-a-Judge 指标**：基于 `deepseek-chat` 按维度打分（要点覆盖率 Key Point Coverage、事实忠实度 Faithfulness、报告结构清晰度），输出 `eval/results/baseline_vs_pro_report.md`。

---

## 三、14 天极速冲刺排期

| 阶段 | 时间 | 核心交付物 | 验收标准 |
|---|---|---|---|
| **Phase 0** | Day 1–2 | Python 3.12 环境 + DeepSeek 适配 + 免费搜索适配 + 跑通原版 Baseline（30 题子集先跑 10~15 题验证，再全量 30 题） | 生成 `eval/results/baseline_metrics.json` |
| **Phase 1** | Day 3–5 | **模块一**：本地 Dense+BM25 混合检索 + 消融实验 + 全局 Evidence Store + Citation 校验器 | 产出检索消融对比数据 + 幻觉引用拦截单测通过 |
| **Phase 2** | Day 6–8 | **模块二**：跨 Subagent 查询去重 + BudgetController + 信息增益早停 | 单次任务冗余检索与 Token 消耗可观测下降 |
| **Phase 3** | Day 9–11 | **模块三**：修复原版吞异常与工具 KeyError Bug + SQLite Checkpointer + 工具幂等缓存 + FastAPI/SSE 服务 | 模拟中途断连/进程杀掉重启后能从 Checkpoint 零重复扣费续跑 |
| **Phase 4** | Day 12–14 | **模块四**：全量 30 题 `Baseline vs 魔改版` 对比评测 + GitHub README（架构图 + 对比表）+ 更新桌面 `hdm` 简历 | GitHub 可一键复现，简历升级至 V3 终版 |
