# 长程 Agent 生产级服务化：FastAPI + SSE 断连续传与事务幂等

> 文档编号：KB-ENG-08 | 更新日期：2026-08 | 适用范围：在线 Agent 后端服务

## 1. 长程任务为什么不能用同步 HTTP 接口
深度研究任务通常耗时 45–180 秒，普通同步 HTTP POST 极易遭遇反向代理（Nginx/ALB 默认 60s）超时断开、移动端切后台断连以及前端长时间白屏焦虑。
生产标准采用 **异步任务提交 + SSE（Server-Sent Events）事件流订阅**：
- `POST /v1/research/runs`：接收 `query` 与可选 `thread_id`（客户端幂等生成），创建或恢复任务，立即返回 `run_id` 与 `thread_id`；
- `GET /v1/research/runs/{thread_id}/stream?last_event_id=...`：按 `EventSource` 规范推送节点进度（`clarify` / `plan` / `subagent_start` / `evidence_added` / `early_stop` / `report_chunk` / `done`）；
- **断线无感续传**：服务端将事件序列持久化（带单调递增 `event_id`），客户端重连携带 `Last-Event-ID` 时先重放缺失事件，再无缝挂载实时流。

## 2. 并发锁粒度拆分（避免全局粗锁阻塞）
在多轮状态恢复与人工接管/取消场景下，对整个用户或全局加粗锁会导致高并发阻塞，推荐按职责拆分为三类细粒度锁：
1. **会话顺序锁（Session Order Lock）**：保证同一 `thread_id` 下用户新消息按序入队，避免乱序写状态；
2. **干预/接管锁（Intervention Lock）**：仅在用户手动中断、修改研究大纲或人工接管时短暂互斥；
3. **Checkpoint 持久化锁（Checkpoint Lock）**：仅保护状态快照落盘临界区，绝不包裹耗时数十秒的外部 LLM/搜索 I/O。

## 3. 工具调用级幂等缓存
结合 `KB-ARCH-01` 中的 Checkpointer 重放语义，所有昂贵外部只读工具（搜索、网页抽取、摘要）应统一走 `IdempotentToolCache`：
- 缓存键：`sha256(f"{thread_id}:{tool_name}:{canonical_json(args)}")`；
- 存储介质：单机 SQLite（独立表 `tool_idempotency_cache`）或集群 Redis（TTL 24h）；
- 故障演练验收标准：在执行到第 2 个子 Agent 时主动 `SIGKILL` 杀掉服务进程，重启后用同一 `thread_id` 恢复，已完成子 Agent 的外部搜索命中缓存率为 **100%**，总耗时与重复 API 费用显著下降。
