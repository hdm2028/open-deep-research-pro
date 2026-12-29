# LangGraph 长程多 Agent 系统：崩溃窗口故障分析与完整恢复方案

## 一、问题本质：Checkpoint 落盘前的"副作用-状态"裂缝

LangGraph 的 Checkpointer **仅在节点返回后**才将当前 super-step 的状态持久化 [E2]。这意味着存在一个不可消除的时间窗口：外部搜索已扣费、订单/工单已写入，但 checkpoint 尚未落盘。此时进程崩溃（SIGKILL、OOM、Pod 驱逐），恢复时系统按 `thread_id + checkpoint_id` 回退到上一个已落盘检查点并**重放该节点**，形成 At-Least-Once 语义 [E2, E8]。

### 具体不一致问题清单

| 故障类型 | 表现 | 根因 |
|---|---|---|
| 副作用重复执行 | 检索 API 重复扣费、订单重复创建 | 重放节点时外部写操作无去重 [E2] |
| 并行结果丢失 | Supervisor 派发 3–5 个 Researcher，单个子 Agent 429/超时导致整组中断，已完成分支结果全部丢弃 | `asyncio.gather` 未传 `return_exceptions=True` [E4, E16] |
| 状态线性膨胀 | 重放追加消息经默认 `operator.add` reducer 重复累积，历史无限增长 | 需覆写字段未自定义 `override_reducer` [E5] |
| 内存态全丢 | `MemorySaver` 承载 >60s 长程任务，崩溃即全部状态蒸发 | 无磁盘持久化 [E8] |
| 观测重复上报 | 重试/重放导致 trace 重复计数，根因定位失真 | 缺少 `(trace_id, task_id, message_id)` 三元组去重 [E13] |

## 二、完整故障恢复解决方案

### 2.1 持久化层：选对 Checkpointer 与事务边界

- **严禁** `MemorySaver` 用于长程任务；QPS<20 用 `AsyncSqliteSaver`（WAL 模式 + `busy_timeout=5000ms`，单次序列化仅 1.8–4.2ms）；QPS≥20 切换 `AsyncPostgresSaver`（连接池 min=5/max=30，行级锁天然防止同 `thread_id` 并发写冲突）[E8]。
- 恢复粒度精确到 `thread_id + checkpoint_id`，重启后从最近落盘点续跑而非从头重来 [E8]。

### 2.2 幂等层：工具调用级缓存 + 事务性写入

核心思路：**让重放变成"查缓存"而非"再执行"**。

1. **统一幂等键**：`sha256(f"{thread_id}:{tool_name}:{canonical_json(args)}")`，所有工具调用统一走 `IdempotentToolCache` [E12]。参数须做 canonical JSON 规范化（键排序、去空白），避免语义相同但字节不同的键漏判。
2. **读型工具**（付费搜索、检索）：结果落独立表 `tool_idempotency_cache`（SQLite）或集群 Redis，TTL 24h。重放时命中缓存直接返回，实现 **0 重复扣费** [E2, E12]。
3. **写型工具**（下单、写工单）：业务写入与幂等回执必须置于**同一 DB 事务**——要么都成功，要么都回滚，杜绝"业务已写、回执未记"的半提交状态 [E2]。
4. **验收标准**：第 2 个子 Agent 执行中 SIGKILL，重启后同 `thread_id` 恢复，已完成子 Agent 的搜索缓存命中率须达 **100%** [E12]。

### 2.3 容错层：并行子图局部失败隔离

- 所有并行派发强制 `asyncio.gather(*tasks, return_exceptions=True)`，单个 429/超时只影响自身分支，仅对失败分支做带指数退避的局部重试 [E16]。
- Supervisor 一次派发 3–5 个 Researcher 时，5×3=15 并发搜索易触发 429 雪崩，须配合查询去重与限流闸门 [E4]。
- 状态传递用 `TypedDict + Annotated[list, reducer]`；对需覆写的字段自定义 `override_reducer`，防止重放导致历史线性膨胀 [E5]。

### 2.4 观测层：重放可辨识

以 `(trace_id, task_id, message_id)` 三元组关联主图/子图/工具日志，重试与重放的重复上报按环境+请求 ID 去重，保证故障复盘时能区分"首次执行"与"恢复重放" [E13]。

## 三、锁粒度设计：一致性与吞吐的平衡

### 3.1 三类细粒度锁拆分（禁止全局粗锁）

| 锁类型 | 范围 | 持有时间 | 冲突处理 |
|---|---|---|---|
| **会话顺序锁** | 单 `thread_id` | 用户消息入队至路由完成（毫秒级） | 同会话新消息排队等待，保证有序；跨会话完全并行 [E9] |
| **干预接管锁** | 单 `thread_id` 的人工干预通道 | 干预开始至确认/超时释放 | 与自动执行互斥，超时自动释放防死锁 [E9] |
| **Checkpoint 持久化锁** | 单 `thread_id` 的存储写入 | 仅覆盖序列化+落盘（SQLite 实测 1.8–4.2ms）[E8] | Postgres 行级锁天然串行化同 thread 写入 [E8] |

**铁律：Checkpoint 锁绝不包裹数十秒的外部 LLM/搜索 I/O** [E9]。若把外部调用纳入锁内，一个慢搜索会阻塞该会话所有后续步骤，高并发下吞吐坍塌。正确做法是：I/O 在锁外执行 → 拿到结果后短暂持锁落盘 → 立即释放。

### 3.2 高并发吞吐保障

- **锁间正交**：三类锁职责不重叠，会话锁不阻塞其他 thread 的 checkpoint 写入；不同 `thread_id` 之间零竞争。
- **存储层兜底**：`AsyncPostgresSaver` 的行级锁在应用锁失效（如进程崩溃残留）时仍能保证同 `thread_id` 不出现并发写脏数据 [E8]；SQLite 场景靠 WAL + `busy_timeout=5000ms` 消化短时写冲突 [E8]。
- **崩溃残留处理**：进程崩溃后应用层锁随进程消亡自然释放（进程内锁）或由 TTL/超时机制回收（分布式场景），恢复流程重新按 `checkpoint_id` 续跑，配合幂等缓存保证重放安全 [E2, E8, E12]。
- **并行分支免锁**：子 Agent 各自持有独立幂等键，缓存写入以键为唯一约束（upsert），无需跨分支持锁，最大化并行度 [E12, E16]。

### 3.3 已知边界与缺口

本地知识库未覆盖 fencing token（防僵尸进程持旧锁写入）、Redlock 争议、transactional outbox、saga 补偿等外部实践。若部署为多副本分布式服务，建议在上述方案基础上补充：分布式锁租约 + fencing token 校验、outbox 表保证"业务写入与事件发布"原子性——这些需另行取证验证，不在本报告断言范围内。

## 四、方案总结

```
崩溃发生 → 按 thread_id+checkpoint_id 回退 [E8]
        → 重放节点 → 幂等键查缓存 [E12]
            ├─ 读型命中 → 直接返回，0 重复扣费 [E2]
            ├─ 写型 → 同事务回执判重，跳过已提交写入 [E2]
            └─ 未命中 → 正常执行 + 落缓存
        → 短暂持 Checkpoint 锁落盘（毫秒级）→ 释放 [E9]
        → 并行分支 return_exceptions 隔离，局部重试 [E16]
```

该方案以"**短锁 + 幂等重放 + 事务回执**"三件套，在不牺牲并行吞吐的前提下，将 At-Least-Once 的重放风险收敛为业务侧的 Exactly-Once 效果。

### Sources
- [E2] LangGraph 状态编排与 Checkpoint 持久化架构规范 - 3. 崩溃边界与幂等风险（At-Least-Once 语义）: local://knowledge_base/01_langgraph_state_and_checkpointing.md#c4
- [E4] 多 Agent 并行调度、查询去重与限流策略 - 1. Supervisor-Researcher 模式的三大并发陷阱: local://knowledge_base/06_multi_agent_coordination_and_dedup.md#c2
- [E5] LangGraph 状态编排与 Checkpoint 持久化架构规范 - 1. 状态归约与子图隔离: local://knowledge_base/01_langgraph_state_and_checkpointing.md#c2
- [E8] LangGraph 状态编排与 Checkpoint 持久化架构规范 - 2. Checkpointer 选型与断点恢复: local://knowledge_base/01_langgraph_state_and_checkpointing.md#c3
- [E9] 长程 Agent 生产级服务化：FastAPI + SSE 断连续传与事务幂等 - 2. 并发锁粒度拆分（避免全局粗锁阻塞）: local://knowledge_base/08_fastapi_sse_and_idempotent_recovery.md#c3
- [E12] 长程 Agent 生产级服务化：FastAPI + SSE 断连续传与事务幂等 - 3. 工具调用级幂等缓存: local://knowledge_base/08_fastapi_sse_and_idempotent_recovery.md#c4
- [E13] 跨服务全链路 Trace 观测、并行耗时还原与根因定位 - 2. 全链路关联与并行区间合并算法: local://knowledge_base/12_trace_observability_and_root_cause_analysis.md#c3
- [E16] LangGraph 状态编排与 Checkpoint 持久化架构规范 - 4. 并行子图容错缺陷与修复: local://knowledge_base/01_langgraph_state_and_checkpointing.md#c5
