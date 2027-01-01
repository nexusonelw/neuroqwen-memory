# NeuroQwen v9 记忆底层实现原理

> 本文只讲**底层机制**：记忆在磁盘/内存里长什么样、怎么被加载、一次 memory call 从 MCP 到答案
> 走过哪些代码、意图与目标分类是怎么判出来又怎么被核验的、KV 缓存在什么时机被量化、降级与卸载。
> 所有结论都来自源码，关键处标了 `文件:行号`，可直接跳读。

---

## 0. 一句话总览

记忆不是「文本 + 向量检索」，而是**预先算好的注意力状态**。每条记忆在写入时就被编译成模型自己的
KV / 隐藏态表示并落盘；召回时把这些状态直接挂回模型的注意力层，**跑一次前向**，看模型自己的注意力
头把能量投到了哪些槽位上——没有 embedding、没有余弦检索库、没有 BM25、没有 top-k 拼 prompt。
路由层同样是一块记忆：全局分类目录被编译成一个 3-bit 全量 KV 的「核心路由记忆」，意图识别就是对
这块记忆做一次问答。

---

## 1. 记忆的物理表示：四层

每个「记忆分类」（lobe）是一个目录，由 `V9LobeInfo`（`neuroqwen/engram_v9.py:134`）描述，自带
`index_mode / kv_bits / slot_budget / compile_policy / lobe_type / project_name`。同一台机器上不同
分类可以用不同的索引架构，互不影响。

| 层 | 载体 | 代码 | 作用 |
|---|---|---|---|
| L0 原文 | `episodes.sqlite` | `_sqlite_path` `engram_v9.py:1075` | 唯一的「原文真相」，带 engram_id 与时间戳 |
| L1 突触场 | `cortical_synapses.safetensors` + `.json` | `CorticalSynapticField` `engram_v9.py:248` | 量化 K/V + GDN 快权重，`index_mode="kv_budget"` 用 |
| L1' 神经索引 | `neural_index.safetensors` + `.json` | `NeuralMultiScaleIndex` `engram_v9.py:436` | 隐藏态白化地图 / 2-bit Key，`hidden_ms`（默认）等用 |
| L2 工作池 | 仅 RAM | `WorkingSynapsePool` `engram_v9.py:821` | 命中记忆的 **bf16 全精度**中央凹，挂到各层参与生成 |

### 1.1 突触场（kv_budget）里到底存了什么

```
fa_qk[layer] / fa_qv[layer]   量化 (M_K, M_V)，形状 (1, n_kv, M_slots, D_head)
kv_bits / kv_group_size       1/2/3/4-bit，group 32/64/128（自描述，加载时不靠猜）
body_gdn_conv / body_gdn_state   GatedDeltaNet 快权重 checkpoint（线性注意力的常数大小状态）
post_gdn_conv / post_gdn_state   可直接挂载的 post-footer 快权重
slot_engram_ids   int32[M_slots]：每个槽位属于哪条记忆，-1 = header/footer/时间戳标记
resting_attn_mass float32[M_slots]：静息注意力基线
```

`slot_engram_ids` 是整套机制的枢纽——它把「注意力落在第 37412 个槽」翻译成「这是 #12 号记忆」。

**静息基线**（`_compute_resting_baseline` `engram_v9.py:2114`）用三句中性输入各跑一次前向：
`"你好"`、`"今天天气不错随便聊聊"`、`"请问今天星期几？随便问一下"`，取
`max(m1, 0.92·m2, 0.88·m3)`。它扣掉的是与问题无关的位置性/格式性注意力——后面所有判定都基于
**差分**而非绝对注意力，这是「闲聊不误触发记忆」的根。

### 1.2 神经索引（hidden_ms，新分类默认）

磁盘上只存两样东西：4-bit 的 32 词窗口隐藏态（`WIN_SIZE=32`）和 fp16 的 chunk 均值；288k token
大约 21~42 MiB。真正用于比较的白化空间**不落盘**，在加载时现算（见 §2.3）。

---

## 2. 加载路径：懒加载 + 三条冷启动路

入口统一是 `_ensure_lobe_index_loaded`（`engram_v9.py:2893`）：先 `touch_lobes` 打访问时间戳
（这决定它什么时候被卸载），再按分类自己的 `index_mode` 分流。

```python
def _ensure_lobe_index_loaded(self, lobe_id):
    self.touch_lobes([lobe_id])
    if self._lobe_index_mode(lobe_id) == "kv_budget":
        return self._ensure_lobe_field_loaded(lobe_id)
    return self._ensure_neural_index_loaded(lobe_id)
```

### 2.1 突触场加载（`_ensure_lobe_field_loaded` `engram_v9.py:2356`）

1. **RAM 命中**就直接返回。若调用方要求 `need_full_kv=True` 而当前处于 MFlash 分级态，则从 SSD
   把完整逐 token 量化 K 重建回来（`reconstruct_full_layer_quant`，`:2364`）。
2. **模型兼容性门禁**：`_is_lobe_compatible_with_path` 不通过就返回空场，一个 byte 都不读——
   跨模型的记忆不可混用（`CrossModelIncompatibilityError` `:117`）。
3. **签名校验**：`_mflash_source_sig`（`:1551`）=
   `total_slots:body_slots:kv_bits:kv_group_size:compiled_max_eid:compiled_tokens`。冷页文件的
   签名不等于 meta 算出来的签名，就不用冷页，老老实实读完整文件。
4. 三条冷启动路：
   - **MFlashKV 极速冷启**（`:2383`）：`kv_bits == 1` 且 `total_slots > 65536`
     （`MFLASH_OFFLOAD_MIN_SLOTS` `:912`）且热元数据存在时，只读
     `mflash_hot_meta.safetensors`（GDN 状态 + `slot_engram_ids` + 静息基线）与 16-token 块索引，
     约 0.15s、RAM 少约 95%；逐 token K 留在 4 KiB 页对齐的 `mflash_cold_kv.bin` 里。
   - **完整 safetensors**（`:2441`）：`load_index` → `_hydrate_field_common_from_tensors`
     （`:2303`，灌 metadata / GDN / tail_v，GDN 快权重是 8-bit 存、取出时反量化成 fp32）→ 逐层灌
     `fa_qk / fa_qv`。注意 `:2470` 的分级判断：1-bit 分类只灌**凝视层**的 K，**V 一层都不灌**
     （1-bit 的 V 不参与生成，留着纯浪费内存）。
   - **legacy 回退**（`:2558`）：老格式 `global_intuition_48mb.safetensors` 还能用，标
     `needs_rebuild = True` 让 UI 提示升级。
5. magic 版本低于 `SYNAPSE_MAGIC_VER = 107` 时现场重算静息基线并回写；已有的大 1-bit 分类会被
   一次性透明升级成 MFlash 分级结构（`:2520`）。

### 2.2 为什么「哪几层」很讲究

- `_peripheral_fa_layers`（`:1453`）：FA 层 ≤ 8 的模型全存；更深的只存**上面 8 层**，磁盘与显存
  砍一半而凝视精度不降。
- `_semantic_gaze_layers`（`:1518`）：取上半 FA 的最后 4 层（9B 上即 L24/L28 附近那组）；Gemma 4
  取顶部 4 个 global 层。
- `_gaze_kv_owner_layers`（`:1534`）：把「语义凝视层」解析成**真正持有 KV 的层**，自动处理
  Gemma 4 的共享 KV。只有这几层的 K 需要常驻。

### 2.3 神经索引加载（`_ensure_neural_index_loaded` `engram_v9.py:2701`）

读完 4-bit 窗口与 fp16 chunk 后调 `rebuild_whitening`（`:599`），在 RAM 里 <25ms 现算两套东西：

1. **原始单位化矩阵 + 静息基线余弦**（给 `DIFF_COS` 用）；
2. **多样性自适应 All-but-the-Top PCA 白化**：先用最多 256 个 chunk 采样算
   `corpus_homogeneity`（平均互余弦）。`hom ≥ 0.895`（单一主题/单本书）时 `k_pc = 0`——**一个主成分
   都不剥**，否则会把这本书自己的主题方向投成 0；`≥ 0.85` 剥最多 3 个；更杂的库剥最多 8 个。

这就是为什么索引文件可以这么小：落盘只存原始隐藏态，判别空间是加载时重建的。

---

## 3. 一次 memory call 的完整链路

```
MCP 客户端 (Codex / Claude Code / Antigravity)
   │  memory_query / memory_add / memory_update / memory_delete / memory_route
   ↓  mcp_hub.py:48  TOOL_ACTION_MAP → forced_action（memory_route 为 None = 自主判定）
submit_async (memory_hub.py:5989)  ──► 立即返回 task_id "nqtask_…"
   │
   ↓  _FifoConcurrencyGate (memory_hub.py:5396)  严格到达顺序，默认 max_concurrency = 1
阶段 1  route_request_stream (memory_hub.py:2715)   意图 + 目标分类
   ↓
阶段 2  stream_routed_request (memory_hub.py:4142)  挂载 → 召回 → 执行 → 生成
   │
   ↓  客户端 memory_result(task_id, wait_seconds)  领取结果
```

关键常量（`memory_hub.py:76-96`）：`DEFAULT_MAX_CONCURRENCY = 1`、
`DEFAULT_IDLE_UNLOAD_SECONDS = 600`、`ASYNC_WAIT_DEFAULT_SECONDS = 25`、
`ASYNC_WAIT_MAX_SECONDS = 600`、`ASYNC_RESULT_TTL_SECONDS = 3600`、`MAX_ASYNC_TASKS = 512`。

异步握手的意义：本地模型一次完整推理可能几十秒，远超多数 MCP 客户端的工具调用超时。队列不受超时
影响继续跑，结果留 60 分钟——**所以超时后绝不能重发原请求（会写重），只能重复 `memory_result`**。
并发设成 >1 时，同一个分类的请求会在 per-lobe 的 `asyncio.Lock`（`_get_lobe_lock` `:5828`）上
排队，避免同一分类被并发改写。

---

## 4. 意图识别：路由记忆 + 严格核验

### 4.1 路由记忆本身是一块编译好的记忆

`ensure_router_lobe`（`memory_hub.py:1543`）强制把它建成 / 修正成
`index_mode="kv_budget"` + `compile_policy="uncapped"` + `kv_bits=3`，`lobe_type="router"`。

`sync_router_catalog`（`:1614`）把每个全局分类写成一条记忆：

```
[全局记忆分类目录] 分类ID=… | 分类名称=… | 类型=项目记忆（项目名=…）/通用记忆 | 索引模式=…
简介描述：…（约 200 字内，_fit_description_200）
```

**增量重编译的触发条件**是一个结构签名：

```python
sig = sha256(json([(lobe_id, name, description, index_mode, project_name) for c in catalog]))
```

签名里**不包含**记忆条数和时间戳——那些实时值直接写进提示词。所以你往某个分类里加 100 条记忆，
路由记忆**一次都不会重编译**；只有新增/删除/改名/改简介才会。而且是逐条比对 `raw_text`，只重植
真正变了的那一条（`:1673`）。

### 4.2 判意图 = 对路由记忆做一次受约束的问答

`_build_routing_prompt`（`:1771`）把**活目录**（含实时条数）直接铺进提示词，要求只输出一个 JSON：

```json
{"reason":"","action":"chat","source_lobe_id":"","target_lobe_ids":[],"missing_category_name":"",
 "store_memory":false,"store_lobe_id":"","new_lobe_name":"","new_lobe_description":"",
 "memory_content":"","target_memory_query":"","target_engram_id":null,"query_text":""}
```

动作空间：`chat | query | create_lobe | add_memory | update_memory | delete_memory | move_memory`。

执行方式是 `stream_chat_v9(prompt, query_lobes=[router_lid], enable_recall_memory=False,
max_tokens=512)`——即只挂路由记忆这一块，不做二级召回。思考预算由
`_stage_thinking_policy`（`:1199`）压到极低：`off/low` 时 **0 个 CoT token**，直出带 `reason`
字段的 JSON（快 5~10 倍）；`medium/high` 时也只给 160/280 token 上限，不让阶段 1 烧掉
1400~2400 token。阶段 2 的问答仍用用户选的思考档位。

提示词里写死了几条硬约束，值得注意的是它们都是**可被下游核验的结构性约束**，不是口头规劝：
- 读取类动作（`chat`/`query`）`target_lobe_ids` 可以填多个（≤4），宁多挂一个相关分类也不漏；
- 写入类动作（`add_memory`/`update_memory`/`delete_memory`）**只能**指向唯一一个分类；
- `add_memory` 的 `memory_content` 必须留空——正文由阶段 2 的 AI 整理器拿**完整原文**去写，
  路由器不许抄写（防截断）；
- 没有真正对口的分类时，必须 `target_lobe_ids: []` + 起新名，**禁止塞兜底分类**。

### 4.3 模型的 JSON 不被信任：`_finalize_decision`

`_finalize_decision`（`:1884`）是真正决定行为的地方，它把 JSON 对着**活目录**逐项核验：

- `_resolve_valid_lobe_ids`（`:1865`）：只接受目录里真实存在的 `lobe_id`，或能精确命名匹配的
  名字；其余一律丢弃。**模型幻觉出来的分类 ID 进不了下游。**
- `action` 不在白名单 → 退到 `_safe_heuristic_action`（`:736`），而
  `_IRREVERSIBLE_ACTIONS = {delete_memory, update_memory, move_memory}`（`:733`）**永远不会由
  关键词启发式产生**——不可逆动作必须是模型明确要求的。
- 纯陈述句 + 显式存储命令时，`query` 自动升级成 `add_memory`（`_looks_like_declarative_fact`
  `:655`），避免「有人欠我们家 9 万块钱」被当成查询而失败。
- 护栏：用户点名了目标分类（`_extract_explicit_target_category` `:311`）时，要核验模型选中的
  已有分类是否真的匹配那个名字——防止小模型因为共享「个人」二字就把「个人书签」塞进
  「用户基本信息与个人档案」。
- 项目作用域：caller 传了 `project` 时，`_apply_project_scope`（`:2935`）独占分类列表，
  A 项目的内容进不了 B 项目。

另有一条可选的「循环扫描」路由（`routing_mode="scan"`，`_scan_catalog_in_batches` `:2298`）：
逐个分类问「这个分类和本轮问题有关吗，是/否」，读取类动作直接以扫描命中表为准。慢，但确定性更高。

---

## 5. 召回：模型自己的注意力就是检索器

阶段 2 先逐个 `_ensure_lobe_index_loaded(lid)` 再 `touch_lobes(valid_targets)`
（`memory_hub.py:5055 / :5301`），然后把 `query_lobes=valid_targets` 交给 `stream_chat_v9`。

### 5.1 kv_budget：注意力凝视（`intercept_thought_indices` `engram_v9.py:5585`）

1. **问候语旁路**：`salience_monitor.evaluate_utterance` 判为 `greeting_or_ack` 直接返回，一次
   前向都不跑。
2. `_assemble_combined_peripheral_field`（`:5399`）把多个分类的场拼成一个联合场（联合检索）。
3. `_compute_field_attention_mass`（`:1977`）——**核心的一次前向**：
   - GDN 层 `set_persistent(conv, state)`，FA 层 `set_persistent_quantized(qk, qv)`，让残差流在
     **每个深度**都吸收自底向上的突触记忆；
   - 用 `_encode_compact_gaze_ids`（`:1766`）编一段紧凑提示，记下 query 的 `[q_start:q_end]`；
   - 跑一次 `tm(inputs=…)`，在 4 个语义凝视层抓 query，对持久槽位做精确多头 softmax，得到
     `attn_mass[M_slots]`；
   - 1-bit 场走 `clean_probe`：**FA 层保持不挂载**，避免 1-bit 的 V 噪声在打分之前就污染 query
     的投影；
   - 打分用 `mx.quantized_matmul` 直接在量化权重上做（`_attend_single_chunk` `layers.py:825`），
     **零解量化**；槽位超 4096 时改走「精确 LSE + Top-1024 稀疏 V gather」（`:849`），避开
     Metal 上未加速的 `transpose=False` 量化矩乘。
4. `_equalize_positional_gain`（`:2090`）：`max(0, task − rest)` 再除以 1024 槽的局部基线包络
   （只在 >4096 槽时启用）。这是在抹掉 RoPE 在 5 万~10 万槽尺度上的**近因偏置**——不做这一步，
   永远只能召回最近写的记忆。
5. `score_episode_top6`（`:320`）按 `slot_engram_ids` 分组，每条记忆取**最强 6 个槽**求和。向量化
   实现约 0.15ms；分组网格按 `(lobe_id, slot 数, compiled_max_eid)` 缓存。
6. **触发判定**（`:5720`）：
   ```
   dilution        = sqrt(max(1, M_slots / 6144))
   eff_fire_thresh = max(0.038, 0.22 / dilution)      # GAZE_FIRE_THRESHOLD = 0.22
   should_fire =  (peak ≥ eff 且 (条目≤20 或 Z≥2.2))
               or (条目≥40 且 Z≥4.2 且 peak≥0.033)
               or (条目≤6  且 peak≥0.045)
   ```
   `dilution` 让阈值随库变大而自动放宽（注意力被更多槽摊薄），Z 分则保证「不是全局都亮，而是这
   几条特别亮」。不过线就返回 `resting_neural_equilibrium`——**不注入任何记忆**，这是沉默的常态。
7. 选锚点：最多 5（≥48 层的重模型）或 8 条；次级条目要求 `≥ peak × 0.22~0.35` 且 `Z ≥ 2.0~2.3`。
   再对头部锚点共激活紧邻的 `+1` chunk（同一毫秒级时间戳内，即同一篇文档的下一段）。

### 5.2 hidden_ms：静息校准差分余弦（`_probe_neural_index_live` `:9194`）

- 在 `_hidden_tap_layers`（`:1651`，≈0.75N 与 0.875N，32 层 9B 上是 L24/L28）流式抓隐藏态。
- `_score_hidden_lobe`（`:8864`）同时算两个指标：
  - `DIFF_COS = cos(h_q, h_d) − cos(h_rest, h_d)`：静息校准差分余弦，既不会抹掉单一主题库自己的
    主题，也能干净地拒掉 OOD / 闲聊；
  - 白化余弦：在多领域库上拉开对比度。
- 分块 / 32 词窗口两个尺度；阈值随 chunk 总数、语料是否同质（`is_hom`）、以及这次是 prefill 还是
  生成中途（`is_prefill_tap`）而变——生成中途要求「清晰的新峰」才允许二次注入，否则会无限自我触发。
- 命中后用 `_best_window_span_for_chk` 把命中定位到具体的 32 词窗口，**只从 SQLite 取那一段原文**。

---

## 6. 注入：零重编码的中央凹切片

`_try_instant_synaptic_foveation`（`:5977`）是快路径。满足以下条件时：分类是 kv_budget、
`kv_bits ≥ 3`、全部 FA 层的 K/V 都在 RAM、目标全在同一个分类、且没有命中 pinned core rule——

```python
mask = zeros(total_slots, bool)
mask[:header_n] = True              # 系统头
mask[body_n:]   = True              # footer
mask[s] = True  for s where slot_engram_ids[s] in target_eids     # 命中记忆的槽
# 再把命中段前面紧邻的时间戳标记槽（owners == -1）一并带上
sel = nonzero(mask)
pool.post_fa_k[idx] = dequantize(take(fa_qk[idx], sel, axis=2)).astype(bfloat16)
pool.rope_base_offset = fld.total_slots     # 保持原始时序位置
```

直接 `mx.take` 切片 + 反量化成 bf16 塞进工作池，约 6ms，**不重新编码、不重跑前向**。
`rope_base_offset` 保留原场长度，所以被切出来的记忆在时间轴上的相对位置不变。
快路径不满足（跨分类、低比特、命中 core rule）才回退 `_compile_records_into_working_pool`
（`:6092`）从 SQLite 取原文重新编码。

`_mount_pool_to_brain_layers`（`:5867`）负责挂载：
- GDN 层 `set_persistent`；`hybrid` 模式下工作池与外周场按 `0.8 / 0.2` 混合（`alpha_g = 0.20`）；
- FA 层 `set_persistent_full_precision`（bf16，零量化损失），带 `focus_mask / focus_bias`
  （`RECALL_FOCUS_BIAS = 0.65`）给刚召回的槽一点注意力偏置。

生成时每层的注意力 = **持久槽 + 会话 KVCache 的在线 softmax 精确合并**
（`_fused_two_part_attention` `layers.py:1172`）：两部分各自算 `logsumexp`，再
`logaddexp` 加权相加。持久槽**从不被 `concatenate` 进会话 cache**——这是「记忆不占上下文窗口」
的技术含义。解码单 token 或 ≤16 token 的验证块走零拷贝路径（`VERIFY_BLOCK_LIMIT = 16`）；
更长的 prefill 在 `M ≤ 49152`（凝视短查询时 `M ≤ 131072`，`platform_compat.py:233`）内走硬件
融合的 Metal FlashAttention。

---

## 7. KV 缓存的动态卸载：五个层次

### 7.1 会话 KV 量化（`_make_session_cache` `engram_v9.py:1574`）

```python
cache = make_prompt_cache(self.brain.model)
for i, c in enumerate(cache):
    if type(c) is not KVCache or i in shared_donors:   # 跳过 GDN ArraysCache / RotatingKVCache
        continue                                        # 和 Gemma 4 共享 KV 的 donor 层
    gsz = 64 if (hd >= 64 and hd % 64 == 0) else (32 if hd % 32 == 0 else 0)
    if gsz > 0:
        cache[i] = QuantizedKVCache(group_size=gsz, bits=q_bits)   # 默认 8-bit，可 4
```

把无界增长的 `KVCache` 换成 `QuantizedKVCache`，长思考 / 多轮对话的会话 KV 显存降 50%~75%。
递归型的 GDN 状态是常数大小，不需要动。

### 7.2 挂载粒度：大库主动不挂 FA

`_mount_pool_to_brain_layers`（`:5915`）里这一条很关键：外周场超过 **20480 槽**，或 `kv_bits < 2`
时，**GDN 快权重继续挂，但 FA 层主动 `clear_persistent()`**，等凝视真的唤醒了全精度工作池再挂。
也就是说一个 5.6 万槽的全代码库分类，平时只以常数大小的快权重形式「在场」，不长期占 FA 显存。

### 7.3 分类级空闲卸载（`unload_idle_lobes` `:2850`）

驱动者是 `server.py:8570` 的 lifespan worker：

```python
while not stop_ev.is_set():
    await wait_for(stop_ev.wait(), timeout=30.0)      # 每 30s 醒一次
    mcp_scheduler.purge_expired_async_tasks()          # 顺手清过期异步结果
    idle_sec = mcp_scheduler.idle_unload_seconds       # 默认 600，0 = 关闭，上限 86400
    if idle_sec <= 0 or v9_engine is None: continue
    if gpu_lock.locked(): continue                     # 有推理在跑就不动手
    async with gpu_lock:
        v9_engine.unload_idle_lobes(idle_sec)
```

`unload_idle_lobes` 的逻辑：
- 候选 = `fields` ∪ `neural_indices` ∪ 工作池里还有槽的分类；
- `lobe_type == "router"` 的分类**永久 protected**（路由记忆必须随时在线，否则下一次意图识别就得
  重新冷启动）；
- `now − lobe_last_access[lid] ≥ idle_seconds` 的逐个 `unload_lobe`；
- 最后把它们从 `active_query_lobes` 里摘掉。

`unload_lobe`（`:2826`）做四件事：`field.clear()`（内含 `mflash_store.close()`，关掉 SSD 句柄）
并 `del`；`neural_index.clear()` 并 `del`；把工作池里**不属于**该分类的条目重新编译回来再
`_mount_pool_to_brain_layers()`（不能把别的分类的记忆一起扔了）；最后 `clear_cache()` 真正把
Metal buffer 还给系统。磁盘状态一个字节都不动——下次命中时按 §2 再加载回来。

`release_inactive_lobe_indices`（`:2882`）是更轻的一档：只保留 active + 写入分类 + router，且
`needs_rebuild` 的不碰（`server.py:9167 / :9263` 调用）。另外 `release_inactive_lobe_kv`
（`:2134`）实现了「只摘 `fa_qk/fa_qv` 这些重量级 Metal buffer、保留场的其余部分」的选择性驱逐，
**但当前代码里没有调用点**（全仓 grep 只有定义），算是一个备好但未接线的能力。

### 7.4 MFlashKV 两级 KV（`neuroqwen/mflash_kv.py`）

1-bit 大分类常驻 RAM 的只有 **16-token 块摘要**（`MFLASH_BLOCK_TOKENS = 16`；位宽按
`n_kv × D` 自适应，>2048 用 2-bit 否则 4-bit，`mflash_kv.py:65`），逐 token 的精确 K 在 4 KiB
页对齐的 `mflash_cold_kv.bin` 里，一个块一条连续记录（消除读放大）。凝视时
（`compute_mflash_slot_attention` `layers.py:1050`）：

- Stage 1 在 RAM 里给全部 `N_blk` 个块打分（1~3ms），同时算出**精确的背景 LogSumExp 尾项**
  `lse_bg`，使 Stage 2 的概率与全槽 softmax 标定一致；
- 后台线程池按 `lookahead_layers` 预取下一个凝视层要用的页，进 64 MB 上限的 LRU；
- Stage 2 只 `os.pread` Top-K 块的页，做精确量化矩乘 + LSE 校准 softmax。

### 7.5 模型热切换

`detach_brain_for_unload`（`:1008`）/ `rebind_brain`（`:1026`）。`server.py:8727` 在加载新模型
**之前**彻底卸掉旧模型（`release_gpu_resources` → `gc.collect()` → `clear_cache()` →
`reset_peak_memory()`），严格「RAM 里只有一个模型」。

---

## 8. 写入侧（为了完整）

- `implant_memory` 写 SQLite，再增量 append 到索引：`_append_engram_to_neural_index`（`:4079`）；
- 删除是**物理切除**：`_excise_engrams_from_neural_index`（`:4182`）把对应槽位从索引里剜掉，
  不是打 tombstone；
- 全量重编译 `distill_global_intuition_stream`（`:4304`）；
- `kv_budget` 的流式编译在 `_kv_funnel_layer`（`:1501`，9B 上是第 3 层 / 32 层，其他模型按同等
  相对深度选）给 8-token span 打分做裁剪——但只在 `compile_policy="auto_prune"` 时裁；默认的
  `uncapped` 是 **0 裁剪、全 token 保留**（路由记忆就是 uncapped）；
- 两层校验：AI 自动写入的记忆带 `〔⚠未确认〕` 标记（`verification.py`），`memory_verify_list`
  / `memory_verify_update` 走确认或转人工。

---

## 9. 常量速查

| 常量 | 值 | 位置 |
|---|---|---|
| `SLOT_BUDGET_DEFAULT` | 57344（范围 2048 ~ 4194304） | `engram_v9.py:128` |
| `KV_BITS_DEFAULT` | 3（可选 1/2/3/4） | `engram_v9.py:175` |
| `INDEX_MODE_DEFAULT_NEW` | `hidden_ms` | `engram_v9.py:186` |
| `GAZE_FIRE_THRESHOLD` | 0.22（经 dilution 缩放，下限 0.038） | `engram_v9.py:906` |
| `MFLASH_OFFLOAD_MIN_SLOTS` | 65536 | `engram_v9.py:912` |
| `SYNAPSE_MAGIC_VER` / `INDEX_MAGIC_VER` | 107 / 201 | `engram_v9.py:909` / `:457` |
| `WIN_SIZE` / `MAX_WHITEN_PCS` | 32 / 8 | `engram_v9.py:450` / `:455` |
| 会话 KV 量化位宽 | 8（可 4，0 = bf16 不量化） | `engram_v9.py:968` |
| `VERIFY_BLOCK_LIMIT` | 16 | `layers.py:557` |
| `DEQUANT_SDPA_SLOT_LIMIT` / `GAZE_LIMIT` | 49152 / 131072（Metal） | `platform_compat.py:233` |
| `DEFAULT_MAX_CONCURRENCY` | 1 | `memory_hub.py:76` |
| `DEFAULT_IDLE_UNLOAD_SECONDS` | 600 | `memory_hub.py:77` |
| `ASYNC_WAIT_DEFAULT / MAX / TTL` | 25s / 600s / 3600s | `memory_hub.py:87-92` |
| `MFLASH_BLOCK_TOKENS` / `PAGE_ALIGN` | 16 / 4096 | `mflash_kv.py:41` |

---

## 10. 四个设计取舍，一句话各一条

1. **路由记忆常驻，其他分类按需进出。** 意图识别必须是热的，内容可以是冷的。所以 router 分类在
   每一处卸载逻辑里都被 protected，其他分类 600 秒不用就还给系统。
2. **一切判定基于差分，不基于绝对值。** 静息基线（`resting_attn_mass` / `rest_cos_chk`）+ 位置
   增益均衡 + Z 分三件套，共同保证「闲聊时记忆保持沉默」是默认行为而不是调出来的。
3. **模型的输出永远要被结构核验。** 阶段 1 的 JSON 里的分类 ID 必须在活目录里查得到，不可逆动作
   不接受启发式推断。小模型可以出错，但出错不能变成误删。
4. **量化位宽是分类级而非全局的属性。** 同一个库里可以有 3-bit 全量 KV 的路由记忆、1-bit + SSD
   分页的代码库分类、和 hidden_ms 的个人记忆分类，各按自己的精度/体积取舍工作。
