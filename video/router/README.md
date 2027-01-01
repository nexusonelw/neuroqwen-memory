# NeuroQwen Memory · 记忆路由底层实现

一段约 **4 分 50 秒**、13 个章节的动画，只讲一件事：**这套记忆在模型里到底是怎么跑的**——
突触场怎么编译、FA 与 GDN 两种层各存什么、一次凝视怎么在量化权重上打分、
静息基线怎么决定「要不要召回」、中央凹怎么零重编码切片、
在线 softmax 为什么让记忆不占上下文、会话 KV 怎么动态量化、
MFlash 怎么把十万槽拆成内存摘要 + SSD 冷页、KV 又是在哪几层被动态卸载掉的。

**没有向量、没有检索、没有 top-k 拼提示词**：记忆被编译成模型自己的注意力状态。
每一章都对照仓库里的真实源码行号。

它是 [`../`](..) 那支《记忆机制科普》的姊妹片：同一套节拍网格、同一个播放器，
但讲的是**模型层面的实现**，不是上层的使用方式。

- **没有配音，只有音乐**：配乐由这支片子自己的时间轴生成，120 BPM，字幕按乐句卡点出现。
- **每一章都标出源码位置**：右上角的「源码 ·」标签随字幕切换，指向
  `layers.py:825 › _attend_single_chunk() · mx.quantized_matmul`、
  `engram_v9.py:5977 › _try_instant_synaptic_foveation()`、
  `mflash_kv.py:42 › MFLASH_PAGE_ALIGN = 4096` 这些真实位置。
- 用 **HTML + SVG + 原生 JavaScript** 实现，没有第三方库，播放时不需要联网。

## 播放

直接用浏览器打开 `index.html`（双击就行）。也可以起一个本地服务：

```bash
cd video
python3 -m http.server 8080
# 打开 http://127.0.0.1:8080/router/
```

快捷键与 URL 参数和主片完全一致：`Space` 播放 / 暂停，`[` `]` 切章，`C` 章节，
`L` 切字幕（中文 → 中英 → English → 关），`M` 音乐，`F` 全屏；
`?t=96`、`?lang=en`、`?autoplay=1`、`?ui=0`（录屏用）、`?music=0`。

## 章节

| # | 时间 | 内容 | 对应源码 |
|---|---|---|---|
| 01 | 0:00 | 开场：记忆不是检索（没有 embedding / 向量库 / 余弦 / top-k） | — |
| 02 | 0:16 | 突触场：一条记忆被编译成 `(1, n_kv, M_slots, D_head)` 的量化 K/V，`slot_engram_ids` 是铰链 | `engram_v9.py` · `CorticalSynapticField` |
| 03 | 0:40 | 两种层，两种记忆形态：FA 逐 token KV（O(M_slots)）vs GDN 固定大小快权重（O(1)） | `layers.py:380` · `PersistentGatedDeltaNet` |
| 04 | 1:02 | 注意力凝视：挂满每一层，一次前向，在最后 4 个 FA 层抓 query，`mx.quantized_matmul` 零解量化打分；>4096 槽走精确 LSE + Top-1024 稀疏 | `layers.py:825` · `_attend_single_chunk()` |
| 05 | 1:30 | 静息基线：三条中性探针、RoPE 位置增益归一、Top-6、稀释修正与 Z ≥ 2.2，决定沉默还是召回 | `engram_v9.py:1977` · `_compute_field_attention_mass` |
| 06 | 1:54 | 中央凹：布尔掩码 → `take` → `dequantize` → bf16 工作池，约 6 ms，零重编码 | `engram_v9.py:5977` · `_try_instant_synaptic_foveation()` |
| 07 | 2:18 | 为什么记忆不占上下文：两段各算 LogSumExp，`logaddexp` 合并，持久槽从不并进会话 cache | `layers.py:1172` · `_fused_two_part_attention` |
| 08 | 2:40 | 会话 KV 的动态量化：无界 KVCache → 8-bit QuantizedKVCache，GDN / Rotating / donor 层不动，−50%…−75% | `engram_v9.py:1574` · `_make_session_cache()` |
| 09 | 3:00 | MFlash 两级：内存只留 16 词一块的 Key 摘要，精确逐 token Key 放 4 KiB 页对齐冷文件；阶段 1 打分 + 精确 `lse_bg`，阶段 2 只 `pread` Top-K | `mflash_kv.py` · `MFlashKVStore` |
| 10 | 3:26 | KV 的动态卸载：>20480 槽卸 FA 保 GDN；守护每 30 秒看一眼，空闲 600 秒整块卸；清场 / 清索引 / 关句柄 / `clear_cache()`；路由记忆永不卸 | `engram_v9.py:2850` · `unload_idle_lobes` |
| 11 | 3:50 | 另一条路：隐藏态白化地图（≈0.75N / 0.875N 抽取、DIFF_COS、自适应 All-but-the-Top 白化） | `neural_index.safetensors` · `hidden_ms` |
| 12 | 4:12 | 意图识别用的是同一套机制：目录编译成 3-bit 全量 KV 路由记忆；sha256 结构签名不含条数与时间戳；模型输出的 JSON 全部回查活目录 | `memory_hub.py:1631` · `sync_router_catalog()` |
| 13 | 4:34 | 开源：每一条都能翻到行号，MIT | `LICENSE` |

## 导出为 MP4

画面完全由时间驱动，可以逐帧导出。复用主片的导出器，用 `--root` 指到这支片子：

```bash
node ../tools/export_mp4.js --root . --out dist/memory-router-both.mp4
```

```bash
node ../tools/export_mp4.js --root . --check 1 --lang zh
```

```bash
node ../tools/export_mp4.js --root . --lang zh --stills 84,150,196 --stills-dir /tmp/stills
```

## 配乐

和主片一样，配乐是**从时间轴生成**的，所以字幕和音乐天然对齐：

```bash
tools/build_music.sh
```

`tools/export_timeline.js` 加载 `../js/core.js`、`../js/beat.js`、本目录的 `js/kit.js`、
`js/kit2.js` 和章节，导出卡点时间轴（并校验每章都落在小节线上、字幕不越界），
再交给主片的 `../tools/make_music.py` 合成，最后用 ffmpeg 做 -16 LUFS 响度标准化。
改了字幕或章节时长，重跑一次即可。

## 结构

```
router/
  index.html        画布与控制条（复用 ../css/style.css）
  css/router.css    只改了主色：这支片子偏琥珀色
  js/kit.js         通用构件：记忆分区、路由灯塔、配置卡、队列…
  js/kit2.js        模型层构件：槽位网格、层栈、张量牌、代码块、曲线、柱状图、公式
  js/scenes-a.js    第 1–6 章
  js/scenes-b.js    第 7–13 章
  js/meta.js        每章的音乐能量与源码标签（覆盖 ../js/beat.js 里主片的那两张表）
  audio/soundtrack.m4a      生成的配乐
  tools/export_timeline.js  导出卡点时间轴
  tools/build_music.sh      一键重建配乐
```

`../js/core.js`、`../js/beat.js`、`../js/player.js` 原样复用，没有改动；
`meta.js` 在加载完章节之后覆盖 `NQV.MUSIC` 和 `NQV.SOURCE`，所以两支片子互不影响。

每一章仍是 `{ dur, title, cues, build(g) }`：`build` 只创建一次 SVG，返回 `update(t)`。
`dur` 保持 2 秒的整数倍，章节才落在小节线上。

## 文字版

同一批内容的文字说明在 [`../../docs/MEMORY-INTERNALS.zh-CN.md`](../../docs/MEMORY-INTERNALS.zh-CN.md)。
