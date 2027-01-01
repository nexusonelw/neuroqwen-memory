# NeuroQwen Memory · 竖屏短片（抖音版）

一段 **2 分 46 秒**、1080 × 1920 的竖屏动画，只讲一件事：
**一次真实请求，在这套记忆系统里从头走到尾，都经过了什么。**

不是知识点罗列，是**程序流程**——顺序就是代码实际跑的顺序：

```
MCP 调用进来 → 发任务号 / 排队 → 阶段 1 判意图 → 核验模型输出
→ 懒加载并挂回模型 → 跑一次前向（这就是召回）→ 静息基线决定要不要说话
→ 中央凹零重编码切片 → 在线 softmax 生成 → 卸载还显存 → 写回 / 开源
```

左边那条竖轴是流水线本身，每一章点亮一站，所以随时看得出请求走到哪了。

和 [`../router/`](../router) 那支横屏片子的区别：
- **竖屏 9:16**，字幕按手机尺寸放大，底部留出短视频 App 自己的 UI 条；
- **几乎不放代码**。全片只有两处小代码块（阶段 1 吐出的那个 JSON、模型吐出的那条坏 JSON），
  其余全部换成流程框、队列、能量图、槽位掩码这类可视化；
- 章节更短、节奏更快（11 章 / 166 秒，横屏版是 13 章 / 290 秒）。

每一章右上角仍然标出它在仓库里的位置，`memory_hub.py:1884 › _finalize_decision()` 这类。

## 播放

浏览器打开 `index.html` 即可（双击就行）。也可以起个本地服务：

```bash
cd video
python3 -m http.server 8080
# 打开 http://127.0.0.1:8080/short/
```

快捷键与 URL 参数和另外两支一致：`Space` 播放 / 暂停，`[` `]` 切章，`C` 章节，
`L` 切字幕（中文 → 中英 → English → 关），`M` 音乐，`F` 全屏；
`?t=96`、`?lang=en`、`?autoplay=1`、`?ui=0`（录屏用）、`?music=0`。

## 章节

| # | 时间 | 这一步在干什么 | 对应源码 |
|---|---|---|---|
| 01 | 0:00 | 开场：没有向量库、没有余弦、没有 top-k 拼提示词 | — |
| 02 | 0:14 | 请求进来：登记成任务号立刻返回；FIFO 队列并发 1；结果留 60 分钟，超时只能重领 | `memory_hub.py:5396` · `_FifoConcurrencyGate` |
| 03 | 0:30 | 阶段 1 判意图：对常驻的 3-bit 全量 KV 路由记忆做一次受约束问答，只吐一个 JSON，0 个思考 token | `memory_hub.py:2715` · `route_request_stream()` |
| 04 | 0:46 | 核验：分类 ID 必须在活目录里查得到；删 / 改 / 移不接受启发式；项目作用域独占 | `memory_hub.py:1884` · `_finalize_decision()` |
| 05 | 1:00 | 阶段 2 挂载：懒加载 + 打访问时间戳；GDN 层挂常数大小快权重，FA 层挂量化 K/V | `engram_v9.py:5867` · `_mount_pool_to_brain_layers()` |
| 06 | 1:16 | 召回 = 一次前向：末 4 个 FA 层抓 query，量化权重上直接打分，得到 `attn_mass`，再按 `slot_engram_ids` 归成记忆编号 | `engram_v9.py:1977` · `_compute_field_attention_mass()` |
| 07 | 1:34 | 沉默才是常态：任务减静息、抹掉近因偏置、再看 Z 分，不过线一条都不注入 | `engram_v9.py:2114` · `_compute_resting_baseline()` |
| 08 | 1:50 | 命中：布尔掩码 → `take` → 反量化 → bf16 工作池，约 6 ms，位置偏移不变 | `engram_v9.py:5977` · `_try_instant_synaptic_foveation()` |
| 09 | 2:04 | 生成：持久槽与会话 KV 各算各的 LSE 再精确合并，持久槽从不并进会话缓存 | `layers.py:1172` · `_fused_two_part_attention()` |
| 10 | 2:18 | 还显存：会话 KV 换 8-bit；守护每 30 秒看一眼，空闲 600 秒整块卸；路由记忆永不卸 | `engram_v9.py:2850` · `unload_idle_lobes()` |
| 11 | 2:34 | 写回与开源：原文进 SQLite、增量追加进索引、删除是物理切除；MIT | `engram_v9.py:4182` · `_excise_engrams_from_*()` |

## 导出为 MP4（竖屏）

和另外两支共用导出器，多传一个 `--size`：

```bash
node ../tools/export_mp4.js --root . --size 1080x1920 --lang zh --out dist/memory-pipeline-vertical-zh.mp4
```

```bash
node ../tools/export_mp4.js --root . --size 1080x1920 --check 1
```

```bash
node ../tools/export_mp4.js --root . --size 1080x1920 --lang zh --stills 44,92,122 --stills-dir /tmp/stills
```

发抖音建议用 `--lang zh`（只出中文字幕）；要中英双语就换成 `--lang both`。

## 配乐

和另外两支一样，配乐是**从这支片子自己的时间轴生成**的：

```bash
tools/build_music.sh
```

## 画幅是怎么切换的

三支片子共用 `../js/core.js`、`../js/beat.js`、`../js/player.js`。
`core.js` 启动时读 `#stage` 的 `viewBox`，得到 `NQV.W / NQV.H / NQV.PORTRAIT`；
播放器的背景星场、角标和闪白都按这两个值铺，竖屏时源码标签自动从右上角挪到章节名下面一行。
导出器的 `--size` 只是把无头浏览器的视口换成同样的尺寸。
所以横屏那两支一个字都没改。

## 结构

```
short/
  index.html        1080×1920 画布（复用 ../css/style.css）
  css/short.css     .pic 这个 9:16 画框 + 手机尺寸的字幕
  js/kit3.js        竖屏构件：左侧流水线轴、流程框、槽位网格、能量图、曲线、仪表
  js/scenes.js      全部 11 章
  js/meta.js        每章的音乐能量与源码标签
  audio/soundtrack.m4a      生成的配乐
  tools/export_timeline.js  导出卡点时间轴
  tools/build_music.sh      一键重建配乐
```

每一章仍是 `{ dur, title, cues, build(g) }`：`build` 只创建一次 SVG，返回 `update(t)`。
`dur` 保持 2 秒的整数倍，章节才落在小节线上。

## 布局约定

竖屏上能用的地方比横屏窄，`js/kit3.js` 开头写了这几条，改章节时照着来：

| | |
|---|---|
| x 56 … 1024 | 整个可用宽度 |
| x 96 | 左侧流水线轴 |
| y 200 … 1500 | 正文区（上面是章节名 + 源码标签，下面是字幕） |
| y 1540 … 1790 | 字幕带，内容不要压进来 |
| x > 900, y > 1000 | 短视频 App 的右侧按钮列，关键信息避开 |
