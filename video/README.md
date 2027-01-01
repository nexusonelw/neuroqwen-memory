# NeuroQwen Memory · 记忆机制科普视频

一段约 **4 分 44 秒**、11 个章节的记忆机制科普动画，**按本项目源码的真实实现**讲解
NeuroQwen 的本地原生「意识层面」记忆：记忆分块与固结、注意力凝视检索、中央凹全精度注入、
边想边回忆、增改删、记忆分区与核心路由（含项目记忆 / MCP）、两层记忆校验，以及完全本地运行。

- **没有配音，只有音乐**：配乐是 120 BPM 的合成电子乐，字幕按乐句**卡点**出现——
  每条字幕落在拍子上，短语逐个在八分音符上弹出，每个短语配一声铃音；换章节有上升音效和重拍，
  背景的神经网络随鼓点脉动。
- **每一章都标出源码位置**：右上角的「源码 ·」标签随字幕切换，指向讲的那段机制在
  `neuroqwen/` 里的实际位置，例如 `engram_v9.py › _compute_resting_baseline()`、
  `GAZE_FIRE_THRESHOLD = 0.22`、`verification.py › list_pending_memories()`。
- 用 **HTML + SVG + 原生 JavaScript** 实现，没有第三方库，播放时不需要联网。

成片：`node tools/export_mp4.js` 导出到 `dist/neuroqwen-memory-both.mp4`（中英字幕，1080p30，带配乐）。

> 竖屏短片：[`short/`](short/) —— 2 分 46 秒、1080×1920、11 章，几乎不放代码，
> 按**真实程序流程**走一遍：MCP 调用进来 → 任务号与队列 → 判意图 → 核验 → 挂载 →
> 一次前向召回 → 静息基线 → 中央凹注入 → 在线 softmax 生成 → 卸载 → 写回。适合发抖音 / Reels。
>
> 姊妹片：[`router/`](router/) —— 约 4 分 50 秒、13 章，讲**模型层面的实现原理**：
> 突触场怎么编译、FA 与 GDN 两种层、注意力凝视与静息基线、中央凹零重编码切片、
> 在线 softmax 为什么让记忆不占上下文、会话 KV 动态量化、MFlash 两级分页、KV 动态卸载、
> 隐藏态白化地图，以及意图识别用的同一套机制。同一套播放器与节拍网格，配乐各自生成。

## 播放

直接用浏览器打开 `index.html` 即可（双击就行，不需要服务器）。也可以起一个本地服务：

```bash
cd video
python3 -m http.server 8080
# 打开 http://127.0.0.1:8080/
```

## 控制

| 操作 | 快捷键 |
|---|---|
| 播放 / 暂停（也可点画面） | `Space` / `K` |
| 后退 / 前进 5 秒 | `←` / `→` |
| 上一章 / 下一章 | `[` / `]` |
| 章节列表 | `C` |
| 字幕：中文 → 中英 → English → 关 | `L` |
| 音乐开 / 关（默认开） | `M` |
| 全屏 | `F` |

字幕选 **English** 时，画面里的标签也会切换成英文；其它模式画面为中文。

## URL 参数

| 参数 | 作用 |
|---|---|
| `?t=96` | 从第 96 秒开始 |
| `?lang=zh\|both\|en\|off` | 字幕模式 |
| `?autoplay=1` | 打开即播放 |
| `?ui=0` | 隐藏所有控件，只留 16:9 画面（录屏用） |
| `?music=0` | 静音启动 |

## 导出为 MP4

画面完全由时间驱动（同一时刻永远是同一帧），所以可以逐帧导出。脚本没有 npm 依赖，
需要 Google Chrome 和 ffmpeg：

```bash
node tools/export_mp4.js                       # 中英字幕 → dist/neuroqwen-memory-both.mp4
node tools/export_mp4.js --lang zh             # 只要中文字幕（en / off 同理）
node tools/export_mp4.js --workers 6 --fps 30  # 并行的无头浏览器数、帧率
node tools/export_mp4.js --check 1             # 逐帧扫一遍时间轴，报错或出现 NaN 就失败
node tools/export_mp4.js --stills 12,96.5 --stills-dir /tmp/stills   # 导出几帧 PNG 预览
```

每个 worker 用 DevTools 协议驱动一个无头 Chrome：`NQV.seek(t)` → 截图 → 送进 ffmpeg 编码成一段，
最后拼接各段，并直接封装 `audio/soundtrack.m4a`（不重新编码音频）。

## 配乐与卡点

配乐不是素材库里的音乐，而是由画面的时间轴**生成**出来的，所以字幕和音乐天然对齐：

```bash
tools/build_music.sh    # 时间轴 → 合成 → 响度标准化（-16 LUFS）→ audio/soundtrack.m4a
```

1. `tools/export_timeline.js` 在 Node 里加载各章节，导出卡点后的时间轴：章节起点（都在小节线上）、
   每章的能量和情绪、每个字幕短语出现的时刻。
2. `tools/make_music.py`（只依赖 numpy，项目的 `.venv` 里有）据此合成：A 小调 120 BPM，
   铺底和弦、贝斯、琶音、鼓组；能量 1 的章节只在小节首拍有心跳般的底鼓，能量 2–3 的章节四拍底鼓；
   每个字幕短语一声铃音（沿当前和弦向上爬），换章前两拍鼓组留空，加上升音效，切章时一声重拍。
3. `js/beat.js` 定义同一套网格：`NQV.BPM`、每章能量 `NQV.MUSIC`、字幕卡点 `NQV.cueTrack()`、
   源码标签 `NQV.SOURCE`。播放器播放音乐时以音乐为主时钟，所以卡点不会漂。

改了字幕或章节时长后，重新运行 `tools/build_music.sh` 即可。

## 章节

| # | 时间 | 内容 |
|---|---|---|
| 01 | 0:00 | 开场：搜索，还是回忆？ |
| 02 | 0:14 | 传统做法：搜出来，再照着念（RAG 的问题） |
| 03 | 0:40 | 换个思路：把记忆长进模型里（零向量 / 突触场 / 一次前向传播） |
| 04 | 1:02 | 记忆分块与固结（原文金库、L24/L28 隐藏层地图、3-bit K/V 突触场、情景片段） |
| 05 | 1:34 | 检索 = 注意力的凝视（ΔAttn、Z 分数阈值） |
| 06 | 2:08 | 注入 = 中央凹聚焦（工作突触池全精度注入，零提示词拼接） |
| 07 | 2:34 | 边想边回忆（隐藏层监听闪回、recall_memory） |
| 08 | 3:00 | 记忆的增、改、删（前额叶意图判别、增量追加、精准切除） |
| 09 | 3:36 | 记忆分区、核心路由与项目记忆（MCP） |
| 10 | 4:04 | 两层记忆校验（AI Agent → 人工） |
| 11 | 4:26 | 完全本地 · 结尾 |

## 结构

```
video/
  index.html        画布（1920×1080 SVG）、字幕层、控制条
  css/style.css     播放器样式
  js/core.js        时间轴工具函数、SVG 构件、吉祥物「Q」
  js/beat.js        节拍网格、字幕卡点、每章能量、源码标签
  js/scenes-1.js    第 1–4 章
  js/scenes-2.js    第 5–8 章
  js/scenes-3.js    第 9–11 章
  js/player.js      播放、拖动、章节、卡点字幕、源码标签、音乐同步
  audio/soundtrack.m4a   生成的配乐
  tools/export_timeline.js  导出卡点时间轴（给配乐用）
  tools/make_music.py       合成配乐
  tools/build_music.sh      一键重建配乐
  tools/export_mp4.js       逐帧导出 MP4 / 检查时间轴 / 导出静帧
```

每一章是一个对象：`{ dur, title, cues, build(g) }`。`build` 只创建一次 SVG，返回
`update(t)`，根据章节内的时间 `t` 摆放所有元素。修改字幕改 `cues`（`t` 为大致出现时刻，
播放时会吸附到最近的拍子上），调整时长改 `dur`（保持为 2 秒的整数倍，章节才落在小节线上），
章节起点会自动重新计算；改完后运行 `tools/build_music.sh` 重建配乐。
