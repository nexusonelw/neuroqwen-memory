# NeuroQwen Memory

**完全跑在你自己机器上的个人记忆客户端。**

没有云端，没有 API Key，没有遥测，没有向量数据库。你的记忆是你自己硬盘上的一个文件夹，
读取它的模型也是你自己硬盘上的一个文件夹。

[English](README.md)

[![Release](https://img.shields.io/github/v/release/nexusonelw/neuroqwen-memory?include_prereleases&sort=semver)](https://github.com/nexusonelw/neuroqwen-memory/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-macOS%2014%2B%20Apple%20Silicon-black)](https://github.com/nexusonelw/neuroqwen-memory/releases)

---

## 它到底哪里不一样

几乎所有「和你的笔记对话」的工具，本质都是在一个冻结的模型外面接一条检索流水线：
切块、做 embedding、存向量、按余弦相似度搜索、把 top-k 结果塞回 prompt。模型本身什么
都没学到——它只是拿到一份搜索结果，然后念出来。

NeuroQwen **根本没有检索流水线**：

- **零** embedding
- **零** 向量库
- **零** BM25 / 关键词索引
- **零** top-k 闸门
- **零** RAG prompt 拼接

取而代之的是：一条记忆被直接写进模型权重，成为常驻的快权重矩阵（fast-weight matrix），
嫁接进模型自己的注意力层——线性注意力层用 `PersistentGatedDeltaNet`，全注意力层用
`PersistentSynapticAttention` / `PersistentGemma4Attention` / `PersistentStandardAttention`。

于是回忆就是**一次前向传播**。没有「搜索」这一步，也就没有搜索出错的可能：高层注意力
在嫁接突触场上的分布**本身就是**检索信号。模型不是在读搜索结果，它是在回忆。

这也是为什么它是一个**记忆**客户端而不是**搜索**客户端。记忆在一个基质里累积、固化、
衰减，而不是躺在数据库里等着被查询。

## 为什么「完全本地」在这件事上是刚需

记忆客户端会看到你绝不会贴进任何聊天框的东西：你的笔记、日记、源代码、通信记录。
这恰恰是最不该离开本机的数据。

所以它不离开。NeuroQwen 通过 [MLX](https://github.com/ml-explore/mlx) 在 Apple Silicon
上端侧运行模型。没有账号、没有登录、没有要连的服务器，回忆路径上一个网络请求都没有。
模型权重**从不打进安装包**——你把它指向本机任意一个已有的 MLX 模型目录，它就一直用那个。

你的记忆库只在一个地方：

```
~/Library/Application Support/NeuroQwen/brain_state_v9/
```

备份这个目录就等于备份了全部。删掉它就什么都不剩。

## 安装（macOS / Apple Silicon）

从 [**Releases**](https://github.com/nexusonelw/neuroqwen-memory/releases) 下载最新的
`NeuroQwen.dmg`，把 `NeuroQwen.app` 拖进 `/Applications`，然后清掉隔离标记：

```bash
xattr -cr /Applications/NeuroQwen.app
```

这一步是必须的，因为构建产物只做了 **ad-hoc 签名、没有做公证（notarisation）**——这个
项目背后没有 Apple Developer 证书，所以 Gatekeeper 会在首次启动时拦住它，直到隔离标记
被清除。这条命令做的事仅仅是去掉「从互联网下载」这个属性。

NeuroQwen 是**菜单栏常驻程序**（`LSUIElement`），不会出现在 Dock 里。启动后它会打开
<http://127.0.0.1:8765> 的工作台界面，等你选模型。

### 运行要求

| | |
|---|---|
| 系统 | macOS 14.0 (Sonoma) 及以上 |
| 处理器 | Apple Silicon（arm64） |
| 模型 | 任意本地 MLX 模型目录 |
| Intel Mac | **不支持** —— MLX 0.32+ 不再发布 macOS `x86_64` wheel |

### 指定模型

程序不会替你下载任何模型。首次启动时，在工作台的模型管理器里选一个磁盘上已有的模型，
或者直接粘贴任意本地 MLX 目录的绝对路径。注册过的路径会被记住，可以注册多个模型并随时
切换（同一时刻只常驻一个）。

自动扫描的目录，按优先级从高到低：

1. `$NEURO_MODEL_DIRS`（用 `:` 分隔，外置硬盘走这个）
2. 可执行文件同级的 `models/`，以及数据目录下的 `models/`
3. `~/.cache/lm-studio/models`、`~/.lmstudio/models`
4. `~/.cache/huggingface/hub`
5. `~/Library/Caches/lm-studio/models`

已验证的架构：**Qwen3.5 / Qwen3.8**（Dense 与 MoE，线性 GDN + 全注意力混合突触）、
**Gemma 4**（Dense 与 MoE，原生全注意力 + Layer-5 漏斗）、**Qwen3**、**Qwen2**、**Gemma 3**。
GGUF 目录会被主动拒绝——这里需要的是 MLX safetensors。

## 使用

### 工作台界面

<http://127.0.0.1:8765> —— 摄入文档和整个项目目录树、植入单条记忆、浏览与修剪 engram、
管理记忆分区、跑回忆探针、对话，以及配置每个分区的索引参数。

### 记忆分区（Lobe）

记忆被切分成若干 *lobe*，每个都可独立配置：

- `index_mode` —— `hidden_ms`（默认）、`kv_budget`；`key_2bit` 与 `hybrid_h_k2`
  属实验性架构，需先在「⚙️ 设置 → 🧪 实验性功能」中开启「实验性索引架构模式」才可选用
- `kv_bits` —— 1、2、3（默认）或 4
- `compile_policy` —— `uncapped`、`auto_prune`、`full_rebuild`

它们之上还有一个 **核心路由记忆（Core Router Memory）** 分区，持有每个 lobe 的 id、
标题和简短描述。查询走两段式路由：先从路由记忆里判定意图和目标 lobe，再动态只加载这些
lobe（带空闲自动卸载），最后在它们身上执行真正的查询或写入。

### 命令行

```bash
neuroqwen-cli paths                       # 这个安装读写哪些目录
neuroqwen-cli models [--rescan]           # 发现到的本地 MLX 模型
neuroqwen-cli lobes                       # 记忆分区及其规模
neuroqwen-cli ingest FILE [--lobe ID]     # 把一份文档流式摄入某个分区
neuroqwen-cli recall "query" [--lobe ID]  # 纯检索，不生成
neuroqwen-cli chat "message"              # 一次性回答
```

`recall` 和服务端 `/api/v9/recall_probe` 是同一次前向传播，所以它是观察检索行为最快的
入口。

### HTTP API

服务端同时提供自有 API（`/api/status`、`/api/ingest`、`/api/implant`、
`/api/chat/stream`、`/api/v9/recall_probe`、`/api/lobes/*` 等）**以及** OpenAI 兼容接口
`/v1/models` 和 `/v1/chat/completions`，现成的 OpenAI 客户端不用改代码就能接上你本地的
记忆。

### MCP 服务 —— 给你的编码 Agent 装上记忆

NeuroQwen 自带 MCP（Model Context Protocol）服务，暴露自然语言记忆工具。每个工具只有一个必填参数
`request`，另有可选参数 `project`：项目名全局唯一不重复，该项目的记忆单独存放在自己的项目记忆分类中
（首次写入时自动创建，查询 / 修改 / 删除绝不跨出该项目）。

| 工具 | 作用 |
|---|---|
| `memory_query(request, project?)` | 自动路由 → 加载 1..N 个分区 → 回答 |
| `memory_add(request, project?)` | 写入带时间戳的记忆块，分区不存在就自动创建 |
| `memory_update(request, project?)` | 定位到确切的 lobe + engram，用新时间戳更新 |
| `memory_delete(request, project?)` | 定位到确切的 lobe + engram，精确删除 |
| `memory_route(request, project?)` | 通用入口，自动判定意图 |
| `memory_verify_list(category_id?, page_size?, cursor?)` | 记忆校验：分页获取未确认记忆（默认每页 5 条） |
| `memory_verify_update(category_id, memory_id, decision, content?, evidence?)` | 记忆校验：`confirm` 确认（可附修正正文）或 `skip` 跳过转人工 |
| `memory_result(task_id, wait_seconds?)` | 按任务编号取回上面 5 个记忆工具的最终结果 |

**异步任务机制**：上面 5 个记忆工具都是异步受理。调用后立刻返回任务编号 `task_id`，请求进入本地
FIFO 队列（默认并发 1，按到达顺序串行；同一记忆分类始终串行），由本地小模型依次执行。客户端随后用
`memory_result` 取结果：任务完成的瞬间立即返回，未完成则最多等待 `wait_seconds`（默认 25 秒，最大
600 秒）后返回当前排队状态，此时带着同一个 `task_id` 再调用即可，可反复调用。因此**客户端的工具调用
超时不会丢失结果**：队列继续执行，结果在完成后保留 60 分钟，超时未取回才会清除（避免内存无限增长）。
工具说明与 MCP `instructions` 里都写明了这套规则，并明确要求客户端 AI 只重复调用 `memory_result`、
不要重新提交原请求，以免重复写入。工作台 MCP 标签页会显示待执行 / 已完成待取回的任务数。

**记忆校验**默认关闭（系统设置 → 🛡️ 记忆校验）。开启后，本地小模型自行写入或改写的记忆都会标记为未确认，
并带上本地模型与外部 Agent 都能看到的「〔⚠未确认〕」标识。先由外部 AI Agent 通过两个 `memory_verify_*`
工具校验（工作台「记忆校验 → AI Agent 校验」页可一键复制现成提示词）；AI 因缺少依据而跳过的记忆进入
「记忆校验 → 人工校验」，由你确认、修改或删除。

在工作台的 MCP 标签页里，支持对 **Codex**（`~/.codex/config.toml`）、
**Claude Code**（`~/.claude.json`）和 **反重力 Antigravity**（`~/.gemini/config/mcp_config.json`）
做一键、幂等的配置注入与移除。也提供零依赖的 stdio 桥：

```bash
neuroqwen-mcp
```

### 无头 / 服务器模式

```bash
neuroqwen --headless --port 8765          # 不加载托盘，不开浏览器，前台运行
neuroqwen --print-paths                   # 打印解析出的运行时目录后退出
```

常用参数：`--model`、`--data-dir`、`--host`、`--port`、`--threads`、
`--device {auto,cpu,gpu}`、`--no-browser`。

## 从源码构建

```bash
git clone https://github.com/nexusonelw/neuroqwen-memory.git
cd neuroqwen-memory
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[tray,build]"
.venv/bin/neuroqwen --headless --port 8765
```

打出 .app 和 .dmg：

```bash
MAKE_DMG=1 packaging/build_macos.sh
```

PyInstaller 不能交叉编译，MLX 的后端库也不能，所以每个目标平台都必须在自己平台上构建。
`packaging/build_linux.sh` 和 `packaging/build_windows.ps1` 是在的，CPU 后端也接通了，
但**只有 macOS arm64 构建会被发布**——它是唯一能吃到 Metal 加速、也是唯一在真实负载下
被测过的。

| 平台 | 架构 | 后端 | 发布构建 |
|---|---|---|---|
| macOS 14+ | arm64 | Metal | ✅ 有 |
| Linux (glibc 2.35+) | x86_64、aarch64 | CPU | 仅源码 |
| Windows 10+ | x86_64、arm64 | CPU | 仅源码 |

## 开发

这个项目用到的每一条命令——环境搭建、日常开发、质量闸门、冻结 .app、打 dmg、发版、
以及验证已发布的产物——都完整写在 **[docs/BUILD.zh-CN.md](docs/BUILD.zh-CN.md)** 里。
最常用的两条：

```bash
.venv/bin/python tools/lint_invariants.py                              # 架构 linter，<0.5s
.venv/bin/python -m unittest discover -s tests -p "test_*.py" -v       # 161 个测试，不加载模型
```

`tools/lint_invariants.py` 把散文式的规则换成了可执行的检查：平台兼容 shim、冻结构建的
路径解析、FastAPI/Metal 线程安全、MLX kernel 与量化安全、依赖与 spec 卫生。
`tests/test_architecture_invariants.py` 用 `unittest` 跑同一套检查，所以 CI 会在架构退化
时就失败，而不是等到某个函数坏掉。两者都不需要加载模型。

### 代码结构

```
neuroqwen/
  surgery.py        基质 —— 模型加载、层嫁接、prompt、logits processor
  layers.py         常驻突触注意力层本体
  engram_v9.py      引擎 —— 分区、索引、摄入、回忆、固化、对话
  salience.py       判定什么值得记住，以及以什么分辨率记住
  memory_hub.py     核心路由记忆 + 并发安全的请求调度器
  mcp_hub.py        MCP JSON-RPC 服务 + Agent 配置注入
  server.py         HTTP API + 工作台界面
  launcher.py       菜单栏 / 无头入口
  runtime_paths.py  运行时所有路径的唯一真相来源
  model_registry.py 本地 MLX 模型发现与注册
```

### 桌面版围绕的三条硬约束

每一条都是真实崩过的，不是假设：

1. **托盘必须占住主线程。** AppKit 只肯在 0 号线程跑事件循环，所以主线程**只**跑托盘，
   绝不碰任何 `mx.*` 对象。
2. **所有 MLX 工作必须留在同一个线程。** 模型加载、层嫁接和每一个推理请求都发生在那条
   单独的服务线程上，它持有自己的 asyncio loop。在一个线程创建 Metal command buffer
   却从另一个线程提交，就是过去把 FastAPI 在高负载下打挂的原因。
3. **退出必须真的退出。** 一条没关的 SSE 流会让 Uvicorn 的优雅关闭无限等待，留下一个
   占着 8765 端口的僵尸进程。退出会取消在途任务、请求 Uvicorn 退出、有界等待、释放锁，
   然后硬退出。

## 隐私

- 摄入和回忆路径上没有任何网络请求。
- 没有账号、没有登录、没有遥测、没有崩溃上报。
- 模型权重从你指定的路径读取，从不上传，也从不打进安装包。
- 所有持久化内容都在 `~/Library/Application Support/NeuroQwen/` 下。
- 公开仓库里不含任何记忆数据、模型权重或记忆库——见 [`.gitignore`](.gitignore)。

## 状态

个人研究性质的软件，发布出来是因为可能对别人有用。记忆格式尚未冻结，版本之间不保证能
迁移；**升级前请先备份 `brain_state_v9/`。** 欢迎 issue 和 PR，但这个项目是业余时间在
一台机器上维护的。

## 许可

[MIT](LICENSE) © nexusonelw
