# 构建、测试与发布命令手册

这个项目用到的每一条命令，按真正会用到的顺序排列。没有任何隐含步骤：从一次干净的
clone 到一个发布好的 GitHub Release，中间需要的每条命令都写在下面。

[English](BUILD.md) · [← README](../README.zh-CN.md)

---

## 0. 前置条件

| | |
|---|---|
| 系统 | macOS 14.0+ (Sonoma)，Metal 构建需要 |
| 处理器 | Apple Silicon（arm64） |
| Python | 3.12 或 3.13 |
| 工具链 | [uv](https://github.com/astral-sh/uv)、Xcode 命令行工具 |
| 发版额外需要 | [GitHub CLI](https://cli.github.com)（`gh`），且已登录 |

安装工具链：

```bash
xcode-select --install
```

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

```bash
brew install gh
```

确认环境真的是你以为的那个：

```bash
uname -m && sw_vers -productVersion && python3 --version && uv --version
```

`uname -m` 必须输出 `arm64`。Intel Mac 构建不了：MLX 0.32+ 不再发布 macOS
`x86_64` wheel。

---

## 1. Clone 与环境搭建

```bash
git clone https://github.com/nexusonelw/neuroqwen-memory.git
```

```bash
cd neuroqwen-memory
```

建虚拟环境。解释器版本必须显式指定——否则 `uv` 会挑它最先找到的那个，而冻结出来的
程序必须和冻结时所用的 venv 一致：

```bash
uv venv .venv --python 3.12
```

以可编辑模式安装。`tray` 拉入 `rumps`（菜单栏入口需要），`build` 拉入 PyInstaller：

```bash
uv pip install --python .venv/bin/python -e ".[tray,build]"
```

确认 MLX 认到了 GPU，而不是悄悄退回 CPU：

```bash
.venv/bin/python -c "import mlx.core as mx; print(mx.default_device())"
```

Apple Silicon 上应当输出 `Device(gpu, 0)`。

### 要可复现环境，而不是宽松契约

`pyproject.toml` 里是宽松的依赖契约，`requirements.txt` 里是用于召回一致性比对的
精确 pin。需要后者时：

```bash
uv pip install --python .venv/bin/python -r requirements.txt
```

### 把环境彻底重建

```bash
rm -rf .venv && uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python -e ".[tray,build]"
```

---

## 2. 运行

无头服务，不加载托盘、不开浏览器——CI 和远程主机用的就是这个：

```bash
.venv/bin/neuroqwen --headless --port 8765
```

桌面模式：菜单栏图标，并在浏览器里打开工作台：

```bash
.venv/bin/neuroqwen
```

只跑服务——没有托盘、没有单实例锁，想在不同端口同时跑两个时用它：

```bash
.venv/bin/neuroqwen-server --port 8766
```

打印解析出来的运行时目录后退出。只要怀疑读写位置不对，第一条就该跑这个：

```bash
.venv/bin/neuroqwen --print-paths
```

指定模型目录：

```bash
.venv/bin/neuroqwen --headless --model /绝对路径/到/mlx模型目录
```

换一个数据根目录（这样测试跑不到你真正的记忆库）：

```bash
.venv/bin/neuroqwen --headless --data-dir /tmp/neuro-scratch
```

强制 CPU 后端：

```bash
.venv/bin/neuroqwen --headless --device cpu --threads 8
```

### 脚本接口

```bash
.venv/bin/neuroqwen-cli paths
```

```bash
.venv/bin/neuroqwen-cli models --rescan
```

```bash
.venv/bin/neuroqwen-cli lobes
```

```bash
.venv/bin/neuroqwen-cli ingest ./notes.md --lobe LOBE_ID
```

```bash
.venv/bin/neuroqwen-cli recall "关于调度器我当时是怎么定的"
```

```bash
.venv/bin/neuroqwen-cli chat "把你知道的这个项目的情况讲一遍"
```

### MCP stdio 桥

```bash
.venv/bin/neuroqwen-mcp
```

它在 stdin/stdout 上讲 JSON-RPC，所以启动时屏幕上什么都不会有。它是一座**桥**：请求
会被转发到服务端的 `/mcp`，所以工作台必须已经在跑，否则每次调用都会返回连接错误。

先把服务起来，然后验证桥是通的：

```bash
echo '{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}' | .venv/bin/neuroqwen-mcp
```

---

## 3. 质量闸门

这两条都不加载模型，所以没有任何理由跳过。

架构 linter——纯静态，半秒以内。检查平台兼容 shim、冻结构建的路径解析、
FastAPI/Metal 线程安全、MLX kernel 与量化安全、依赖与 spec 卫生、重复文档：

```bash
.venv/bin/python tools/lint_invariants.py
```

完整单元测试：

```bash
.venv/bin/python -m unittest discover -s tests -p "test_*.py" -v
```

只关心是绿还是红时的安静版本：

```bash
.venv/bin/python -m unittest discover -s tests -p "test_*.py"
```

只跑一个模块：

```bash
.venv/bin/python -m unittest tests.test_architecture_invariants -v
```

只跑一个用例：

```bash
.venv/bin/python -m unittest tests.test_port_integrity.NoLegacyResidueTests.test_no_hardcoded_machine_paths -v
```

### 独立排查脚本

`tests/verify_loop_guard.py` 用真实形态的流式文本检查 `ShortListLoopGuard`。它按文件
路径直接加载 `salience.py`，所以不需要模型、不需要 MLX、也不需要服务在跑：

```bash
.venv/bin/python tests/verify_loop_guard.py
```

它每项检查打印一行 `PASS`/`FAIL`，有任何一项失败就以非零退出。它故意**不**叫
`test_*.py`，因此不在 CI 把关的那套测试里——截至目前 8 项里过 7 项，
`trim keeps the legit header` 这项是失败的，原因是 guard 现在比当初写 fixture 时触发得
更早。把它的输出当作需要阅读的信号，而不是一道闸门。

### 确定性辅助

`tools/clockshim/sitecustomize.py` 会把生理时钟钉死，让两次运行可以逐字节对比。用
`PYTHONPATH` 把它放到搜索路径最前：

```bash
PYTHONPATH=tools/clockshim NEURO_FREEZE_CLOCK=1800000000 .venv/bin/python -m unittest discover -s tests -p "test_*.py"
```

### 两个构建之间的召回一致性

用另一个解释器的构建和当前构建，在同样的权重与索引文件上并排跑，然后 diff 召回结果：

```bash
.venv/bin/python tools/compare_recall.py --help
```

```bash
.venv/bin/python tools/compare_recall.py \
  --python /另一个/.venv/bin/python \
  --model /绝对路径/到/mlx模型目录 \
  --lobe LOBE_ID \
  --freeze-clock 1800000000 \
  --tolerance 0.0
```

---

## 4. 构建程序

PyInstaller 不能交叉编译，MLX 的后端库也不能，所以每个目标平台都必须在自己平台上构建。

### macOS —— 唯一会发布的目标

```bash
packaging/build_macos.sh
```

同时打出磁盘镜像：

```bash
MAKE_DMG=1 packaging/build_macos.sh
```

用别处的 venv：

```bash
VENV=/某处/.venv MAKE_DMG=1 packaging/build_macos.sh
```

这个脚本会在非 macOS、非 arm64 上直接拒绝运行；缺 PyInstaller 会自动装；清空
`build/` 和 `dist/`；按 spec 冻结；对 bundle 做 ad-hoc 签名；最后打印体积。产物：

```
dist/NeuroQwen.app
dist/NeuroQwen.dmg     # 仅在 MAKE_DMG=1 时
```

想自己加参数时直接调 PyInstaller：

```bash
.venv/bin/pyinstaller packaging/neuroqwen.spec --noconfirm --clean
```

### Linux 与 Windows —— 仅源码，不发布

```bash
packaging/build_linux.sh
```

```powershell
packaging\build_windows.ps1
```

CPU 后端是接通的，支持下限也是带类型的
（`neuroqwen.platform_compat.PLATFORM_SUPPORT_FLOORS`），但只有 macOS arm64 构建会被
发布：它是唯一有 Metal 的，也是唯一在真实负载下测过的。

---

## 5. 发布前验证构建产物

bundle 在：

```bash
test -d dist/NeuroQwen.app && test -x dist/NeuroQwen.app/Contents/MacOS/NeuroQwen && echo ok
```

确认是 arm64，没有意外变成 universal 或 x86_64：

```bash
lipo -archs dist/NeuroQwen.app/Contents/MacOS/NeuroQwen
```

签名生效了：

```bash
codesign -dv dist/NeuroQwen.app
```

确认是菜单栏常驻，且声明了正确的系统下限：

```bash
/usr/libexec/PlistBuddy -c 'Print :LSUIElement' dist/NeuroQwen.app/Contents/Info.plist
```

```bash
/usr/libexec/PlistBuddy -c 'Print :LSMinimumSystemVersion' dist/NeuroQwen.app/Contents/Info.plist
```

冻结出来的二进制真的能启动——这一条能抓住漏掉的 hidden import，而任何静态分析都抓不到：

```bash
dist/NeuroQwen.app/Contents/MacOS/NeuroQwen --print-paths
```

看体积，防止不小心把模型打进去了：

```bash
du -sh dist/NeuroQwen.app
```

用临时数据根跑冻结后的程序，确保它碰不到你的记忆库：

```bash
dist/NeuroQwen.app/Contents/MacOS/NeuroQwen --headless --no-browser --data-dir /tmp/neuro-scratch --port 8799
```

---

## 6. 安装本地构建

```bash
rm -rf /Applications/NeuroQwen.app && cp -R dist/NeuroQwen.app /Applications/
```

```bash
xattr -cr /Applications/NeuroQwen.app
```

```bash
open /Applications/NeuroQwen.app
```

从菜单栏图标退出。如果卡住了：

```bash
pkill -f NeuroQwen
```

看谁占着端口：

```bash
lsof -nP -iTCP:8765 -sTCP:LISTEN
```

---

## 7. 发布一个版本

发布由 GitHub Actions 构建，不在本机打包。推一个 `v*` tag 就是全部触发条件：
`.github/workflows/release.yml` 会在 `macos-15` arm64 runner 上 checkout 该 tag、
断言 runner 是 Apple Silicon、安装依赖、跑 linter 和单元测试、冻结 `.app`、打 dmg 和
zip、写 `SHA256SUMS.txt`，然后发布 Release。

先确认工作区是绿的、也都提交了：

```bash
.venv/bin/python tools/lint_invariants.py && .venv/bin/python -m unittest discover -s tests -p "test_*.py" && git status --short
```

三处版本号都要改——它们之间没有互相派生关系，不一致会打出一个 Finder 里显示的版本
和包版本对不上的 `.app`：

| 文件 | 键 |
|---|---|
| `pyproject.toml` | `version` |
| `neuroqwen/__init__.py` | `__version__` |
| `packaging/neuroqwen.spec` | `CFBundleShortVersionString`、`CFBundleVersion` |

确认三处一致：

```bash
grep -n 'version = "' pyproject.toml && grep -n '__version__ = ' neuroqwen/__init__.py && grep -n 'CFBundle.*Version' packaging/neuroqwen.spec
```

然后：

```bash
git add -A && git commit -m "release: v9.1.0"
```

```bash
git push origin main
```

```bash
git tag -a v9.1.0 -m "NeuroQwen Memory v9.1.0"
```

```bash
git push origin v9.1.0
```

盯着构建：

```bash
gh run list --limit 5
```

```bash
gh run watch --exit-status
```

失败了就看日志：

```bash
gh run view --log-failed
```

不动 tag、重跑一次已有 tag 的构建：

```bash
gh workflow run "Release (macOS arm64)" -f tag=v9.1.0
```

### 构建失败后挪动 tag

只在 Release 还不存在时这么做。一旦别人已经能下载产物，就改为发一个新版本号。

```bash
git tag -d v9.1.0 && git push --delete origin v9.1.0
```

```bash
git tag -a v9.1.0 -m "NeuroQwen Memory v9.1.0" && git push origin v9.1.0
```

---

## 8. 验证已发布的产物

```bash
gh release view v9.1.0
```

```bash
gh release download v9.1.0 --pattern '*.dmg' --pattern 'SHA256SUMS.txt' --dir /tmp/relcheck
```

```bash
cd /tmp/relcheck && shasum -a 256 -c SHA256SUMS.txt
```

```bash
hdiutil attach -nobrowse -readonly -mountpoint /tmp/relcheck/mnt /tmp/relcheck/NeuroQwen-*.dmg
```

```bash
lipo -archs /tmp/relcheck/mnt/NeuroQwen.app/Contents/MacOS/NeuroQwen
```

```bash
hdiutil detach /tmp/relcheck/mnt
```

---

## 9. 仓库初始化

留档用——这些是当初创建公共仓库的命令，不会再跑第二次：

```bash
git init -b main
```

```bash
git config user.name "nexusonelw" && git config user.email "nexusonelw@users.noreply.github.com"
```

第二条很关键：不设的话，提交会永久带上你全局 git 配置里的那个个人邮箱，而且是在一个
公开的日志里。

```bash
gh repo create nexusonelw/neuroqwen-memory --public --source=. --remote=origin --disable-wiki --description "..."
```

```bash
git push -u origin main
```

```bash
gh repo edit --add-topic mlx,apple-silicon,local-first,llm,memory,mcp,macos,privacy
```

### 任何首次推送之前，先看清你要公开什么

这个项目紧挨着一个个人记忆库和几十 GB 的模型权重。先确认暂存的只有源码：

```bash
git add -A && git diff --cached --name-only | sort
```

```bash
git diff --cached --name-only -z | xargs -0 du -ch | tail -1
```

扫的是暂存区的**内容**，不只是文件名：

```bash
git grep -I --cached -nE 'BEGIN .*PRIVATE KEY|sk-[A-Za-z0-9]{16,}|ghp_|hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}'
```

确认该排除的没有混进来：

```bash
git ls-files | grep -E 'brain_state|\.venv/|^dist/|^build/|\.safetensors$|\.sqlite3$|\.DS_Store' || echo "clean"
```

测试 fixture 也要扫一遍。真实语料做出来的 fixture，会把另一个项目的内部结构一起带出去：

```bash
git grep -I --cached -niE '你另一个私有项目的关键词'
```

---

## 10. 环境变量

| 变量 | 作用 |
|---|---|
| `NEURO_DATA_DIR` | 可写数据根，内含 `brain_state_v9/`、日志、锁 |
| `NEURO_MODEL_DIRS` | 额外的模型扫描根，`:` 分隔，优先级最高 |
| `NEURO_DEVICE` | `auto`、`cpu` 或 `gpu`；在 import 时读取 |
| `NEURO_FREEZE_CLOCK` | 把生理时钟钉在某个 unix 时间戳 |
| `HF_ENDPOINT` | 覆盖下载用的 Hugging Face 基址 |
| `NEURO_HF_ENDPOINT` | 把一个自定义镜像加成独立下载通道 |
| `NEURO_MODELSCOPE_ENDPOINT` | 覆盖 ModelScope 基址 |
| `HF_TOKEN` | 访问受限 Hugging Face 仓库的 bearer token |
| `MODELSCOPE_API_TOKEN` | 访问受限 ModelScope 仓库的 bearer token |
| `VENV` | `packaging/build_macos.sh` 从哪个 venv 冻结 |
| `MAKE_DMG` | 设为 `1` 时额外打出 `dist/NeuroQwen.dmg` |

token 只从进程环境变量里读，本程序从不把它们写到磁盘。

---

## 11. 疑难排查

**「NeuroQwen 已损坏，无法打开」** —— 这是 Gatekeeper，不是真的损坏。构建只做了
ad-hoc 签名、没有做公证，因为这个项目背后没有 Apple Developer 证书：

```bash
xattr -cr /Applications/NeuroQwen.app
```

**一个模型都列不出来。** 程序不会替你下载。先看它到哪里找了：

```bash
.venv/bin/neuroqwen-cli paths
```

然后把它指到真实位置：

```bash
NEURO_MODEL_DIRS=/Volumes/外置盘/mlx-models .venv/bin/neuroqwen --headless
```

**8765 端口被占** —— 通常是上一个实例没退干净：

```bash
lsof -nP -iTCP:8765 -sTCP:LISTEN
```

```bash
pkill -f NeuroQwen
```

**Apple Silicon 上 `mx.default_device()` 报 CPU。** 装成了 `mlx[cpu]` 而不是 Metal
版。按第 1 节重建 venv。

**冻结后的程序能跑，但某些 import 失败。** 有一个动态导入的模块没被写进 spec 的
`hiddenimports`。spec 里逐条说明了每个 collection 为什么必须存在；把你的加到那里，
而不是用一个只活在 shell 历史里的 `--hidden-import` 参数。

**CI 红了但本机是绿的。** runner 从一次干净的 checkout 开始，所以通常是只在本地存在
的东西——某个没纳入版本控制的文件，或者一个过期的 `.venv`。按 CI 的视角复现：

```bash
git stash -u && rm -rf .venv && uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python -e ".[tray,build]" && .venv/bin/python -m unittest discover -s tests -p "test_*.py"
```

```bash
git stash pop
```
