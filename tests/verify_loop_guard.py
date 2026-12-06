"""Offline check for `ShortListLoopGuard` (pure text, no MLX / model needed).

Run: .venv/bin/python tests/verify_loop_guard.py
"""
import importlib.util
import random
import sys
from pathlib import Path

_SAL = Path(__file__).resolve().parents[1] / "neuroqwen" / "salience.py"
_spec = importlib.util.spec_from_file_location("salience_only", _SAL)
sal = importlib.util.module_from_spec(_spec)
sys.modules["salience_only"] = sal
_spec.loader.exec_module(sal)

HEAD = """1. 【记录时间：2026-11-24 09:17:18 周二】
[文件: client.go | 成员: NewID | 路径: internal/queueclient/client.go (1/5)]
- Package queueclient implements the authenticated control plane. Workers use the returned session identity.
- Config struct: APIURL, APIKey, ProxyAddress, ClientID, ServerID
- ConfigView struct: APIURL, ProxyAddress, HasAPIKey, ServerID
- NewID() 函数
- View() 方法

2. 【记录时间：2026-11-24 09:17:18 周二】
[文件: queue_test.go | 成员: TestMCPProfileAndRegionEditsRetainRemoteBindingAndRejectDetach | 路径: internal/mcp/queue_test.go]
- 测试中涉及 remote binding，MCP 编辑实例时保留远程绑定，拒绝 detach
- stored.Queue.BindingID 保持 "binding"

4. 【记录时间：2026-11-24 09:17:18 周三】
[文件: queue_test.go | 类: queue.go | 路径: (1/4)]
- SaveQueueInstanceConfig 的完整实现
- SaveQueueRemoteConfig
- SwitchQueueNode
- probeQueues
"""
LOOP_ITEMS = """normalizeSelection normalizeRemoteSelection normalizeRemoteSelectionForEdit applyRemoteSelection
applyRemoteSelectionForEdit probeRemote probeRemoteForEdit applyRemoteNodeSwitch mergeRemoteSelection
mergeRemoteSelectionForEdit mergeRemoteNodeSwitch remoteSelection remoteSelectionForCreate parseRemoteSelection
parseRemoteSelection parseRemoteNodeSwitch selectionToBinding selectionToBinding selectionToNodeSwitch
bindingToSelection bindingToNodeSwitch normalizeBinding normalizeBinding normalizeNodeSwitch nodeSwitchToBinding
nodeSwitchID bindingID switchID switchID switchToBinding mergeSwitch mergeSwitch mergeSwitch remoteBinding
remoteBinding probe probe probe remoteBinding parseBinding parseBinding parse normalized normalized normalized
selectionTo selectionTo bindingTo bindingTo normalize normalize normalize NodeSwitchID NodeSwitchID NodeSwitch
BindingID BindingID SwitchID SwitchID Switch Merge Merge Merge Remote Remote Probe Probe Probe Remote Parse Parse
Parse Normalized Normalized Selection Selection Binding Binding Normalize Normalize node node node binding switch
merge remote probe parse normalized selection Probing probing normalization Select select""".split()


def feed_stream(guard, text):
    rnd = random.Random(7)
    i = 0
    while i < len(text):
        n = rnd.randint(1, 6)
        if guard.feed(text[i : i + n]):
            return i + n
        i += n
    return None


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    return cond


ok = True

# 1) The user's degenerate thought must trip, and the trim must land inside the loop body.
loop_txt = HEAD + "".join(f"- {w}\n" for w in LOOP_ITEMS)
g = sal.ShortListLoopGuard()
stop_at = feed_stream(g, loop_txt)
ok &= check("degenerate list triggers", stop_at is not None)
if stop_at is not None:
    fed = loop_txt[:stop_at]
    kept = fed[: len(fed) - g.trim_chars]
    print(f"     triggered after {fed.count(chr(10)) - HEAD.count(chr(10))} list lines, report={g.report()}")
    ok &= check("trim keeps the legit header", kept.startswith(HEAD.rstrip("\n")[:200]) and "probeQueues" in kept)
    ok &= check("stops well before 600 lines", fed.count("\n") < HEAD.count("\n") + 60)

# 2) Legit member list (distinct names, few shared stems) must NOT trip.
legit = HEAD + "".join(
    f"- {w}\n"
    for w in """SaveQueueInstanceConfig SaveQueueRemoteConfig SwitchQueueNode probeQueues loadRegionChoices
    resetNetworkForm renderNetworkChoice locationProfile clearLocationSource NewID View TestMCPProfile
    EnsureServerReady ListServers DeleteBinding CreateBinding fetchSubscription decodePayloadLink buildOutbound
    writeConfigAtomically restartCore waitForSocket healthCheck""".split()
)
g2 = sal.ShortListLoopGuard()
ok &= check("legit member list does not trigger", feed_stream(g2, legit) is None)

# 3) Repeated `if err != nil { return err }` style code inside fences must NOT trip.
code = "看下错误处理:\n```go\n" + "if err != nil {\n\treturn err\n}\n" * 12 + "```\n"
g3 = sal.ShortListLoopGuard()
ok &= check("fenced repeated code does not trigger", feed_stream(g3, code) is None)

# 4) Unfenced repeated code (no bullets) must NOT trip either.
g4 = sal.ShortListLoopGuard()
ok &= check("unfenced repeated code does not trigger", feed_stream(g4, "if err != nil {\n    return err\n}\n" * 12) is None)

# 5) Chinese reasoning with numbered steps must NOT trip.
zh = "".join(f"{i}. 检查 {name} 是否保留远程绑定并拒绝 detach 操作的边界条件\n" for i, name in enumerate(["SaveQueueRemoteConfig", "SwitchQueueNode", "probeQueues", "applyRemoteSelection"] * 3, 1))
g5 = sal.ShortListLoopGuard()
ok &= check("long numbered reasoning lines do not trigger", feed_stream(g5, zh) is None)

# 6) A pure single-word bullet cycle (case-rotated) trips quickly.
g6 = sal.ShortListLoopGuard()
cyc = "".join(f"- {w}\n" for w in ["Probe", "probe", "Remote", "remote", "Merge", "merge", "Probe", "Remote"] * 6)
stop6 = feed_stream(g6, "先列出相关函数:\n" + cyc)
ok &= check("case-rotated single-word cycle triggers", stop6 is not None)

sys.exit(0 if ok else 1)
