#!/usr/bin/env python3
"""
Run the legacy server and this build side by side and diff their recall results.

This is the acceptance test for the port. The claim being checked is narrow and
falsifiable: **given the same model weights and the same index files, the legacy
v9 engine and this build must return the same engram hits, in the same order, with
the same scores.** If the slimmed substrate or the rewritten paths broke anything
in the retrieval path, this is where it shows up.

How it stays honest:

  * Both sides get their own copy-on-write snapshot of ``brain_state_v9`` (APFS
    ``cp -c``, so it costs nothing and neither process can perturb the other's
    index files, or the original).
  * Both load the *same* model directory. Lobes record the model they were
    compiled with, so comparing across models would be meaningless.
  * The probe is one forward pass with no sampler and no state mutation, so a
    difference is a real difference and not sampling noise.
  * Queries run interleaved against both live servers, so each side sees the same
    sequence of requests against the same warm state.

    python tools/compare_recall.py \\
        --model /path/to/Qwen3-4B-Thinking-2507-MLX-4bit \\
        --lobe v9lobe_6e3b2102 --lobe v9lobe_6cdab442
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT = Path(__file__).resolve().parent.parent
DEFAULT_LEGACY_ROOT = PROJECT.parent

#: Probe queries. Deliberately a mix: direct entity lookups, multi-entity queries,
#: an off-corpus query (should come back untriggered or empty on both sides) and a
#: greeting (must hit the `greeting_or_ack` bypass identically on both sides).
DEFAULT_QUERIES: Tuple[str, ...] = (
    "林黛玉初进贾府时的情形",
    "葫芦庙里的穷儒姓什么",
    "甄士隐和贾雨村是什么关系",
    "大观园里有哪些主要的住处",
    "刘姥姥进荣国府",
    "太虚幻境中的判词",
    "贾宝玉的通灵宝玉是从哪里来的",
    "王熙凤协理宁国府",
    "秦可卿出殡的排场",
    "香菱学诗",
    "青埂峰下的那块石头",
    "Kubernetes 集群的滚动升级策略",
    "你好",
)


# --------------------------------------------------------------------------- #
# HTTP
# --------------------------------------------------------------------------- #

def _get(url: str, timeout: float = 5.0) -> Any:
    with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 - localhost only
        return json.loads(resp.read().decode("utf-8"))


def _post(url: str, payload: Dict[str, Any], timeout: float = 600.0) -> Any:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(  # noqa: S310 - localhost only
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_ready(name: str, port: int, proc: subprocess.Popen, timeout: float) -> Dict[str, Any]:
    url = f"http://127.0.0.1:{port}/api/probe_health"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise SystemExit(f"{name} exited early with code {proc.returncode}; see its log")
        try:
            return _get(url, timeout=3.0)
        except (urllib.error.URLError, OSError, ValueError, TimeoutError):
            time.sleep(1.0)
    raise SystemExit(f"{name} did not become ready within {timeout:.0f}s")


# --------------------------------------------------------------------------- #
# Snapshots
# --------------------------------------------------------------------------- #

def snapshot_state(source: Path, dest_parent: Path) -> Path:
    """
    Give one side its own ``brain_state_v9``.

    On APFS ``cp -c`` clones by reference, so a multi-gigabyte index snapshot is
    near-instant and consumes no extra space until something diverges. Elsewhere
    it falls back to a real copy.
    """
    dest_parent.mkdir(parents=True, exist_ok=True)
    dest = dest_parent / source.name
    if dest.exists():
        shutil.rmtree(dest)
    cloned = subprocess.run(
        ["cp", "-c", "-R", str(source), str(dest)],
        capture_output=True,
        text=True,
    )
    if cloned.returncode != 0:
        shutil.rmtree(dest, ignore_errors=True)
        shutil.copytree(source, dest)
    return dest


# --------------------------------------------------------------------------- #
# Comparison
# --------------------------------------------------------------------------- #

#: Keys excluded from the diff because they measure the run, not the result.
IGNORED_KEYS = frozenset({"intercept_ms", "elapsed_ms", "ms"})

#: Fields that are identifiers or token offsets, not measurements. Comparing them
#: with a float tolerance is meaningless and actively misleading: two different
#: engram ids read as "delta 636", which looks like a numerical catastrophe when it
#: is really a rank swap between two near-tied hits.
EXACT_KEYS = frozenset({
    "engram_id", "lobe_id", "matched_keys", "window_span", "hit_spans",
    "index_mode", "reason", "slot", "slots",
})


def deep_diff(
    legacy: Any, ported: Any, tolerance: float, path: str = "result", exact: bool = False
) -> List[str]:
    """
    Structurally diff two gaze results, with a numeric tolerance on floats.

    The engine returns nested data — an ordered ``matched_keys`` list of
    ``(lobe_id, engram_id)`` pairs and a parallel ``scores`` list of per-hit metric
    dicts (``attn_gain``, ``sim``, ``z_score``, ``already_resident``,
    ``co_activated_sibling``) alongside top-level ``peak_sim`` / ``peak_z``.
    Walking the whole structure means a regression in any of them is caught, not
    just one hand-picked field. Booleans and strings must match exactly; only
    floats get the tolerance.
    """
    diffs: List[str] = []

    if isinstance(legacy, dict) and isinstance(ported, dict):
        for key in sorted(set(legacy) | set(ported)):
            if key in IGNORED_KEYS:
                continue
            if key not in legacy:
                diffs.append(f"{path}.{key}: absent on legacy, {ported[key]!r} on ported")
            elif key not in ported:
                diffs.append(f"{path}.{key}: {legacy[key]!r} on legacy, absent on ported")
            else:
                diffs += deep_diff(
                    legacy[key], ported[key], tolerance, f"{path}.{key}",
                    exact=exact or key in EXACT_KEYS,
                )
        return diffs

    if isinstance(legacy, list) and isinstance(ported, list):
        if len(legacy) != len(ported):
            diffs.append(f"{path}: length {len(legacy)} != {len(ported)}")
            # Ordered hit lists: say which entries differ, not just the count.
            l_set, p_set = {repr(x) for x in legacy}, {repr(x) for x in ported}
            only_l = sorted(l_set - p_set)[:4]
            only_p = sorted(p_set - l_set)[:4]
            if only_l:
                diffs.append(f"{path}: legacy-only {only_l}")
            if only_p:
                diffs.append(f"{path}: ported-only {only_p}")
            return diffs
        for i, (a, b) in enumerate(zip(legacy, ported)):
            diffs += deep_diff(a, b, tolerance, f"{path}[{i}]", exact=exact)
        return diffs

    # bool before int: in Python `True == 1`, and a flag flip is never "within tolerance".
    if isinstance(legacy, bool) or isinstance(ported, bool):
        if legacy is not ported:
            diffs.append(f"{path}: {legacy!r} != {ported!r}")
        return diffs

    if isinstance(legacy, (int, float)) and isinstance(ported, (int, float)):
        a, b = float(legacy), float(ported)
        if math.isnan(a) and math.isnan(b):
            return diffs
        if exact:
            if legacy != ported:
                diffs.append(f"{path}: {legacy!r} != {ported!r}")
            return diffs
        delta = abs(a - b)
        if delta > tolerance:
            diffs.append(f"{path}: {a:.6g} != {b:.6g} (delta {delta:.3g} > {tolerance:g})")
        return diffs

    if legacy != ported:
        diffs.append(f"{path}: {legacy!r} != {ported!r}")
    return diffs


def max_float_delta(legacy: Any, ported: Any) -> float:
    """Largest absolute difference between any pair of matching numeric fields."""
    worst = 0.0
    for diff in deep_diff(legacy, ported, tolerance=0.0):
        if "!=" in diff and "delta" not in diff:
            continue  # identifier mismatch, not a measurement
        match = re.search(r"delta ([0-9.eE+-]+) >", diff)
        if match:
            worst = max(worst, float(match.group(1)))
    return worst


def measure_noise_floor(port: int, probes: List[Dict[str, Any]], max_fetch: int) -> Dict[str, Any]:
    """
    Probe one server twice with each query and report how much its own numbers move.

    Without this the comparison cannot be interpreted. A small float delta between
    two builds means nothing until you know whether a single build reproduces its
    own numbers to that precision: the attention gaze accumulates bf16/f16 products
    over thousands of slots, and the reported metrics are already rounded to 4 and
    2 decimals. If a server disagrees with *itself* by the same order of magnitude,
    the cross-build delta is arithmetic noise, not a port regression.
    """
    worst = 0.0
    worst_query = ""
    unstable = 0
    for probe in probes:
        first = _post(f"http://127.0.0.1:{port}/api/v9/recall_probe", probe)
        second = _post(f"http://127.0.0.1:{port}/api/v9/recall_probe", probe)
        a, b = first.get("result") or {}, second.get("result") or {}
        keys_a = [tuple(k) for k in (a.get("matched_keys") or [])]
        keys_b = [tuple(k) for k in (b.get("matched_keys") or [])]
        if keys_a != keys_b:
            unstable += 1
        delta = max_float_delta(a, b)
        if delta > worst:
            worst, worst_query = delta, probe["query"]
    return {"max_self_delta": worst, "worst_query": worst_query, "unstable_hit_sets": unstable}


def summarize(result: Dict[str, Any]) -> str:
    """One-cell summary of a gaze result for the console table."""
    hits = result.get("matched_keys") or []
    if not result.get("triggered"):
        return f"- ({result.get('reason') or 'untriggered'})"[:22]
    peak = result.get("peak_sim")
    peak_txt = f" p={peak:.3f}" if isinstance(peak, (int, float)) else ""
    return f"{len(hits)} hits{peak_txt}"


def compare_one(
    legacy: Dict[str, Any], ported: Dict[str, Any], tolerance: float
) -> Tuple[bool, List[str]]:
    """Diff two probe responses. Returns (identical, list of human-readable diffs)."""
    diffs = deep_diff(legacy.get("result") or {}, ported.get("result") or {}, tolerance)
    return not diffs, diffs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--legacy-root", default=str(DEFAULT_LEGACY_ROOT),
                        help="legacy project root containing neuro_qwen/ and brain_state_v9/")
    parser.add_argument("--legacy-python", default=None, help="default: <legacy-root>/.venv/bin/python")
    parser.add_argument("--python", default=sys.executable, help="interpreter for this build")
    parser.add_argument("--model", required=True, help="MLX model directory both sides load")
    parser.add_argument("--lobe", action="append", default=[], required=True,
                        help="lobe id to probe (repeatable)")
    parser.add_argument("--queries-file", default=None, help="one query per line; UTF-8")
    parser.add_argument("--port-legacy", type=int, default=8765)
    parser.add_argument("--port-ported", type=int, default=8766)
    parser.add_argument("--max-fetch", type=int, default=10)
    parser.add_argument("--tolerance", type=float, default=1e-4,
                        help="absolute score tolerance; 0 demands bit-identical scores")
    parser.add_argument("--boot-timeout", type=float, default=420.0)
    parser.add_argument("--workdir", default=None, help="where snapshots and logs go")
    parser.add_argument("--keep", action="store_true", help="keep snapshots and logs on exit")
    parser.add_argument("--self-check", action="store_true",
                        help="first probe each side twice to measure its own numeric noise floor")
    parser.add_argument("--control", action="store_true",
                        help="control run: launch THIS build on both sides instead of the legacy "
                             "server, to establish the floor for a cross-process comparison")
    parser.add_argument("--freeze-clock", nargs="?", const="1800000000", default=None,
                        metavar="EPOCH",
                        help="pin both sides' wall clock to the same instant so recall is "
                             "bit-reproducible (see tools/clockshim/sitecustomize.py). Without "
                             "this, hidden_ms lobes drift in the 4th decimal between processes "
                             "because the circadian resting baseline is time-dependent.")
    parser.add_argument("--report", default=None, help="write the full JSON report here")
    args = parser.parse_args()

    legacy_root = Path(args.legacy_root).expanduser().resolve()
    legacy_python = Path(args.legacy_python) if args.legacy_python else legacy_root / ".venv" / "bin" / "python"
    model = Path(args.model).expanduser().resolve()
    state_src = legacy_root / "brain_state_v9"

    required = [("model dir", model), ("legacy state", state_src)]
    if not args.control:
        required += [("legacy tree", legacy_root / "neuro_qwen"), ("legacy python", legacy_python)]
    for label, path in required:
        if not path.exists():
            raise SystemExit(f"missing {label}: {path}")

    # Default the workdir to the *same volume* as the source state. `cp -c` only
    # clones within one APFS volume; across volumes it silently degrades to a full
    # byte copy, which for a multi-gigabyte index is the difference between an
    # instant snapshot and several minutes of I/O.
    workdir = (
        Path(args.workdir).expanduser().resolve()
        if args.workdir
        else legacy_root / ".compare_work"
    )
    workdir.mkdir(parents=True, exist_ok=True)

    queries = list(DEFAULT_QUERIES)
    if args.queries_file:
        raw = Path(args.queries_file).expanduser().read_text(encoding="utf-8")
        queries = [ln.strip() for ln in raw.splitlines() if ln.strip() and not ln.startswith("#")]

    print(f"workdir   {workdir}")
    print(f"model     {model}")
    print(f"lobes     {', '.join(args.lobe)}")
    print(f"queries   {len(queries)}  tolerance {args.tolerance:g}\n")

    print("cloning brain_state_v9 for each side ...", flush=True)
    t0 = time.monotonic()
    legacy_state = snapshot_state(state_src, workdir / "legacy")
    ported_state = snapshot_state(state_src, workdir / "ported")
    print(f"  done in {time.monotonic() - t0:.1f}s\n")

    legacy_log = (workdir / "legacy_server.log").open("w", encoding="utf-8")
    ported_log = (workdir / "ported_server.log").open("w", encoding="utf-8")
    procs: List[Tuple[str, subprocess.Popen]] = []

    try:
        if args.control:
            # Two instances of this build, same weights, same snapshot layout. Any
            # difference here is inherent to running the engine twice in separate
            # processes, and is the floor against which the legacy comparison must
            # be read — not something the port introduced.
            legacy_cmd = [
                str(args.python), "-m", "neuroqwen.launcher", "--headless",
                "--model", str(model),
                "--data-dir", str(legacy_state.parent),
                "--host", "127.0.0.1", "--port", str(args.port_legacy),
            ]
        else:
            legacy_cmd = [
                str(legacy_python), str(PROJECT / "tools" / "legacy_probe_server.py"),
                "--legacy-root", str(legacy_root),
                "--model", str(model),
                # The legacy server derives its v9 root as <lobe-dir>/../brain_state_v9.
                "--lobe-dir", str(legacy_state.parent / "brain_state"),
                "--port", str(args.port_legacy),
            ]
        ported_cmd = [
            str(args.python), "-m", "neuroqwen.launcher", "--headless",
            "--model", str(model),
            "--data-dir", str(ported_state.parent),
            "--host", "127.0.0.1", "--port", str(args.port_ported),
        ]
        child_env = dict(os.environ)
        if args.freeze_clock:
            child_env["NEURO_FREEZE_CLOCK"] = str(float(args.freeze_clock))
            shim = str(PROJECT / "tools" / "clockshim")
            existing = child_env.get("PYTHONPATH", "")
            child_env["PYTHONPATH"] = f"{shim}{os.pathsep}{existing}" if existing else shim
            print(f"clock frozen at {args.freeze_clock} on both sides (bit-reproducible mode)")

        label = "THIS build on both sides (control)" if args.control else "legacy vs ported"
        print(f"starting both servers, {label}; same weights loaded concurrently ...", flush=True)
        procs.append(("legacy", subprocess.Popen(
            legacy_cmd, cwd=str(PROJECT if args.control else legacy_root),
            env=child_env, stdout=legacy_log, stderr=subprocess.STDOUT)))
        procs.append(("ported", subprocess.Popen(
            ported_cmd, cwd=str(PROJECT), env=child_env,
            stdout=ported_log, stderr=subprocess.STDOUT)))

        t0 = time.monotonic()
        health = {}
        for name, proc in procs:
            port = args.port_legacy if name == "legacy" else args.port_ported
            health[name] = wait_ready(name, port, proc, args.boot_timeout)
            print(f"  {name:<7} ready on :{port}  lobes={len(health[name].get('lobes', []))}")
        print(f"  both up in {time.monotonic() - t0:.1f}s\n")

        noise: Dict[str, Any] = {}
        if args.self_check:
            print("measuring each side's own numeric noise floor (2 passes per query) ...", flush=True)
            probes = [
                {"query": q, "query_lobes": [lobe], "max_fetch": args.max_fetch}
                for lobe in args.lobe for q in queries
            ]
            for side, port in (("legacy", args.port_legacy), ("ported", args.port_ported)):
                noise[side] = measure_noise_floor(port, probes, args.max_fetch)
                info = noise[side]
                print(
                    f"  {side:<7} max self-delta {info['max_self_delta']:.2e}"
                    f"  unstable hit sets {info['unstable_hit_sets']}/{len(probes)}"
                    + (f"  (worst: {info['worst_query']})" if info["max_self_delta"] else "")
                )
            print()

        results: List[Dict[str, Any]] = []
        mismatches = 0
        print(f"{'lobe':<18} {'query':<28} {'legacy':<17} {'ported':<17} verdict")
        print("-" * 92)
        for lobe in args.lobe:
            for query in queries:
                payload = {"query": query, "query_lobes": [lobe], "max_fetch": args.max_fetch}
                legacy_out = _post(f"http://127.0.0.1:{args.port_legacy}/api/v9/recall_probe", payload)
                ported_out = _post(f"http://127.0.0.1:{args.port_ported}/api/v9/recall_probe", payload)
                same, diffs = compare_one(legacy_out, ported_out, args.tolerance)
                if not same:
                    mismatches += 1
                print(
                    f"{lobe:<18} {query[:26]:<28} "
                    f"{summarize(legacy_out.get('result') or {}):<17} "
                    f"{summarize(ported_out.get('result') or {}):<17} "
                    f"{'MATCH' if same else 'DIFF'}"
                )
                for diff in diffs:
                    print(f"    diff: {diff}")
                results.append({
                    "lobe": lobe, "query": query, "match": same, "diffs": diffs,
                    "legacy": legacy_out, "ported": ported_out,
                })

        total = len(results)
        print("-" * 92)
        print(f"\n{total - mismatches}/{total} probes identical; {mismatches} mismatch(es)")
        if results:
            def mean_ms(side: str) -> float:
                vals = [(r[side].get("result") or {}).get("intercept_ms") or 0.0 for r in results]
                return sum(vals) / max(1, len(vals))

            print(f"mean gaze latency  legacy {mean_ms('legacy'):.1f} ms   ported {mean_ms('ported'):.1f} ms")
            triggered = sum(1 for r in results if (r["ported"].get("result") or {}).get("triggered"))
            print(f"triggered on {triggered}/{total} probes (the rest are bypass/equilibrium cases)")

            # The decision surface — what actually drives recall — reported apart
            # from the float metrics, which carry arithmetic noise.
            decisions = sum(
                1 for r in results
                if [tuple(k) for k in ((r["legacy"].get("result") or {}).get("matched_keys") or [])]
                == [tuple(k) for k in ((r["ported"].get("result") or {}).get("matched_keys") or [])]
                and bool((r["legacy"].get("result") or {}).get("triggered"))
                == bool((r["ported"].get("result") or {}).get("triggered"))
                and ((r["legacy"].get("result") or {}).get("reason") or None)
                == ((r["ported"].get("result") or {}).get("reason") or None)
            )
            print(f"identical retrieval decisions (hits, order, triggered, reason): {decisions}/{total}")
            cross = max(
                (max_float_delta(r["legacy"].get("result") or {}, r["ported"].get("result") or {})
                 for r in results),
                default=0.0,
            )
            print(f"max cross-build float delta: {cross:.2e}")
            if noise:
                floor = max(v["max_self_delta"] for v in noise.values())
                print(f"max within-build float delta (noise floor): {floor:.2e}")
                verdict = (
                    "cross-build delta is at or below each build's own noise floor"
                    if cross <= floor
                    else "cross-build delta EXCEEDS the noise floor - investigate"
                )
                print(f"=> {verdict}")

        report = {
            "control": args.control,
            "freeze_clock": args.freeze_clock,
            "model": str(model),
            "lobes": args.lobe,
            "tolerance": args.tolerance,
            "health": health,
            "noise_floor": noise,
            "total": total,
            "mismatches": mismatches,
            "results": results,
        }
        report_path = Path(args.report) if args.report else workdir / "report.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"full report: {report_path}")
        return 1 if mismatches else 0

    finally:
        for name, proc in procs:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
        for name, proc in procs:
            try:
                proc.wait(timeout=12)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        legacy_log.close()
        ported_log.close()
        if not args.keep:
            shutil.rmtree(workdir / "legacy", ignore_errors=True)
            shutil.rmtree(workdir / "ported", ignore_errors=True)
            print(f"(snapshots removed; logs kept in {workdir})")


if __name__ == "__main__":
    raise SystemExit(main())
