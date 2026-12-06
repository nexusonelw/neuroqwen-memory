#!/usr/bin/env python3
"""
Run the **legacy** dual-engine server in v9 mode with a recall-probe route added.

Executed with the legacy virtualenv's interpreter and the legacy tree on
``sys.path``. The legacy source is never modified: this builds its real
``create_app`` (``default_engine="v9"``), reaches the ``SubconsciousEngramEngine``
that ``create_app`` keeps as a closure variable, and registers one extra route on
the resulting app.

So the old side of the comparison is the genuine old server — same substrate, same
engine, same index files — plus a read-only endpoint that returns what the neural
gaze matched, with no generation involved.

    <legacy>/.venv/bin/python tools/legacy_probe_server.py \\
        --legacy-root /path/to/new_modal --model /path/to/model \\
        --lobe-dir /tmp/snap/brain_state --port 8765
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


def jsonable(value: Any) -> Any:
    """
    Make the engine's raw gaze result JSON-safe without reshaping it.

    `intercept_thought_indices` returns tuples as match keys, dicts of per-hit
    metrics under "scores", and numpy scalars throughout. Normalising instead of
    cherry-picking fields means the comparison covers everything the engine
    reports — including fields added later — rather than only the three the probe
    happened to know about.
    """
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    item = getattr(value, "item", None)  # numpy / mlx scalars
    if callable(item):
        try:
            return jsonable(item())
        except Exception:
            pass
    return str(value)


class ProbeRequest(BaseModel):
    """Must be module level: see the note in `main()` about annotation resolution."""

    query: str = Field(..., min_length=1)
    history: Optional[List[Dict[str, str]]] = None
    query_lobes: Optional[List[str]] = None
    max_fetch: int = 10


def find_closure_value(app: Any, name: str) -> Any:
    """
    Pull a closure variable out of any route handler registered by ``create_app``.

    ``create_app`` builds the engine as a local and closes over it in every
    endpoint, so it is reachable without touching the legacy source. Faster and
    far less fragile than re-implementing the legacy wiring here, where any
    difference would quietly invalidate the comparison.
    """
    for route in app.routes:
        fn = getattr(route, "endpoint", None)
        closure = getattr(fn, "__closure__", None)
        if not fn or not closure:
            continue
        freevars = fn.__code__.co_freevars
        if name in freevars:
            return closure[freevars.index(name)].cell_contents
    raise RuntimeError(f"could not find closure variable {name!r} on any route")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-root", required=True, help="directory containing neuro_qwen/")
    parser.add_argument("--model", required=True)
    parser.add_argument("--lobe-dir", required=True, help="v8 lobe dir; its sibling brain_state_v9/ is the v9 root")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    legacy_root = Path(args.legacy_root).expanduser().resolve()
    if not (legacy_root / "neuro_qwen" / "engram_v9.py").is_file():
        raise SystemExit(f"not a legacy tree (no neuro_qwen/engram_v9.py): {legacy_root}")
    sys.path.insert(0, str(legacy_root))

    import uvicorn
    from fastapi import HTTPException

    from neuro_qwen.model_registry import DEFAULT_QWEN9B_PATH
    from neuro_qwen.server import create_app
    from neuro_qwen.surgery import BioBrainEngine

    model_path = str(Path(args.model).expanduser().resolve())
    print(f"⏳ [legacy] loading {model_path}", flush=True)
    brain = BioBrainEngine(
        model_path=model_path,
        lobe_dir=args.lobe_dir,
        # Matches what legacy `main()` does for a non-default model: the v8 lobe
        # system stays dormant, exactly as in a real v9-mode launch.
        auto_load_lobe=(model_path == DEFAULT_QWEN9B_PATH),
    )
    app = create_app(brain, default_engine="v9")
    engine = find_closure_value(app, "v9_engine")
    gpu_lock = find_closure_value(app, "gpu_lock")
    print(f"✅ [legacy] engine ready ({brain.load_seconds:.1f}s), lobes={len(engine.lobes)}", flush=True)

    @app.post("/api/v9/recall_probe")
    async def recall_probe(req: ProbeRequest) -> Dict[str, Any]:
        # Deliberately no `release_inactive_lobe_indices()` here. That helper keeps
        # only the *selected* lobes resident, so probing a lobe that is not the
        # current selection would evict its index after every single call and
        # reload hundreds of MB from disk on the next one. Keeping it warm makes
        # repeated probes fast and, because both sides do the same, keeps the
        # comparison fair.
        async with gpu_lock:
            try:
                out = engine.intercept_thought_indices(
                    req.query,
                    history=req.history,
                    query_lobes=req.query_lobes,
                    max_fetch=req.max_fetch,
                )
            except Exception as exc:
                raise HTTPException(500, f"{type(exc).__name__}: {exc}") from exc
        return {"ok": True, "side": "legacy", "query": req.query, "result": jsonable(out)}

    @app.get("/api/probe_health")
    async def probe_health() -> Dict[str, Any]:
        return {"ok": True, "side": "legacy", "lobes": sorted(engine.lobes.keys())}

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
