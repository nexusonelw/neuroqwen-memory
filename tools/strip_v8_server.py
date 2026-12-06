#!/usr/bin/env python3
"""
Fold the dual-engine ``server.py`` down to a single-engine (v9) server.

The legacy server picks between the v8 ``BioBrainEngine`` business layer and the
v9 ``SubconsciousEngramEngine`` at 15 branch points. Deleting those by eye is
error-prone — one missed ``else:`` leaves a call to a method that no longer
exists, and it only shows up as a 500 inside a streaming response. So the fold is
done on the AST, by exact line span, with every surviving line keeping its
original text (the 2800-line embedded ``STUDIO_HTML`` string is never reparsed).

Three branch shapes occur, all handled mechanically:

  ``if _is_v9(): ... else: ...``   keep the body, drop the ``else`` arm
  ``if _is_v9(): ...; return``     keep the body; every *following sibling*
                                   statement in that function is v8-only and goes
  ``x = v9_engine if _is_v9() else brain``   collapses to ``x = v9_engine``

Then the engine-selection scaffolding itself is removed: ``engine_state``,
``_is_v9``, the ``SelectEngineRequest`` model and the ``/api/engine/select`` route.

Run with ``--report`` to see the plan without writing.
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

PROJECT = Path(__file__).resolve().parent.parent
TARGET = PROJECT / "neuroqwen" / "server.py"


def _is_v9_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_is_v9"
    )


def _parent_map(tree: ast.AST) -> Dict[ast.stmt, Tuple[ast.AST, str]]:
    parents: Dict[ast.stmt, Tuple[ast.AST, str]] = {}
    for node in ast.walk(tree):
        for field, value in ast.iter_fields(node):
            if isinstance(value, list):
                for item in value:
                    if isinstance(item, ast.stmt):
                        parents[item] = (node, field)
    return parents


def fold(source: str, *, report: bool = False) -> str:
    tree = ast.parse(source)
    parents = _parent_map(tree)
    lines = source.splitlines(keepends=True)

    drop: Set[int] = set()
    dedent: Set[int] = set()
    plan: List[str] = []

    for node in ast.walk(tree):
        if not (isinstance(node, ast.If) and _is_v9_call(node.test)):
            continue
        body_start, body_end = node.body[0].lineno, node.body[-1].end_lineno or node.body[-1].lineno
        drop.add(node.lineno)
        dedent.update(range(body_start, body_end + 1))

        if node.orelse:
            else_start = node.orelse[0].lineno
            # The `else:` keyword sits on the last line before the first else-body
            # statement that is not part of the if-body.
            else_kw = next(
                i for i in range(body_end + 1, else_start + 1)
                if lines[i - 1].strip().startswith("else")
            )
            else_end = node.orelse[-1].end_lineno or node.orelse[-1].lineno
            drop.update(range(else_kw, else_end + 1))
            plan.append(f"IF/ELSE  @{node.lineno}: keep {body_start}-{body_end}, drop else {else_kw}-{else_end}")
            continue

        # No `else`: the v9 arm returns, and the v8 path is the remaining siblings.
        if not isinstance(node.body[-1], ast.Return):
            raise SystemExit(
                f"server.py:{node.lineno}: `if _is_v9()` without else must end in `return`; "
                "the legacy tree changed shape and this fold needs revisiting"
            )
        parent, field = parents[node]
        siblings = getattr(parent, field)
        after = siblings[siblings.index(node) + 1:]
        if after:
            tail_start = after[0].lineno
            tail_end = after[-1].end_lineno or after[-1].lineno
            drop.update(range(tail_start, tail_end + 1))
            plan.append(
                f"IF-only  @{node.lineno}: keep {body_start}-{body_end}, "
                f"drop v8 tail {tail_start}-{tail_end} ({len(after)} stmt)"
            )
        else:
            plan.append(f"IF-only  @{node.lineno}: keep {body_start}-{body_end}, no tail")

    if report:
        for line in plan:
            print(line)
        print(f"\n{len(plan)} branch sites; {len(drop)} lines dropped, {len(dedent)} dedented")
        return source

    out: List[str] = []
    for num, text in enumerate(lines, start=1):
        if num in drop:
            continue
        if num in dedent and text.startswith("    "):
            text = text[4:]
        out.append(text)
    return "".join(out)


#: Textual replacements applied after the AST fold. Each is asserted present, so a
#: drift in the legacy tree fails loudly instead of silently skipping a removal.
REPLACEMENTS: List[Tuple[str, str]] = [
    # --- ternary engine picks ------------------------------------------------ #
    ("target = v9_engine if _is_v9() else brain", "target = v9_engine"),
    # --- engine-selection scaffolding ---------------------------------------- #
    (
        """    engine_state: Dict[str, str] = {
        "mode": default_engine if default_engine in ("v8", "v9") else "v8"
    }

    def _is_v9(override: Optional[str] = None) -> bool:
        m = override if override in ("v8", "v9") else engine_state["mode"]
        return m == "v9"

""",
        "",
    ),
    (
        """    @app.post("/api/engine/select")
    async def api_select_engine(req: SelectEngineRequest) -> Dict[str, Any]:
        async with gpu_lock:
            engine_state["mode"] = req.mode
            if req.mode == "v9":
                v9_engine._mount_pool_to_brain_layers()
            else:
                brain.ensure_query_lobes_mounted()
            return {
                "ok": True,
                "mode": engine_state["mode"],
                "active_metal_gb": round(mx.get_active_memory() / (1024**3), 3),
            }

""",
        "",
    ),
    (
        """        if not is_default_qwen9b and engine_state["mode"] == "v8":
            engine_state["mode"] = "v9"
""",
        "",
    ),
    ('"owned_by": f"neuro_qwen_mlx_{engine_state[\'mode\']}",', '"owned_by": "neuroqwen_mlx_v9",'),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()

    source = TARGET.read_text(encoding="utf-8")
    folded = fold(source, report=args.report)
    if args.report:
        return 0

    for old, new in REPLACEMENTS:
        if old not in folded:
            print(f"replacement target missing:\n{old[:160]}", file=sys.stderr)
            return 1
        folded = folded.replace(old, new)

    ast.parse(folded)  # fail here rather than at import time
    TARGET.write_text(folded, encoding="utf-8")
    before, after = len(source.splitlines()), len(folded.splitlines())
    print(f"server.py: {before} -> {after} lines (-{before - after})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
