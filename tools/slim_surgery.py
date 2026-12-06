#!/usr/bin/env python3
"""
Derive the pure-substrate ``surgery.py`` from the legacy dual-engine version.

``SubconsciousEngramEngine`` (v9) does not subclass ``BioBrainEngine`` — it *borrows*
it through ``self.brain``, reaching into 27 low-level capabilities: the tokenizer,
the grafted layer index lists, the chat prompt templates, the logits processors and
the plasticity-suspension context manager. So ``surgery.py`` cannot simply be
deleted; the v8 *business* layer has to come off while the substrate stays intact.

Guessing which methods are v8-only is how this kind of cut introduces latent
``AttributeError``s months later, so nothing here is guessed. The script:

  1. parses the class and records, per method, every ``self.<attr>`` it touches
     (including inside nested closures and comprehensions);
  2. seeds a worklist with the attributes v9 actually consumes — extracted
     mechanically from ``engram_v9.py`` and the v9 server rather than typed by hand;
  3. takes the transitive closure, and deletes only methods outside it, by exact
     line span so every surviving line keeps its original formatting.

Run with ``--report`` to see the kept/removed split without writing anything.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent

CLASS_NAME = "BioBrainEngine"

#: Attributes the v9 server touches on the substrate, plus the construction chain.
#: (The engram_v9 set is derived from source at runtime, see `discover_v9_roots`.)
SERVER_ROOTS: Set[str] = {
    "__init__",
    "model_path",
    "lobe_dir",
    "load_seconds",
    "release_gpu_resources",
    "tokenizer",
    "salience_monitor",
    "total_synaptic_slots",
    "synaptic_memory_bytes",
    "QWEN35_MEMORY_TOOLS",
}

#: v8 business surface that must go even if something in the dead subgraph still
#: references it. Listed explicitly so the removal is a stated decision, not a
#: side effect of reachability: these are the memory CRUD + chat entry points that
#: v9 reimplements on top of its own cortical field.
FORCE_REMOVE: Set[str] = {
    "implant_memory",
    "delete_memory",
    "prune_memories_by_time",
    "forget_synapse",
    "clear_all_memories",
    "delete_by_natural_command",
    "ingest_external_data",
    "ingest_external_data_stream",
    "consolidate_sleep",
    "chat",
    "stream_chat",
    "save_brain",
    "load_brain",
    "get_brain_status",
    "request_cancel_ingest",
    "_consolidate_all_32_layers",
    "_append_consolidate_blocks",
    "_turbo_consolidate_compact_blocks",
    "_excise_conflicting_blocks",
    "_can_incremental_append",
    "_resolve_target_lobe",
    "_commit_lobe_mutation",
    "_chronological_ids",
    "_block_to_embeddings",
    "_resolve_keep_ratio",
    "_save_single_lobe_dir",
    "_load_single_lobe_dir",
    "_compute_signature_from_text",
    "_whiten_emb_signature",
    "_encode_neural_block",
    "_stream_blocks_and_footer",
    "stream_generate_safe",
}


def discover_v9_roots(engram_src: str) -> Set[str]:
    """
    Every ``self.brain.<attr>`` and ``getattr(self.brain, "<attr>", ...)`` appearing
    in ``engram_v9.py``. Derived from source on every run, so if the v9 engine later
    starts leaning on another substrate method the port picks it up automatically
    instead of silently producing a broken class.

    The server side is *not* scanned — the copy on disk is still the dual-engine
    original at the time this runs, and its v8 branches would drag the whole
    business layer back in. The v9 server's needs are stated in ``SERVER_ROOTS``.
    """
    roots: Set[str] = set()
    roots |= set(re.findall(r"self\.brain\.([A-Za-z_][A-Za-z0-9_]*)", engram_src))
    roots |= set(re.findall(r'getattr\(\s*self\.brain\s*,\s*"([A-Za-z_][A-Za-z0-9_]*)"', engram_src))
    return roots


def self_attrs(node: ast.AST) -> Set[str]:
    """All ``self.<name>`` attribute names reachable anywhere inside `node`."""
    found: Set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name) and sub.value.id == "self":
            found.add(sub.attr)
        # `BioBrainEngine._make_x(self, ...)` / `cls._make_x(...)` style calls
        elif isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name) and sub.value.id in ("cls", CLASS_NAME):
            found.add(sub.attr)
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy", default=str(PROJECT.parent / "neuro_qwen"))
    parser.add_argument("--report", action="store_true", help="print the plan, write nothing")
    args = parser.parse_args()

    legacy = Path(args.legacy).expanduser().resolve()
    source = (legacy / "surgery.py").read_text(encoding="utf-8")
    engram_src = (PROJECT / "neuroqwen" / "engram_v9.py").read_text(encoding="utf-8")

    tree = ast.parse(source)
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == CLASS_NAME
    )

    # --- 1. per-method dependency map -------------------------------------- #
    methods: Dict[str, ast.FunctionDef] = {}
    deps: Dict[str, Set[str]] = {}
    for item in cls.body:
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            methods[item.name] = item  # type: ignore[assignment]
            deps[item.name] = self_attrs(item)

    # --- 2. seed roots ----------------------------------------------------- #
    roots = (discover_v9_roots(engram_src) | SERVER_ROOTS) - FORCE_REMOVE

    # --- 3. transitive closure -------------------------------------------- #
    # Only method names enter `keep`; plain data attributes (`self.model`,
    # `self.gdn_layer_indices`, ...) are assigned in `__init__` and need no entry.
    keep: Set[str] = set()
    work: List[str] = sorted(roots)
    while work:
        name = work.pop()
        if name in keep or name in FORCE_REMOVE or name not in methods:
            continue
        keep.add(name)
        work.extend(sorted(deps[name] - keep))

    remove = sorted(set(methods) - keep)
    kept = sorted(keep & set(methods))

    # --- 3b. prove the cut is clean --------------------------------------- #
    # Two ways a reachability cut can still break at runtime, both checked here
    # rather than discovered later as an AttributeError in a streaming response.
    problems: List[str] = []
    for name in kept:
        dangling = deps[name] & set(remove)
        if dangling:
            problems.append(f"{name}() calls removed method(s) {sorted(dangling)}")

    stores: Dict[str, Set[str]] = {}
    for mname, mnode in methods.items():
        for sub in ast.walk(mnode):
            if (
                isinstance(sub, ast.Attribute)
                and isinstance(sub.value, ast.Name)
                and sub.value.id == "self"
                and isinstance(sub.ctx, ast.Store)
            ):
                stores.setdefault(sub.attr, set()).add(mname)
    class_level: Set[str] = set()
    for item in cls.body:
        targets = item.targets if isinstance(item, ast.Assign) else (
            [item.target] if isinstance(item, ast.AnnAssign) else []
        )
        for tgt in targets:
            if isinstance(tgt, ast.Name):
                class_level.add(tgt.id)
            elif isinstance(tgt, ast.Attribute):
                class_level.add(tgt.attr)
    for name in kept:
        for attr in sorted(deps[name]):
            if attr in methods or attr in class_level:
                continue
            owners = stores.get(attr, set())
            if owners and not owners & keep:
                problems.append(
                    f"{name}() reads self.{attr}, only ever assigned in removed {sorted(owners)}"
                )
    if problems:
        print("\nCUT IS NOT CLEAN:", file=sys.stderr)
        for line in problems:
            print(f"  ! {line}", file=sys.stderr)
        return 1

    print(f"class {CLASS_NAME}: {len(methods)} methods -> keep {len(kept)}, remove {len(remove)}")
    print("\nREMOVED (v8 business layer):")
    for name in remove:
        node = methods[name]
        print(f"  - {name:<38} lines {node.lineno}-{node.end_lineno}")
    if args.report:
        print("\nKEPT (substrate v9 depends on):")
        for name in kept:
            print(f"  + {name}")
        return 0

    # --- 4. delete by exact line span ------------------------------------- #
    lines = source.splitlines(keepends=True)
    drop = set()
    for name in remove:
        node = methods[name]
        start = min([node.lineno] + [d.lineno for d in node.decorator_list])
        drop.update(range(start, (node.end_lineno or node.lineno) + 1))
    out = "".join(ln for i, ln in enumerate(lines, start=1) if i not in drop)

    (PROJECT / "neuroqwen" / "surgery.py").write_text(out, encoding="utf-8")
    removed_lines = len(lines) - len(out.splitlines())
    print(
        f"\nwrote neuroqwen/surgery.py: {len(lines)} -> {len(out.splitlines())} lines "
        f"(-{removed_lines}, -{removed_lines * 100.0 / len(lines):.0f}%)"
    )
    print("NOTE: the MultiLobeMixin base, the lobe-system bootstrap and the module")
    print("      header are rewritten by hand afterwards (checked by tests/test_port_integrity.py).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
