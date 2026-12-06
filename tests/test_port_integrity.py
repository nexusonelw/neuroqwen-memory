"""
Structural invariants of the port. Fast, no model load, no MLX device work.

These catch the class of mistake that slimming a 2900-line substrate invites: a
name that only one lazily-executed branch imports, so it compiles, imports, and
serves traffic right up until the one request that needs it. `format_relative_age`
was exactly that — referenced only by a function-local import inside
`engram_v9.get_status`, so it survived every static check and failed on the first
`/api/status` call.

Run: .venv/bin/python -m unittest discover -s tests -v
"""

from __future__ import annotations

import ast
import io
import re
import tokenize
import unittest
from pathlib import Path
from typing import Dict, List

PKG = Path(__file__).resolve().parents[1] / "neuroqwen"


def module_source(name: str) -> str:
    return (PKG / f"{name}.py").read_text(encoding="utf-8")


def code_lines(path: Path) -> Dict[int, str]:
    """
    Executable lines only, keyed by line number, with comments and string literals
    blanked out.

    The "no residue" rules below are about what the program *does*. A docstring
    that explains which v8 route was removed, or which hardcoded volume path the
    scanner used to have, is documentation worth keeping — scanning raw text would
    make those notes un-writable.
    """
    source = path.read_text(encoding="utf-8")
    kept: Dict[int, List[str]] = {}
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except (tokenize.TokenError, IndentationError):  # pragma: no cover
        return {i: ln for i, ln in enumerate(source.splitlines(), 1)}
    for tok in tokens:
        if tok.type in (tokenize.COMMENT, tokenize.STRING, tokenize.NL, tokenize.NEWLINE):
            continue
        if tok.type == getattr(tokenize, "FSTRING_START", -1):
            continue
        kept.setdefault(tok.start[0], []).append(tok.string)
    return {num: " ".join(parts) for num, parts in kept.items()}


class SurgeryExportsTests(unittest.TestCase):
    """Everything any module imports from `.surgery` must still exist there."""

    def test_every_surgery_import_resolves(self) -> None:
        wanted: set[str] = set()
        for path in PKG.glob("*.py"):
            if path.name == "surgery.py":
                continue
            for match in re.finditer(r"from \.surgery import ([^\n(]+)", path.read_text(encoding="utf-8")):
                wanted.update(n.strip() for n in match.group(1).split(",") if n.strip())
        self.assertTrue(wanted, "expected at least BioBrainEngine to be imported somewhere")

        tree = ast.parse(module_source("surgery"))
        defined = {
            node.name
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        }
        for node in tree.body:
            if isinstance(node, ast.Assign):
                defined.update(t.id for t in node.targets if isinstance(t, ast.Name))
        missing = sorted(wanted - defined)
        self.assertEqual([], missing, f"surgery.py no longer exports: {missing}")

    def test_substrate_keeps_every_capability_v9_reaches_for(self) -> None:
        engram = module_source("engram_v9")
        wanted = set(re.findall(r"self\.brain\.([A-Za-z_][A-Za-z0-9_]*)", engram))
        wanted |= set(re.findall(r'getattr\(\s*self\.brain\s*,\s*"([A-Za-z_][A-Za-z0-9_]*)"', engram))

        tree = ast.parse(module_source("surgery"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "BioBrainEngine")
        provided = {n.name for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        for item in cls.body:
            targets = item.targets if isinstance(item, ast.Assign) else (
                [item.target] if isinstance(item, ast.AnnAssign) else []
            )
            provided.update(t.id for t in targets if isinstance(t, ast.Name))
        # Instance attributes assigned anywhere in the class body.
        for node in ast.walk(cls):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "self"
                and isinstance(node.ctx, ast.Store)
            ):
                provided.add(node.attr)
        missing = sorted(wanted - provided)
        self.assertEqual([], missing, f"v9 reaches brain.{{{','.join(missing)}}} but the substrate lost them")


class NoLegacyResidueTests(unittest.TestCase):
    def test_v8_engine_is_gone(self) -> None:
        offenders = []
        for num, line in code_lines(PKG / "server.py").items():
            for token in ("_is_v9", "engine_state", "MultiLobeMixin"):
                if token in line:
                    offenders.append(f"server.py:{num} ({token})")
        self.assertEqual([], offenders, f"v8 residue in server.py: {offenders}")
        self.assertNotIn("/api/engine/select", module_source("server").replace(
            "the `/api/engine/select` route", ""), "the engine-select route is still registered")
        self.assertFalse((PKG / "lobe_manager.py").exists(), "lobe_manager.py should be deleted")

    def test_no_hardcoded_machine_paths(self) -> None:
        # The legacy scanner hardcoded one machine's external volume. Nothing may
        # reintroduce an absolute path outside the user's own directories.
        offenders = []
        for path in sorted(PKG.glob("*.py")):
            for num, line in code_lines(path).items():
                if "/Volumes/" in line or "lmstudio_modal_cache" in line:
                    offenders.append(f"{path.name}:{num}")
        self.assertEqual([], offenders, f"hardcoded machine paths: {offenders}")

    def test_memory_telemetry_goes_through_compat(self) -> None:
        # A direct mx.get_active_memory() call reports 0.0 on the CPU backend.
        pattern = re.compile(r"\bmx \. (get_active_memory|get_cache_memory|get_peak_memory|reset_peak_memory)\b")
        offenders = []
        for path in sorted(PKG.glob("*.py")):
            if path.name == "platform_compat.py":
                continue
            for num, line in code_lines(path).items():
                if pattern.search(line):
                    offenders.append(f"{path.name}:{num}")
        self.assertEqual([], offenders, f"raw MLX memory calls: {offenders}")

    def test_atomic_writes_go_through_compat(self) -> None:
        # Bare os.replace() raises PermissionError on Windows when the target still
        # has an open mmap or SQLite handle.
        offenders = []
        for path in sorted(PKG.glob("*.py")):
            if path.name == "platform_compat.py":
                continue
            for num, line in code_lines(path).items():
                if "os . replace" in line:
                    offenders.append(f"{path.name}:{num}")
        self.assertEqual([], offenders, f"bare os.replace calls: {offenders}")


class RuntimePathsTests(unittest.TestCase):
    def test_roots_are_distinct_and_absolute(self) -> None:
        from neuroqwen import runtime_paths

        info = runtime_paths.describe()
        for key in ("bundle_dir", "data_dir", "state_dir", "log_path"):
            self.assertTrue(info[key].startswith("/"), f"{key} is not absolute: {info[key]}")
        self.assertTrue(info["state_dir"].startswith(info["data_dir"]))

    def test_data_dir_override_wins(self) -> None:
        import tempfile

        from neuroqwen import runtime_paths

        previous = runtime_paths.data_dir()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                runtime_paths.set_data_dir(tmp)
                self.assertEqual(Path(tmp).resolve(), runtime_paths.data_dir())
                self.assertEqual(Path(tmp).resolve() / "brain_state_v9", runtime_paths.state_dir())
        finally:
            runtime_paths.set_data_dir(None)
            self.assertEqual(previous, runtime_paths.data_dir())


class PlatformCompatTests(unittest.TestCase):
    def test_metal_path_is_an_exact_passthrough(self) -> None:
        import mlx.core as mx

        from neuroqwen import platform_compat as pc

        if not pc.is_metal():
            self.skipTest("not on the Metal backend")
        self.assertEqual(mx.get_cache_memory(), pc.cache_memory_bytes())
        self.assertEqual(49152, pc.DEQUANT_SDPA_SLOT_LIMIT)
        self.assertEqual(131072, pc.DEQUANT_SDPA_GAZE_LIMIT)
        # active memory can move between the two reads; just bound the drift
        self.assertLess(abs(mx.get_active_memory() - pc.active_memory_bytes()), 64 << 20)

    def test_set_cache_limit_returns_previous(self) -> None:
        from neuroqwen import platform_compat as pc

        original = pc.set_cache_limit(64 << 20)
        restored = pc.set_cache_limit(original)
        self.assertEqual(64 << 20, restored)

    def test_atomic_replace_round_trip(self) -> None:
        import tempfile

        from neuroqwen.platform_compat import atomic_replace

        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "a", Path(tmp) / "b"
            src.write_text("new", encoding="utf-8")
            dst.write_text("old", encoding="utf-8")
            atomic_replace(src, dst)
            self.assertEqual("new", dst.read_text(encoding="utf-8"))
            self.assertFalse(src.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
