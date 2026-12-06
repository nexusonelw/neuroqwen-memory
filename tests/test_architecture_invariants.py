"""
Automated architecture, packaging, and cross-platform invariant tests.

Backed by `tools/lint_invariants.py` so every enforceable invariant previously
documented in prose fails fast inside `unittest discover` as well as standalone CI.

Run: .venv/bin/python -m unittest tests/test_architecture_invariants.py -v
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import lint_invariants  # noqa: E402
from neuroqwen import payloads  # noqa: E402


class ArchitectureInvariantsTests(unittest.TestCase):
    def test_platform_compat_shims(self) -> None:
        self.assertEqual([], lint_invariants.check_platform_compat_shims())

    def test_runtime_paths_and_frozen_boot(self) -> None:
        self.assertEqual([], lint_invariants.check_runtime_paths_and_frozen_boot())

    def test_fastapi_metal_thread_safety(self) -> None:
        self.assertEqual([], lint_invariants.check_fastapi_metal_thread_safety())

    def test_mlx_kernel_and_quant_safety(self) -> None:
        self.assertEqual([], lint_invariants.check_mlx_kernel_and_quant_safety())

    def test_dependency_and_spec_hygiene(self) -> None:
        self.assertEqual([], lint_invariants.check_dependency_and_spec_hygiene())

    def test_no_duplicate_docs(self) -> None:
        self.assertEqual([], lint_invariants.check_no_duplicate_docs())

    def test_package_init_defers_mlx_and_platform_compat_import(self) -> None:
        import subprocess

        code = (
            "import sys, neuroqwen; "
            "assert 'mlx' not in sys.modules; "
            "assert 'neuroqwen.platform_compat' not in sys.modules; "
            "assert hasattr(neuroqwen, 'BioBrainEngine')"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)


class AtomicWriteJsonContractTests(unittest.TestCase):
    """Locks in atomic JSON export safety (recurring failure modes turned into code + tests)."""

    def test_atomic_write_json_creates_parents_fsyncs_and_overwrites(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "nested" / "sub" / "out.json"
            with mock.patch("neuroqwen.payloads.os.fsync") as m_fsync:
                res = payloads.atomic_write_json(target, {"v": 1})
                self.assertEqual(res, target.resolve())
                self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"v": 1})
                self.assertGreaterEqual(m_fsync.call_count, 1)
                # Overwrite existing file cleanly with zero leftover .tmp files
                payloads.atomic_write_json(target, {"v": 2})
                self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"v": 2})
                self.assertEqual([p.name for p in target.parent.iterdir()], ["out.json"])

    def test_atomic_write_json_rejects_blank_and_directory_targets(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                payloads.atomic_write_json("   ", {"a": 1})
            with self.assertRaises(IsADirectoryError):
                payloads.atomic_write_json(td, {"a": 1})

    def test_atomic_write_json_preserves_prior_file_and_cleans_tmp_on_replace_failure(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "snap.json"
            target.write_text('{"keep": true}', encoding="utf-8")
            with mock.patch("neuroqwen.payloads.atomic_replace", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    payloads.atomic_write_json(target, {"keep": False})
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"keep": True})
            self.assertEqual([p.name for p in Path(td).iterdir()], ["snap.json"])


class PlatformFloorsAndParityCliTests(unittest.TestCase):
    """Locks in typed platform support floors and tools/compare_recall.py CLI flags."""

    def test_platform_support_floors_typed_contract(self) -> None:
        from neuroqwen import platform_compat as pc

        floors = pc.PLATFORM_SUPPORT_FLOORS
        self.assertEqual(set(floors.keys()), {"darwin", "linux", "windows"})
        self.assertEqual(floors["darwin"].architectures, ("arm64",))
        self.assertEqual(floors["darwin"].min_os_version, (14, 0))
        self.assertEqual(floors["darwin"].backend, "metal")
        self.assertEqual(floors["linux"].architectures, ("x86_64", "aarch64"))
        self.assertEqual(floors["linux"].min_glibc_version, (2, 35))
        self.assertEqual(floors["linux"].backend, "cpu")
        self.assertEqual(floors["windows"].architectures, ("x86_64", "arm64"))
        self.assertEqual(floors["windows"].min_os_version, (10, 0))
        self.assertEqual(floors["windows"].backend, "cpu")
        self.assertTrue(all(f.native_build_only for f in floors.values()))

    def test_compare_recall_cli_exposes_parity_flags(self) -> None:
        import subprocess

        proc = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "compare_recall.py"), "--help"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for flag in ("--python", "--model", "--lobe", "--freeze-clock", "--tolerance"):
            self.assertIn(flag, proc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
