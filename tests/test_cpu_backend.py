"""
The CPU-backend branches, exercised for real.

These matter because the macOS development machine always runs Metal, so every
CPU branch in :mod:`platform_compat` is dead code locally — and dead code that
only executes on the Linux/Windows targets is exactly where a cross-platform port
breaks. Forcing ``NEURO_DEVICE=cpu`` runs them on Apple Silicon.

Each test runs in a subprocess, because the device is chosen when
`platform_compat` is imported and cannot be switched afterwards (the dequantise
thresholds are module constants that `layers` reads at its call site).

Run: .venv/bin/python -m unittest tests.test_cpu_backend -v
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]


def run_with_device(device: str, snippet: str) -> dict:
    env = dict(os.environ)
    env["NEURO_DEVICE"] = device
    env.pop("MLX_DISABLE_COMPILE", None)
    proc = subprocess.run(
        [sys.executable, "-c", snippet],
        cwd=str(PROJECT), env=env, capture_output=True, text=True, timeout=300,
    )
    if proc.returncode != 0:
        raise AssertionError(f"subprocess failed:\n{proc.stdout}\n{proc.stderr}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


PROBE = """
import json
import mlx.core as mx
from neuroqwen import platform_compat as pc
print(json.dumps({
    "device": str(mx.default_device()),
    "is_metal": pc.is_metal(),
    "backend": pc.backend_name(),
    "slot_limit": pc.DEQUANT_SDPA_SLOT_LIMIT,
    "gaze_limit": pc.DEQUANT_SDPA_GAZE_LIMIT,
    "configured": pc.configure_backend(),
    "stats": pc.memory_stats_gb(),
}))
"""


class CpuBackendTests(unittest.TestCase):
    def test_cpu_device_is_selected_at_import(self) -> None:
        out = run_with_device("cpu", PROBE)
        self.assertIn("cpu", out["device"])
        self.assertFalse(out["is_metal"])
        self.assertEqual("cpu", out["backend"])

    def test_dequant_thresholds_drop_on_cpu(self) -> None:
        # 49152 slots of dequantised bf16 K/V is fine in unified memory and an OOM
        # on a 16 GB CPU box, so the fused-SDPA fast path must shrink.
        out = run_with_device("cpu", PROBE)
        self.assertEqual(8192, out["slot_limit"])
        self.assertEqual(16384, out["gaze_limit"])

    def test_metal_thresholds_are_the_legacy_values(self) -> None:
        out = run_with_device("gpu", PROBE)
        self.assertEqual(49152, out["slot_limit"])
        self.assertEqual(131072, out["gaze_limit"])

    def test_cpu_tuning_is_applied(self) -> None:
        out = run_with_device("cpu", PROBE)
        configured = out["configured"]
        self.assertEqual("1", configured["MLX_DISABLE_COMPILE"])
        self.assertGreaterEqual(configured["threads"], 1)
        self.assertNotIn("warning", configured)

    def test_cpu_memory_telemetry_is_not_zero(self) -> None:
        # The whole point of the shim: mx.get_active_memory() returns 0 on CPU, so
        # the UI and API would report a flat 0.0G for everything.
        out = run_with_device("cpu", PROBE)
        self.assertEqual("cpu", out["stats"]["backend"])
        self.assertGreater(out["stats"]["active_metal_gb"], 0.0)
        self.assertGreaterEqual(out["stats"]["peak_metal_gb"], out["stats"]["active_metal_gb"])

    def test_operators_layers_depends_on_run_on_cpu(self) -> None:
        # `layers.py` needs exactly these four. If any were Metal-only, the CPU
        # targets would be a non-starter regardless of the rest of the port.
        out = run_with_device("cpu", """
import json
import mlx.core as mx
from neuroqwen import platform_compat as pc
w, s, b = mx.quantize(mx.random.normal((512, 256)), group_size=64, bits=4)
w2, s2, b2 = mx.quantize(mx.random.normal((256, 512)), group_size=64, bits=4)
x = mx.random.normal((8, 256))
qt = mx.quantized_matmul(x, w, s, b, transpose=True, group_size=64, bits=4)
qf = mx.quantized_matmul(x, w2, s2, b2, transpose=False, group_size=64, bits=4)
q = mx.random.normal((1, 4, 8, 64)).astype(mx.float16)
k = mx.random.normal((1, 4, 32, 64)).astype(mx.float16)
v = mx.random.normal((1, 4, 32, 64)).astype(mx.float16)
sdpa = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125, mask=None)
deq = mx.dequantize(w, s, b, group_size=64, bits=4)
mx.eval(qt, qf, sdpa, deq)
print(json.dumps({
    "is_metal": pc.is_metal(),
    "qmm_transpose_true": list(qt.shape),
    "qmm_transpose_false": list(qf.shape),
    "sdpa": list(sdpa.shape),
    "dequantize": list(deq.shape),
}))
""")
        self.assertFalse(out["is_metal"], "must have actually been on CPU")
        self.assertEqual([8, 512], out["qmm_transpose_true"])
        self.assertEqual([8, 512], out["qmm_transpose_false"])
        self.assertEqual([1, 4, 8, 64], out["sdpa"])
        self.assertEqual([512, 256], out["dequantize"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
