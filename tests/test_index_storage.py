import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from neuroqwen import index_storage


class IndexStorageTests(unittest.TestCase):
    def test_legacy_compaction_and_round_trip(self):
        rng = np.random.default_rng(7)
        # Include an incompressible block, multi-block KV with a partial tail,
        # an owner array and BF16 bit patterns (including NaNs and signed zeros).
        tensors = {
            "fa.3.kw": mx.array(rng.integers(0, 2**32, (1, 2, 16385, 16), dtype=np.uint32)),
            "fa.3.ks": mx.array(rng.integers(0, 2**16, (1, 2, 16385, 4), dtype=np.uint16)).view(mx.bfloat16),
            "slot_engram_ids": mx.zeros((350000,), dtype=mx.int32),
            "k2_rest_mass": mx.array([0.25, -0.0]),
            "total_slots": mx.array([32770]),
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "index.safetensors"
            mx.save_safetensors(str(path), tensors, metadata={"model": "test"})
            before, after = index_storage.compact_index(path)
            self.assertLess(after, before)
            self.assertEqual(index_storage.compact_index(path), (after, after))
            restored = index_storage.load_index(path)
            self.assertEqual(restored.keys(), tensors.keys())
            for key, value in tensors.items():
                result = restored[key]
                self.assertEqual((result.shape, result.dtype), (value.shape, value.dtype))
                np.testing.assert_array_equal(np.asarray(result.view(mx.uint8)), np.asarray(value.view(mx.uint8)))
            self.assertEqual(mx.load(str(path), return_metadata=True)[1]["model"], "test")

    def test_failed_publication_preserves_previous_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "index.safetensors"
            mx.save_safetensors(str(path), {"old": mx.array([1])})
            with patch.object(index_storage.mx, "save_safetensors", side_effect=OSError("write failed")):
                with self.assertRaises(OSError):
                    index_storage.save_index(path, {"new": mx.array([2])})
            self.assertEqual(index_storage.load_index(path)["old"].item(), 1)
            self.assertEqual(list(Path(directory).iterdir()), [path])


if __name__ == "__main__":
    unittest.main()
