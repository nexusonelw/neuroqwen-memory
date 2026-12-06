import unittest

from neuroqwen.salience import (
    AutonomousPlasticityMonitor,
    normalize_ingest_split_mode,
)


def _transcript_with_one_file_block() -> str:
    """A long chat transcript that pastes a single `<file>` code block in the middle."""
    paras = [f"第{i}段对话：讨论神经网络记忆机制的实现细节，编号 {i}。" * 3 for i in range(400)]
    paras.insert(
        200,
        "<file><file_path>/repo/src/Foo.cs</file_path><file_content>"
        "public class Foo {\n    public int Bar() { return 1; }\n}\n"
        "</file_content></file>",
    )
    return "\n\n".join(paras)


class IngestSplitModeTests(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize_ingest_split_mode("full"), "full")
        self.assertEqual(normalize_ingest_split_mode(" FULL "), "full")
        self.assertEqual(normalize_ingest_split_mode("file_path"), "file_path")
        self.assertEqual(normalize_ingest_split_mode(None), "file_path")
        self.assertEqual(normalize_ingest_split_mode("bogus"), "file_path")

    def test_default_keeps_file_path_archive_parsing(self):
        raw = _transcript_with_one_file_block()
        default = AutonomousPlasticityMonitor.chunk_external_document(raw)
        explicit = AutonomousPlasticityMonitor.chunk_external_document(
            raw, split_mode="file_path"
        )
        self.assertEqual(default, explicit)
        joined = "\n".join(default)
        self.assertIn("Foo", joined)
        # Legacy behaviour: only the archived file content survives.
        self.assertNotIn("第0段对话", joined)

    def test_full_mode_imports_whole_document(self):
        raw = _transcript_with_one_file_block()
        chunks = AutonomousPlasticityMonitor.chunk_external_document(raw, split_mode="full")
        joined = "\n".join(chunks)
        self.assertIn("第0段对话", joined)
        self.assertIn("第399段对话", joined)
        self.assertIn("<file_path>/repo/src/Foo.cs</file_path>", joined)
        self.assertGreater(sum(len(c) for c in chunks), len(raw) * 0.95)

    def test_plain_text_identical_in_both_modes(self):
        raw = "\n\n".join(f"普通段落 {i}，没有任何源码归档标签。" * 4 for i in range(50))
        self.assertEqual(
            AutonomousPlasticityMonitor.chunk_external_document(raw, split_mode="full"),
            AutonomousPlasticityMonitor.chunk_external_document(raw, split_mode="file_path"),
        )


if __name__ == "__main__":
    unittest.main()
