"""
Multi-channel model download: the guarantees, not the happy path.

The happy path is easy to eyeball. What needs pinning is everything that could
cost a user their existing setup or their bandwidth:

  * a destination that already holds a model is never written to;
  * only MLX-loadable files are transferred — a repo that also ships GGUF,
    PyTorch or a second full-precision copy must not multiply the download;
  * an architecture `mlx_lm` cannot load is refused *before* the bytes move;
  * a stopped transfer keeps its parts and resumes with HTTP `Range`;
  * nothing is registered until every file's size has been verified.

All of it runs against a local fake hub speaking the real Hugging Face REST
dialect, so the suite is offline, deterministic and finishes in a second. The two
live dialects (`huggingface.co` / `hf-mirror.com` and `modelscope.cn`) were
verified by hand against the real endpoints, including `206 Partial Content`
support for resume.
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, Optional, Tuple
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neuroqwen import model_downloader as md  # noqa: E402
from neuroqwen.model_registry import LocalModelRegistry  # noqa: E402

QWEN3_CONFIG = {
    "model_type": "qwen3",
    "num_hidden_layers": 28,
    "hidden_size": 1024,
    "quantization": {"group_size": 64, "bits": 4},
}

#: One repo shaped like the awkward real ones: MLX weights at the root, plus a
#: GGUF conversion, a PyTorch dump and a full-precision copy in a subdirectory.
MIXED_REPO: Dict[str, bytes] = {
    "config.json": json.dumps(QWEN3_CONFIG).encode(),
    "model.safetensors": bytes(range(256)) * 400,
    "tokenizer_config.json": b'{"model_max_length": 4096}',
    "tokenizer.json": b'{"version": "1.0"}',
    "chat_template.jinja": b"{{ messages }}",
    "README.md": b"# fake",
    ".gitattributes": b"*.safetensors filter=lfs",
    "model-q4.gguf": b"GGUF" + b"\x00" * 50_000,
    "pytorch_model.bin": b"\x80\x02" + b"\x00" * 50_000,
    "original/config.json": json.dumps(QWEN3_CONFIG).encode(),
    "original/model.safetensors": b"\xff" * 200_000,
}

MLX_ONLY_KEYS = (
    "config.json",
    "model.safetensors",
    "tokenizer_config.json",
    "tokenizer.json",
    "chat_template.jinja",
    "README.md",
)


class _FakeHub(BaseHTTPRequestHandler):
    """Hugging Face REST dialect, enough of it to drive the real downloader."""

    protocol_version = "HTTP/1.1"
    files: Dict[str, bytes] = {}
    stall_path: str = ""
    range_requests: list = []
    server_version = "FakeHub/1.0"

    def log_message(self, *_a) -> None:  # keep the test output clean
        return

    def _send(self, code: int, body: bytes, ctype: str, extra: Optional[Dict[str, str]] = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload) -> None:
        self._send(200, json.dumps(payload).encode(), "application/json")

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        parts = [p for p in parsed.path.split("/") if p]

        # GET /api/models?search=...
        if parts[:2] == ["api", "models"] and len(parts) == 2:
            q = parse_qs(parsed.query).get("search", [""])[0]
            self._json([
                {"id": f"fake-org/{q}-4bit", "downloads": 42, "likes": 7,
                 "tags": ["mlx", "safetensors", "qwen3", "license:apache-2.0"]}
            ])
            return

        # GET /api/models/<org>/<repo>?blobs=true
        if parts[:2] == ["api", "models"] and len(parts) == 4:
            self._json({
                "id": f"{parts[2]}/{parts[3]}",
                "siblings": [
                    {"rfilename": name, "size": len(blob)}
                    for name, blob in type(self).files.items()
                ],
            })
            return

        # GET /<org>/<repo>/resolve/<rev>/<path...>
        if len(parts) >= 5 and parts[2] == "resolve":
            rel = "/".join(parts[4:])
            blob = type(self).files.get(rel)
            if blob is None:
                self._send(404, b"not found", "text/plain")
                return
            start = 0
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                type(self).range_requests.append((rel, rng))
                start = int(rng.split("=", 1)[1].split("-", 1)[0])
            if rel == type(self).stall_path:
                self._stall(blob, start)
                return
            if start:
                chunk = blob[start:]
                self._send(206, chunk, "application/octet-stream", {
                    "Content-Range": f"bytes {start}-{len(blob) - 1}/{len(blob)}",
                })
            else:
                self._send(200, blob, "application/octet-stream")
            return

        self._send(404, b"no route", "text/plain")

    def _stall(self, blob: bytes, start: int) -> None:
        """Dribble bytes out so a cancel can land mid-transfer."""
        self.send_response(206 if start else 200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(blob) - start))
        if start:
            self.send_header("Content-Range", f"bytes {start}-{len(blob) - 1}/{len(blob)}")
        self.end_headers()
        sent = start
        while sent < len(blob):
            try:
                self.wfile.write(blob[sent:sent + 4096])
                self.wfile.flush()
            except OSError:
                return
            sent += 4096
            time.sleep(0.05)


def _serve(files: Dict[str, bytes], stall_path: str = "") -> Tuple[ThreadingHTTPServer, md.DownloadChannel]:
    handler = type("_Hub", (_FakeHub,), {"files": dict(files), "stall_path": stall_path, "range_requests": []})
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    endpoint = f"http://127.0.0.1:{httpd.server_address[1]}"
    return httpd, md.resolve_channel("hf", endpoint)


def _wait(mgr: md.DownloadManager, job_id: str, timeout: float = 60.0) -> Dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        snap = mgr.get(job_id) or {}
        if snap.get("terminal"):
            return snap
        time.sleep(0.05)
    raise AssertionError(f"download job did not finish in {timeout}s: {mgr.get(job_id)}")


class _Fixture(unittest.TestCase):
    """A throwaway registry plus destination root per test."""

    files: Dict[str, bytes] = MIXED_REPO
    stall_path = ""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        base = Path(self._tmp.name)
        self.root = base / "models"
        self.root.mkdir(parents=True)
        self.registry = LocalModelRegistry(state_dir=base / "brain_state_v9")
        self.manager = md.DownloadManager(self.registry)
        self.httpd, self.channel = _serve(self.files, self.stall_path)

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self._tmp.cleanup()


class ProbeTests(_Fixture):
    def test_only_mlx_loadable_root_files_are_selected(self) -> None:
        probe = md.probe_repo("fake-org/fake-mlx-4bit", self.channel)
        picked = sorted(f.path for f in probe.files)
        self.assertEqual(picked, sorted(MLX_ONLY_KEYS))
        # The GGUF, the PyTorch dump, the subdirectory copy and .gitattributes
        # are what turn a 5 GB model into a 20 GB transfer.
        for excluded in ("model-q4.gguf", "pytorch_model.bin", "original/model.safetensors", ".gitattributes"):
            self.assertNotIn(excluded, picked)
        self.assertEqual(probe.total_bytes, sum(len(MIXED_REPO[k]) for k in MLX_ONLY_KEYS))
        self.assertEqual(probe.subfolder, "")

    def test_config_is_read_before_any_weight_moves(self) -> None:
        probe = md.probe_repo("fake-org/fake-mlx-4bit", self.channel)
        self.assertEqual(probe.model_type, "qwen3")
        self.assertEqual(probe.num_layers, 28)
        self.assertEqual(probe.hidden_size, 1024)
        self.assertEqual(probe.bits, 4)
        md.check_supported(probe)  # must not raise

    def test_search_reaches_the_configured_endpoint(self) -> None:
        rows = md.search_models("fake-mlx", self.channel)
        self.assertTrue(rows)
        self.assertEqual(rows[0]["repo_id"], "fake-org/fake-mlx-4bit")
        self.assertTrue(rows[0]["mlx"])
        self.assertEqual(rows[0]["model_type"], "qwen3")


class GgufOnlyRepoTests(_Fixture):
    files = {"model-q4.gguf": b"GGUF" + b"\x00" * 100, "README.md": b"# gguf only"}

    def test_a_gguf_only_repo_is_refused_with_a_reason(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            md.probe_repo("fake-org/gguf-only", self.channel)
        self.assertIn("GGUF", str(ctx.exception))


class UnsupportedArchTests(_Fixture):
    files = {
        "config.json": json.dumps({
            "model_type": "definitely_not_a_real_arch",
            "num_hidden_layers": 4,
            "hidden_size": 64,
        }).encode(),
        "model.safetensors": b"\x00" * 1024,
    }

    def test_an_unloadable_architecture_never_starts_transferring(self) -> None:
        job = self.manager.start(
            repo_id="fake-org/not-loadable", channel=self.channel, dest_root=str(self.root)
        )
        snap = _wait(self.manager, job.job_id)
        self.assertEqual(snap["status"], "error")
        self.assertIn("mlx_lm", snap["error"])
        self.assertFalse(Path(snap["dest_path"]).exists())
        self.assertEqual(snap["done_bytes"], 0)


class SubfolderRepoTests(_Fixture):
    files = {
        "README.md": b"# nothing at root",
        "mlx-4bit/config.json": json.dumps(QWEN3_CONFIG).encode(),
        "mlx-4bit/model.safetensors": b"\x11" * 4096,
        "mlx-8bit/config.json": json.dumps(QWEN3_CONFIG).encode(),
        "mlx-8bit/model.safetensors": b"\x22" * 40960,
    }

    def test_one_quantisation_subdirectory_is_chosen_not_all_of_them(self) -> None:
        probe = md.probe_repo("fake-org/multi-quant", self.channel)
        self.assertEqual(probe.subfolder, "mlx-4bit")
        self.assertEqual(probe.total_bytes, 4096 + len(json.dumps(QWEN3_CONFIG).encode()))
        self.assertTrue(probe.warnings)

    def test_an_explicit_subfolder_wins(self) -> None:
        probe = md.probe_repo("fake-org/multi-quant", self.channel, subfolder="mlx-8bit")
        self.assertEqual(probe.subfolder, "mlx-8bit")
        self.assertEqual(probe.files[0].path.split("/")[0], "mlx-8bit")

    def test_subfolder_weights_install_flat_into_the_model_directory(self) -> None:
        job = self.manager.start(
            repo_id="fake-org/multi-quant", channel=self.channel,
            dest_root=str(self.root), name="FromSubdir-4bit",
        )
        snap = _wait(self.manager, job.job_id)
        self.assertEqual(snap["status"], "done", snap["error"])
        dest = Path(snap["dest_path"])
        # mlx_lm.load() needs config.json at the top of the directory it is given.
        self.assertTrue((dest / "config.json").is_file())
        self.assertTrue((dest / "model.safetensors").is_file())
        self.assertFalse((dest / "mlx-4bit").exists())


class InstallTests(_Fixture):
    def test_a_finished_download_is_verified_installed_and_registered(self) -> None:
        job = self.manager.start(
            repo_id="fake-org/fake-mlx-4bit", channel=self.channel,
            dest_root=str(self.root), activate=True,
        )
        snap = _wait(self.manager, job.job_id)
        self.assertEqual(snap["status"], "done", snap["error"])
        self.assertEqual(snap["percent"], 100.0)
        self.assertEqual(snap["files_done"], snap["files_total"])
        # `activate` is only ever a flag handed back to the caller: loading weights
        # happens on the event loop under the server's gpu_lock, never here.
        self.assertTrue(snap["activate"])

        dest = Path(snap["dest_path"])
        self.assertEqual(
            sorted(p.name for p in dest.iterdir()), sorted(MLX_ONLY_KEYS)
        )
        self.assertEqual((dest / "model.safetensors").read_bytes(), MIXED_REPO["model.safetensors"])
        # No `.part` leftovers and no staging directory masquerading as a model.
        self.assertEqual(list(dest.glob("*.part")), [])
        self.assertFalse((self.root / md.STAGING_DIR_NAME / dest.name).exists())
        self.assertEqual(self.manager.resumable(), [])

        reg = self.registry.models[snap["model_id"]]
        self.assertEqual(reg.source, "downloaded")
        self.assertEqual(reg.model_type, "qwen3")
        self.assertEqual(reg.num_layers, 28)
        self.assertIn(reg.path, self.registry.downloaded_paths)
        saved = json.loads((self.registry.registry_file).read_text(encoding="utf-8"))
        self.assertIn(reg.path, saved["downloaded_paths"])

    def test_an_in_flight_transfer_is_invisible_to_the_model_scan(self) -> None:
        """
        A half-written model must never show up in the model list.

        The registry discovers models by globbing ``<root>/*`` and
        ``<root>/*/*``, and `glob` does not match a leading dot — which is the
        entire reason the staging directory is named ``.neuro_downloads``. This
        pins that coupling: rename the constant without a dot and this fails.
        """
        import glob as globmod

        self.assertTrue(md.STAGING_DIR_NAME.startswith("."))
        stage = self.root / md.STAGING_DIR_NAME / "Partial-4bit"
        stage.mkdir(parents=True)
        (stage / "config.json").write_text(json.dumps(QWEN3_CONFIG), encoding="utf-8")
        (stage / "model.safetensors.part").write_bytes(b"\x00" * 64)

        hits = globmod.glob(str(self.root / "*")) + globmod.glob(str(self.root / "*" / "*"))
        self.assertEqual([h for h in hits if md.STAGING_DIR_NAME in h], [])

        # And the finished model *is* found, in the same root.
        job = self.manager.start(
            repo_id="fake-org/fake-mlx-4bit", channel=self.channel,
            dest_root=str(self.root), name="Visible-4bit",
        )
        snap = _wait(self.manager, job.job_id)
        self.assertEqual(snap["status"], "done", snap["error"])
        after = globmod.glob(str(self.root / "*"))
        self.assertIn(snap["dest_path"], [str(Path(h).resolve()) for h in after])

    def test_forgetting_a_downloaded_model_clears_both_persisted_lists(self) -> None:
        job = self.manager.start(
            repo_id="fake-org/fake-mlx-4bit", channel=self.channel, dest_root=str(self.root)
        )
        snap = _wait(self.manager, job.job_id)
        mid = snap["model_id"]
        path = self.registry.models[mid].path
        self.assertTrue(self.registry.remove_model(mid))
        self.assertNotIn(path, self.registry.downloaded_paths)
        self.assertNotIn(path, self.registry.custom_paths)
        # Forgetting is not deleting: the weights are still on disk.
        self.assertTrue((Path(path) / "model.safetensors").is_file())


class ExistingModelProtectionTests(_Fixture):
    def test_a_configured_model_directory_is_never_overwritten(self) -> None:
        guarded = self.root / "Already-Mine-4bit"
        guarded.mkdir()
        (guarded / "config.json").write_text(json.dumps(QWEN3_CONFIG), encoding="utf-8")
        (guarded / "model.safetensors").write_bytes(b"MINE")

        with self.assertRaises(ValueError) as ctx:
            self.manager.start(
                repo_id="fake-org/fake-mlx-4bit", channel=self.channel,
                dest_root=str(self.root), name="Already-Mine-4bit",
            )
        self.assertRegex(str(ctx.exception), "已存在同名模型|already has a model named")
        self.assertEqual((guarded / "model.safetensors").read_bytes(), b"MINE")
        self.assertEqual(self.manager.active_count(), 0)

    def test_a_non_empty_destination_is_refused_even_without_a_config(self) -> None:
        busy = self.root / "Half-Thing"
        busy.mkdir()
        (busy / "stray.bin").write_bytes(b"x")
        with self.assertRaises(ValueError) as ctx:
            self.manager.start(
                repo_id="fake-org/fake-mlx-4bit", channel=self.channel,
                dest_root=str(self.root), name="Half-Thing",
            )
        self.assertRegex(str(ctx.exception), "非空|not empty")

    def test_two_jobs_cannot_target_the_same_directory(self) -> None:
        self.manager.start(
            repo_id="fake-org/fake-mlx-4bit", channel=self.channel,
            dest_root=str(self.root), name="Same-Target",
        )
        with self.assertRaises(ValueError):
            self.manager.start(
                repo_id="fake-org/fake-mlx-4bit", channel=self.channel,
                dest_root=str(self.root), name="Same-Target",
            )

    def test_discarding_staging_refuses_anything_that_is_not_staging(self) -> None:
        model_dir = self.root / "Precious-4bit"
        model_dir.mkdir()
        (model_dir / "config.json").write_text("{}", encoding="utf-8")
        with self.assertRaises(ValueError):
            md.DownloadManager.discard_staging(str(model_dir))
        self.assertTrue((model_dir / "config.json").is_file())


class ResumeTests(_Fixture):
    def test_an_existing_part_file_is_continued_with_a_range_request(self) -> None:
        name = "Resumed-4bit"
        stage = self.root / md.STAGING_DIR_NAME / name
        stage.mkdir(parents=True)
        whole = MIXED_REPO["model.safetensors"]
        head = len(whole) // 3
        (stage / "model.safetensors.part").write_bytes(whole[:head])

        job = self.manager.start(
            repo_id="fake-org/fake-mlx-4bit", channel=self.channel,
            dest_root=str(self.root), name=name,
        )
        snap = _wait(self.manager, job.job_id)
        self.assertEqual(snap["status"], "done", snap["error"])
        ranges = [r for r in self.httpd.RequestHandlerClass.range_requests if r[0] == "model.safetensors"]
        self.assertEqual(ranges, [("model.safetensors", f"bytes={head}-")])
        self.assertEqual((Path(snap["dest_path"]) / "model.safetensors").read_bytes(), whole)

    def test_an_already_complete_file_is_not_fetched_again(self) -> None:
        name = "Partly-There-4bit"
        stage = self.root / md.STAGING_DIR_NAME / name
        stage.mkdir(parents=True)
        (stage / "tokenizer.json").write_bytes(MIXED_REPO["tokenizer.json"])

        job = self.manager.start(
            repo_id="fake-org/fake-mlx-4bit", channel=self.channel,
            dest_root=str(self.root), name=name,
        )
        snap = _wait(self.manager, job.job_id)
        self.assertEqual(snap["status"], "done", snap["error"])
        self.assertEqual(snap["done_bytes"], snap["total_bytes"])


class CancelTests(_Fixture):
    stall_path = "model.safetensors"

    def setUp(self) -> None:
        super().setUp()
        # Cancellation is checked between socket reads, and a read of the
        # production 1 MiB buffer swallows this fixture's whole file in one go.
        # Shrinking only the buffer keeps the logic under test unchanged.
        self._chunk = md._CHUNK
        md._CHUNK = 2048

    def tearDown(self) -> None:
        md._CHUNK = self._chunk
        super().tearDown()

    def test_a_stopped_transfer_keeps_its_parts_and_shows_up_as_resumable(self) -> None:
        job = self.manager.start(
            repo_id="fake-org/fake-mlx-4bit", channel=self.channel,
            dest_root=str(self.root), name="Stopped-4bit",
        )
        deadline = time.monotonic() + 20.0
        stopped = False
        while time.monotonic() < deadline:
            snap = self.manager.get(job.job_id) or {}
            if snap.get("status") == "downloading" and snap.get("done_bytes", 0) > 2048:
                stopped = self.manager.cancel(job.job_id)
                break
            time.sleep(0.02)
        self.assertTrue(stopped, self.manager.get(job.job_id))
        snap = _wait(self.manager, job.job_id, timeout=30.0)
        self.assertEqual(snap["status"], "cancelled")

        # Nothing was installed, and the bytes already paid for are still there.
        self.assertFalse(Path(snap["dest_path"]).exists())
        stage = self.root / md.STAGING_DIR_NAME / "Stopped-4bit"
        self.assertTrue((stage / "model.safetensors.part").is_file())
        pending = self.manager.resumable()
        # `_validate_root` resolves the destination, which on macOS turns
        # /var/folders into /private/var/folders.
        want = str(stage.resolve())
        mine = [r for r in pending if str(Path(r["stage_path"]).resolve()) == want]
        self.assertEqual(len(mine), 1, pending)
        self.assertEqual(mine[0]["repo_id"], "fake-org/fake-mlx-4bit")
        self.assertFalse(mine[0]["stale"])

        self.assertEqual(self.manager.clear_finished(), 1)
        self.assertEqual(self.manager.jobs(), [])


class InputHandlingTests(unittest.TestCase):
    def test_repo_ids_are_normalised_from_what_people_actually_paste(self) -> None:
        for raw, want in (
            ("mlx-community/Qwen3.5-9B-4bit", "mlx-community/Qwen3.5-9B-4bit"),
            ("  mlx-community/Qwen3.5-9B-4bit  ", "mlx-community/Qwen3.5-9B-4bit"),
            ("https://huggingface.co/mlx-community/Qwen3.5-9B-4bit", "mlx-community/Qwen3.5-9B-4bit"),
            ("https://hf-mirror.com/prism-ml/Ternary-Bonsai-2-9B-mlx-2bit/tree/main",
             "prism-ml/Ternary-Bonsai-2-9B-mlx-2bit"),
            ("https://huggingface.co/mlx-community/Qwen3.5-9B-4bit/resolve/main/config.json",
             "mlx-community/Qwen3.5-9B-4bit"),
            ("https://modelscope.cn/models/mlx-community/gemma-4-e4b-it-4bit",
             "mlx-community/gemma-4-e4b-it-4bit"),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(md.normalize_repo_id(raw), want)

        for bad in ("", "   ", "just-a-name", "a/b/c/d/e", "org/../escape"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    md.normalize_repo_id(bad)

    def test_directory_names_stay_filesystem_safe(self) -> None:
        self.assertEqual(md.safe_dir_name("Qwen3.5-9B-4bit"), "Qwen3.5-9B-4bit")
        self.assertEqual(md.safe_dir_name("mlx-community/Qwen3.5-9B-4bit"), "Qwen3.5-9B-4bit")
        self.assertEqual(md.safe_dir_name("../../etc/passwd"), "passwd")
        self.assertNotIn("/", md.safe_dir_name("a/b:c*d?e"))
        with self.assertRaises(ValueError):
            md.safe_dir_name("...")

    def test_channels_cover_the_mirrors_and_reject_a_bad_endpoint(self) -> None:
        ids = [c.channel_id for c in md.list_channels()]
        self.assertEqual(ids[:3], ["hf", "hf_mirror", "modelscope"])
        self.assertEqual(md.resolve_channel("modelscope").kind, "modelscope")
        self.assertEqual(md.default_revision(md.resolve_channel("modelscope")), "master")
        self.assertEqual(md.default_revision(md.resolve_channel("hf")), "main")
        # An override repoints the channel without changing which dialect it speaks.
        over = md.resolve_channel("modelscope", "https://my-mirror.example/")
        self.assertEqual(over.endpoint, "https://my-mirror.example")
        self.assertEqual(over.kind, "modelscope")
        for bad in ("ftp://x", "not a url", "example.com"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    md.resolve_channel("hf", bad)
        with self.assertRaises(ValueError):
            md.resolve_channel("no-such-channel")

    def test_file_urls_match_each_dialect(self) -> None:
        hf = md.resolve_channel("hf", "https://hf.example")
        self.assertEqual(
            md.file_url("org/repo", hf, "main", "model.safetensors"),
            "https://hf.example/org/repo/resolve/main/model.safetensors",
        )
        ms = md.resolve_channel("modelscope", "https://ms.example")
        self.assertEqual(
            md.file_url("org/repo", ms, "master", "model.safetensors"),
            "https://ms.example/api/v1/models/org/repo/repo"
            "?Revision=master&FilePath=model.safetensors",
        )

    def test_no_token_ever_reaches_a_job_payload(self) -> None:
        """A gated-repo token lives in the environment and must stay there."""
        import os

        os.environ["HF_TOKEN"] = "hf_secret_value_do_not_leak"
        try:
            chan = md.resolve_channel("hf")
            self.assertEqual(
                md._auth_header(chan), {"Authorization": "Bearer hf_secret_value_do_not_leak"}
            )
            job = md.DownloadJob(
                job_id="j", repo_id="o/r", name="n", channel_id="hf",
                channel_label="l", endpoint=chan.endpoint, revision="main", subfolder="",
                dest_root="/tmp", dest_path="/tmp/n", stage_path="/tmp/.s/n",
            )
            self.assertNotIn("hf_secret_value_do_not_leak", json.dumps(job.to_dict()))
        finally:
            os.environ.pop("HF_TOKEN", None)


class CatalogTests(unittest.TestCase):
    def test_every_catalogued_architecture_is_loadable_by_this_mlx_lm(self) -> None:
        """
        A catalog entry the engine cannot load is a user downloading gigabytes for
        nothing, so the whole list is checked against the same supported-type set
        the registry enforces.
        """
        from neuroqwen.model_registry import EXCLUDED_MODEL_TYPES, _mlx_supported_model_types

        supported = _mlx_supported_model_types()
        for entry in md.CATALOG:
            with self.subTest(entry=entry.catalog_id):
                self.assertNotIn(entry.model_type, EXCLUDED_MODEL_TYPES)
                if supported:
                    self.assertIn(entry.model_type, supported)

    def test_catalog_entries_are_unique_and_fully_specified(self) -> None:
        ids = [e.catalog_id for e in md.CATALOG]
        names = [e.name for e in md.CATALOG]
        repos = [e.repo_id for e in md.CATALOG]
        self.assertEqual(len(set(ids)), len(ids))
        self.assertEqual(len(set(names)), len(names))
        self.assertEqual(len(set(repos)), len(repos))
        families = {f for f, _ in md.FAMILY_GROUPS}
        for e in md.CATALOG:
            with self.subTest(entry=e.catalog_id):
                self.assertEqual(len(e.repo_id.split("/")), 2)
                self.assertEqual(md.normalize_repo_id(e.repo_id), e.repo_id)
                self.assertEqual(e.name, e.repo_id.split("/")[-1])
                self.assertIn(e.family, families)
                self.assertGreater(e.size_gb, 0)
                self.assertGreater(e.num_layers, 0)
                self.assertGreater(e.hidden_size, 0)
                self.assertTrue(e.note)
                if e.is_moe:
                    self.assertGreater(e.num_experts, 0)
        self.assertTrue(any(e.recommended for e in md.CATALOG))
        # The built-in default must be offered, or a fresh machine has no way to
        # fetch the model the whole engine is calibrated against.
        self.assertIn("mlx-community/Qwen3.5-9B-4bit", repos)

    def test_installed_models_are_marked_not_offered_again(self) -> None:
        rows = md.catalog_payload({"qwen3.5-9b-4bit": "/some/where/Qwen3.5-9B-4bit"})
        hit = next(r for r in rows if r["name"] == "Qwen3.5-9B-4bit")
        self.assertTrue(hit["installed"])
        self.assertEqual(hit["installed_path"], "/some/where/Qwen3.5-9B-4bit")
        self.assertTrue(hit["arch_label"])
        self.assertFalse(
            next(r for r in rows if r["name"] == "gemma-4-e4b-it-4bit")["installed"]
        )


class DestinationRootTests(unittest.TestCase):
    def test_directories_holding_existing_models_are_offered_as_targets(self) -> None:
        """
        A registry full of weights on an external volume says more about where the
        next 15 GB belongs than the system disk does.
        """
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            volume = Path(tmp) / "external" / "mlx-community"
            volume.mkdir(parents=True)
            paths = [r["path"] for r in md.download_roots([str(volume)])]
            self.assertIn(str(volume.resolve()), paths)
            # The default stays the app's own writable root, wherever it is listed.
            defaults = [r for r in md.download_roots([str(volume)]) if r["is_default"]]
            self.assertEqual(len(defaults), 1)
            self.assertEqual(defaults[0]["path"], md.default_download_root())

    def test_hugging_face_cache_innards_are_not_offered(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            inner = Path(tmp) / "hub" / "models--org--repo" / "snapshots"
            inner.mkdir(parents=True)
            paths = [r["path"] for r in md.download_roots([str(inner)])]
            self.assertNotIn(str(inner.resolve()), paths)

    def test_an_unwritable_or_missing_root_is_rejected_before_a_job_exists(self) -> None:
        with self.assertRaises(ValueError):
            md._validate_root("/proc/definitely/not/writable/neuroqwen")

    def test_writable_roots_are_listed_before_read_only_ones(self) -> None:
        rows = md.download_roots()
        flags = [r["writable"] for r in rows]
        self.assertEqual(flags, sorted(flags, reverse=True))


class HttpSurfaceTests(unittest.TestCase):
    """The download routes must answer with no weights loaded — that is the point."""

    @classmethod
    def setUpClass(cls) -> None:
        from fastapi.testclient import TestClient

        from neuroqwen import server

        cls._tmp = tempfile.TemporaryDirectory()
        cls.app = server.create_app(None, state_root=Path(cls._tmp.name) / "brain_state_v9")
        cls.client = TestClient(cls.app)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_catalog_answers_before_any_model_exists(self) -> None:
        body = self.client.get("/api/models/catalog").json()
        self.assertTrue(body["ok"])
        self.assertEqual(len(body["catalog"]), len(md.CATALOG))
        self.assertTrue(body["default_dest_root"])
        self.assertTrue(any(c["channel_id"] == "hf_mirror" for c in body["channels"]))
        self.assertTrue(any(g["family"] == "qwen3_5" for g in body["family_groups"]))
        self.assertEqual(body["jobs"], [])
        for root in body["dest_roots"]:
            self.assertIn("free_gb", root)
            self.assertIn("writable", root)

    def test_jobs_endpoint_starts_empty_and_clears_cleanly(self) -> None:
        body = self.client.get("/api/models/download/jobs").json()
        self.assertEqual(body["active"], 0)
        self.assertEqual(self.client.post("/api/models/download/clear").json()["cleared"], 0)

    def test_malformed_requests_are_rejected_with_a_readable_reason(self) -> None:
        cases = (
            ("/api/models/download", {"repo_id": "not-a-repo"}),
            ("/api/models/download", {"catalog_id": "no-such-entry"}),
            ("/api/models/download", {}),
            ("/api/models/download", {"repo_id": "a/b", "channel": "no-such-channel"}),
            ("/api/models/download", {"repo_id": "a/b", "endpoint": "ftp://nope"}),
            ("/api/models/download/cancel", {"job_id": "dl_does_not_exist"}),
            ("/api/models/download/discard", {"stage_path": "/etc"}),
        )
        for path, payload in cases:
            with self.subTest(path=path, payload=payload):
                res = self.client.post(path, json=payload)
                self.assertIn(res.status_code, (400, 404), res.text)

    def test_the_download_surface_is_not_behind_the_needs_model_guard(self) -> None:
        self.assertEqual(self.client.get("/api/models/catalog").status_code, 200)
        self.assertEqual(self.client.get("/api/models/download/jobs").status_code, 200)
        # Contrast: an engine route still answers 503 with no weights.
        self.assertEqual(self.client.get("/v1/models").status_code, 503)

    def test_the_page_ships_the_download_center(self) -> None:
        page = self.client.get("/").text
        for marker in (
            "mmPanelDownload", "dlChannelSelect", "dlRootSelect", "dlCatalogList",
            "dlJobsList", "dlResumeList", "switchModelTab", "startCatalogDownload",
            "cancelDownloadJob", "resumeDownload", "fetchDownloadCatalog",
        ):
            self.assertIn(marker, page, marker)


if __name__ == "__main__":
    unittest.main(verbosity=2)
