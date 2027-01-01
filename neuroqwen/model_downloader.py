"""
Multi-channel weight acquisition for :mod:`model_registry`.

The registry can only ever *find* models that already sit on disk. Getting them
there was a manual step outside the program: open a terminal, remember which
Hugging Face repo matches which architecture, run ``hf download``, then paste the
cache path back into the model manager. This module closes that loop without
changing anything about how existing models are discovered or loaded.

Three properties matter more than features here:

  * **Existing models are never touched.** Downloads land in a dedicated
    ``<root>/.neuro_downloads/<name>`` staging directory and are moved into
    ``<root>/<name>`` only after every byte is verified. A destination that
    already holds a ``config.json`` is refused outright, so re-downloading a
    catalogued model can never overwrite the weights already configured, and a
    half-finished transfer is invisible to :func:`model_registry.model_scan_patterns`
    (the staging directory is dotted, so the scan globs skip it).
  * **Channels are data, not code paths.** Hugging Face, its China mirror,
    ModelScope and any user-supplied endpoint differ only in a base URL and which
    of the two REST dialects they speak, so adding a mirror is one tuple entry.
  * **No new dependency.** ``huggingface_hub`` is installed but its download stack
    changes shape across majors, offers no cancellation and reports progress only
    to a terminal. Plain ``urllib`` with HTTP ``Range`` resume gives byte-accurate
    progress, mid-flight cancel and restart-resume in ~200 lines that behave the
    same inside a PyInstaller build.

Only MLX-loadable files are fetched: ``.safetensors`` plus the tokenizer/config
sidecars. GGUF, PyTorch ``.bin`` and duplicate full-precision copies that often
share a repo are skipped, which is frequently the difference between an 8 GB and
an 88 GB transfer for the same model.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Tuple

from . import runtime_paths
from .ui_i18n import L

#: Generic client name. Never carries user or machine identity.
USER_AGENT = "NeuroQwen/9.0 (MLX model downloader)"

STAGING_DIR_NAME = ".neuro_downloads"
MANIFEST_NAME = "_neuro_download.json"

_CHUNK = 1 << 20
_NET_TIMEOUT = 60.0
_MAX_ACTIVE_JOBS = 2
_FILE_WORKERS = 3

ENV_CUSTOM_ENDPOINT = "NEURO_HF_ENDPOINT"
ENV_MODELSCOPE_ENDPOINT = "NEURO_MODELSCOPE_ENDPOINT"

#: Files worth transferring. Whitelist, not blacklist: a repo that also ships
#: GGUF, ``.bin`` or bf16 duplicates must not quietly multiply the download size.
_KEEP_SUFFIXES = frozenset({
    ".safetensors", ".json", ".jinja", ".model", ".txt", ".tiktoken", ".vocab",
    ".merges", ".md", ".py",
})
_SKIP_NAMES = frozenset({".gitattributes", ".gitignore"})


# ---------------------------------------------------------------------------
# Channels
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DownloadChannel:
    channel_id: str
    label: str
    endpoint: str
    kind: str  # "hf" | "modelscope"
    note: str
    searchable: bool = True


def _env_endpoint(name: str, default: str) -> str:
    raw = (os.environ.get(name) or "").strip().rstrip("/")
    return raw or default


def list_channels() -> List[DownloadChannel]:
    """
    Available download channels, highest priority first.

    ``$HF_ENDPOINT`` is honoured for the primary channel because that is the
    variable every Hugging Face tool already reads, and ``$NEURO_HF_ENDPOINT``
    adds a private/self-hosted mirror as a fourth option when it is set.
    """
    chans = [
        DownloadChannel(
            channel_id="hf",
            label="Hugging Face 官方",
            endpoint=_env_endpoint("HF_ENDPOINT", "https://huggingface.co"),
            kind="hf",
            note="原始仓库，境外直连；可用 $HF_ENDPOINT 覆盖",
        ),
        DownloadChannel(
            channel_id="hf_mirror",
            label="HF 国内镜像 (hf-mirror)",
            endpoint="https://hf-mirror.com",
            kind="hf",
            note="hf-mirror.com 全量反代，仓库 ID 与官方完全一致",
        ),
        DownloadChannel(
            channel_id="modelscope",
            label="魔搭 ModelScope",
            endpoint=_env_endpoint(ENV_MODELSCOPE_ENDPOINT, "https://modelscope.cn"),
            kind="modelscope",
            note="阿里云魔搭社区，mlx-community 等组织同名镜像",
        ),
    ]
    custom = (os.environ.get(ENV_CUSTOM_ENDPOINT) or "").strip().rstrip("/")
    if custom:
        chans.append(
            DownloadChannel(
                channel_id="custom_env",
                label=f"自定义镜像 ({urllib.parse.urlparse(custom).netloc or custom})",
                endpoint=custom,
                kind="hf",
                note=f"来自环境变量 ${ENV_CUSTOM_ENDPOINT}",
            )
        )
    return chans


def channels_payload() -> List[Dict[str, Any]]:
    """Channels as plain dicts for the HTTP surface."""
    return [asdict(c) for c in list_channels()]


def resolve_channel(
    channel_id: Optional[str], endpoint_override: Optional[str] = None
) -> DownloadChannel:
    """Pick a channel by id, optionally repointing it at a user-supplied endpoint."""
    chans = list_channels()
    chosen = next((c for c in chans if c.channel_id == (channel_id or "hf")), None)
    if chosen is None:
        known = "、".join(c.channel_id for c in chans)
        raise ValueError(L(f"未知下载渠道「{channel_id}」，可用渠道：{known}", f"Unknown download channel “{channel_id}”; available: {known.replace('、', ', ')}"))
    override = (endpoint_override or "").strip().rstrip("/")
    if override:
        parsed = urllib.parse.urlparse(override)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(L(f"自定义镜像地址无效（需 http(s)://开头）：{override}", f"Invalid custom mirror URL (must start with http(s)://): {override}"))
        chosen = DownloadChannel(
            channel_id=chosen.channel_id,
            label=f"{chosen.label} → {parsed.netloc}",
            endpoint=override,
            kind=chosen.kind,
            note="本次请求指定的自定义镜像地址",
            searchable=chosen.searchable,
        )
    return chosen


# ---------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CatalogEntry:
    """
    One known-good remote model.

    Every field below was read off the live repo (``config.json`` plus the blob
    sizes reported by the hub API), not inferred from the name: ``model_type``
    decides which persistent-synapse stack :func:`model_registry.classify_model_family`
    grafts, and ``size_gb`` is the real ``.safetensors`` total so the UI can warn
    before a 27 GB transfer rather than after.
    """

    catalog_id: str
    repo_id: str
    name: str
    family: str
    model_type: str
    num_layers: int
    hidden_size: int
    size_gb: float
    bits: int
    is_moe: bool = False
    num_experts: int = 0
    recommended: bool = False
    note: str = ""

    def local_dir_name(self) -> str:
        return self.name


#: Curated, verified remote models grouped by the synapse stack they drive.
#: ``mlx-community`` / ``prism-ml`` / ``lmstudio-community`` all mirror onto
#: ModelScope under the same ``org/name``, so one id serves every channel.
CATALOG: Tuple[CatalogEntry, ...] = (
    # ---- Qwen3.5 / Qwen3.8 — linear-GDN + full-attention hybrid (native) ----
    CatalogEntry(
        "qwen35-9b-4bit", "mlx-community/Qwen3.5-9B-4bit", "Qwen3.5-9B-4bit",
        "qwen3_5", "qwen3_5", 32, 4096, 5.54, 4, recommended=True,
        note="引擎默认底座，记忆召回与注意力凝视全部按它标定，首选",
    ),
    CatalogEntry(
        "qwen35-9b-mlx-4bit", "mlx-community/Qwen3.5-9B-MLX-4bit", "Qwen3.5-9B-MLX-4bit",
        "qwen3_5", "qwen3_5", 32, 4096, 5.54, 4,
        note="与默认底座同权重的 MLX 社区再转版本",
    ),
    CatalogEntry(
        "qwen35-9b-8bit", "mlx-community/Qwen3.5-9B-8bit", "Qwen3.5-9B-8bit",
        "qwen3_5", "qwen3_5", 32, 4096, 9.71, 8,
        note="8-bit 量化，突触写入精度更高，显存约 10 GB",
    ),
    CatalogEntry(
        "qwen35-4b-mlx-4bit", "mlx-community/Qwen3.5-4B-MLX-4bit", "Qwen3.5-4B-MLX-4bit",
        "qwen3_5", "qwen3_5", 32, 2560, 2.83, 4, recommended=True,
        note="32 层中量级，16 GB 机器上长期常驻的平衡选择",
    ),
    CatalogEntry(
        "qwen35-4b-mlx-8bit", "mlx-community/Qwen3.5-4B-MLX-8bit", "Qwen3.5-4B-MLX-8bit",
        "qwen3_5", "qwen3_5", 32, 2560, 4.78, 8, recommended=True,
        note="32 层 4B 8-bit 量化，高信噪比且显存约 4.8 GB",
    ),
    CatalogEntry(
        "qwen35-2b-mlx-4bit", "mlx-community/Qwen3.5-2B-MLX-4bit", "Qwen3.5-2B-MLX-4bit",
        "qwen3_5", "qwen3_5", 24, 2048, 1.60, 4,
        note="轻量 24 层，适合后台 MCP 常驻与快速验证",
    ),
    CatalogEntry(
        "qwen35-2b-mlx-8bit", "mlx-community/Qwen3.5-2B-MLX-8bit", "Qwen3.5-2B-MLX-8bit",
        "qwen3_5", "qwen3_5", 24, 2048, 2.48, 8,
        note="轻量 8-bit，小模型里召回信噪比最好的一档",
    ),
    CatalogEntry(
        "qwen35-08b-mlx-4bit", "mlx-community/Qwen3.5-0.8B-MLX-4bit", "Qwen3.5-0.8B-MLX-4bit",
        "qwen3_5", "qwen3_5", 24, 1024, 0.58, 4,
        note="最小可用底座，0.6 GB，用于冒烟测试与路由模型",
    ),
    CatalogEntry(
        "qwen35-08b-mlx-8bit", "mlx-community/Qwen3.5-0.8B-MLX-8bit", "Qwen3.5-0.8B-MLX-8bit",
        "qwen3_5", "qwen3_5", 24, 1024, 0.93, 8,
        note="最小 8-bit 底座，核心路由模型推荐",
    ),
    CatalogEntry(
        "qwen35-27b-4bit", "mlx-community/Qwen3.5-27B-4bit", "Qwen3.5-27B-4bit",
        "qwen3_5", "qwen3_5", 64, 5120, 14.95, 4,
        note="64 层大底座，需 ≥32 GB 统一内存",
    ),
    CatalogEntry(
        "qwen35-35b-a3b-4bit", "mlx-community/Qwen3.5-35B-A3B-4bit", "Qwen3.5-35B-A3B-4bit",
        "qwen3_5", "qwen3_5_moe", 40, 2048, 18.99, 4, is_moe=True, num_experts=256,
        note="256 专家 MoE，激活 3B，需 ≥32 GB 统一内存",
    ),
    CatalogEntry(
        "qwen38-9b-mlx-4bit", "keXjos/Qwen3.8-9B-mlx-4Bit", "Qwen3.8-9B-mlx-4Bit",
        "qwen3_5", "qwen3_5", 32, 4096, 4.69, 4, recommended=True,
        note="Qwen3.8 9B 4-bit 纯文本 MLX，32 层 GDN+全注意力全特性原生适配",
    ),
    CatalogEntry(
        "qwen38-27b-4bit", "mlx-community/Qwen3.8-27B-4bit", "Qwen3.8-27B-4bit",
        "qwen3_5", "qwen3_5", 64, 5120, 14.95, 4, recommended=True,
        note="Qwen3.8 旗舰 27B，社区下载量最高的 MLX 版本，需 ≥32 GB",
    ),
    CatalogEntry(
        "qwen38-27b-8bit", "mlx-community/Qwen3.8-27B-8bit", "Qwen3.8-27B-8bit",
        "qwen3_5", "qwen3_5", 64, 5120, 27.48, 8,
        note="Qwen3.8-27B 8-bit，需 ≥64 GB 统一内存",
    ),

    # ---- Ternary Bonsai — Prism Hadamard 2-bit on the Qwen3.5 stack ----
    CatalogEntry(
        "bonsai25-27b-2bit", "prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit",
        "Ternary-Bonsai-2.5-27B-mlx-2bit",
        "qwen3_5", "prism_hadamard_qwen35", 64, 5120, 8.25, 2, recommended=True,
        note="Hadamard 2-bit：27B 的层数与隐藏维，只占 8 GB，2-bit 锐度已校准",
    ),
    CatalogEntry(
        "bonsai2-9b-2bit", "prism-ml/Ternary-Bonsai-2-9B-mlx-2bit",
        "Ternary-Bonsai-2-9B-mlx-2bit",
        "qwen3_5", "prism_hadamard_qwen35", 32, 4096, 3.35, 2,
        note="Hadamard 2-bit 9B，3.4 GB 常驻",
    ),
    CatalogEntry(
        "bonsai2-4b-2bit", "prism-ml/Ternary-Bonsai-2-4B-mlx-2bit",
        "Ternary-Bonsai-2-4B-mlx-2bit",
        "qwen3_5", "prism_hadamard_qwen35", 32, 2560, 1.81, 2,
        note="Hadamard 2-bit 4B，1.8 GB，最省内存的 32 层底座",
    ),
    CatalogEntry(
        "bonsai-27b-2bit", "prism-ml/Ternary-Bonsai-27B-mlx-2bit",
        "Ternary-Bonsai-27B-mlx-2bit",
        "qwen3_5", "qwen3_5", 64, 5120, 7.91, 2,
        note="初代 Ternary Bonsai 27B 2-bit（标准 qwen3_5 权重布局）",
    ),

    # ---- Gemma 4 — native full attention + Layer-5 funnel ----
    CatalogEntry(
        "gemma4-e2b-4bit", "mlx-community/gemma-4-e2b-it-4bit", "gemma-4-e2b-it-4bit",
        "gemma4", "gemma4", 35, 1536, 3.31, 4,
        note="Gemma 4 E2B，35 层小底座",
    ),
    CatalogEntry(
        "gemma4-e4b-4bit", "mlx-community/gemma-4-e4b-it-4bit", "gemma-4-e4b-it-4bit",
        "gemma4", "gemma4", 42, 2560, 4.79, 4, recommended=True,
        note="Gemma 4 E4B，Layer-5 漏斗突触的参考配置",
    ),
    CatalogEntry(
        "gemma4-e4b-qat-4bit", "mlx-community/gemma-4-E4B-it-qat-4bit", "gemma-4-E4B-it-qat-4bit",
        "gemma4", "gemma4", 42, 2560, 6.33, 4,
        note="Gemma 4 E4B QAT 量化感知训练版，4-bit 下质量更稳",
    ),
    CatalogEntry(
        "gemma4-12b-4bit", "mlx-community/gemma-4-12B-it-4bit", "gemma-4-12B-it-4bit",
        "gemma4", "gemma4_unified", 48, 3840, 6.28, 4,
        note="Gemma 4 12B 统一架构，48 层",
    ),
    CatalogEntry(
        "gemma4-26b-a4b-qat-4bit", "mlx-community/gemma-4-26B-A4B-it-qat-4bit",
        "gemma-4-26B-A4B-it-qat-4bit",
        "gemma4", "gemma4", 30, 2816, 14.54, 4, is_moe=True, num_experts=128,
        note="Gemma 4 128 专家 MoE，激活 4B，需 ≥32 GB",
    ),
    CatalogEntry(
        "gemma4-31b-4bit", "mlx-community/gemma-4-31b-it-4bit", "gemma-4-31b-it-4bit",
        "gemma4", "gemma4", 60, 5376, 17.15, 4,
        note="Gemma 4 31B 稠密旗舰，60 层，需 ≥32 GB",
    ),

    # ---- Standard full-attention transformers ----
    CatalogEntry(
        "gptoss-20b-mxfp4", "mlx-community/gpt-oss-20b-MXFP4-Q8", "gpt-oss-20b-MXFP4-Q8",
        "standard_fa", "gpt_oss", 24, 2880, 11.25, 4, is_moe=True, num_experts=32,
        note="OpenAI GPT-OSS 20B，混合滑窗+全注意力 MoE，MXFP4 权重",
    ),
    CatalogEntry(
        "gptoss-20b-8bit", "lmstudio-community/gpt-oss-20b-MLX-8bit", "gpt-oss-20b-MLX-8bit",
        "standard_fa", "gpt_oss", 24, 2880, 20.70, 8, is_moe=True, num_experts=32,
        note="GPT-OSS 20B 8-bit，需 ≥32 GB",
    ),
    CatalogEntry(
        "qwen3-4b-2507-4bit", "mlx-community/Qwen3-4B-Instruct-2507-4bit",
        "Qwen3-4B-Instruct-2507-4bit",
        "standard_fa", "qwen3", 36, 2560, 2.11, 4,
        note="Qwen3 标准全注意力 4B，2.1 GB",
    ),
    CatalogEntry(
        "qwen3-06b-4bit", "mlx-community/Qwen3-0.6B-4bit", "Qwen3-0.6B-4bit",
        "standard_fa", "qwen3", 28, 1024, 0.31, 4,
        note="0.3 GB，最快的烟测底座",
    ),
    CatalogEntry(
        "qwen25-coder-7b-4bit", "mlx-community/Qwen2.5-Coder-7B-Instruct-4bit",
        "Qwen2.5-Coder-7B-Instruct-4bit",
        "standard_fa", "qwen2", 28, 3584, 3.99, 4,
        note="代码场景底座，项目目录记忆灌注常用",
    ),
    CatalogEntry(
        "gemma3-4b-qat-4bit", "mlx-community/gemma-3-4b-it-qat-4bit", "gemma-3-4b-it-qat-4bit",
        "standard_fa", "gemma3", 34, 2560, 2.79, 4,
        note="Gemma 3 4B QAT，标准全注意力突触",
    ),
    CatalogEntry(
        "gemma3-12b-qat-4bit", "mlx-community/gemma-3-12b-it-qat-4bit", "gemma-3-12b-it-qat-4bit",
        "standard_fa", "gemma3", 48, 3840, 7.48, 4,
        note="Gemma 3 12B QAT，48 层",
    ),
)

FAMILY_GROUPS: Tuple[Tuple[str, str], ...] = (
    ("qwen3_5", "Qwen3.5 / Qwen3.8 · 线性GDN+全注意力混合突触"),
    ("gemma4", "Google Gemma 4 · 原生全注意力 + Layer-5 漏斗突触"),
    ("standard_fa", "标准 Transformer 全注意力突触"),
)


def catalog_by_id(catalog_id: str) -> Optional[CatalogEntry]:
    return next((e for e in CATALOG if e.catalog_id == catalog_id), None)


# ---------------------------------------------------------------------------
# HTTP plumbing
# ---------------------------------------------------------------------------

class _Redirect308(urllib.request.HTTPRedirectHandler):
    """``hf-mirror`` answers API calls with 308, unhandled before Python 3.11."""

    def http_error_308(self, req, fp, code, msg, headers):  # noqa: D102, ANN001
        return self.http_error_307(req, fp, 307, msg, headers)


_OPENER = urllib.request.build_opener(_Redirect308)


def _auth_header(channel: DownloadChannel) -> Dict[str, str]:
    """
    Bearer token for gated repos, taken from the environment only.

    Deliberately never accepted over HTTP or echoed back in any job payload: a
    token that only lives in the process environment cannot leak through the
    studio UI or the job list.
    """
    if channel.kind == "modelscope":
        tok = os.environ.get("MODELSCOPE_API_TOKEN") or ""
        return {"Authorization": f"Bearer {tok}"} if tok.strip() else {}
    for env in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN"):
        tok = (os.environ.get(env) or "").strip()
        if tok:
            return {"Authorization": f"Bearer {tok}"}
    return {}


def _request(
    url: str,
    channel: DownloadChannel,
    *,
    method: str = "GET",
    data: Optional[bytes] = None,
    extra_headers: Optional[Dict[str, str]] = None,
    timeout: float = _NET_TIMEOUT,
):
    headers = {"User-Agent": USER_AGENT, "Accept-Encoding": "identity"}
    headers.update(_auth_header(channel))
    if data is not None:
        headers["Content-Type"] = "application/json"
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    return _OPENER.open(req, timeout=timeout)


def _get_json(url: str, channel: DownloadChannel, **kw: Any) -> Any:
    with _request(url, channel, **kw) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


def _human_net_error(exc: BaseException, channel: DownloadChannel) -> str:
    if isinstance(exc, urllib.error.HTTPError):
        if exc.code in (401, 403):
            return L(
                f"{channel.label} 拒绝访问 (HTTP {exc.code})：该仓库可能需要授权，"
                "请先在环境变量中设置 HF_TOKEN 后重启程序。",
                f"{channel.label} denied access (HTTP {exc.code}): the repo may require authorization; "
                "set HF_TOKEN in the environment and restart.",
            )
        if exc.code == 404:
            return L(
                f"{channel.label} 上不存在该仓库 (HTTP 404)，请检查仓库 ID 或换一个渠道。",
                f"The repo does not exist on {channel.label} (HTTP 404); check the repo ID or try another channel.",
            )
        return L(f"{channel.label} 返回 HTTP {exc.code}：{exc.reason}", f"{channel.label} returned HTTP {exc.code}: {exc.reason}")
    if isinstance(exc, urllib.error.URLError):
        return L(
            f"无法连接 {channel.endpoint}：{exc.reason}（可在渠道里切换国内镜像）",
            f"Cannot connect to {channel.endpoint}: {exc.reason} (try switching to a China mirror channel)",
        )
    return f"{type(exc).__name__}: {exc}"


# ---------------------------------------------------------------------------
# Repo probing
# ---------------------------------------------------------------------------

@dataclass
class RemoteFile:
    path: str
    size: int


@dataclass
class RepoProbe:
    repo_id: str
    channel_id: str
    endpoint: str
    revision: str
    subfolder: str
    files: List[RemoteFile]
    total_bytes: int
    model_type: str = ""
    text_model_type: str = ""
    num_layers: int = 0
    hidden_size: int = 0
    bits: int = 0
    is_moe: bool = False
    warnings: List[str] = field(default_factory=list)

    @property
    def size_gb(self) -> float:
        return round(self.total_bytes / (1024 ** 3), 2)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["files"] = [asdict(f) for f in self.files]
        d["size_gb"] = self.size_gb
        d["file_count"] = len(self.files)
        return d


def normalize_repo_id(raw: str) -> str:
    """
    Accept what users actually paste: a bare id, a full URL, or a ``resolve`` link.

    Anything that is not ``org/name`` is rejected here rather than turning into a
    confusing 404 three calls later.
    """
    text = (raw or "").strip()
    if not text:
        raise ValueError(L("请填写模型仓库 ID，例如 mlx-community/Qwen3.5-9B-4bit", "Enter a model repo ID, e.g. mlx-community/Qwen3.5-9B-4bit"))
    if "://" in text:
        parsed = urllib.parse.urlparse(text)
        parts = [p for p in parsed.path.split("/") if p]
        for marker in ("resolve", "tree", "blob", "files"):
            if marker in parts:
                parts = parts[: parts.index(marker)]
        if parts and parts[0] in ("models", "api"):
            parts = parts[1:]
        if parts and parts[0] == "models":
            parts = parts[1:]
        text = "/".join(parts[:2])
    text = text.strip("/")
    segs = [s for s in text.split("/") if s]
    if len(segs) != 2:
        raise ValueError(
            L(
                f"仓库 ID 需为「组织/名称」两段格式（收到：{raw.strip()}），"
                "例如 mlx-community/Qwen3.5-9B-4bit",
                f"A repo ID must have two parts, “org/name” (got: {raw.strip()}), "
                "e.g. mlx-community/Qwen3.5-9B-4bit",
            )
        )
    if any(s in (".", "..") or "\\" in s for s in segs):
        raise ValueError(L(f"仓库 ID 含非法路径片段：{raw.strip()}", f"The repo ID contains an illegal path segment: {raw.strip()}"))
    return "/".join(segs)


def _wanted(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    if name in _SKIP_NAMES or name.startswith("."):
        return False
    return Path(name).suffix.lower() in _KEEP_SUFFIXES


def _pick_model_root(files: List[RemoteFile], prefer: str = "") -> Tuple[str, List[str]]:
    """
    Decide which directory inside the repo is the model.

    Many repos keep several quantisations side by side, or park the original
    full-precision weights in a subdirectory. Downloading the union of those is
    how a 15 GB model turns into an 88 GB transfer, so exactly one directory —
    the one holding ``config.json`` next to ``.safetensors`` — is selected.
    """
    warnings: List[str] = []
    by_dir: Dict[str, Dict[str, bool]] = {}
    for f in files:
        folder = f.path.rsplit("/", 1)[0] if "/" in f.path else ""
        slot = by_dir.setdefault(folder, {"cfg": False, "weights": False})
        base = f.path.rsplit("/", 1)[-1]
        if base == "config.json":
            slot["cfg"] = True
        elif base.endswith(".safetensors"):
            slot["weights"] = True

    complete = [d for d, s in by_dir.items() if s["cfg"] and s["weights"]]
    if not complete:
        if any(f.path.endswith(".gguf") for f in files):
            raise ValueError(
                L(
                    "该仓库只提供 GGUF 权重。类脑突触直连引擎需要直接操控 MLX 张量"
                    "（config.json + .safetensors），请选择带 MLX / mlx 标识的仓库。",
                    "This repo only offers GGUF weights. The synaptic engine needs to work on MLX tensors directly "
                    "(config.json + .safetensors); pick a repo marked MLX / mlx.",
                )
            )
        raise ValueError(
            L(
                "该仓库未找到同目录下的 config.json + .safetensors 组合，无法作为 MLX 模型加载。",
                "No directory in this repo has both config.json and .safetensors, so it cannot load as an MLX model.",
            )
        )

    prefer = (prefer or "").strip("/")
    if prefer:
        if prefer not in complete:
            raise ValueError(L(f"指定的子目录「{prefer}」内没有完整的 MLX 权重。", f"Subfolder “{prefer}” does not contain complete MLX weights."))
        chosen = prefer
    elif "" in complete:
        chosen = ""
    else:
        sizes = {
            d: sum(f.size for f in files if f.path.startswith(f"{d}/") and f.path.endswith(".safetensors"))
            for d in complete
        }
        chosen = min(complete, key=lambda d: (sizes.get(d, 0), d))
        warnings.append(
            L(
                f"仓库根目录没有权重，已自动选用子目录「{chosen}」"
                + (f"（另有 {len(complete) - 1} 个候选目录被跳过）" if len(complete) > 1 else ""),
                f"No weights at the repo root; using subfolder “{chosen}”"
                + (f" ({len(complete) - 1} other candidate folders skipped)" if len(complete) > 1 else ""),
            )
        )
    if len(complete) > 1 and chosen == "":
        warnings.append(
            L(
                f"已忽略 {len(complete) - 1} 个子目录中的其它量化副本，只下载根目录权重。",
                f"Ignored other quantized copies in {len(complete) - 1} subfolders; downloading the root weights only.",
            )
        )
    return chosen, warnings


def _hf_list_files(repo_id: str, channel: DownloadChannel, revision: str) -> List[RemoteFile]:
    url = (
        f"{channel.endpoint}/api/models/{urllib.parse.quote(repo_id)}"
        f"?blobs=true&revision={urllib.parse.quote(revision)}"
    )
    info = _get_json(url, channel)
    out: List[RemoteFile] = []
    for sib in info.get("siblings") or []:
        rel = str(sib.get("rfilename") or "")
        if rel:
            out.append(RemoteFile(path=rel, size=int(sib.get("size") or 0)))
    return out


def _ms_list_files(repo_id: str, channel: DownloadChannel, revision: str) -> List[RemoteFile]:
    url = (
        f"{channel.endpoint}/api/v1/models/{repo_id}/repo/files"
        f"?Revision={urllib.parse.quote(revision)}&Recursive=True"
    )
    payload = _get_json(url, channel)
    data = payload.get("Data") or {}
    out: List[RemoteFile] = []
    for item in data.get("Files") or []:
        if str(item.get("Type") or "") != "blob":
            continue
        rel = str(item.get("Path") or "")
        if rel:
            out.append(RemoteFile(path=rel, size=int(item.get("Size") or 0)))
    return out


def file_url(repo_id: str, channel: DownloadChannel, revision: str, rel_path: str) -> str:
    quoted = urllib.parse.quote(rel_path)
    if channel.kind == "modelscope":
        return (
            f"{channel.endpoint}/api/v1/models/{repo_id}/repo"
            f"?Revision={urllib.parse.quote(revision)}&FilePath={quoted}"
        )
    return (
        f"{channel.endpoint}/{repo_id}/resolve/"
        f"{urllib.parse.quote(revision)}/{quoted}"
    )


def default_revision(channel: DownloadChannel) -> str:
    return "master" if channel.kind == "modelscope" else "main"


def probe_repo(
    repo_id: str,
    channel: DownloadChannel,
    *,
    revision: Optional[str] = None,
    subfolder: str = "",
) -> RepoProbe:
    """
    Resolve the exact file set to transfer, and read ``config.json`` up front.

    Reading the config before downloading means an unsupported architecture costs
    one 3 KB request instead of 15 GB: the same ``model_type`` check the registry
    applies after the fact is applied here first.
    """
    repo_id = normalize_repo_id(repo_id)
    rev = (revision or "").strip() or default_revision(channel)
    try:
        listing = (
            _ms_list_files(repo_id, channel, rev)
            if channel.kind == "modelscope"
            else _hf_list_files(repo_id, channel, rev)
        )
    except Exception as exc:
        raise ValueError(_human_net_error(exc, channel)) from exc
    if not listing:
        raise ValueError(L(f"{channel.label} 返回的文件列表为空：{repo_id}", f"{channel.label} returned an empty file list: {repo_id}"))

    root, warnings = _pick_model_root(listing, subfolder)
    prefix = f"{root}/" if root else ""
    picked = [
        f
        for f in listing
        if f.path.startswith(prefix)
        and "/" not in f.path[len(prefix):]
        and _wanted(f.path)
    ]
    if not any(f.path.endswith(".safetensors") for f in picked):
        raise ValueError(L(f"筛选后没有 .safetensors 权重可下载：{repo_id}", f"No .safetensors weights left to download after filtering: {repo_id}"))

    probe = RepoProbe(
        repo_id=repo_id,
        channel_id=channel.channel_id,
        endpoint=channel.endpoint,
        revision=rev,
        subfolder=root,
        files=picked,
        total_bytes=sum(f.size for f in picked),
        warnings=warnings,
    )

    cfg_rel = f"{prefix}config.json"
    try:
        with _request(file_url(repo_id, channel, rev, cfg_rel), channel, timeout=30.0) as resp:
            cfg = json.loads(resp.read().decode("utf-8", "replace"))
    except Exception as exc:
        probe.warnings.append(
            L(
                f"未能预读 config.json（{type(exc).__name__}），将在下载完成后校验架构。",
                f"Could not prefetch config.json ({type(exc).__name__}); the architecture will be checked after download.",
            )
        )
        return probe

    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    probe.model_type = str(cfg.get("model_type") or "").strip()
    probe.text_model_type = str(tc.get("model_type") or probe.model_type).strip()
    probe.num_layers = int(tc.get("num_hidden_layers") or cfg.get("num_hidden_layers") or 0)
    probe.hidden_size = int(tc.get("hidden_size") or cfg.get("hidden_size") or 0)
    quant = cfg.get("quantization") if isinstance(cfg.get("quantization"), dict) else {}
    probe.bits = int(quant.get("bits") or 0)
    probe.is_moe = bool(
        tc.get("enable_moe_block") or tc.get("num_experts") or tc.get("num_local_experts")
        or "moe" in probe.model_type.lower()
    )
    if probe.total_bytes <= 0:
        probe.warnings.append(
            L(
                "远端未提供文件大小，进度条将按已下载字节显示。",
                "The remote did not report file sizes; the progress bar will show downloaded bytes.",
            )
        )
    return probe


def check_supported(probe: RepoProbe) -> None:
    """Reject an architecture this ``mlx_lm`` build cannot load, before transferring."""
    if not probe.model_type:
        return
    from .model_registry import EXCLUDED_MODEL_TYPES, _mlx_supported_model_types

    if probe.model_type in EXCLUDED_MODEL_TYPES:
        raise ValueError(
            L(
                f"model_type='{probe.model_type}' 是纯视觉多模态包装，无法作为文本底座运行，已阻止下载。",
                f"model_type='{probe.model_type}' is a vision-only multimodal wrapper and cannot run as a text base; download blocked.",
            )
        )
    supported = _mlx_supported_model_types()
    if supported and probe.model_type not in supported:
        raise ValueError(
            L(
                f"当前环境的 mlx_lm 不支持 model_type='{probe.model_type}'，"
                "下载后也无法加载（支持 qwen3_5 / gemma4 / qwen3 / qwen2 / llama 等），已阻止下载。",
                f"The installed mlx_lm does not support model_type='{probe.model_type}', so it could not load after "
                "download either (supported: qwen3_5 / gemma4 / qwen3 / qwen2 / llama, etc.); download blocked.",
            )
        )


#: Hub tags that describe packaging or licensing rather than an architecture.
_NON_ARCH_TAGS = frozenset({
    "mlx", "safetensors", "gguf", "transformers", "pytorch", "text-generation",
    "conversational", "quantized", "4bit", "8bit", "2bit", "6bit", "chat",
    "vision-language-model", "image-text-to-text", "endpoints_compatible",
})


def _guess_model_type(tags: List[str]) -> str:
    """
    The architecture tag out of a hub tag list.

    The hub mixes `model_type` values ("qwen3_5", "gemma4") in with packaging and
    licence tags and gives no way to ask for just the former, so the shape of the
    value is what identifies it: no namespace separator, not a known packaging
    word, and not a bare region/licence marker.
    """
    for tag in tags:
        low = tag.lower()
        if ":" in low or "-" in low or low in _NON_ARCH_TAGS:
            continue
        if any(ch.isdigit() for ch in low) or "_" in low:
            return tag
    return ""


def search_models(query: str, channel: DownloadChannel, limit: int = 24) -> List[Dict[str, Any]]:
    """Look up MLX repos on a channel so users need not leave the studio to find an id."""
    q = (query or "").strip()
    if not q:
        return []
    try:
        if channel.kind == "modelscope":
            body = json.dumps(
                {
                    "Name": q,
                    "PageSize": int(limit),
                    "PageNumber": 1,
                    "SortBy": "Default",
                    "Target": "",
                    "SingleCriterion": [],
                },
                ensure_ascii=False,
            ).encode("utf-8")
            payload = _get_json(
                f"{channel.endpoint}/api/v1/dolphin/models", channel, method="PUT", data=body
            )
            items = ((payload.get("Data") or {}).get("Model") or {}).get("Models") or []
            out = []
            for it in items:
                org, name = str(it.get("Path") or ""), str(it.get("Name") or "")
                if not org or not name:
                    continue
                libs = [str(x).lower() for x in (it.get("Libraries") or [])]
                out.append({
                    "repo_id": f"{org}/{name}",
                    "downloads": int(it.get("Downloads") or 0),
                    "likes": int(it.get("Stars") or 0),
                    "model_type": ", ".join(str(x) for x in (it.get("ModelType") or [])),
                    "mlx": "mlx" in libs,
                })
            return out

        def _hf(extra: str) -> List[Dict[str, Any]]:
            url = (
                f"{channel.endpoint}/api/models?search={urllib.parse.quote(q)}"
                f"&limit={int(limit)}&sort=downloads&direction=-1{extra}"
            )
            rows = _get_json(url, channel) or []
            out = []
            for r in rows:
                repo = str(r.get("id") or "")
                if not repo:
                    continue
                tags = [str(t) for t in (r.get("tags") or [])]
                out.append({
                    "repo_id": repo,
                    "downloads": int(r.get("downloads") or 0),
                    "likes": int(r.get("likes") or 0),
                    "model_type": _guess_model_type(tags),
                    "mlx": "mlx" in tags or "safetensors" in tags,
                })
            return out

        found = _hf("&filter=mlx")
        return found or _hf("")
    except Exception as exc:
        raise ValueError(_human_net_error(exc, channel)) from exc


# ---------------------------------------------------------------------------
# Destination roots
# ---------------------------------------------------------------------------

def _is_hub_internal(path: Path) -> bool:
    """
    True for the innards of a Hugging Face cache entry.

    ``~/.cache/huggingface/hub/models--org--repo/snapshots/<sha>`` is a real model
    directory, but its *parent* is cache bookkeeping that nothing should be
    downloaded into. The cache root itself stays eligible.
    """
    parts = path.parts
    return "snapshots" in parts or any(p.startswith("models--") for p in parts)


def download_roots(extra_roots: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """
    Writable directories a download may land in.

    Three sources, in priority order: ``data_dir()/models`` (created on demand,
    and the only location guaranteed writable on a read-only ``.app`` install),
    the ordinary model-scan roots, and ``extra_roots`` — the directories the
    user's *existing* models already sit in. That last source matters because a
    registry full of models on an external volume says far more about where the
    next 15 GB should go than the system disk does.
    """
    primary = runtime_paths.data_dir() / "models"
    try:
        primary.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass

    extras: List[Path] = []
    for raw in extra_roots or []:
        cand = Path(os.path.expanduser(str(raw)))
        if cand.is_dir() and not _is_hub_internal(cand):
            extras.append(cand)

    out: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for path in [primary, *runtime_paths.model_dirs(), *extras]:
        try:
            resolved = path.resolve()
        except OSError:
            continue
        key = str(resolved)
        if key in seen or not resolved.is_dir():
            continue
        seen.add(key)
        usable = os.access(key, os.W_OK)
        free_gb = 0.0
        try:
            free_gb = round(shutil.disk_usage(key).free / (1024 ** 3), 1)
        except OSError:
            usable = False
        out.append({
            "path": key,
            "writable": usable,
            "free_gb": free_gb,
            "is_default": key == str(primary.resolve()),
        })
    return [r for r in out if r["writable"]] + [r for r in out if not r["writable"]]


def default_download_root() -> str:
    roots = [r for r in download_roots() if r["writable"]]
    for r in roots:
        if r["is_default"]:
            return str(r["path"])
    if roots:
        return str(roots[0]["path"])
    return str(runtime_paths.data_dir() / "models")


def _validate_root(raw: Optional[str]) -> Path:
    chosen = (raw or "").strip() or default_download_root()
    root = Path(os.path.expanduser(chosen))
    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ValueError(L(f"保存目录不可创建：{root}（{exc}）", f"Cannot create the save directory: {root} ({exc})")) from exc
    if not os.access(root, os.W_OK):
        raise ValueError(L(f"保存目录没有写入权限：{root}", f"The save directory is not writable: {root}"))
    return root.resolve()


def safe_dir_name(raw: str) -> str:
    """A model directory name that is safe on every supported filesystem."""
    name = (raw or "").strip().replace("\\", "/").rsplit("/", 1)[-1]
    cleaned = "".join(c if (c.isalnum() or c in "._-+") else "-" for c in name).strip(".-")
    if not cleaned:
        raise ValueError(
            L(
                f"无法从「{raw}」推导出合法的本地目录名，请手动指定名称。",
                f"Cannot derive a valid local directory name from “{raw}”; please give a name.",
            )
        )
    return cleaned[:120]


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------

class _RegistryLike(Protocol):
    def add_downloaded_model_path(self, abs_path: str) -> Any: ...


@dataclass
class DownloadJob:
    job_id: str
    repo_id: str
    name: str
    channel_id: str
    channel_label: str
    endpoint: str
    revision: str
    subfolder: str
    dest_root: str
    dest_path: str
    stage_path: str
    activate: bool = False
    status: str = "queued"  # queued|probing|downloading|installing|done|error|cancelled
    message: str = ""
    error: str = ""
    total_bytes: int = 0
    done_bytes: int = 0
    files_total: int = 0
    files_done: int = 0
    current_file: str = ""
    speed_bps: float = 0.0
    model_id: str = ""
    model_type: str = ""
    warnings: List[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    finished_at: float = 0.0

    @property
    def terminal(self) -> bool:
        return self.status in ("done", "error", "cancelled")

    def to_dict(self) -> Dict[str, Any]:
        total = max(int(self.total_bytes), 0)
        done = max(int(self.done_bytes), 0)
        pct = round(min(done / total, 1.0) * 100, 1) if total > 0 else (100.0 if self.status == "done" else 0.0)
        eta = 0.0
        if self.status == "downloading" and self.speed_bps > 1024 and total > done:
            eta = round((total - done) / self.speed_bps, 0)
        return {
            "job_id": self.job_id,
            "repo_id": self.repo_id,
            "name": self.name,
            "channel_id": self.channel_id,
            "channel_label": self.channel_label,
            "dest_root": self.dest_root,
            "dest_path": self.dest_path,
            "activate": self.activate,
            "status": self.status,
            "message": self.message,
            "error": self.error,
            "total_bytes": total,
            "done_bytes": done,
            "total_gb": round(total / (1024 ** 3), 2),
            "done_gb": round(done / (1024 ** 3), 2),
            "percent": pct,
            "files_total": self.files_total,
            "files_done": self.files_done,
            "current_file": self.current_file,
            "speed_mbps": round(self.speed_bps / (1024 ** 2), 2),
            "eta_seconds": eta,
            "model_id": self.model_id,
            "model_type": self.model_type,
            "warnings": list(self.warnings),
            "terminal": self.terminal,
            "created_at": self.created_at,
            "finished_at": self.finished_at,
        }


class DownloadManager:
    """
    Background, cancellable, resumable transfers that end in a registered model.

    Activation is deliberately *not* performed here. A finished job only reports
    ``activate`` back to the caller: loading weights touches Metal and must happen
    on the event loop under the server's ``gpu_lock``, never on a download thread.
    """

    def __init__(self, registry: _RegistryLike) -> None:
        self._registry = registry
        #: Guards every mutation of a `DownloadJob`. Public because the progress
        #: reporter runs on download threads and shares this one lock discipline.
        self.state_lock = threading.RLock()
        self._lock = self.state_lock
        self._jobs: Dict[str, DownloadJob] = {}
        self._cancels: Dict[str, threading.Event] = {}
        self._threads: Dict[str, threading.Thread] = {}
        #: Destination roots used in this process. A custom directory is not a
        #: model-scan root, so without this its unfinished transfers would be
        #: invisible to `resumable()` even while the studio stays open.
        self._roots: set[str] = set()

    # -- introspection -----------------------------------------------------
    def jobs(self) -> List[Dict[str, Any]]:
        with self._lock:
            ordered = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
            return [j.to_dict() for j in ordered]

    def active_count(self) -> int:
        with self._lock:
            return sum(1 for j in self._jobs.values() if not j.terminal)

    def get(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.to_dict() if job else None

    def clear_finished(self) -> int:
        with self._lock:
            gone = [jid for jid, j in self._jobs.items() if j.terminal]
            for jid in gone:
                self._jobs.pop(jid, None)
                self._cancels.pop(jid, None)
                self._threads.pop(jid, None)
            return len(gone)

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            ev = self._cancels.get(job_id)
            if job is None or job.terminal or ev is None:
                return False
            job.message = L("正在停止…（已下载的分片会保留，可稍后续传）", "Stopping… (downloaded parts are kept for resuming later)")
        ev.set()
        return True

    # -- resumable leftovers ----------------------------------------------
    def resumable(self) -> List[Dict[str, Any]]:
        """
        Unfinished transfers found on disk, so a restart can continue a 15 GB pull.

        Each staging directory carries the manifest it was created with; a stale
        one whose model has since been installed is reported as ``stale`` instead
        of being silently deleted. Restarting a transfer is what actually resumes
        it — the parts are picked up by size — so this list is discovery only.
        """
        out: List[Dict[str, Any]] = []
        scan: List[str] = [r["path"] for r in download_roots()]
        with self.state_lock:
            scan += sorted(self._roots)
        seen_roots: set[str] = set()
        for path in scan:
            if path in seen_roots:
                continue
            seen_roots.add(path)
            stage_root = Path(path) / STAGING_DIR_NAME
            if not stage_root.is_dir():
                continue
            for entry in sorted(stage_root.iterdir()):
                manifest = entry / MANIFEST_NAME
                if not entry.is_dir() or not manifest.is_file():
                    continue
                try:
                    data = json.loads(manifest.read_text(encoding="utf-8"))
                except Exception:
                    continue
                have = sum(
                    p.stat().st_size
                    for p in entry.rglob("*")
                    if p.is_file() and p.name != MANIFEST_NAME
                )
                total = int(data.get("total_bytes") or 0)
                out.append({
                    "name": str(data.get("name") or entry.name),
                    "repo_id": str(data.get("repo_id") or ""),
                    "channel_id": str(data.get("channel_id") or "hf"),
                    "dest_root": str(data.get("dest_root") or path),
                    "stage_path": str(entry),
                    "total_gb": round(total / (1024 ** 3), 2),
                    "done_gb": round(have / (1024 ** 3), 2),
                    "percent": round(min(have / total, 1.0) * 100, 1) if total else 0.0,
                    "stale": (Path(str(data.get("dest_root") or path)) / str(data.get("name") or "")
                              / "config.json").is_file(),
                })
        return out

    @staticmethod
    def discard_staging(stage_path: str) -> bool:
        """Delete one staging directory. Only ever a ``.neuro_downloads`` child."""
        target = Path(os.path.expanduser((stage_path or "").strip())).resolve()
        if target.parent.name != STAGING_DIR_NAME or not (target / MANIFEST_NAME).is_file():
            raise ValueError(
                L(
                    f"只能清理 {STAGING_DIR_NAME} 下的未完成下载目录：{target}",
                    f"Only unfinished download directories under {STAGING_DIR_NAME} can be cleaned: {target}",
                )
            )
        shutil.rmtree(target, ignore_errors=True)
        return not target.exists()

    # -- starting ----------------------------------------------------------
    def start(
        self,
        *,
        repo_id: str,
        channel: DownloadChannel,
        dest_root: Optional[str] = None,
        name: Optional[str] = None,
        activate: bool = False,
        revision: Optional[str] = None,
        subfolder: str = "",
    ) -> DownloadJob:
        if self.active_count() >= _MAX_ACTIVE_JOBS:
            raise ValueError(
                L(
                    f"已有 {self.active_count()} 个下载任务在进行中（上限 {_MAX_ACTIVE_JOBS} 个），"
                    "请等待或先停止其中一个。",
                    f"{self.active_count()} downloads are already running (limit {_MAX_ACTIVE_JOBS}); "
                    "wait or stop one first.",
                )
            )
        repo = normalize_repo_id(repo_id)
        root = _validate_root(dest_root)
        local_name = safe_dir_name(name or repo.rsplit("/", 1)[-1])
        dest = root / local_name

        # The one hard guarantee: an already-configured model is never overwritten.
        if (dest / "config.json").is_file():
            raise ValueError(
                L(
                    f"目标目录已存在同名模型「{local_name}」：{dest}\n"
                    "为保护已配置好的本地模型，下载不会覆盖它。如需重新下载请改用其它名称。",
                    f"The target directory already has a model named “{local_name}”: {dest}\n"
                    "To protect configured local models the download will not overwrite it. Use another name to download again.",
                )
            )
        if dest.exists() and any(dest.iterdir()):
            raise ValueError(L(f"目标目录已存在且非空：{dest}，请改用其它名称。", f"The target directory exists and is not empty: {dest}; use another name."))

        with self._lock:
            for job in self._jobs.values():
                if not job.terminal and job.dest_path == str(dest):
                    raise ValueError(L(f"该目标目录已有下载任务在进行中：{dest}", f"A download into this directory is already running: {dest}"))

        stage = root / STAGING_DIR_NAME / local_name
        job = DownloadJob(
            job_id=f"dl_{uuid.uuid4().hex[:12]}",
            repo_id=repo,
            name=local_name,
            channel_id=channel.channel_id,
            channel_label=channel.label,
            endpoint=channel.endpoint,
            revision=(revision or "").strip() or default_revision(channel),
            subfolder=subfolder or "",
            dest_root=str(root),
            dest_path=str(dest),
            stage_path=str(stage),
            activate=bool(activate),
            message=L("排队中…", "Queued…"),
        )
        cancel = threading.Event()
        thread = threading.Thread(
            target=self._run, args=(job, channel, cancel), name=f"neuro-dl-{job.job_id}", daemon=True
        )
        with self._lock:
            self._jobs[job.job_id] = job
            self._cancels[job.job_id] = cancel
            self._threads[job.job_id] = thread
            self._roots.add(str(root))
        thread.start()
        return job

    # -- worker ------------------------------------------------------------
    def _run(self, job: DownloadJob, channel: DownloadChannel, cancel: threading.Event) -> None:
        stage = Path(job.stage_path)
        try:
            with self._lock:
                job.status = "probing"
                job.message = L(f"正在从 {channel.label} 读取仓库文件清单…", f"Reading the repo file list from {channel.label}…")

            probe = probe_repo(
                job.repo_id, channel, revision=job.revision, subfolder=job.subfolder
            )
            check_supported(probe)

            with self._lock:
                job.revision = probe.revision
                job.subfolder = probe.subfolder
                job.files_total = len(probe.files)
                job.total_bytes = probe.total_bytes
                job.model_type = probe.model_type
                job.warnings = list(probe.warnings)
                job.status = "downloading"
                job.message = L(
                    f"开始下载 {len(probe.files)} 个文件（{probe.size_gb} GB）",
                    f"Downloading {len(probe.files)} files ({probe.size_gb} GB)",
                )

            stage.mkdir(parents=True, exist_ok=True)
            self._write_manifest(job, probe)
            self._transfer(job, channel, probe, cancel)

            if cancel.is_set():
                self._finish(
                    job,
                    "cancelled",
                    L("已停止，分片保留在暂存目录，可随时续传。", "Stopped; parts are kept in the staging directory to resume any time."),
                )
                return

            with self._lock:
                job.status = "installing"
                job.message = L("校验完成，正在装入模型目录…", "Verified; installing into the model directory…")
            self._install(job, stage)

            reg = self._registry.add_downloaded_model_path(job.dest_path)
            with self._lock:
                job.model_id = getattr(reg, "model_id", "") or job.name
                job.model_type = getattr(reg, "model_type", "") or job.model_type
            self._finish(job, "done", L(f"下载完成并已加入模型列表：{job.name}", f"Downloaded and added to the model list: {job.name}"))
        except Exception as exc:  # noqa: BLE001 - every failure must reach the UI
            detail = str(exc) or f"{type(exc).__name__}"
            self._finish(job, "error", "", error=detail)

    def _finish(self, job: DownloadJob, status: str, message: str, error: str = "") -> None:
        with self._lock:
            job.status = status
            job.message = message
            job.error = error
            job.finished_at = time.time()
            job.speed_bps = 0.0
            job.current_file = ""

    def _write_manifest(self, job: DownloadJob, probe: RepoProbe) -> None:
        payload = {
            "name": job.name,
            "repo_id": job.repo_id,
            "channel_id": job.channel_id,
            "endpoint": job.endpoint,
            "revision": job.revision,
            "subfolder": job.subfolder,
            "dest_root": job.dest_root,
            "total_bytes": probe.total_bytes,
            "files": [asdict(f) for f in probe.files],
            "created_at": job.created_at,
        }
        from .payloads import atomic_write_json

        atomic_write_json(Path(job.stage_path) / MANIFEST_NAME, payload)

    def _transfer(
        self,
        job: DownloadJob,
        channel: DownloadChannel,
        probe: RepoProbe,
        cancel: threading.Event,
    ) -> None:
        stage = Path(job.stage_path)
        prefix = f"{probe.subfolder}/" if probe.subfolder else ""
        pending: List[Tuple[RemoteFile, Path]] = []
        preloaded = 0

        for remote in probe.files:
            local = stage / remote.path[len(prefix):]
            if local.is_file() and remote.size > 0 and local.stat().st_size == remote.size:
                preloaded += remote.size
                with self._lock:
                    job.files_done += 1
                continue
            pending.append((remote, local))

        with self._lock:
            job.done_bytes = preloaded

        progress = _Progress(self, job, preloaded)
        errors: List[str] = []
        err_lock = threading.Lock()

        def _one(item: Tuple[RemoteFile, Path]) -> None:
            remote, local = item
            if cancel.is_set():
                return
            try:
                with self._lock:
                    job.current_file = remote.path.rsplit("/", 1)[-1]
                self._fetch_file(job, channel, remote, local, progress, cancel)
                with self._lock:
                    job.files_done += 1
            except Exception as exc:  # noqa: BLE001
                with err_lock:
                    errors.append(f"{remote.path}: {_human_net_error(exc, channel)}")
                cancel.set()

        # Small sidecars first: a repo whose config is already broken fails in a
        # second instead of after the first multi-GB shard.
        pending.sort(key=lambda it: it[0].size)
        workers = max(1, min(_FILE_WORKERS, len(pending)))
        if pending:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="neuro-dlf") as pool:
                list(pool.map(_one, pending))

        if errors:
            raise ValueError(
                L("下载失败：", "Download failed: ")
                + errors[0]
                + (L(f"（另有 {len(errors) - 1} 个文件失败）", f" ({len(errors) - 1} more files failed)") if len(errors) > 1 else "")
            )

    def _fetch_file(
        self,
        job: DownloadJob,
        channel: DownloadChannel,
        remote: RemoteFile,
        local: Path,
        progress: "_Progress",
        cancel: threading.Event,
    ) -> None:
        local.parent.mkdir(parents=True, exist_ok=True)
        part = local.with_name(local.name + ".part")
        have = part.stat().st_size if part.is_file() else 0
        if remote.size > 0 and have > remote.size:
            part.unlink(missing_ok=True)
            have = 0

        url = file_url(job.repo_id, channel, job.revision, remote.path)
        headers = {"Range": f"bytes={have}-"} if have > 0 else None
        last_err: Optional[BaseException] = None

        for attempt in range(3):
            if cancel.is_set():
                return
            try:
                with _request(url, channel, extra_headers=headers) as resp:
                    # A mirror that ignores `Range` answers 200 with the whole
                    # file; appending to it would corrupt the shard, so restart.
                    resumed = getattr(resp, "status", 200) == 206 and have > 0
                    if have > 0 and not resumed:
                        part.unlink(missing_ok=True)
                        have = 0
                    progress.bump(remote.path, have)
                    with open(part, "ab" if resumed else "wb") as fh:
                        while True:
                            if cancel.is_set():
                                return
                            chunk = resp.read(_CHUNK)
                            if not chunk:
                                break
                            fh.write(chunk)
                            have += len(chunk)
                            progress.bump(remote.path, have)
                last_err = None
                break
            except Exception as exc:  # noqa: BLE001 - retried, then surfaced
                last_err = exc
                have = part.stat().st_size if part.is_file() else 0
                headers = {"Range": f"bytes={have}-"} if have > 0 else None
                if attempt < 2 and not cancel.is_set():
                    time.sleep(1.5 * (attempt + 1))
        if last_err is not None:
            raise last_err
        if cancel.is_set():
            return

        got = part.stat().st_size if part.is_file() else 0
        if remote.size > 0 and got != remote.size:
            raise ValueError(L(f"文件大小校验不符（期望 {remote.size}，实到 {got}）", f"File size mismatch (expected {remote.size}, got {got})"))
        progress.bump(remote.path, got)
        part.rename(local)

    def _install(self, job: DownloadJob, stage: Path) -> None:
        """Move the verified staging tree into place as one filesystem rename."""
        (stage / MANIFEST_NAME).unlink(missing_ok=True)
        for leftover in stage.rglob("*.part"):
            leftover.unlink(missing_ok=True)
        if not (stage / "config.json").is_file():
            raise ValueError(L(f"暂存目录缺少 config.json，拒绝装入：{stage}", f"The staging directory has no config.json; refusing to install: {stage}"))

        dest = Path(job.dest_path)
        if (dest / "config.json").is_file():
            raise ValueError(
                L(
                    f"目标目录在下载期间出现了同名模型，已放弃装入以保护现有权重：{dest}",
                    f"A same-name model appeared in the target directory during download; install abandoned to protect existing weights: {dest}",
                )
            )
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            if any(dest.iterdir()):
                raise ValueError(L(f"目标目录已存在且非空，已放弃装入：{dest}", f"The target directory exists and is not empty; install abandoned: {dest}"))
            dest.rmdir()
        shutil.move(str(stage), str(dest))


class _Progress:
    """
    Shared byte counter with a 2-second moving speed estimate.

    Callers report each file's *absolute* byte count rather than a delta, so a
    retried or range-resumed file corrects its own contribution instead of
    double-counting the bytes it had already credited.
    """

    def __init__(self, manager: DownloadManager, job: DownloadJob, base: int) -> None:
        self._manager = manager
        self._job = job
        self._lock = threading.Lock()
        self._total = base
        self._credited: Dict[str, int] = {}
        self._mark_t = time.monotonic()
        self._mark_b = base

    def bump(self, rel_path: str, file_bytes: int) -> None:
        """Record that ``rel_path`` now holds ``file_bytes`` bytes on disk."""
        with self._lock:
            self._total += file_bytes - self._credited.get(rel_path, 0)
            self._credited[rel_path] = file_bytes
            self._publish_locked()

    def _publish_locked(self) -> None:
        total = max(self._total, 0)
        now = time.monotonic()
        dt = now - self._mark_t
        speed: Optional[float] = None
        if dt >= 2.0:
            speed = max(0.0, (total - self._mark_b) / dt)
            self._mark_t, self._mark_b = now, total
        job = self._job
        with self._manager.state_lock:
            job.done_bytes = total
            if speed is not None:
                job.speed_bps = speed if job.speed_bps <= 0 else (job.speed_bps * 0.4 + speed * 0.6)


def catalog_payload(installed_paths: Dict[str, str]) -> List[Dict[str, Any]]:
    """
    The catalog as the UI needs it, with each entry marked installed or not.

    ``installed_paths`` maps a lowercased directory basename to its absolute path,
    which is how an entry already present on disk (including the built-in default
    model) is shown as installed instead of offered for download again.
    """
    out: List[Dict[str, Any]] = []
    for entry in CATALOG:
        here = installed_paths.get(entry.name.lower(), "")
        row = asdict(entry)
        row["installed"] = bool(here)
        row["installed_path"] = here
        row["arch_label"] = _arch_label(entry)
        out.append(row)
    return out


def _arch_label(entry: CatalogEntry) -> str:
    try:
        from .model_registry import classify_model_family

        return classify_model_family(entry.model_type, entry.model_type, entry.is_moe)[1]
    except Exception:
        return entry.model_type
