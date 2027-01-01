"""
Local MLX Model Registry, Validator & Strict Single-Model Hot-Swap Manager.

Discovers local MLX models (`Qwen3.5/3.8`, `Gemma 4` Dense & MoE, `Qwen3`, `Qwen2`,
`Gemma 3`), lets the user register custom model directories by absolute path, and
guarantees only ONE model ever resides in unified memory at a time while switching.

Two things differ from the legacy version, both about not baking one machine's
layout into the program:

  * model search roots come from :mod:`runtime_paths` (binary-adjacent ``models/``,
    the per-user data dir, LM Studio and Hugging Face caches, plus anything in
    ``$NEURO_MODEL_DIRS``) instead of a hardcoded ``/Volumes/...`` path;
  * supported ``model_type`` detection no longer globs ``mlx_lm/models/*.py``.
    Under PyInstaller those modules live inside the ``PYZ`` archive with no ``.py``
    files on disk, so the glob returns nothing and every model gets rejected as
    unsupported. :func:`pkgutil.iter_modules` reads the frozen importer correctly,
    and a static whitelist covers the case where even that comes back empty.
"""

from __future__ import annotations

import dataclasses
import glob
import json
import os
import pkgutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlx_lm

from . import runtime_paths
from .platform_compat import atomic_replace
from .ui_i18n import L

DEFAULT_QWEN9B_ID = "Qwen3.5-9B-4bit"


def _resolve_default_qwen9b() -> str:
    """Locate the built-in default model across the configured search roots."""
    for root in runtime_paths.model_dirs():
        candidate = root / DEFAULT_QWEN9B_ID
        if (candidate / "config.json").is_file():
            return str(candidate.resolve())
    # Not installed yet: report where it is expected so the UI can guide the user
    # to drop weights there (or register another path) instead of crashing.
    return str(runtime_paths.data_dir() / "models" / DEFAULT_QWEN9B_ID)


DEFAULT_QWEN9B_PATH = _resolve_default_qwen9b()


def model_scan_patterns() -> Tuple[str, ...]:
    """
    Glob patterns for auto-discovery, one and two levels deep under each root.

    Two levels covers the ``<cache>/<org>/<repo>`` layout that LM Studio and the
    Hugging Face hub both use.
    """
    patterns: List[str] = []
    for root in runtime_paths.model_dirs():
        patterns.append(str(root / "*"))
        patterns.append(str(root / "*" / "*"))
    return tuple(patterns)

#Unsupported VLM-only wrappers whose inner text stack cannot run text-only causal LM cleanly
EXCLUDED_MODEL_TYPES = frozenset({"minicpmv4_6", "qwen3_vl", "qwen2_vl"})


@dataclass
class RegisteredModel:
    model_id: str
    name: str
    path: str
    model_type: str
    text_model_type: str
    family: str  # "qwen3_5" | "gemma4" | "standard_fa"
    arch_label: str
    num_layers: int
    hidden_size: int
    disk_gb: float
    is_moe: bool = False
    source: str = "discovered"  # "builtin" | "discovered" | "custom" | "downloaded"
    added_at: float = 0.0


#: Last-resort whitelist if neither the frozen importer nor the filesystem can
#: enumerate `mlx_lm.models`. Rejecting every model would be far worse than
#: letting a genuinely unsupported one through to `mlx_lm.load`, which raises a
#: precise error of its own.
_FALLBACK_MODEL_TYPES = frozenset({
    "qwen3_5", "qwen3_5_moe", "qwen3_8", "qwen3_8_moe", "qwen3", "qwen3_moe", "qwen2", "qwen2_moe",
    "gemma4", "gemma4_text", "gemma4_unified", "gemma3", "gemma3_text", "gemma2",
    "llama", "mistral", "mixtral", "phi", "phi3", "phimoe", "gpt_oss",
    "deepseek_v2", "deepseek_v3", "glm4", "glm4_moe", "cohere", "cohere2",
    "prism_hadamard_qwen35", "olmo2", "granite", "internlm3", "minicpm",
})

_supported_types_cache: Optional[set[str]] = None


def _mlx_supported_model_types() -> set[str]:
    """
    Enumerate the `model_type` values this `mlx_lm` build can load.

    `pkgutil.iter_modules` goes through the import system, so it works both from a
    normal site-packages install and from a PyInstaller `PYZ` archive where the
    `.py` files do not exist on disk. The filesystem glob stays as a secondary
    source only.
    """
    global _supported_types_cache
    if _supported_types_cache is not None:
        return _supported_types_cache

    types: set[str] = set()
    try:
        import mlx_lm.models as _models

        types.update(
            m.name for m in pkgutil.iter_modules(_models.__path__)
            if not m.name.startswith("_")
        )
    except Exception:
        pass

    models_dir = Path(mlx_lm.__file__).resolve().parent / "models"
    if models_dir.is_dir():
        types.update(
            p.stem for p in models_dir.glob("*.py") if not p.name.startswith("_")
        )

    try:
        from mlx_lm.utils import MODEL_REMAPPING

        types.update(MODEL_REMAPPING.keys())
    except Exception:
        pass

    if not types:
        types = set(_FALLBACK_MODEL_TYPES)
    _supported_types_cache = types
    return types


def _resolve_lmstudio_hub_dir(norm_path: str) -> Optional[str]:
    """
    If `norm_path` is an LM Studio Hub metadata directory (containing `manifest.json`
    without `.safetensors`), resolve it to the matching local MLX `.safetensors`
    model directory in local LM Studio cache roots.
    """
    manifest_p = os.path.join(norm_path, "manifest.json")
    if not os.path.isfile(manifest_p):
        return None
    try:
        data = json.loads(Path(manifest_p).read_text(encoding="utf-8"))
    except Exception:
        return None

    candidates: List[Tuple[str, str]] = []
    for dep in data.get("dependencies", []):
        if not isinstance(dep, dict):
            continue
        for src in dep.get("sources", []):
            if isinstance(src, dict) and src.get("user") and src.get("repo"):
                candidates.append((str(src["user"]), str(src["repo"])))

    if not candidates:
        return None

    # Prefer MLX / non-GGUF repos first
    candidates.sort(
        key=lambda ur: (
            0 if ("mlx" in ur[1].lower() or "mlx" in ur[0].lower()) else 1,
            1 if "gguf" in ur[1].lower() else 0,
        )
    )
    cache_roots = [str(root) for root in runtime_paths.model_dirs()]
    for user, repo in candidates:
        for root in cache_roots:
            cand_dir = os.path.join(root, user, repo)
            if (
                os.path.isdir(cand_dir)
                and os.path.isfile(os.path.join(cand_dir, "config.json"))
                and glob.glob(os.path.join(cand_dir, "*.safetensors"))
            ):
                return os.path.abspath(cand_dir)
    return None


def classify_model_family(
    model_type: str, text_model_type: str, is_moe: bool
) -> Tuple[str, str]:
    mt = (model_type or "").lower()
    tt = (text_model_type or mt).lower()
    if mt == "prism_hadamard_qwen35":
        moe_tag = " · MoE" if is_moe else ""
        return (
            "qwen3_5",
            f"Prism Hadamard 2-bit · Qwen3.5/3.8 线性GDN+全注意力混合突触{moe_tag}",
        )
    if mt in ("qwen3_5", "qwen3_5_moe", "qwen3_8", "qwen3_8_moe") or tt.startswith(("qwen3_5", "qwen3_8")):
        moe_tag = " · MoE" if is_moe else ""
        return "qwen3_5", f"Qwen3.5/3.8 线性GDN+全注意力混合突触{moe_tag}"
    if mt in ("gemma4", "gemma4_text", "gemma4_unified") or tt.startswith("gemma4"):
        moe_tag = " · 128专家MoE" if is_moe else ""
        return "gemma4", f"Gemma 4 原生全注意力+Layer-5漏斗突触{moe_tag}"
    if mt == "gpt_oss":
        return "standard_fa", "OpenAI GPT-OSS 混合滑窗+全注意力MoE突触"
    moe_tag = " · MoE" if is_moe else ""
    return "standard_fa", f"标准 Transformer 全注意力突触 ({mt}{moe_tag})"


def inspect_mlx_model_dir(
    raw_path: str, source: str = "discovered"
) -> RegisteredModel:
    """
    Validate that `raw_path` is a loadable local MLX model directory containing
    `config.json` and `.safetensors` weights supported by `mlx_lm`.
    Raises `ValueError` with a user-friendly Chinese diagnostic if invalid.
    """
    clean = (raw_path or "").strip()
    if not clean:
        raise ValueError(
            L(
                "模型路径不能为空，请输入本地 MLX 模型目录的绝对路径。",
                "The model path cannot be empty; enter the absolute path of a local MLX model directory.",
            )
        )

    norm_path = os.path.abspath(os.path.expanduser(clean))
    if not os.path.exists(norm_path):
        raise ValueError(L(f"路径不存在：{norm_path}", f"Path does not exist: {norm_path}"))

    if os.path.isfile(norm_path):
        if norm_path.lower().endswith(".gguf"):
            raise ValueError(
                L(
                    "检测到 .gguf 文件：类脑突触直连引擎需要在 Apple Silicon 上直接操控 MLX "
                    "神经网络层权重张量（.safetensors 目录），不支持黑盒 GGUF 单文件。请选择本地 MLX 模型文件夹路径。",
                    "That is a .gguf file. The synaptic engine works directly on MLX layer weight tensors on Apple Silicon "
                    "(a .safetensors directory) and does not support single GGUF files. Pick a local MLX model folder.",
                )
            )
        norm_path = os.path.dirname(norm_path)

    if not os.path.isdir(norm_path):
        raise ValueError(L(f"不是有效的模型文件夹：{norm_path}", f"Not a valid model folder: {norm_path}"))

    gguf_files = glob.glob(os.path.join(norm_path, "*.gguf"))
    st_files = glob.glob(os.path.join(norm_path, "model*.safetensors")) or glob.glob(
        os.path.join(norm_path, "*.safetensors")
    )
    cfg_path = os.path.join(norm_path, "config.json")

    if not st_files and not gguf_files:
        resolved_hub = _resolve_lmstudio_hub_dir(norm_path)
        if resolved_hub:
            norm_path = resolved_hub
            gguf_files = glob.glob(os.path.join(norm_path, "*.gguf"))
            st_files = glob.glob(
                os.path.join(norm_path, "model*.safetensors")
            ) or glob.glob(os.path.join(norm_path, "*.safetensors"))
            cfg_path = os.path.join(norm_path, "config.json")

    if not st_files:
        if gguf_files:
            raise ValueError(
                L(
                    f"目录「{os.path.basename(norm_path)}」仅包含 GGUF 文件，缺少 MLX .safetensors 权重与 config.json。"
                    "请选择带 MLX 标识的模型目录（如 Qwen3.5 / Qwen3.8-MLX / gemma-4-*-MLX）。",
                    f"Directory “{os.path.basename(norm_path)}” only has GGUF files and lacks MLX .safetensors weights and config.json. "
                    "Pick a directory marked MLX (e.g. Qwen3.5 / Qwen3.8-MLX / gemma-4-*-MLX).",
                )
            )
        raise ValueError(L(f"目录中未找到任何 .safetensors 权重文件：{norm_path}", f"No .safetensors weight files in the directory: {norm_path}"))

    if not os.path.exists(cfg_path):
        raise ValueError(L(f"目录中缺少 config.json 配置文件：{norm_path}", f"The directory has no config.json: {norm_path}"))

    try:
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    except Exception as exc:
        raise ValueError(L(f"解析 config.json 失败：{exc}", f"Failed to parse config.json: {exc}")) from exc

    model_type = str(cfg.get("model_type") or "").strip()
    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    text_model_type = str(tc.get("model_type") or model_type).strip()

    if model_type in EXCLUDED_MODEL_TYPES and source not in ("custom", "downloaded"):
        raise ValueError(L(f"纯视觉多模态包装类型 {model_type} 默认跳过自动挂载", f"Vision-only multimodal wrapper type {model_type} is skipped by default"))

    supported = _mlx_supported_model_types()
    if supported and model_type not in supported:
        raise ValueError(
            L(
                f"当前环境的 mlx_lm 暂不支持 model_type='{model_type}'（支持 qwen3_5 / gemma4 / qwen3 / qwen2 / llama 等）。",
                f"The installed mlx_lm does not support model_type='{model_type}' yet (supported: qwen3_5 / gemma4 / qwen3 / qwen2 / llama, etc.).",
            )
        )

    num_layers = int(tc.get("num_hidden_layers") or cfg.get("num_hidden_layers") or 0)
    hidden_size = int(tc.get("hidden_size") or cfg.get("hidden_size") or 0)
    if num_layers <= 0 or hidden_size <= 0:
        raise ValueError(L(f"config.json 缺少有效的层数或隐藏层维度信息：{norm_path}", f"config.json lacks a valid layer count or hidden size: {norm_path}"))

    is_moe = bool(
        tc.get("enable_moe_block")
        or tc.get("num_experts")
        or tc.get("num_local_experts")
        or "moe" in model_type.lower()
    )
    family, arch_label = classify_model_family(model_type, text_model_type, is_moe)
    disk_bytes = sum(os.path.getsize(p) for p in st_files if os.path.exists(p))
    disk_gb = round(disk_bytes / (1024**3), 2)

    base_name = os.path.basename(norm_path.rstrip("/"))
    return RegisteredModel(
        model_id=base_name,
        name=base_name,
        path=norm_path,
        model_type=model_type,
        text_model_type=text_model_type,
        family=family,
        arch_label=arch_label,
        num_layers=num_layers,
        hidden_size=hidden_size,
        disk_gb=disk_gb,
        is_moe=is_moe,
        source=source,
        added_at=time.time(),
    )


class LocalModelRegistry:
    """
    Persistent registry of initialized + user-added local MLX models.
    """

    PRIORITY_PREFIXES: Tuple[str, ...] = (
        "Qwen3.8-9B",
        "Qwen3.5-9B-4bit",
        "Qwen3.5-9B-MLX",
        "Qwen3.5-4B",
        "Ternary-Bonsai-2.5",
        "gemma-4-E4B",
        "gemma-4-12B",
        "gemma-4-26B-A4B",
        "gemma-4-31B",
        "gpt-oss-20b",
        "Qwen3.8-27B-ABLITERATED",
        "Qwen3.8-27B-AEON",
        "Qwen3.8-27B-Uncensored",
        "Ternary-Bonsai",
        "Bonsai-27B",
        "Qwen3.5-2B-MLX-4bit",
        "Qwen3.5-2B-MLX-8bit",
        "Qwen3.5-0.8B-MLX-4bit",
        "Qwen3.5-0.8B-MLX-8bit",
        "Qwen3-4B",
        "Qwen2.5-Coder",
        "gemma-3",
    )

    def __init__(self, state_dir: str | Path, initial_model_path: Optional[str] = None) -> None:
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.registry_file = self.state_dir / "models_registry.json"

        self.models: Dict[str, RegisteredModel] = {}
        self.custom_paths: List[str] = []
        #: Directories written by `model_downloader`. Kept apart from
        #: `custom_paths` only so the UI can still tell "I typed this path" from
        #: "the studio fetched this for me" after a restart.
        self.downloaded_paths: List[str] = []
        self.active_model_id: str = DEFAULT_QWEN9B_ID
        self.active_model_path: str = ""

        self._load_saved_custom_paths()
        self.refresh_local_models(initial_model_path=initial_model_path)

    def _load_saved_custom_paths(self) -> None:
        if not self.registry_file.exists():
            return
        try:
            data = json.loads(self.registry_file.read_text(encoding="utf-8"))
            saved_active = str(data.get("active_model_id") or "").strip()
            if saved_active:
                self.active_model_id = saved_active
            saved_active_path = str(data.get("active_model_path") or "").strip()
            if saved_active_path:
                self.active_model_path = saved_active_path
            self.custom_paths = [
                str(p) for p in data.get("custom_paths", []) if str(p).strip()
            ]
            # Absent from registries written before downloads existed.
            self.downloaded_paths = [
                str(p) for p in data.get("downloaded_paths", []) if str(p).strip()
            ]
        except Exception:
            self.custom_paths = []
            self.downloaded_paths = []

    def _save_registry(self) -> None:
        active_obj = self.models.get(self.active_model_id)
        if active_obj is not None:
            self.active_model_path = active_obj.path
        data = {
            "active_model_id": self.active_model_id,
            "active_model_path": self.active_model_path,
            "custom_paths": list(dict.fromkeys(self.custom_paths)),
            "downloaded_paths": list(dict.fromkeys(self.downloaded_paths)),
            "updated_at": time.time(),
        }
        tmp = self.registry_file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        atomic_replace(tmp, self.registry_file)

    def _register_obj(self, m: RegisteredModel) -> RegisteredModel:
        # Ensure unique model_id if two distinct directories ever share a basename
        cand_id = m.model_id
        if cand_id in self.models and self.models[cand_id].path != m.path:
            parent_slug = os.path.basename(os.path.dirname(m.path))
            cand_id = f"{parent_slug}__{m.model_id}"
            m.model_id = cand_id
            m.name = f"{m.name} ({parent_slug})"
        self.models[cand_id] = m
        return m

    def refresh_local_models(self, initial_model_path: Optional[str] = None) -> List[RegisteredModel]:
        seen_paths: set[str] = set()

        # 1) Default Qwen3.5-9B-4bit first
        if os.path.isdir(DEFAULT_QWEN9B_PATH):
            try:
                m0 = inspect_mlx_model_dir(DEFAULT_QWEN9B_PATH, source="builtin")
                self._register_obj(m0)
                seen_paths.add(m0.path)
            except ValueError:
                pass

        # 2) Initial CLI model path if different
        if initial_model_path:
            abs_init = os.path.abspath(os.path.expanduser(initial_model_path))
            if abs_init not in seen_paths and os.path.isdir(abs_init):
                try:
                    mi = inspect_mlx_model_dir(abs_init, source="builtin")
                    self._register_obj(mi)
                    seen_paths.add(mi.path)
                    self.active_model_id = mi.model_id
                except ValueError:
                    pass

        # 3) Auto-discover local MLX caches
        for pat in model_scan_patterns():
            for p in sorted(glob.glob(pat)):
                abs_p = os.path.abspath(p)
                if abs_p in seen_paths or not os.path.isdir(abs_p):
                    continue
                if not os.path.exists(os.path.join(abs_p, "config.json")):
                    continue
                try:
                    md = inspect_mlx_model_dir(abs_p, source="discovered")
                    self._register_obj(md)
                    seen_paths.add(md.path)
                except ValueError:
                    continue

        # 4) Weights fetched by the built-in downloader
        for dp in list(self.downloaded_paths):
            abs_dp = os.path.abspath(os.path.expanduser(dp))
            if abs_dp in seen_paths:
                for ex in self.models.values():
                    if ex.path == abs_dp and ex.source == "discovered":
                        ex.source = "downloaded"
                continue
            try:
                mdl = inspect_mlx_model_dir(abs_dp, source="downloaded")
                self._register_obj(mdl)
                seen_paths.add(mdl.path)
            except ValueError:
                continue

        # 5) User-registered custom absolute paths
        for cp in list(self.custom_paths):
            abs_cp = os.path.abspath(os.path.expanduser(cp))
            if abs_cp in seen_paths:
                # Upgrade source badge to custom if user explicitly added it
                for ex in self.models.values():
                    if ex.path == abs_cp and ex.source == "discovered":
                        ex.source = "custom"
                continue
            try:
                mc = inspect_mlx_model_dir(abs_cp, source="custom")
                self._register_obj(mc)
                seen_paths.add(mc.path)
            except ValueError:
                continue

        if initial_model_path:
            found = self.find_by_path_or_id(initial_model_path)
            if found:
                self.active_model_id = found.model_id

        self._save_registry()
        return self.list_models()

    def add_custom_model_path(self, abs_path: str) -> RegisteredModel:
        m = inspect_mlx_model_dir(abs_path, source="custom")
        for existing in self.models.values():
            if existing.path == m.path:
                if existing.source == "discovered":
                    existing.source = "custom"
                if m.path not in self.custom_paths:
                    self.custom_paths.append(m.path)
                    self._save_registry()
                return existing
        reg = self._register_obj(m)
        if reg.path not in self.custom_paths:
            self.custom_paths.append(reg.path)
        self._save_registry()
        return reg

    def add_downloaded_model_path(self, abs_path: str) -> RegisteredModel:
        """
        Register weights the built-in downloader just finished writing.

        Identical to :meth:`add_custom_model_path` except for the badge and which
        persisted list the path joins, so a model that was downloaded and a model
        whose path was typed in behave the same everywhere else — including
        :meth:`remove_model`, which still only forgets and never deletes.
        """
        m = inspect_mlx_model_dir(abs_path, source="downloaded")
        for existing in self.models.values():
            if existing.path == m.path:
                if existing.source in ("discovered", "custom"):
                    existing.source = "downloaded"
                if m.path not in self.downloaded_paths:
                    self.downloaded_paths.append(m.path)
                    self._save_registry()
                return existing
        reg = self._register_obj(m)
        if reg.path not in self.downloaded_paths:
            self.downloaded_paths.append(reg.path)
        self._save_registry()
        return reg

    def installed_dir_names(self) -> Dict[str, str]:
        """
        Lowercased directory basename -> absolute path, for every known model.

        The download catalog uses this to mark an entry as already installed, so
        a model that is on disk is never offered for download a second time.
        """
        return {os.path.basename(m.path).lower(): m.path for m in self.models.values()}

    def find_by_path_or_id(self, key: Optional[str]) -> Optional[RegisteredModel]:
        if not key:
            return None
        k = key.strip()
        if k in self.models:
            return self.models[k]
        abs_k = os.path.abspath(os.path.expanduser(k))
        for m in self.models.values():
            if m.path == abs_k or m.name == k:
                return m
        # If it's an on-disk path not yet in registry, inspect & register it seamlessly
        if os.path.isdir(abs_k) and os.path.exists(os.path.join(abs_k, "config.json")):
            try:
                return self.add_custom_model_path(abs_k)
            except ValueError:
                return None
        return None

    def remove_model(self, model_id: str) -> bool:
        """
        Forget a registered model. Nothing on disk is deleted.

        A path the user typed in is also dropped from ``custom_paths`` so the next
        refresh does not resurrect it; a model that merely sits in a scanned cache
        directory will legitimately come back on the next rescan.
        """
        m = self.models.pop(model_id, None)
        if m is None:
            return False
        self.custom_paths = [
            p
            for p in self.custom_paths
            if os.path.abspath(os.path.expanduser(p)) != m.path
        ]
        self.downloaded_paths = [
            p
            for p in self.downloaded_paths
            if os.path.abspath(os.path.expanduser(p)) != m.path
        ]
        if self.active_model_id == model_id:
            remaining = self.list_models()
            self.active_model_id = remaining[0].model_id if remaining else DEFAULT_QWEN9B_ID
        self._save_registry()
        return True

    def set_active_model(self, model_id: str) -> None:
        if model_id in self.models:
            self.active_model_id = model_id
            self.active_model_path = self.models[model_id].path
            self._save_registry()

    def _sort_rank(self, m: RegisteredModel) -> Tuple[int, int, str]:
        if m.source in ("custom", "downloaded") and not any(
            m.name.startswith(px) for px in self.PRIORITY_PREFIXES
        ):
            return (0, 0, m.name.lower())
        for idx, px in enumerate(self.PRIORITY_PREFIXES):
            if m.name.startswith(px):
                return (1, idx, m.name.lower())
        return (2, 0, m.name.lower())

    def list_models(self) -> List[RegisteredModel]:
        return sorted(self.models.values(), key=self._sort_rank)

    def to_api_list(self, active_model_path: Optional[str] = None) -> List[Dict[str, Any]]:
        abs_active = (
            os.path.abspath(active_model_path) if active_model_path else None
        )
        out = []
        for m in self.list_models():
            d = dataclasses.asdict(m)
            d["is_loaded"] = (
                (m.path == abs_active)
                if abs_active
                else (m.model_id == self.active_model_id)
            )
            out.append(d)
        return out
