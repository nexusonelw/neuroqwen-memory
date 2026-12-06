"""
NeuroQwen v9 — Subconscious Engram Memory Engine (MLX).

Zero BM25, zero RAG, zero embedding retrieval, zero top-k gate. Memories live as
persistent fast-weight matrices grafted into the model's own attention layers:
`PersistentGatedDeltaNet` across linear-attention layers and
`PersistentSynapticAttention` / `PersistentGemma4Attention` /
`PersistentStandardAttention` across full-attention layers. Recall is one forward
pass whose upper-layer attention mass *is* the retrieval signal.

Layering:
  `surgery.BioBrainEngine`            the substrate — model, graft, prompts, processors
  `engram_v9.SubconsciousEngramEngine` the engine — lobes, index, recall, chat
  `server`                             HTTP + studio UI
  `launcher`                           desktop tray / headless entry point
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .engram_v9 import SubconsciousEngramEngine
    from .layers import PersistentGatedDeltaNet, PersistentSynapticAttention
    from .surgery import BioBrainEngine

__version__ = "9.1.0"

__all__ = [
    "BioBrainEngine",
    "PersistentGatedDeltaNet",
    "PersistentSynapticAttention",
    "SubconsciousEngramEngine",
    "__version__",
]

_LAZY_EXPORTS = {
    "BioBrainEngine": (".surgery", "BioBrainEngine"),
    "PersistentGatedDeltaNet": (".layers", "PersistentGatedDeltaNet"),
    "PersistentSynapticAttention": (".layers", "PersistentSynapticAttention"),
    "SubconsciousEngramEngine": (".engram_v9", "SubconsciousEngramEngine"),
}


def __getattr__(name: str) -> Any:
    """Lazy package exports so `neuroqwen --device cpu` parses CLI args before importing MLX/platform_compat."""
    if name in _LAZY_EXPORTS:
        import importlib

        mod_name, attr = _LAZY_EXPORTS[name]
        mod = importlib.import_module(mod_name, __name__)
        val = getattr(mod, attr)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
