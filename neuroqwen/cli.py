"""
Thin v9 command line, for scripting and for debugging without a browser.

The legacy ``cli.py`` was a full interactive v8 terminal hard-wired to the v8
memory CRUD; none of that survives. What is left is the set of operations that are
genuinely more convenient from a shell than from the studio UI:

    neuroqwen-cli paths                       where this install reads and writes
    neuroqwen-cli models [--rescan]           discovered local MLX models
    neuroqwen-cli lobes                       memory partitions and their sizes
    neuroqwen-cli ingest FILE [--lobe ID]     stream a document into a lobe
    neuroqwen-cli recall "query" [--lobe ID]  pure retrieval, no generation
    neuroqwen-cli chat "message"             one-shot answer

``recall`` is the same single forward pass the server exposes at
``/api/v9/recall_probe``, so it is the quickest way to check retrieval behaviour
against another build.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import runtime_paths
from .payloads import jsonable
from .platform_compat import configure_backend, memory_stats_gb


def _load_engine(model: Optional[str] = None):
    """Build the substrate and engine in-process (same thread, as MLX requires)."""
    from .engram_v9 import SubconsciousEngramEngine
    from .model_registry import LocalModelRegistry
    from .server import resolve_boot_model
    from .surgery import BioBrainEngine

    root = runtime_paths.state_dir()
    boot = resolve_boot_model(root, model)
    if boot is None:
        raise SystemExit(
            "未找到任何可用的本地 MLX 模型。请用 --model 指定目录，或设置 "
            f"NEURO_MODEL_DIRS。已扫描：{', '.join(str(d) for d in runtime_paths.model_dirs()) or '(无)'}"
        )
    brain = BioBrainEngine(model_path=boot, lobe_dir=root)
    engine = SubconsciousEngramEngine(brain, root_dir=root)
    registry = LocalModelRegistry(state_dir=root, initial_model_path=boot)
    reg = registry.find_by_path_or_id(boot)
    if reg:
        engine.current_model_id = reg.model_id
        engine.current_model_name = reg.name
    return engine


def cmd_paths(_: argparse.Namespace) -> int:
    print(json.dumps({**runtime_paths.describe(), **memory_stats_gb()}, ensure_ascii=False, indent=2))
    return 0


def cmd_models(args: argparse.Namespace) -> int:
    from .model_registry import LocalModelRegistry

    registry = LocalModelRegistry(state_dir=runtime_paths.state_dir())
    if args.rescan:
        registry.refresh_local_models()
    models = registry.list_models()
    if not models:
        print("未发现任何本地 MLX 模型。搜索目录：")
        for directory in runtime_paths.model_dirs():
            print(f"  - {directory}")
        return 1
    for model in models:
        print(
            f"{model.model_id:<38} {model.disk_gb:>6.2f} GB  {model.family:<12}"
            f" {model.num_layers:>3}L  {model.source}"
        )
        print(f"{'':<38} {model.path}")
    return 0


def cmd_lobes(args: argparse.Namespace) -> int:
    engine = _load_engine(args.model)
    status = engine.get_status()
    for lobe in status.get("lobes", []):
        print(
            f"{lobe.get('lobe_id'):<22} {str(lobe.get('name'))[:22]:<24}"
            f" engrams={lobe.get('num_engrams', 0):<7} model={lobe.get('model_name', '—')}"
        )
    print(f"\n{memory_stats_gb()}")
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    source = args.source
    path = Path(source).expanduser()
    if path.is_file():
        source = str(path.resolve())
    engine = _load_engine(args.model)
    last: Dict[str, Any] = {}
    for event in engine.ingest_external_data_stream(source, lobe_id=args.lobe, batch_size=32):
        last = event
        stage, done, total = event.get("stage"), event.get("done"), event.get("total")
        if stage and done is not None and total:
            print(f"\r{stage}: {done}/{total}", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    print(json.dumps(last, ensure_ascii=False, indent=2))
    return 0


def cmd_recall(args: argparse.Namespace) -> int:
    engine = _load_engine(args.model)
    lobes: Optional[List[str]] = args.lobe or None
    out = engine.intercept_thought_indices(args.query, query_lobes=lobes, max_fetch=args.max_fetch)
    payload = {"query": args.query, "result": jsonable(out)}
    if args.no_timing:
        # Timing varies run to run; dropping it makes two runs byte-comparable
        # with `diff`, which is how you check reproducibility across processes.
        payload["result"].pop("intercept_ms", None)
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    engine = _load_engine(args.model)
    out = engine.chat_v9(
        args.message,
        query_lobes=args.lobe or None,
        max_tokens=args.max_tokens,
        auto_memorize=not args.no_memorize,
    )
    if out.get("reasoning_content") and args.show_thinking:
        print("--- think ---", file=sys.stderr)
        print(out["reasoning_content"], file=sys.stderr)
        print("--- /think ---", file=sys.stderr)
    print(out.get("reply", ""))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="neuroqwen-cli", description=__doc__)
    parser.add_argument("--model", default=None, help="本地 MLX 模型目录绝对路径")
    parser.add_argument("--data-dir", default=None, help="可写数据根目录")
    parser.add_argument("--threads", type=int, default=None, help="CPU 后端线程数")
    parser.add_argument("--device", choices=["auto", "cpu", "gpu"], default=None,
                        help="强制 MLX 后端（等价于 NEURO_DEVICE 环境变量）")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("paths", help="打印运行时目录与后端信息").set_defaults(func=cmd_paths)

    p_models = sub.add_parser("models", help="列出本地可用模型")
    p_models.add_argument("--rescan", action="store_true")
    p_models.set_defaults(func=cmd_models)

    sub.add_parser("lobes", help="列出记忆区块").set_defaults(func=cmd_lobes)

    p_ingest = sub.add_parser("ingest", help="导入文档或源码归档")
    p_ingest.add_argument("source", help="文件路径或直接粘贴的文本")
    p_ingest.add_argument("--lobe", default=None)
    p_ingest.set_defaults(func=cmd_ingest)

    p_recall = sub.add_parser("recall", help="纯检索（单次前向，不生成）")
    p_recall.add_argument("query")
    p_recall.add_argument("--lobe", action="append", default=[], help="可重复指定多个查询区块")
    p_recall.add_argument("--max-fetch", type=int, default=10)
    p_recall.add_argument("--no-timing", action="store_true",
                          help="omit intercept_ms so two runs can be diffed byte for byte")
    p_recall.set_defaults(func=cmd_recall)

    p_chat = sub.add_parser("chat", help="单轮问答")
    p_chat.add_argument("message")
    p_chat.add_argument("--lobe", action="append", default=[])
    p_chat.add_argument("--max-tokens", type=int, default=None)
    p_chat.add_argument("--no-memorize", action="store_true")
    p_chat.add_argument("--show-thinking", action="store_true")
    p_chat.set_defaults(func=cmd_chat)

    args = parser.parse_args(argv)
    if args.device:
        os.environ[runtime_paths.ENV_DEVICE_HINT] = args.device
    if args.data_dir:
        runtime_paths.set_data_dir(args.data_dir)
    configure_backend(threads=args.threads)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
