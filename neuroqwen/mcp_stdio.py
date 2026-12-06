"""
Zero-dependency MCP stdio-to-HTTP bridge for NeuroQwen v9.

Allows stdio-based MCP clients (Antigravity, Claude Code, Codex) to connect
directly to a running NeuroQwen HTTP workbench (`http://127.0.0.1:8765/mcp`)
so every call is queued, executed, and monitored live in the MCP Management tab.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional


def forward_once(url: str, payload: Dict[str, Any], *, client_name: str = "stdio", timeout: float = 600.0) -> Optional[Dict[str, Any]]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(  # noqa: S310 - local NeuroQwen MCP endpoint
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "X-NeuroQwen-Client": client_name,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 202:
                return None
            raw = resp.read().decode("utf-8").strip()
            if not raw:
                return None
            return json.loads(raw)
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="ignore").strip()
        if "id" not in payload:
            return None
        return {
            "jsonrpc": "2.0",
            "id": payload.get("id"),
            "error": {"code": -32000, "message": f"HTTP {exc.code}: {err_body or exc.reason}"},
        }
    except Exception as exc:
        if "id" not in payload:
            return None
        return {
            "jsonrpc": "2.0",
            "id": payload.get("id"),
            "error": {
                "code": -32001,
                "message": f"无法连接到 NeuroQwen MCP 服务 ({url})：{exc}。请先启动 NeuroQwen 工作台。",
            },
        }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="NeuroQwen v9 MCP stdio bridge")
    parser.add_argument(
        "--url",
        default=os.environ.get("NEUROQWEN_MCP_URL", "http://127.0.0.1:8765/mcp"),
        help="Running NeuroQwen HTTP MCP endpoint URL",
    )
    parser.add_argument(
        "--client",
        default=os.environ.get("NEUROQWEN_MCP_CLIENT", "stdio"),
        help="Client label displayed in the NeuroQwen MCP Monitor tab",
    )
    parser.add_argument("--timeout", type=float, default=600.0)
    args = parser.parse_args(argv)

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except Exception as exc:
            err = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
            sys.stdout.write(json.dumps(err, ensure_ascii=False) + "\n")
            sys.stdout.flush()
            continue

        resp = forward_once(args.url, payload, client_name=args.client, timeout=args.timeout)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
