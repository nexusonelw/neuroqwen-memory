"""
External MCP (Model Context Protocol) JSON-RPC 2.0 Server & Client Auto-Injector
for NeuroQwen v9 Core Router Memory Hub.

Exposes single-parameter natural-language memory tools for Codex, Claude Code,
and Antigravity (反重力):
  - `memory_query(request)`  : auto-route -> load 1..N global lobes -> answer (or report missing category)
  - `memory_add(request)`    : write timestamped memory chunk (auto-creating global hidden_ms lobe + ~200-char desc if missing)
  - `memory_update(request)` : locate exact lobe_id & engram -> update with fresh timestamp
  - `memory_delete(request)` : locate exact lobe_id & engram -> delete precisely
  - `memory_route(request)`  : general natural-language entry (auto-detect query/add/update/delete/create_lobe)

Also manages safe, idempotent one-click client config injection & removal for:
  - Codex       (`~/.codex/config.toml`)
  - Claude Code (`~/.claude.json`)
  - Antigravity (`~/.gemini/config/mcp_config.json`)
"""

from __future__ import annotations

import json
import os
import re
import sys
import tomllib
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional

from .payloads import atomic_write_json
from .platform_compat import atomic_replace

MCP_PROTOCOL_VERSION = "2025-03-26"
MCP_SERVER_NAME = "neuroqwen_memory"
MCP_SERVER_KEY_JSON = "neuroqwen-memory"
MCP_SERVER_KEY_TOML = "neuroqwen_memory"

TOOL_ACTION_MAP: Dict[str, Optional[str]] = {
    "memory_query": "query",
    "memory_add": "add_memory",
    "memory_update": "update_memory",
    "memory_delete": "delete_memory",
    "memory_route": None,
}

MCP_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "memory_query",
        "description": (
            "查询 NeuroQwen 全局核心记忆库。只需传入一句自然语言描述（例如：「帮我查询 xxx 项目的某模块是如何实现的」）。"
            "核心路由记忆（3-bit KV）会自动根据描述匹配一个或多个全局项目记忆分类，按需自动加载后进行深度检索并回答；"
            "若目标记忆分类不存在，会明确返回「记忆分类 xxx 不存在」。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "request": {
                    "type": "string",
                    "description": "自然语言查询描述，建议指明目标项目或主题名称及想查询的具体问题。",
                }
            },
            "required": ["request"],
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_add",
        "description": (
            "向 NeuroQwen 全局核心记忆库新增一条带时间戳的独立记忆分块。"
            "只需传入一句自然语言描述（例如：「在 xxx 项目中记录：登录态改用 Redis 滑动过期」）。"
            "若目标记忆分类已存在则直接写入；若目标记忆分类尚不存在，会自动创建新的全隐藏层全局记忆分类及约 200 字简介描述，同步到核心路由后再写入。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "request": {
                    "type": "string",
                    "description": "自然语言新增描述，说明目标项目/分类名称以及需要持久化的记忆内容。",
                }
            },
            "required": ["request"],
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_update",
        "description": (
            "修改/更新 NeuroQwen 全局记忆库中指定分类下的某条已有记忆，并自动刷新更新时间戳。"
            "只需传入一句自然语言描述（例如：「把 xxx 项目中关于缓存失效策略的记忆更新为：改为 15 分钟 TTL」或指定记忆编号 #3）。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "request": {
                    "type": "string",
                    "description": "自然语言更新描述，指明目标项目/分类、待更新记忆的关键词或 #ID，以及更新后的内容。",
                }
            },
            "required": ["request"],
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_delete",
        "description": (
            "从 NeuroQwen 全局记忆库中精准删除指定分类下的某条记忆分块。"
            "只需传入一句自然语言描述（例如：「删除 xxx 项目中关于旧版接口的记忆 #5」）。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "request": {
                    "type": "string",
                    "description": "自然语言删除描述，指明目标项目/分类名称以及待删除记忆的关键词或 #ID。",
                }
            },
            "required": ["request"],
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_route",
        "description": (
            "NeuroQwen 核心记忆路由统一入口（支持查询、新增、修改、删除及创建新的全隐藏层全局记忆分类）。"
            "只需传入一个自然语言描述参数，核心路由会自动判断意图并按需加载目标记忆分类后执行。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "request": {
                    "type": "string",
                    "description": "自然语言记忆操作请求（查询 / 新增 / 修改 / 删除 / 创建新分类）。",
                }
            },
            "required": ["request"],
            "additionalProperties": False,
        },
    },
]


def _jsonrpc_ok(req_id: Any, result: Any) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_err(req_id: Any, code: int, message: str, data: Any = None) -> Dict[str, Any]:
    err: Dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


async def handle_mcp_jsonrpc(
    body: Dict[str, Any],
    *,
    dispatch_tool: Callable[[str, str, str], Awaitable[Dict[str, Any]]],
    client_name: str = "mcp",
) -> Optional[Dict[str, Any]]:
    """
    Handle one MCP JSON-RPC 2.0 message.
    Returns `None` for JSON-RPC notifications (no `id`), otherwise a JSON-RPC response dict.
    """
    if not isinstance(body, dict):
        return _jsonrpc_err(None, -32600, "Invalid Request: expected JSON object")

    req_id = body.get("id")
    method = str(body.get("method") or "").strip()
    params = body.get("params") if isinstance(body.get("params"), dict) else {}

    # Notifications have no `id` and expect HTTP 202 / no response body.
    if method.startswith("notifications/"):
        return None

    if method == "initialize":
        req_ver = str(params.get("protocolVersion") or MCP_PROTOCOL_VERSION)
        return _jsonrpc_ok(
            req_id,
            {
                "protocolVersion": req_ver,
                "capabilities": {
                    "tools": {"listChanged": False},
                },
                "serverInfo": {
                    "name": MCP_SERVER_NAME,
                    "version": "9.0.0",
                },
                "instructions": (
                    "NeuroQwen v9 Global Core Router Memory Center. "
                    "Use memory_query / memory_add / memory_update / memory_delete / memory_route "
                    "with a single natural-language `request` parameter mentioning the target project/category."
                ),
            },
        )

    if method == "ping":
        return _jsonrpc_ok(req_id, {})

    if method == "tools/list":
        return _jsonrpc_ok(req_id, {"tools": MCP_TOOLS})

    if method == "tools/call":
        tool_name = str(params.get("name") or "").strip()
        arguments = params.get("arguments")
        if not isinstance(arguments, dict):
            arguments = {}
        if tool_name not in TOOL_ACTION_MAP:
            return _jsonrpc_err(req_id, -32602, f"Unknown tool: {tool_name}")

        # Accept `request` (canonical single parameter), or forgivingly fall back to single string arg.
        req_text = str(
            arguments.get("request")
            or arguments.get("query")
            or arguments.get("instruction")
            or arguments.get("prompt")
            or ""
        ).strip()
        if not req_text:
            return _jsonrpc_ok(
                req_id,
                {
                    "content": [{"type": "text", "text": "参数错误：请提供非空的 `request` 自然语言描述。"}],
                    "isError": True,
                },
            )

        try:
            res = await dispatch_tool(tool_name, req_text, client_name)
            text_out = str(res.get("answer") or res.get("text") or json.dumps(res, ensure_ascii=False))
            is_err = bool(res.get("is_error", False))
            return _jsonrpc_ok(
                req_id,
                {
                    "content": [{"type": "text", "text": text_out}],
                    "isError": is_err,
                    "structuredContent": {
                        "call_id": res.get("call_id"),
                        "action": res.get("action"),
                        "target_lobe_ids": res.get("target_lobe_ids") or [],
                        "target_lobe_names": res.get("target_lobe_names") or [],
                        "ok": not is_err,
                    },
                },
            )
        except Exception as exc:
            return _jsonrpc_ok(
                req_id,
                {
                    "content": [{"type": "text", "text": f"NeuroQwen 记忆路由执行失败：{exc}"}],
                    "isError": True,
                },
            )

    return _jsonrpc_err(req_id, -32601, f"Method not found: {method}")


# --------------------------------------------------------------------------- #
# Client Auto-Injector (Codex, Claude Code, Antigravity / 反重力)
# --------------------------------------------------------------------------- #

def _find_stdio_command(server_url: str, client_id: str) -> Dict[str, Any]:
    """Build a reliable stdio bridge invocation pointing at this Python environment."""
    py = sys.executable
    # Prefer installed `neuroqwen-mcp` console script next to `sys.executable` when available.
    bin_dir = Path(py).parent
    cand = bin_dir / ("neuroqwen-mcp.exe" if os.name == "nt" else "neuroqwen-mcp")
    if cand.is_file():
        return {
            "command": str(cand),
            "args": ["--url", server_url, "--client", client_id],
        }
    return {
        "command": str(py),
        "args": ["-m", "neuroqwen.mcp_stdio", "--url", server_url, "--client", client_id],
    }


def _read_json_safe(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return {}
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f"{path} root is not a JSON object")
    return data


def _upsert_codex_toml_section(content: str, section_key: str, block_lines: List[str]) -> str:
    """Idempotently replace or append `[mcp_servers.<section_key>]` in a TOML file."""
    header_re = re.compile(
        rf"(?m)^\[mcp_servers\.{re.escape(section_key)}\]\s*$"
    )
    next_header_re = re.compile(r"(?m)^\[[^\]]+\]\s*$")
    new_block = "\n".join(block_lines).rstrip() + "\n"

    m = header_re.search(content)
    if m:
        start = m.start()
        nxt = next_header_re.search(content, m.end())
        end = nxt.start() if nxt else len(content)
        before = content[:start].rstrip()
        after = content[end:].lstrip("\n")
        parts = [p for p in (before, new_block.rstrip("\n"), after.rstrip("\n")) if p]
        return "\n\n".join(parts) + "\n"

    base = content.rstrip()
    if not base:
        return new_block
    return base + "\n\n" + new_block


def _remove_codex_toml_section(content: str, section_key: str) -> str:
    header_re = re.compile(
        rf"(?m)^\[mcp_servers\.{re.escape(section_key)}\]\s*$"
    )
    next_header_re = re.compile(r"(?m)^\[[^\]]+\]\s*$")
    m = header_re.search(content)
    if not m:
        return content
    start = m.start()
    nxt = next_header_re.search(content, m.end())
    end = nxt.start() if nxt else len(content)
    before = content[:start].rstrip()
    after = content[end:].lstrip("\n")
    parts = [p for p in (before, after.rstrip("\n")) if p]
    return ("\n\n".join(parts) + "\n") if parts else ""


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    atomic_replace(tmp, path)


class McpClientInjector:
    """Detects and injects/removes NeuroQwen MCP config for Codex, Claude Code, and Antigravity."""

    def __init__(self, home_dir: Optional[Path] = None) -> None:
        self.home = Path(home_dir) if home_dir is not None else Path.home()

    def _antigravity_config_path(self) -> Path:
        p1 = self.home / ".gemini" / "config" / "mcp_config.json"
        p2 = self.home / ".gemini" / "antigravity" / "mcp_config.json"
        if p1.exists() or p1.parent.exists():
            return p1
        if p2.exists() or p2.parent.exists():
            return p2
        return p1

    def client_paths(self) -> Dict[str, Path]:
        return {
            "codex": self.home / ".codex" / "config.toml",
            "claude_code": self.home / ".claude.json",
            "antigravity": self._antigravity_config_path(),
        }

    def _is_codex_installed(self, path: Path) -> bool:
        if not path.is_file():
            return False
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
            return MCP_SERVER_KEY_TOML in (data.get("mcp_servers") or {})
        except Exception:
            return f"[mcp_servers.{MCP_SERVER_KEY_TOML}]" in path.read_text(encoding="utf-8", errors="ignore")

    def _is_json_client_installed(self, path: Path) -> bool:
        if not path.is_file():
            return False
        try:
            data = _read_json_safe(path)
            servers = data.get("mcpServers") or {}
            return isinstance(servers, dict) and MCP_SERVER_KEY_JSON in servers
        except Exception:
            return False

    def get_clients_status(self, server_url: str) -> List[Dict[str, Any]]:
        paths = self.client_paths()
        url_codex = f"{server_url.rstrip('/')}"
        url_claude = f"{server_url.rstrip('/')}"
        stdio_ag = _find_stdio_command(server_url, "antigravity")
        return [
            {
                "client_id": "codex",
                "name": "Codex",
                "description": "OpenAI Codex CLI / Desktop (Streamable HTTP MCP)",
                "config_path": str(paths["codex"]),
                "config_exists": paths["codex"].is_file(),
                "installed": self._is_codex_installed(paths["codex"]),
                "preview": (
                    f"[mcp_servers.{MCP_SERVER_KEY_TOML}]\n"
                    f'url = "{url_codex}"\n'
                    'startup_timeout_sec = 30\n'
                    'tool_timeout_sec = 600\n'
                ),
            },
            {
                "client_id": "claude_code",
                "name": "Claude Code",
                "description": "Anthropic Claude Code CLI (HTTP MCP Server)",
                "config_path": str(paths["claude_code"]),
                "config_exists": paths["claude_code"].is_file(),
                "installed": self._is_json_client_installed(paths["claude_code"]),
                "preview": json.dumps(
                    {
                        "mcpServers": {
                            MCP_SERVER_KEY_JSON: {
                                "type": "http",
                                "url": url_claude,
                                "headers": {"X-NeuroQwen-Client": "claude_code"},
                            }
                        }
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
            },
            {
                "client_id": "antigravity",
                "name": "反重力 (Antigravity)",
                "description": "Google Antigravity MCP 配置（零依赖 stdio 桥接直连实时监控）",
                "config_path": str(paths["antigravity"]),
                "config_exists": paths["antigravity"].is_file(),
                "installed": self._is_json_client_installed(paths["antigravity"]),
                "preview": json.dumps(
                    {"mcpServers": {MCP_SERVER_KEY_JSON: stdio_ag}},
                    ensure_ascii=False,
                    indent=2,
                ),
            },
        ]

    def inject(self, client_id: str, server_url: str) -> Dict[str, Any]:
        paths = self.client_paths()
        if client_id not in paths:
            raise ValueError(f"不支持的客户端：{client_id}（可选 codex / claude_code / antigravity）")
        path = paths[client_id]
        clean_url = server_url.rstrip("/")

        if client_id == "codex":
            existing = path.read_text(encoding="utf-8") if path.is_file() else ""
            block = [
                f"[mcp_servers.{MCP_SERVER_KEY_TOML}]",
                f'url = "{clean_url}"',
                "startup_timeout_sec = 30",
                "tool_timeout_sec = 600",
            ]
            updated = _upsert_codex_toml_section(existing, MCP_SERVER_KEY_TOML, block)
            # Validate TOML before replacing!
            tomllib.loads(updated)
            _atomic_write_text(path, updated)
            return {
                "ok": True,
                "client_id": client_id,
                "config_path": str(path),
                "installed": True,
                "message": f"已注入 Codex MCP 配置到 {path}",
            }

        if client_id == "claude_code":
            data = _read_json_safe(path)
            servers = data.get("mcpServers")
            if not isinstance(servers, dict):
                servers = {}
                data["mcpServers"] = servers
            servers[MCP_SERVER_KEY_JSON] = {
                "type": "http",
                "url": clean_url,
                "headers": {"X-NeuroQwen-Client": "claude_code"},
            }
            atomic_write_json(path, data)
            return {
                "ok": True,
                "client_id": client_id,
                "config_path": str(path),
                "installed": True,
                "message": f"已注入 Claude Code MCP 配置到 {path}",
            }

        # antigravity
        data = _read_json_safe(path)
        servers = data.get("mcpServers")
        if not isinstance(servers, dict):
            servers = {}
            data["mcpServers"] = servers
        servers[MCP_SERVER_KEY_JSON] = _find_stdio_command(clean_url, "antigravity")
        atomic_write_json(path, data)
        return {
            "ok": True,
            "client_id": client_id,
            "config_path": str(path),
            "installed": True,
            "message": f"已注入反重力 (Antigravity) MCP 配置到 {path}",
        }

    def remove(self, client_id: str) -> Dict[str, Any]:
        paths = self.client_paths()
        if client_id not in paths:
            raise ValueError(f"不支持的客户端：{client_id}")
        path = paths[client_id]
        if not path.is_file():
            return {
                "ok": True,
                "client_id": client_id,
                "config_path": str(path),
                "installed": False,
                "message": "配置文件不存在，无需移除",
            }

        if client_id == "codex":
            existing = path.read_text(encoding="utf-8")
            updated = _remove_codex_toml_section(existing, MCP_SERVER_KEY_TOML)
            if updated.strip():
                tomllib.loads(updated)
            _atomic_write_text(path, updated)
            return {
                "ok": True,
                "client_id": client_id,
                "config_path": str(path),
                "installed": False,
                "message": f"已从 Codex 配置移除 {MCP_SERVER_KEY_TOML}",
            }

        data = _read_json_safe(path)
        servers = data.get("mcpServers")
        if isinstance(servers, dict) and MCP_SERVER_KEY_JSON in servers:
            del servers[MCP_SERVER_KEY_JSON]
            atomic_write_json(path, data)
        return {
            "ok": True,
            "client_id": client_id,
            "config_path": str(path),
            "installed": False,
            "message": f"已从 {path} 移除 {MCP_SERVER_KEY_JSON}",
        }
