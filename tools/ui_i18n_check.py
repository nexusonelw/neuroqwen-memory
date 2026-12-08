#!/usr/bin/env python3
"""
Studio UI translation checker.

Finds every Chinese text run in the studio page (static markup, plus Chinese string
literals in its JavaScript) and reports:
  - runs with no English entry in `neuroqwen/ui_i18n.py`
  - Chinese JavaScript literals not wrapped in `t(...)`

Run:
    .venv/bin/python tools/ui_i18n_check.py
"""

from __future__ import annotations

import re
import sys
from html.parser import HTMLParser
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HAN = re.compile(r"[㐀-鿿]")


# --------------------------------------------------------------------------- #
# Minimal JS lexer: string-literal spans, skipping comments and regex literals
# --------------------------------------------------------------------------- #


def scan_literals(src: str):
    i, n = 0, len(src)
    prev_sig = ""  # previous significant (non-space) char outside literals/comments
    prev_word = ""
    out = []
    while i < n:
        c = src[i]
        if c in " \t\r\n":
            i += 1
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            j = src.find("\n", i)
            i = n if j < 0 else j
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "*":
            j = src.find("*/", i + 2)
            i = n if j < 0 else j + 2
            continue
        if c == "/" and (prev_sig in "(,=:[!&|?{};+-*%<>~^" or prev_sig == "" or prev_word in ("return", "typeof", "case")):
            # regex literal
            j = i + 1
            in_cls = False
            while j < n:
                ch = src[j]
                if ch == "\\":
                    j += 2
                    continue
                if ch == "[":
                    in_cls = True
                elif ch == "]":
                    in_cls = False
                elif ch == "/" and not in_cls:
                    break
                elif ch == "\n":
                    break
                j += 1
            j += 1
            while j < n and src[j].isalpha():
                j += 1
            i = j
            prev_sig = "x"
            prev_word = ""
            continue
        if c in "'\"`":
            q = c
            j = i + 1
            while j < n:
                ch = src[j]
                if ch == "\\":
                    j += 2
                    continue
                if q == "`" and ch == "$" and j + 1 < n and src[j + 1] == "{":
                    depth = 1
                    j += 2
                    while j < n and depth:
                        if src[j] == "{":
                            depth += 1
                        elif src[j] == "}":
                            depth -= 1
                        j += 1
                    continue
                if ch == q:
                    break
                j += 1
            out.append((q, i, j + 1))
            i = j + 1
            prev_sig = "x"
            prev_word = ""
            continue
        if c.isalnum() or c in "_$":
            j = i
            while j < n and (src[j].isalnum() or src[j] in "_$"):
                j += 1
            prev_word = src[i:j]
            prev_sig = "x"
            i = j
            continue
        prev_sig = c
        prev_word = ""
        i += 1
    return out


def js_unescape(body: str) -> str:
    """Decode the escapes that appear in our literals (\\n, \\', \\", \\\\, \\uXXXX)."""
    out = []
    i = 0
    while i < len(body):
        ch = body[i]
        if ch == "\\" and i + 1 < len(body):
            nx = body[i + 1]
            if nx == "n":
                out.append("\n")
            elif nx == "t":
                out.append("\t")
            elif nx == "u" and i + 5 < len(body):
                out.append(chr(int(body[i + 2 : i + 6], 16)))
                i += 6
                continue
            else:
                out.append(nx)
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)

# full tag, leading partial tag tail (no '<' before first '>'), trailing partial tag head
_TOKEN = re.compile(r"<[^<>]*>|^[^<>]*>|<[^<>]*$")
_ATTR = re.compile(r'((?:title|placeholder|aria-label|alt)=")([^"]*)(")')


def _split_ws(run):
    m = re.match(r"^(\s*)(.*?)(\s*)$", run, re.S)
    return m.group(1), m.group(2), m.group(3)


def segments(value):
    """Yield the CJK text runs (stripped) of a UI string."""
    out = []
    pos = 0
    for m in _TOKEN.finditer(value):
        out.extend(_runs(value[pos:m.start()]))
        for am in _ATTR.finditer(m.group(0)):
            if HAN.search(am.group(2)):
                out.append(am.group(2).strip())
        pos = m.end()
    out.extend(_runs(value[pos:]))
    return out


def _runs(text):
    if not HAN.search(text):
        return []
    _, core, _ = _split_ws(text)
    return [core]


# CJK punctuation outside translated runs (e.g. the 】 closing a quoted name) -> English
PUNCT_EN = {
    "【": "“", "】": "”", "「": "“", "」": "”", "『": "“", "』": "”", "（": "(", "）": ")",
    "、": ", ", "，": ", ", "：": ": ", "。": ". ", "；": "; ", "！": "! ", "？": "? ",
}
PUNCT = re.compile("[" + "".join(PUNCT_EN) + "]")
_WORD_START = re.compile(r"^[A-Za-z0-9(“]")
_WORD_END = re.compile(r"[A-Za-z0-9:,;.!?)]$")


def _punct(text):
    return PUNCT.sub(lambda m: PUNCT_EN[m.group(0)], text)


def translate(value, seg_dict, pad=0):
    """
    Reference for the page's `t(s, pad)`: rebuild `value` with every Chinese text run
    replaced from `seg_dict`, spacing added next to tags / concatenated values,
    and CJK punctuation mapped to English. Returns (new, missing).
    """
    missing = []

    def tr_run(text, pad_l, pad_r):
        if not HAN.search(text):
            return _punct(text)
        lead, core, trail = _split_ws(text)
        en = seg_dict.get(core)
        if en is None:
            missing.append(core)
            return text
        lead = lead or (" " if pad_l and _WORD_START.search(en) else "")
        trail = trail or (" " if pad_r and _WORD_END.search(en) else "")
        return lead + _punct(en) + trail

    def tr_tag(tag):
        def rep(am):
            v = am.group(2)
            if not HAN.search(v):
                return am.group(0)
            en = seg_dict.get(v.strip())
            if en is None:
                missing.append(v.strip())
                return am.group(0)
            return am.group(1) + en.replace('"', "&quot;") + am.group(3)

        return _ATTR.sub(rep, tag)

    toks = []
    pos = 0
    for m in _TOKEN.finditer(value):
        toks.append(("run", value[pos:m.start()]))
        toks.append(("tag", m.group(0)))
        pos = m.end()
    toks.append(("run", value[pos:]))
    parts = []
    for k, (kind, text) in enumerate(toks):
        if kind == "tag":
            parts.append(tr_tag(text))
            continue
        # Space only between siblings: after a closing tag, before an opening tag.
        pad_l = bool(pad & 1) if k == 0 else toks[k - 1][1].startswith("</")
        pad_r = bool(pad & 2) if k == len(toks) - 1 else bool(re.match(r"<[^/]", toks[k + 1][1]))
        parts.append(tr_run(text, pad_l, pad_r))
    return "".join(parts), missing


def translate_data(value, data_dict):
    """Reference for the page's `tData()`: swap known catalog phrases, longest first."""
    out = value
    for zh, en in sorted(data_dict.items(), key=lambda kv: -len(kv[0])):
        out = out.replace(zh, en)
    return _punct(out)


class _MarkupRuns(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.runs: List[str] = []

    def handle_starttag(self, tag, attrs):
        for k, v in attrs:
            if k in ("title", "placeholder", "aria-label", "alt") and v and HAN.search(v):
                self.runs.append(" ".join(v.split()))

    def handle_data(self, data):
        txt = " ".join(data.split())
        if txt and HAN.search(txt):
            self.runs.append(txt)


_SHADOW_PATTERNS = (
    re.compile(r"\b(?:const|let|var)\s+t\s*[=;,]"),
    re.compile(r"\bfunction\s*\w*\s*\(([^)]*)\)"),
    re.compile(r"\(([^()]*)\)\s*=>"),
    re.compile(r"(?<![\w.$])t\s*=>"),
    re.compile(r"\bcatch\s*\(\s*t\s*\)"),
)


def shadowed_t(html: str) -> List[str]:
    """Script lines that declare a local `t`, which would hide the global translator `t()`."""
    m = re.search(r"<script>(.*?)</script>", html, re.S)
    js = m.group(1) if m else ""
    hits: List[str] = []
    for line in js.splitlines():
        code = line.split("//", 1)[0]
        for i, pat in enumerate(_SHADOW_PATTERNS):
            for mm in pat.finditer(code):
                if i in (1, 2):
                    params = [x.strip().split("=")[0].strip() for x in mm.group(1).split(",")]
                    if "t" not in params:
                        continue
                hits.append(line.strip())
    return list(dict.fromkeys(hits))


def check(html: str, table: Dict[str, str]) -> Tuple[List[str], List[str]]:
    """Return (missing translation runs, unwrapped Chinese JS literals)."""
    missing: List[str] = []
    unwrapped: List[str] = []
    m = re.search(r"<script>(.*?)</script>", html, re.S)
    js = m.group(1) if m else ""
    # The i18n runtime's own lookup tables hold raw CJK punctuation on purpose.
    skip_a = js.find("const I18N_PUNCT =")
    skip_b = js.find("const I18N_CACHE", skip_a)
    for _q, i, j in scan_literals(js):
        if skip_a >= 0 and skip_a <= i < skip_b:
            continue
        body = js[i + 1 : j - 1]
        if not (HAN.search(body) or PUNCT.search(body)):
            continue
        if not js[:i].rstrip().endswith("t("):
            unwrapped.append(body)
        for run in segments(js_unescape(body)):
            if run not in table:
                missing.append(run)
    markup = re.sub(r"<script>.*?</script>|<style>.*?</style>", "", html, flags=re.S)
    parser = _MarkupRuns()
    parser.feed(markup)
    missing.extend(r for r in parser.runs if r not in table)
    return list(dict.fromkeys(missing)), list(dict.fromkeys(unwrapped))


def main() -> int:
    from neuroqwen.server import STUDIO_HTML
    from neuroqwen.ui_i18n import UI_TEXT_EN

    missing, unwrapped = check(STUDIO_HTML, UI_TEXT_EN)
    shadows = shadowed_t(STUDIO_HTML)
    for line in shadows:
        print(f"[shadows t()] {line}")
    for run in missing:
        print(f"[missing] {run!r}")
    for lit in unwrapped:
        print(f"[unwrapped] {lit!r}")
    print(f"{len(missing)} missing, {len(unwrapped)} unwrapped, {len(shadows)} shadowing t()")
    return 1 if (missing or unwrapped or shadows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
