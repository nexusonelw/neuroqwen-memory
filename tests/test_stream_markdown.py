"""
A streamed answer must render as Markdown *while* it streams, without flashing.

The first version of the chat view repainted Markdown on a 110 ms timer and
showed `contentSpan.textContent = accText` in between — raw text under
`white-space: pre-wrap`. Tokens arrive every ~20 ms, so almost every frame was
the raw branch: the answer flipped between rendered Markdown and plain source
several times a second (headings resizing, tables collapsing to pipe lines),
and the only stable render was the one painted after `done`. From the outside
that reads as "it only renders at the end", which is exactly what it did.

Two properties are pinned here, both of them the ones the mainstream streaming
renderers rely on (completion of incomplete Markdown, plus frozen completed
blocks):

* the stream path never writes raw text into the message body, and
* feeding the renderer one character at a time never changes a block that is
  no longer the last one, so the incremental painter can keep that DOM and the
  reader never sees finished text reflow.

The Node parts skip when `node` is missing, like the other page tests.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neuroqwen.server import STUDIO_HTML  # noqa: E402

SCRIPT = re.findall(r"<script>(.*?)</script>", STUDIO_HTML, re.S)

# One document that exercises every block type the renderer knows, so the
# prefix walk covers heading/list/table/quote/fence/rule/paragraph boundaries.
SAMPLE_DOC = "\n".join(
    [
        "## 结论",
        "",
        "新的工作台拆成 **记忆分类管理** 与 **AI 聊天** 两部分，Markdown 渲染已接入。",
        "",
        "### 要点",
        "",
        "1. 左侧为导航与会话列表",
        "2. 记忆明细改为弹窗，按条删除",
        "3. `凝练/同步突触场` 与 `全量重编译` 已移到区块行内",
        "",
        "| 能力 | 位置 | 状态 |",
        "| --- | --- | --- |",
        "| 数据导入 | 记忆管理 | 已就绪 |",
        "| 遥测 | 右上角常驻 | 已就绪 |",
        "",
        "> 引用块也会渲染，行内 `code` 可用。见 [文档](https://example.com/docs)。",
        "",
        "```python",
        'def hello(name: str) -> str:',
        '    return f"你好，{name}！"',
        "```",
        "",
        "---",
        "",
        "最后一段正文，确认 *斜体*、~~删除线~~ 的样式。",
    ]
)

# Walks `mdBlockList` over every prefix of the document and reports, as JSON:
#   breaks   - times a block that was no longer the tail changed (visible reflow)
#   same     - whether the finished hardened render equals the unhardened one
#   cases    - rendered HTML for half-written input, for the assertions below
HARNESS = r"""
const fs = require('fs');
const vm = require('vm');
const script = fs.readFileSync(process.argv[2], 'utf8');
const doc = fs.readFileSync(process.argv[3], 'utf8');

const errors = [];
const mk = () => ({
  value: '', textContent: '', innerHTML: '', style: {}, options: [], children: [],
  classList: { add() {}, remove() {}, toggle() {}, contains() { return false; } },
  appendChild(c) { this.children.push(c); return c; },
  add(o) { this.options.push(o); },
  querySelector: () => mk(), querySelectorAll: () => [], addEventListener() {}, focus() {},
});
const sandbox = {
  console: { log() {}, warn() {}, error: (...a) => errors.push(a.map(String).join(' ')) },
  document: {
    getElementById: mk, createElement: mk, querySelector: mk,
    querySelectorAll: () => [], addEventListener() {},
  },
  window: { addEventListener() {}, location: { origin: 'http://127.0.0.1:1' } },
  localStorage: { getItem: () => null, setItem() {} },
  sessionStorage: { getItem: () => null, setItem() {} },
  Option: function (t, v) { return { text: t, value: v }; },
  setTimeout: () => 0,
  clearTimeout() {},
  fetch: async () => ({ ok: true, json: async () => ({ models: [] }) }),
};
sandbox.window.document = sandbox.document;
sandbox.globalThis = sandbox;
vm.runInNewContext(script, sandbox);

// Visible text of a render: tags out, code blocks collapsed (their contents
// are literal by definition), entities back to characters.
const textOf = h => h.replace(/<pre[\s\S]*?<\/pre>/g, '§')
                     .replace(/<[^>]+>/g, '')
                     .replace(/&quot;/g, '"').replace(/&lt;/g, '<')
                     .replace(/&gt;/g, '>').replace(/&amp;/g, '&');
const RAW = /\*\*|~~|##|`|\|\s*-{2,}/;

let breaks = 0;
let rawFrames = 0;
let shrinks = 0;
let prev = null;
let prevLen = 0;
for (let i = 1; i <= doc.length; i++) {
  const cur = sandbox.mdBlockList(doc.slice(0, i), true);
  if (prev) {
    // Every block of the previous frame except its last one is "finished":
    // it must still be byte-identical in this frame.
    for (let k = 0; k < prev.length - 1; k++) {
      if (prev[k] !== cur[k]) { breaks++; break; }
    }
  }
  const t = textOf(cur.join(''));
  if (RAW.test(t)) rawFrames++;          // Markdown source on screen
  if (t.length < prevLen) shrinks++;     // text that was shown and went away
  prev = cur;
  prevLen = t.length;
}

const cases = {};
for (const [key, txt] of Object.entries({
  bold: '**记忆分类',
  code: '行内 `code',
  strike: '~~删除',
  link: '看 [文档](https://exa',
  heading_space: '## ',
  heading_bare: '##',
  table_head: '| 能力 | 位置 |',
  table_sep: '| 能力 | 位置 |\n| ---',
  table_row: '| 能力 | 位置 |\n| --- | --- |\n| 数据导入 | 记忆',
  fence: '```python\ndef f():',
  brackets: '段落 [a] 普通括号文字',
  list_marker: '1. 第一条\n2.',
})) cases[key] = sandbox.mdBlockList(txt, true).join('');

console.log(JSON.stringify({
  breaks,
  rawFrames,
  shrinks,
  same: sandbox.mdBlockList(doc, true).join('') === sandbox.mdBlockList(doc, false).join(''),
  blocks: sandbox.mdBlockList(doc, false).length,
  cases,
  errors,
}));
"""


class StreamPaintContractTests(unittest.TestCase):
    """The stream path itself: what it is allowed to put on screen."""

    def test_exactly_one_script_block(self) -> None:
        self.assertEqual(len(SCRIPT), 1)

    def test_the_stream_never_paints_raw_text_into_the_message_body(self) -> None:
        """
        The regression this file exists for. Raw source in the body is what the
        reader saw flashing; the only writer of the message body during a stream
        is the coalescing painter.
        """
        script = SCRIPT[0]
        self.assertNotIn("contentSpan.textContent = accText", script)
        self.assertIn("streamPainter.push(accText)", script)
        self.assertIn("streamPainter.final(accText)", script)
        # `md-body plain` (white-space: pre-wrap) survives only for errors and
        # the pre-stream placeholder, never as a frame of a rendered answer.
        self.assertNotIn("if (now - lastPaint", script)

    def test_painter_is_incremental_and_tail_aware(self) -> None:
        script = SCRIPT[0]
        for name in ("mdHardenTail", "mdBlockList", "makeStreamPainter", "_mdBlocks"):
            self.assertIn(name, script, name)


class StreamingRenderStabilityTests(unittest.TestCase):
    """Feed the renderer one character at a time and watch for reflow."""

    @classmethod
    def setUpClass(cls) -> None:
        node = shutil.which("node")
        if node is None:
            raise unittest.SkipTest("node not installed; cannot execute the inline script")
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as sf, \
                tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as hf, \
                tempfile.NamedTemporaryFile("w", suffix=".md", delete=False) as df:
            sf.write(SCRIPT[0])
            hf.write(HARNESS)
            df.write(SAMPLE_DOC)
            paths = [sf.name, hf.name, df.name]
        try:
            res = subprocess.run(
                [node, paths[1], paths[0], paths[2]], capture_output=True, text=True
            )
        finally:
            for p in paths:
                Path(p).unlink(missing_ok=True)
        if res.returncode != 0:
            raise AssertionError(res.stderr[:2000])
        import json

        cls.out = json.loads(res.stdout.strip().splitlines()[-1])

    def test_no_console_errors_and_the_document_actually_parsed(self) -> None:
        self.assertEqual(self.out["errors"], [])
        # heading, para, heading, list, table, quote, fence, rule, para
        self.assertGreaterEqual(self.out["blocks"], 9)

    def test_finished_blocks_never_change_again(self) -> None:
        """
        0 breaks is what lets the painter keep the DOM above the tail, and is
        also exactly what the reader experiences as "it does not flicker".
        """
        self.assertEqual(self.out["breaks"], 0)

    def test_markdown_source_is_never_on_screen(self) -> None:
        """
        Not one frame of the whole stream may show `**`, a backtick fence, a
        `##` or a `| --- |` as text. Those are what the reader reported as the
        answer "flashing": source for a frame, styled text the next.
        """
        self.assertEqual(self.out["rawFrames"], 0)

    def test_text_on_screen_only_ever_grows(self) -> None:
        """
        Text that was shown and then vanished re-wraps the paragraph under it,
        which is the "忽大忽小" half of the report. One character of slack: the
        bare "1" of a "1." that opens a list is ambiguous with prose until its
        dot arrives, so it is shown and then held back for a single frame.
        """
        self.assertLessEqual(self.out["shrinks"], 1)

    def test_hardening_does_not_alter_the_finished_answer(self) -> None:
        self.assertTrue(self.out["same"])

    def test_unfinished_markup_renders_as_what_it_will_become(self) -> None:
        c = self.out["cases"]
        self.assertIn("<strong>记忆分类</strong>", c["bold"])
        self.assertIn("<code class=\"md-code\">code</code>", c["code"])
        self.assertIn("<del>删除</del>", c["strike"])
        self.assertIn("<pre class=\"md-pre\" data-lang=\"python\">", c["fence"])
        # A table head renders as a table before its separator row arrives.
        for key in ("table_head", "table_sep", "table_row"):
            self.assertIn("<table class=\"md-table\">", c[key], key)
        self.assertIn("<td>记忆</td>", c["table_row"])
        self.assertIn("<li>第一条</li>", c["list_marker"])

    def test_half_typed_markup_is_held_back_not_shown_as_source(self) -> None:
        c = self.out["cases"]
        # A URL that is still arriving must never become a live href...
        self.assertNotIn("https://exa", c["link"])
        self.assertNotIn("<a ", c["link"])
        # ...and a marker with no content yet renders nothing at all, instead of
        # a literal "##" paragraph that jumps to a heading one token later.
        self.assertEqual(c["heading_space"], "")
        self.assertEqual(c["heading_bare"], "")
        self.assertIn("<li>第一条</li>", c["list_marker"])
        self.assertNotIn("<li></li>", c["list_marker"])

    def test_text_that_only_looks_like_markup_still_shows(self) -> None:
        """Holding back a possible link must not swallow ordinary brackets."""
        self.assertIn("普通括号文字", self.out["cases"]["brackets"])
        self.assertIn("[a]", self.out["cases"]["brackets"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
