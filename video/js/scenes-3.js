/* Scenes 9–11: lobes & core router (+ project memory over MCP) · two-layer verification · fully local outro. */
(function () {
  'use strict';
  const N = window.NQV;
  const C = N.C;
  const E = N.ease;

  function island(parent, name, color, w) {
    const g = N.el('g', null, parent);
    w = w || 300;
    N.el('ellipse', { cx: 0, cy: 46, rx: w / 2, ry: 34, fill: 'rgba(13,21,48,0.95)', stroke: color, 'stroke-width': 3 }, g);
    const glow = N.el('ellipse', { cx: 0, cy: 46, rx: w / 2 + 10, ry: 42, fill: 'none', stroke: color, 'stroke-width': 8, filter: 'url(#glow)' }, g);
    for (let i = 0; i < 8; i++) {
      N.el('rect', { x: -w / 2 + 40 + i * ((w - 80) / 8), y: 6 - (i % 3) * 10, width: (w - 80) / 8 - 6, height: 30 + (i % 3) * 10, rx: 4, fill: color, opacity: 0.75 }, g);
    }
    N.text(g, 0, 128, name, { size: 28, anchor: 'middle', weight: 750 });
    const status = N.text(g, 0, 166, '', { size: 22, anchor: 'middle', fill: C.dim });
    g.glow = glow;
    g.status = status;
    return g;
  }

  // ==================================================================== 09 · Lobes, router, project memory
  N.register({
    id: 'router',
    dur: 28,
    title: { zh: '记忆分区、核心路由与项目记忆', en: 'Lobes, the core router & project memory' },
    cues: [
      { t: 0.4, zh: '记忆按主题分成一个个「分区」，就像大脑里不同的脑区。', en: 'Memories are split into lobes by topic — like different regions of a brain.' },
      { t: 5.6, zh: '最上面有一个 3 位精度的「核心路由记忆」，记着每个分区是干什么的。', en: 'On top sits a 3-bit Core Router Memory that knows what every lobe is for.' },
      { t: 10.6, zh: '问题一来，路由先判断该去哪个分区，只加载它；闲置的分区自动卸载，省内存。', en: 'When a question arrives, the router picks the intent and the lobe, loads only that, and unloads idle lobes to save memory.' },
      { t: 18.2, zh: '编程 Agent 通过 MCP 接进来；带上项目名，每个项目都有自己独立、不重名的记忆分区。', en: 'Coding agents like Codex and Claude Code plug in over MCP; pass a project name and every project gets its own uniquely named lobe.' },
    ],
    build: function (g) {
      const isl = [
        [N.L('支付服务', 'Payments'), N.OWNER[0], 330, 540],
        [N.L('个人书签', 'Bookmarks'), N.OWNER[4], 760, 630],
        [N.L('家庭账目', 'Family ledger'), N.OWNER[3], 1160, 630],
        ['📌 neuroqwen_v9', N.OWNER[2], 1590, 540],
      ].map(function (d) {
        const ig = island(g, d[0], d[1]);
        ig.pos = [d[2], d[3]];
        return ig;
      });
      const alpha = island(g, '📌 alpha', N.OWNER[1], 260);

      // router "lighthouse"
      const router = N.el('g', null, g);
      N.rect(router, -330, -120, 660, 250, { fill: 'rgba(56,225,255,0.07)', stroke: C.cyan, sw: 3, r: 26, glow: true });
      N.text(router, 0, -72, N.L('🧭 核心路由记忆 · 3-bit KV', '🧭 Core Router Memory · 3-bit KV'), { size: 32, anchor: 'middle', fill: C.cyan, weight: 800 });
      const catalog = [
        N.L('支付服务 · 回调、幂等、对账', 'Payments · callbacks, idempotency'),
        N.L('个人书签 · 文章、开源项目', 'Bookmarks · articles, repos'),
        N.L('家庭账目 · 借还款记录', 'Family ledger · loans & repayments'),
        N.L('📌 neuroqwen_v9 · 引擎、MCP、记忆校验', '📌 neuroqwen_v9 · engine, MCP, verification'),
      ].map(function (s, i) {
        return N.text(router, -290, -22 + i * 38, '▸ ' + s, { size: 24, fill: C.ink });
      });

      // MCP client
      const mcp = N.el('g', null, g);
      N.rect(mcp, 0, 0, 380, 150, { fill: C.panel2, stroke: C.violet, sw: 3 });
      N.text(mcp, 190, 52, '🤖 Codex · Claude Code', { size: 28, anchor: 'middle', weight: 750 });
      N.text(mcp, 190, 104, N.L('通过 MCP 调用', 'calling over MCP'), { size: 24, anchor: 'middle', fill: C.dim });
      const call1 = N.chip(g, 'memory_query(request, project="neuroqwen_v9")', { size: 19, stroke: C.violet, color: C.violet, mono: true });
      const call2 = N.chip(g, 'memory_add(request, project="alpha")', { size: 20, stroke: C.pink, color: C.pink, mono: true });
      const beam = N.el('path', { fill: 'none', stroke: C.cyan, 'stroke-width': 6, 'stroke-linecap': 'round', filter: 'url(#glow)' }, g);
      const beam2 = N.el('path', { fill: 'none', stroke: C.pink, 'stroke-width': 6, 'stroke-linecap': 'round', filter: 'url(#glow)' }, g);
      const uniq = N.chip(g, N.L('项目名唯一 · 首次写入自动创建 · 绝不跨项目', 'unique names · created on first write · never cross projects'), { size: 26, stroke: C.pink, color: C.pink });

      return function (t) {
        N.op(g, N.env(t, 0, 28, 0.5, 0.8));
        isl.forEach(function (ig, i) {
          const p = E.back(N.seg(t, 0.6 + i * 0.45, 1.4 + i * 0.45));
          N.place(ig, ig.pos[0], ig.pos[1] + Math.sin(t * 1.4 + i) * 6, p, 0, N.seg(t, 0.6 + i * 0.45, 1 + i * 0.45));
          const target = i === 3;
          const load = N.seg(t, 13, 14);
          N.op(ig.glow, target ? load * (0.6 + 0.4 * Math.sin(t * 4)) : 0);
          ig.status.textContent = t < 13 ? '' : target ? N.L('🔥 已载入', '🔥 loaded') : N.L('💤 空闲自动卸载', '💤 idle → unloaded');
          N.op(ig.status, N.seg(t, 13, 13.6));
          if (!target && t > 13) N.op(ig, 1 - 0.55 * N.seg(t, 13, 14));
        });
        N.place(router, 960, 250, E.back(N.seg(t, 5.6, 6.6)), 0, N.seg(t, 5.6, 6));
        catalog.forEach(function (c, i) { N.op(c, N.seg(t, 6.6 + i * 0.4, 7 + i * 0.4)); });
        N.place(mcp, 70, 130, 1, 0, N.seg(t, 10.4, 11) * 1);
        N.place(call1, 318, 330, E.back(N.seg(t, 11, 11.7)), 0, N.seg(t, 11, 11.4) * (1 - N.seg(t, 17.6, 18.2)));
        // beam: router -> neuroqwen island
        beam.setAttribute('d', 'M1180 330 C 1400 360, 1560 400, 1590 500');
        N.drawTo(beam, N.seg(t, 12, 13), 420);
        N.op(beam, 1 - N.seg(t, 17.6, 18.2));
        // project memory: a brand-new island appears
        N.place(call2, 330, 330, E.back(N.seg(t, 18.4, 19.1)), 0, N.seg(t, 18.4, 18.8));
        beam2.setAttribute('d', 'M1290 200 C 1420 190, 1520 200, 1580 250');
        N.drawTo(beam2, N.seg(t, 19.4, 20.2));
        const aIn = E.back(N.seg(t, 20, 21));
        N.place(alpha, 1640, 250, aIn * 0.7, 0, N.seg(t, 20, 20.4));
        alpha.status.textContent = N.L('🆕 自动创建', '🆕 auto-created');
        N.op(alpha.status, N.seg(t, 20.6, 21));
        N.op(alpha.glow, N.seg(t, 20.4, 21) * (0.5 + 0.5 * Math.sin(t * 4)));
        N.place(uniq, 960, 430, E.back(N.seg(t, 21.6, 22.3)), 0, N.seg(t, 21.6, 22));
      };
    },
  });

  // ==================================================================== 10 · Verification
  N.register({
    id: 'verify',
    dur: 22,
    title: { zh: '两层记忆校验', en: 'Two-layer memory verification' },
    cues: [
      { t: 0.4, zh: 'AI 自己写下的记忆，会不会记错？所以有了可选的两层记忆校验。', en: 'Could an AI misremember what it wrote down itself? Hence optional two-layer verification.' },
      { t: 5, zh: '开启后，AI 写入的记忆都带上「未确认」标记——连模型自己回答时都看得到。', en: "When on, AI-written memories carry an 'unconfirmed' tag — the model sees it too when answering." },
      { t: 9.6, zh: '外部 AI Agent 每次取 5 条，对照代码和文档核对：有依据就确认，没依据就跳过。', en: 'An external AI agent takes 5 at a time and checks each against code and docs: confirm with evidence, skip without.' },
      { t: 15.4, zh: '跳过的那些，交给你做最后的决定。', en: 'Whatever it skips comes to you for the final call.' },
    ],
    build: function (g) {
      const items = [
        [N.L('生产库端口 6432', 'Prod DB port 6432'), 'ok'],
        [N.L('CI 使用 Node 20', 'CI runs Node 20'), 'ok'],
        [N.L('迁移超时阈值 30s', 'Migration timeout 30s'), 'ok'],
        [N.L('老板喜欢周四开会', 'The boss likes Thursday meetings'), 'skip'],
        [N.L('测试账号已停用', 'Test account disabled'), 'skip'],
      ];
      const cards = items.map(function (it) {
        const cg = N.el('g', null, g);
        cg.box = N.rect(cg, 0, 0, 470, 66, { r: 14, fill: C.panel2, stroke: C.amber, sw: 3 });
        N.text(cg, 20, 43, it[0], { size: 25, fill: C.ink });
        cg.tag = N.text(cg, 452, 43, '〔⚠未确认〕', { size: 22, anchor: 'end', fill: C.amber, weight: 700 });
        cg.kind = it[1];
        return cg;
      });
      const agent = N.el('g', null, g);
      N.el('circle', { cx: 0, cy: 0, r: 92, fill: 'rgba(56,225,255,0.10)', stroke: C.cyan, 'stroke-width': 4, filter: 'url(#glow)' }, agent);
      N.text(agent, 0, 24, '🤖', { size: 84, anchor: 'middle' });
      N.text(agent, 0, 140, N.L('第一层 · AI Agent 校验', 'Layer 1 · AI agent'), { size: 28, anchor: 'middle', fill: C.cyan, weight: 750 });
      const evid = N.text(g, 0, 0, '📄 git 🔀 docs', { size: 30, anchor: 'middle', fill: C.dim });
      const page = N.chip(g, 'memory_verify_list · page_size=5', { size: 22, stroke: C.cyan, color: C.cyan, mono: true });
      const upd = N.chip(g, 'memory_verify_update · confirm / skip', { size: 22, stroke: C.cyan, color: C.cyan, mono: true });
      const human = N.el('g', null, g);
      N.el('circle', { cx: 0, cy: 0, r: 80, fill: 'rgba(244,114,182,0.10)', stroke: C.pink, 'stroke-width': 4 }, human);
      N.text(human, 0, 26, '🧑‍💻', { size: 76, anchor: 'middle' });
      N.text(human, 120, 12, N.L('第二层 · 人工校验', 'Layer 2 · you'), { size: 28, fill: C.pink, weight: 750 });
      const okPile = N.text(g, 0, 0, N.L('✅ 已确认', '✅ Confirmed'), { size: 30, anchor: 'middle', fill: C.green, weight: 800 });
      const sum = N.chip(g, N.L('AI 先核对，人做最终决定', 'AI checks first, you decide last'), { size: 40, stroke: C.violet, glow: true, sw: 4 });

      return function (t) {
        N.op(g, N.env(t, 0, 22, 0.5, 0.8));
        N.place(agent, 960, 330, E.back(N.seg(t, 8.6, 9.4)), 0, N.seg(t, 8.6, 9));
        N.place(page, 960, 520, 1, 0, N.seg(t, 9.6, 10.2) * (1 - N.seg(t, 17.6, 18)));
        N.place(upd, 960, 572, 1, 0, N.seg(t, 10.6, 11.2) * (1 - N.seg(t, 17.6, 18)));
        N.place(evid, 960, 200, 1, 0, N.seg(t, 10.4, 11) * (1 - N.seg(t, 15, 15.5)));
        N.place(human, 520, 700, E.back(N.seg(t, 14.6, 15.4)), 0, N.seg(t, 14.6, 15));
        N.place(okPile, 1600, 180, 1, 0, N.seg(t, 11.6, 12.2));
        let okN = 0;
        let skN = 0;
        cards.forEach(function (c, i) {
          const appear = E.out(N.seg(t, 0.8 + i * 0.35, 1.6 + i * 0.35));
          const toAgent = E.inOut(N.seg(t, 10.8 + i * 0.4, 11.6 + i * 0.4));
          const out = E.inOut(N.seg(t, 12 + i * 0.4, 13.2 + i * 0.4));
          let x = N.lerp(-500, 110, appear);
          let y = 200 + i * 86;
          x = N.lerp(x, 725, toAgent);
          y = N.lerp(y, 296, toAgent);
          let s = N.lerp(1, 0.5, toAgent);
          if (c.kind === 'ok') {
            x = N.lerp(x, 1370, out);
            y = N.lerp(y, 220 + okN * 84, out);
            s = N.lerp(s, 1, out);
            okN++;
            const done = N.seg(t, 12.4 + i * 0.4, 12.8 + i * 0.4);
            c.box.setAttribute('stroke', done > 0.5 ? C.green : C.amber);
            N.op(c.tag, 1 - done);
          } else {
            x = N.lerp(x, 1000, out);
            y = N.lerp(y, 640 + skN * 84, out);
            s = N.lerp(s, 1, out);
            skN++;
            // the human decides: first confirmed, second deleted
            const decide = N.seg(t, 17 + (c === cards[3] ? 0 : 1), 17.6 + (c === cards[3] ? 0 : 1));
            if (c === cards[3]) {
              c.box.setAttribute('stroke', decide > 0.5 ? C.green : C.pink);
              N.op(c.tag, 1 - decide);
            } else {
              c.box.setAttribute('stroke', decide > 0.3 ? C.red : C.pink);
              N.op(c, 1 - N.seg(t, 18.6, 19.2));
              if (t > 18.6) { x += (t - 18.6) * 80; }
            }
          }
          N.place(c, x, y, s, 0, Math.min(1, appear * 2) * (c === cards[4] ? 1 - N.seg(t, 18.6, 19.2) : 1));
        });
        N.place(sum, 960, 140, E.back(N.seg(t, 19.2, 20)), 0, N.seg(t, 19.2, 19.6));
      };
    },
  });

  // ==================================================================== 11 · Fully local + outro
  N.register({
    id: 'outro',
    dur: 18,
    title: { zh: '完全本地：你的记忆只属于你', en: 'Fully local: your memory stays yours' },
    cues: [
      { t: 0.4, zh: '一切都在你自己的电脑上：没有云、没有账号、没有遥测，回忆路径上零网络请求。', en: 'All of this happens on your own computer: no cloud, no account, no telemetry — not one network call on the recall path.' },
      { t: 6.8, zh: '你的记忆就是硬盘上的一个文件夹。备份它，就备份了一切。', en: 'Your memory is one folder on your disk. Back it up, and you have backed up everything.' },
      { t: 11.4, zh: 'NeuroQwen Memory —— 它不是在搜索，它是在回忆。', en: "NeuroQwen Memory — it doesn't search. It remembers." },
    ],
    build: function (g) {
      const laptop = N.el('g', null, g);
      N.rect(laptop, -330, -220, 660, 400, { r: 22, fill: '#0b1229', stroke: '#9aa8c9', sw: 5 });
      N.el('path', { d: 'M-420 196 H420 L380 236 H-380 Z', fill: '#9aa8c9' }, laptop);
      const mini = N.makeBrain(laptop);
      N.text(laptop, 0, 140, '🔒 ' + N.L('仅在本机', 'on this machine only'), { size: 28, anchor: 'middle', fill: C.green, weight: 750 });
      const chipTag = N.chip(g, 'Apple Silicon · MLX · Metal', { size: 26, stroke: C.blue, color: C.blue });
      const cloud = N.el('g', null, g);
      N.text(cloud, 0, 0, '☁️', { size: 120, anchor: 'middle' });
      N.el('line', { x1: -80, y1: -90, x2: 80, y2: 30, stroke: C.red, 'stroke-width': 12, 'stroke-linecap': 'round' }, cloud);
      const folder = N.chip(g, '📁 brain_state_v9/', { size: 30, stroke: C.amber, color: C.amber, mono: true });
      const facts = [N.L('无账号', 'no account'), N.L('无遥测', 'no telemetry'), N.L('回忆路径零网络请求', 'zero network calls on recall')].map(function (f) {
        return N.chip(g, f, { size: 26, stroke: C.green, color: C.green });
      });
      const end = N.el('g', null, g);
      const brain = N.makeBrain(end);
      const tagline = N.text(end, 960, 690, N.L('它不是在搜索，它是在回忆。', "It doesn't search. It remembers."), { size: 72, anchor: 'middle', weight: 800, fill: 'url(#gTitle)' });
      const name = N.text(end, 960, 780, 'NeuroQwen Memory', { size: 44, anchor: 'middle', weight: 750 });
      const url = N.text(end, 960, 836, 'github.com/nexusonelw/neuroqwen-memory', { size: 26, anchor: 'middle', fill: C.dim, mono: true });

      return function (t) {
        N.op(g, N.env(t, 0, 18, 0.5, 1.2));
        const first = 1 - N.seg(t, 10.4, 11.2);
        N.place(laptop, 960, 420, E.back(N.seg(t, 0.3, 1.2)), 0, N.seg(t, 0.3, 0.8) * first);
        mini.set(0, -40, 0.62, { t: t, mood: 'happy' });
        N.place(chipTag, 960, 690, 1, 0, N.seg(t, 1.6, 2.2) * first);
        N.place(cloud, 1580, 330, 1, 0, N.seg(t, 2.4, 3) * first);
        N.place(folder, 360, 330, E.back(N.seg(t, 7, 7.8)), 0, N.seg(t, 7, 7.4) * first);
        facts.forEach(function (f, i) {
          N.place(f, [560, 960, 1400][i], 790, E.back(N.seg(t, 3.4 + i * 0.5, 4.1 + i * 0.5)), 0, N.seg(t, 3.4 + i * 0.5, 3.8 + i * 0.5) * first);
        });
        const eIn = N.seg(t, 11, 12);
        N.op(end, eIn);
        brain.set(960, 380, 0.9 * E.back(N.seg(t, 11, 12.2)), { t: t, mood: t > 13 ? 'happy' : 'wow', glow: 1 });
        N.op(tagline, N.seg(t, 12, 13));
        N.op(name, N.seg(t, 13, 13.8));
        N.op(url, N.seg(t, 13.8, 14.6));
      };
    },
  });
})();
