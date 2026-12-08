/* Scenes 5–8: gaze retrieval · foveal injection · recall while thinking · add / update / delete. */
(function () {
  'use strict';
  const N = window.NQV;
  const C = N.C;
  const E = N.ease;

  // ==================================================================== 05 · Gaze retrieval
  N.register({
    id: 'gaze',
    dur: 34,
    title: { zh: '第二步：检索 = 注意力的凝视', en: 'Step 2: retrieval = where attention looks' },
    cues: [
      { t: 0.4, zh: '现在你问一个问题。它不去搜索，而是把问题直接送进挂着突触场的模型。', en: 'Now you ask a question. Nothing gets searched — it goes straight into the model with the synaptic field mounted.' },
      { t: 6.8, zh: '问题一层层往上走，高层的注意力头会自然地把目光投向相关的记忆突触。', en: 'As it rises layer by layer, the upper attention heads naturally turn their gaze toward the relevant memory synapses.' },
      { t: 13.6, zh: '可有些记忆本来就「显眼」，问什么都会被多看两眼。', en: "But some memories are always 'loud' — they get a glance whatever you ask." },
      { t: 17.4, zh: '所以要减去静息时的注意力：ΔAttn = 提问时的注意力 − 静息时的注意力。', en: 'So we subtract resting attention: ΔAttn = attention on the question − attention at rest.' },
      { t: 23.2, zh: '再算 Z 分数，真正被这个问题激发的记忆，会像尖峰一样冲过阈值。', en: 'A Z-score then makes the memories truly excited by this question spike past the threshold.' },
      { t: 28.6, zh: '这就是检索：不是余弦相似度，而是模型自己的注意力在看哪里。', en: "That's retrieval: not cosine similarity, but where the model's own attention is looking." },
    ],
    build: function (g) {
      const names = [
        N.L('部署说明', 'Deploy guide'),
        N.L('团建', 'Team outing'),
        N.L('回滚记录', 'Rollback log'),
        N.L('周报', 'Weekly'),
        N.L('书签', 'Bookmarks'),
        N.L('密码策略', 'Password policy'),
        N.L('CI 报错', 'CI errors'),
        N.L('菜谱', 'Recipes'),
      ];
      const qv = [0.62, 0.42, 0.8, 0.47, 0.36, 0.5, 0.72, 0.33];
      const rv = [0.58, 0.4, 0.22, 0.45, 0.34, 0.48, 0.25, 0.31];
      const win = [2, 6];

      const stack = N.makeStack(g, 8, 470, 14, { h: 28, labels: ['L0', 'L4', 'L8', 'L12', 'L16', 'L20', 'L24', 'L28'], color: C.cyan });
      const q = N.chip(g, N.L('❓ 上周部署为什么回滚了？', '❓ Why was last week’s deploy rolled back?'), { size: 30, stroke: C.amber });

      // synaptic field: 8 memories x 5 slots
      const field = N.el('g', null, g);
      N.rect(field, 0, 0, 800, 300, { fill: 'rgba(167,139,250,0.07)', stroke: C.violet, sw: 3 });
      N.text(field, 24, 42, N.L('突触场（每列 = 一条记忆）', 'Synaptic field (each column = one memory)'), { size: 24, fill: C.violet, weight: 700 });
      const cells = [];
      for (let m = 0; m < 8; m++) {
        N.text(field, 70 + m * 94, 90, '#' + (m + 1), { size: 22, anchor: 'middle', fill: N.OWNER[m], mono: true, weight: 700 });
        N.text(field, 70 + m * 94, 284, names[m], { size: 19, anchor: 'middle', fill: C.dim });
        const col = [];
        for (let k = 0; k < 4; k++) {
          col.push(N.el('rect', { x: 46 + m * 94, y: 106 + k * 38, width: 48, height: 30, rx: 6, fill: N.OWNER[m], opacity: 0.35 }, field));
        }
        cells.push(col);
      }
      const beams = [];
      for (let m = 0; m < 8; m++) beams.push(N.el('path', { fill: 'none', stroke: C.cyan, 'stroke-linecap': 'round' }, g));
      const eye = N.text(g, 0, 0, '👁', { size: 64, anchor: 'middle' });

      // chart
      const chart = N.el('g', null, g);
      N.el('line', { x1: 0, y1: 0, x2: 800, y2: 0, stroke: C.faint, 'stroke-width': 2 }, chart);
      const bars = qv.map(function (v, m) {
        const x = 30 + m * 96;
        const bq = N.el('rect', { x: x, width: 30, rx: 4, fill: C.cyan }, chart);
        const br = N.el('rect', { x: x + 34, width: 30, rx: 4, fill: '#64748b' }, chart);
        const bd = N.el('rect', { x: x + 12, width: 40, rx: 5, fill: C.amber }, chart);
        N.text(chart, x + 32, 30, '#' + (m + 1), { size: 20, anchor: 'middle', fill: N.OWNER[m], mono: true, weight: 700 });
        return { q: bq, r: br, d: bd };
      });
      const legend = N.el('g', null, chart);
      [[C.cyan, N.L('提问时注意力', 'Attn(question)')], ['#64748b', N.L('静息时注意力', 'Attn(rest)')], [C.amber, 'ΔAttn']].forEach(function (l, i) {
        N.el('rect', { x: i * 250, y: -310, width: 22, height: 22, rx: 4, fill: l[0] }, legend);
        N.text(legend, i * 250 + 32, -291, l[1], { size: 22, fill: C.dim });
      });
      const thr = N.el('line', { x1: 0, x2: 800, stroke: C.red, 'stroke-width': 3, 'stroke-dasharray': '10 8' }, chart);
      const thrLbl = N.text(chart, 800, 0, N.L('Z 分数阈值', 'Z-score threshold'), { size: 22, anchor: 'end', fill: C.red, weight: 700 });
      const formula = N.chip(g, 'ΔAttn = Attn(' + N.L('提问', 'question') + ') − Attn(' + N.L('静息', 'rest') + ')', { size: 30, stroke: C.amber, color: C.amber, mono: true });
      const hits = N.chip(g, N.L('命中：#3 回滚记录 · #7 CI 报错', 'Hits: #3 rollback log · #7 CI errors'), { size: 30, stroke: C.green, color: C.green, glow: true });
      const notCos = N.chip(g, N.L('不是余弦相似度 —— 是模型自己的目光', 'Not cosine similarity — the model’s own gaze'), { size: 34, stroke: C.violet, glow: true });

      const H = 260; // chart height scale
      return function (t) {
        N.op(g, N.env(t, 0, 34, 0.5, 0.8));
        N.place(stack.g, 170, 800, 1, 0, N.seg(t, 0.2, 0.8));
        // question rises into the stack
        const qIn = E.out(N.seg(t, 0.8, 2));
        const qUp = E.inOut(N.seg(t, 4.6, 6.4));
        N.place(q, 405, N.lerp(900, 850, qIn) - qUp * 40, 1 - qUp * 0.3, 0, N.seg(t, 0.8, 1.4) * (1 - N.seg(t, 6, 6.6)));
        const wave = N.seg(t, 6.4, 11) * 10 - 1;
        stack.bars.forEach(function (b, i) {
          N.op(b.fill, 0.85 * N.pulse(wave, i, 1.3) + (i >= 6 ? 0.45 * N.seg(t, 10.2, 11) * (1 - N.seg(t, 30, 31)) : 0));
        });
        N.place(field, 1000, 150, 1, 0, N.seg(t, 2.6, 3.4));
        const gaze = N.seg(t, 10.4, 12.2);
        beams.forEach(function (b, m) {
          const ty = 150 + 106 + 60;
          const tx = 1000 + 70 + m * 94;
          const w = (qv[m] - 0.25) * 18;
          b.setAttribute('d', 'M640 492 C 820 492, ' + (tx - 60) + ' 470, ' + tx + ' 412');
          b.setAttribute('stroke-width', Math.max(1, w).toFixed(1));
          N.drawTo(b, gaze);
          N.op(b, 0.25 + 0.55 * qv[m] * (1 - N.seg(t, 13, 14) * 0.6));
        });
        cells.forEach(function (col, m) {
          col.forEach(function (c) {
            const base = 0.3 + 0.55 * gaze * qv[m];
            const winGlow = win.indexOf(m) >= 0 ? N.seg(t, 25, 26) : 0;
            N.op(c, Math.max(base, winGlow));
            c.setAttribute('stroke', winGlow > 0 ? '#fff' : 'none');
            c.setAttribute('stroke-width', (3 * winGlow).toFixed(1));
          });
        });
        N.place(eye, 820, 470 + Math.sin(t * 2) * 6, E.back(N.seg(t, 10.6, 11.4)), 0, N.seg(t, 10.6, 11) * (1 - N.seg(t, 13.4, 14)));

        // chart: question bars, then resting bars, then the difference
        N.place(chart, 1000, 815, 1, 0, N.seg(t, 13.6, 14.2));
        const pq = E.out(N.seg(t, 14, 15.4));
        const pr = E.out(N.seg(t, 15.6, 17));
        const pd = E.inOut(N.seg(t, 19, 21));
        bars.forEach(function (b, m) {
          const hq = qv[m] * H * pq;
          const hr = rv[m] * H * pr;
          const hd = Math.max(0.02, qv[m] - rv[m]) * H * 1.6 * pd;
          b.q.setAttribute('y', (-hq).toFixed(1));
          b.q.setAttribute('height', hq.toFixed(1));
          b.r.setAttribute('y', (-hr).toFixed(1));
          b.r.setAttribute('height', hr.toFixed(1));
          N.op(b.q, 1 - pd * 0.85);
          N.op(b.r, 1 - pd * 0.85);
          b.d.setAttribute('y', (-hd).toFixed(1));
          b.d.setAttribute('height', hd.toFixed(1));
          const isWin = win.indexOf(m) >= 0;
          N.op(b.d, pd * (isWin ? 1 : 0.55 + 0.45 * (1 - N.seg(t, 25, 26))));
          b.d.setAttribute('filter', isWin && t > 25 ? 'url(#glow)' : '');
        });
        N.op(legend, N.seg(t, 14, 14.6));
        N.place(formula, 420, 250, 1, 0, N.seg(t, 17.6, 18.4) * (1 - N.seg(t, 24.4, 25)));
        const ty = -N.lerp(0, 0.34 * H * 1.6, E.out(N.seg(t, 23.4, 25)));
        thr.setAttribute('y1', ty.toFixed(1));
        thr.setAttribute('y2', ty.toFixed(1));
        thrLbl.setAttribute('y', (ty - 10).toFixed(1));
        N.op(thr, N.seg(t, 23.4, 23.8));
        N.op(thrLbl, N.seg(t, 23.6, 24));
        N.place(hits, 420, 250, E.back(N.seg(t, 25.6, 26.4)), 0, N.seg(t, 25.6, 26) * (1 - N.seg(t, 29, 29.5)));
        N.place(notCos, 420, 330, E.back(N.seg(t, 29.2, 30)), 0, N.seg(t, 29.2, 29.6));
      };
    },
  });

  // ==================================================================== 06 · Foveal injection
  N.register({
    id: 'fovea',
    dur: 26,
    title: { zh: '第三步：注入 = 中央凹聚焦', en: 'Step 3: injection = foveal focus' },
    cues: [
      { t: 0.4, zh: '被目光命中的记忆，接下来要「看清楚」。这一步很像人的眼睛。', en: 'The memories the gaze landed on now need to be seen clearly. This works a lot like your eye.' },
      { t: 5.8, zh: '3 位的突触场是周边视野：覆盖全部记忆，但有点模糊。', en: 'The 3-bit synaptic field is peripheral vision: it covers everything, a little blurry.' },
      { t: 11, zh: '命中的记忆从原文金库里被唤醒，以全精度挂进「工作突触池」——这就是中央凹。', en: 'The hits wake up from the raw vault and mount at full precision in the working synapse pool — the fovea.' },
      { t: 18, zh: '所以网址、命令、代码都能一字不差地说出来，提示词里却没塞进任何文字。', en: 'So URLs, commands and code come out exactly right — and not one chunk of text was stuffed into the prompt.' },
    ],
    build: function (g) {
      // eye
      const eyeG = N.el('g', null, g);
      N.el('path', { d: 'M-380 0 Q0 -300 380 0 Q0 300 -380 0 Z', fill: 'rgba(13,21,48,0.9)', stroke: C.dim, 'stroke-width': 4 }, eyeG);
      const blurG = N.el('g', { filter: 'url(#blur6)' }, eyeG);
      const rnd = N.rng(5);
      for (let i = 0; i < 70; i++) {
        const a = rnd() * Math.PI * 2;
        const r = 130 + rnd() * 190;
        N.el('rect', { x: Math.cos(a) * r - 9, y: Math.sin(a) * r * 0.55 - 7, width: 18, height: 14, rx: 3, fill: N.OWNER[i % 8], opacity: 0.8 }, blurG);
      }
      const fovea = N.el('circle', { cx: 0, cy: 0, r: 112, fill: '#0a1430', stroke: C.cyan, 'stroke-width': 4, filter: 'url(#glow)' }, eyeG);
      const fovText = N.text(eyeG, 0, -8, 'kubectl rollout\nundo deploy/api', { size: 19, anchor: 'middle', fill: C.ink, mono: true, weight: 700 });
      const pLbl = N.text(g, 0, 0, N.L('周边视野 · 3-bit 突触场\n全覆盖，略模糊', 'Peripheral · 3-bit synaptic field\nfull coverage, slightly blurry'), { size: 26, anchor: 'middle', fill: C.dim, weight: 600 });
      const fLbl = N.text(g, 0, 0, N.L('中央凹 · 全精度工作池', 'Fovea · full-precision working pool'), { size: 28, anchor: 'middle', fill: C.cyan, weight: 750 });

      // vault + cards + pool
      const vault = N.el('g', null, g);
      N.el('path', { d: 'M0 26 V140 A150 26 0 0 0 300 140 V26', fill: 'url(#gVault)', stroke: C.blue, 'stroke-width': 3 }, vault);
      N.el('ellipse', { cx: 150, cy: 26, rx: 150, ry: 26, fill: '#22305e', stroke: C.blue, 'stroke-width': 3 }, vault);
      N.text(vault, 150, 102, N.L('🔒 原文金库', '🔒 Raw vault'), { size: 28, anchor: 'middle', weight: 750 });
      const pool = N.el('g', null, g);
      N.rect(pool, 0, 0, 700, 300, { fill: 'rgba(56,225,255,0.07)', stroke: C.cyan, sw: 3 });
      N.text(pool, 350, 44, N.L('🧠 工作突触池 · bf16 全精度', '🧠 Working synapse pool · bf16 full precision'), { size: 28, anchor: 'middle', fill: C.cyan, weight: 750 });
      const cards = [
        ['#3', N.L('回滚原因：数据库迁移脚本超时（30s）', 'Cause: DB migration timed out (30s)'), N.OWNER[2]],
        ['#7', N.L('执行：kubectl rollout undo deploy/api', 'Ran: kubectl rollout undo deploy/api'), N.OWNER[6]],
      ].map(function (c) {
        const cg = N.el('g', null, g);
        N.rect(cg, 0, 0, 640, 76, { r: 14, fill: C.panel2, stroke: c[2], sw: 3 });
        N.text(cg, 22, 49, c[0], { size: 28, fill: c[2], mono: true, weight: 800 });
        N.text(cg, 88, 49, c[1], { size: 24, fill: C.ink, mono: c[0] === '#7' });
        return cg;
      });
      const mount = N.chip(g, N.L('⚡ 挂载到模型层', '⚡ mounted on the layers'), { size: 24, stroke: C.violet });
      // answer
      const ans = N.el('g', null, g);
      N.rect(ans, 0, 0, 1640, 120, { r: 20, fill: '#f5f7ff', stroke: 'none' });
      N.text(ans, 30, 50, N.L('🤖 回答', '🤖 Answer'), { size: 24, fill: '#5b6b95', weight: 800 });
      const answer = N.L(
        '上周回滚是因为数据库迁移脚本超时（30s），当时执行了 kubectl rollout undo deploy/api 回退。',
        'The rollback came from a DB migration timeout (30s); we ran kubectl rollout undo deploy/api.'
      );
      const ansT = N.text(ans, 30, 92, '', { size: 28, fill: '#0b1020', weight: 650 });
      const badges = [N.L('零提示词拼接', 'zero prompt stuffing'), N.L('细节零失真', 'details exact')].map(function (b, i) {
        return N.chip(g, b, { size: 26, stroke: [C.green, C.amber][i], color: [C.green, C.amber][i] });
      });

      return function (t) {
        N.op(g, N.env(t, 0, 26, 0.5, 0.8));
        const shift = E.inOut(N.seg(t, 9.4, 10.6));
        N.place(eyeG, N.lerp(960, 520, shift), N.lerp(470, 430, shift), N.lerp(1.15, 0.92, shift), 0, N.seg(t, 0.3, 1));
        const focus = N.seg(t, 2.4, 4.4);
        fovea.setAttribute('r', (112 * E.out(focus)).toFixed(1));
        N.op(fovText, N.seg(t, 4, 4.8));
        N.place(pLbl, N.lerp(960, 520, shift), N.lerp(820, 760, shift), 1, 0, N.seg(t, 5.8, 6.6));
        N.place(fLbl, N.lerp(960, 520, shift), N.lerp(150, 175, shift), 1, 0, N.seg(t, 7.6, 8.4));
        N.place(vault, 1430, 610, 1, 0, N.seg(t, 10.2, 10.8) * (1 - N.seg(t, 17, 17.6)));
        N.place(pool, 1080, 150, 1, 0, N.seg(t, 10.6, 11.2));
        cards.forEach(function (c, i) {
          const p = E.inOut(N.seg(t, 11.6 + i * 0.8, 13.2 + i * 0.8));
          N.place(c, N.lerp(1260, 1110, p), N.lerp(640, 230 + i * 92, p), N.lerp(0.4, 1, p), 0, N.seg(t, 11.6 + i * 0.8, 12 + i * 0.8));
        });
        N.place(mount, 1430, 490, E.back(N.seg(t, 14.6, 15.2)), 0, N.seg(t, 14.6, 15) * (1 - N.seg(t, 17, 17.6)));
        const aIn = N.seg(t, 17.4, 18);
        N.place(ans, 140, 700, 1, 0, aIn);
        ansT.textContent = N.typed(answer, N.seg(t, 18, 23));
        badges.forEach(function (b, i) {
          N.place(b, 1460 + i * 0, 520 + i * 70 + 0, E.back(N.seg(t, 22.6 + i * 0.4, 23.2 + i * 0.4)), 0, N.seg(t, 22.6 + i * 0.4, 23 + i * 0.4));
        });
      };
    },
  });

  // ==================================================================== 07 · Recall while thinking
  N.register({
    id: 'listen',
    dur: 26,
    title: { zh: '边想边回忆：边答边注', en: 'Remembering mid-thought' },
    cues: [
      { t: 0.4, zh: '更有意思的是：模型在思考和回答的过程中，一直都在「回忆」。', en: 'Even better: the model keeps remembering while it thinks and answers.' },
      { t: 5.8, zh: '引擎持续监听隐藏层：思路一到新话题，相关记忆就实时闪回，热追加到当前位置。', en: 'The engine keeps listening to the hidden layers; when the thought reaches a new topic, related memories flash back and are hot-appended at the cursor.' },
      { t: 13.6, zh: '模型也可以主动调用 recall_memory，就像人说：「等等，我想想……」', en: "The model can also call recall_memory itself — like saying, 'wait, let me think…'" },
      { t: 20.2, zh: '思考到哪里，就想起到哪里。', en: 'Wherever the thought goes, the memory follows.' },
    ],
    build: function (g) {
      const panel = N.el('g', null, g);
      N.rect(panel, 0, 0, 1600, 360, { fill: C.panel, stroke: C.line });
      N.text(panel, 34, 56, N.L('💭 思考中…', '💭 Thinking…'), { size: 30, fill: C.violet, weight: 750 });
      const lines = [
        N.L('用户问回滚原因 → 看起来和数据库迁移有关……', 'User asks about the rollback → looks related to the DB migration…'),
        N.L('迁移脚本当时的超时阈值是多少？', 'What was the migration script’s timeout back then?'),
        N.L('还需要确认迁移脚本的超时配置在哪里……', 'Still need to find where the migration timeout is configured…'),
      ];
      const lineEls = lines.map(function (l, i) {
        return N.text(panel, 34, 120 + i * 82, '', { size: 30, fill: C.ink });
      });
      const cursor = N.el('rect', { width: 4, height: 34, fill: C.cyan }, panel);
      const flash1 = N.chip(g, N.L('⚡ 闪回注入 #12 · migrate_v42.sql 超时阈值 30s', '⚡ flashback #12 · migrate_v42.sql timeout 30s'), { size: 26, stroke: C.amber, color: C.amber, glow: true, mono: false });
      const tool = N.chip(g, '🔍 recall_memory(' + N.L('「迁移脚本 超时配置」', '"migration timeout config"') + ')', { size: 26, stroke: C.cyan, color: C.cyan, mono: true });
      const flash2 = N.chip(g, N.L('⚡ 注入 #15 · #16 · config/db.yaml', '⚡ injected #15 · #16 · config/db.yaml'), { size: 26, stroke: C.green, color: C.green, glow: true });

      // hidden-state monitor
      const mon = N.el('g', null, g);
      N.rect(mon, 0, 0, 1600, 170, { fill: 'rgba(13,21,48,0.7)', stroke: C.line });
      N.text(mon, 30, 44, N.L('👂 隐藏层监听', '👂 Hidden-layer listener'), { size: 26, fill: C.dim, weight: 700 });
      const wave = N.el('path', { fill: 'none', stroke: C.cyan, 'stroke-width': 3 }, mon);
      const thrLine = N.el('line', { x1: 260, x2: 1580, y1: 70, y2: 70, stroke: C.red, 'stroke-width': 2, 'stroke-dasharray': '8 8' }, mon);
      const spikes = [8.2, 16.4];
      const tagline = N.chip(g, N.L('思考到哪里，就想起到哪里', 'Wherever the thought goes, memory follows'), { size: 44, stroke: C.violet, glow: true, sw: 4 });

      return function (t) {
        N.op(g, N.env(t, 0, 26, 0.5, 0.8));
        N.place(panel, 160, 150, 1, 0, N.seg(t, 0.2, 0.8));
        const spans = [[1.2, 6.2], [9.6, 12.6], [12.8, 14.4]];
        let cx = 34;
        let cy = 120;
        lineEls.forEach(function (el, i) {
          const p = N.seg(t, spans[i][0], spans[i][1]);
          el.textContent = N.typed(lines[i], p);
          if (p > 0) {
            cx = 34 + N.measure(el.textContent, 30);
            cy = 120 + i * 82;
          }
        });
        cursor.setAttribute('x', Math.min(1560, cx + 4).toFixed(1));
        cursor.setAttribute('y', (cy - 28).toFixed(1));
        N.op(cursor, Math.floor(t * 2.5) % 2 ? 1 : 0.2);
        // monitor waveform scrolling, with spikes at topic changes
        N.place(mon, 160, 610, 1, 0, N.seg(t, 1, 1.6));
        let d = '';
        for (let i = 0; i <= 132; i++) {
          const x = 260 + i * 10;
          const tt = t - (132 - i) * 0.05;
          let y = 120 + Math.sin(tt * 7.1) * 8 + Math.sin(tt * 3.3 + 1) * 10;
          spikes.forEach(function (s) { y -= 80 * N.pulse(tt, s, 0.35); });
          d += (i ? ' L' : 'M') + x + ' ' + y.toFixed(1);
        }
        wave.setAttribute('d', d);
        N.op(thrLine, 0.7);
        const f1 = E.back(N.seg(t, 8.6, 9.4));
        N.place(flash1, 1330, 300, f1, 0, N.seg(t, 8.6, 9) * (1 - N.seg(t, 19.6, 20.2)));
        const tl = E.back(N.seg(t, 14.4, 15.1));
        N.place(tool, 700, 548, tl, 0, N.seg(t, 14.4, 14.8) * (1 - N.seg(t, 19.6, 20.2)));
        const f2 = E.back(N.seg(t, 16.8, 17.6));
        N.place(flash2, 1360, 548, f2, 0, N.seg(t, 16.8, 17.2) * (1 - N.seg(t, 19.6, 20.2)));
        const tg = E.back(N.seg(t, 20.4, 21.2));
        N.place(tagline, 960, 450, tg, 0, N.seg(t, 20.4, 20.8));
        N.op(panel, N.seg(t, 0.2, 0.8) * (1 - 0.75 * N.seg(t, 20, 20.6)));
        N.op(mon, N.seg(t, 1, 1.6) * (1 - 0.75 * N.seg(t, 20, 20.6)));
      };
    },
  });

  // ==================================================================== 08 · Add / update / delete
  N.register({
    id: 'crud',
    dur: 36,
    title: { zh: '记忆的增、改、删', en: 'Adding, updating, deleting' },
    cues: [
      { t: 0.4, zh: '记忆不只会被读，也会被写。每句话进来，先过一道约 120 毫秒的「前额叶意图判别」。', en: "Memory isn't read-only. Every message first passes a ~120 ms 'prefrontal' intent check." },
      { t: 5.6, zh: '它判断你是在提问、让它记住一件事、立一条长期规则，还是让它忘掉什么。', en: 'Are you asking, asking it to remember, setting a lasting rule, or asking it to forget?' },
      { t: 10, zh: '新增：原文入库，突触直接追加到突触场末尾——一眨眼的事，不用重建索引。', en: 'Add: the text goes into the vault and its synapses are appended to the field — in a blink, no full rebuild.' },
      { t: 17, zh: '更新：精准找到那一条，切掉它的旧突触，追加新版本，时间戳一起刷新。', en: 'Update: find exactly that memory, cut out its old synapses, append the new version, refresh the timestamp.' },
      { t: 26, zh: '删除：属于它的突触槽被物理切除，原文一并删掉，干干净净。', en: 'Delete: its synaptic slots are physically excised and the original removed with them. Clean.' },
    ],
    build: function (g) {
      const say = N.chip(g, '', { size: 32, stroke: C.amber, w: 760 });
      const sayText = say.lastChild;
      const prism = N.el('g', null, g);
      N.el('path', { d: 'M0 -70 L90 60 L-90 60 Z', fill: 'rgba(167,139,250,0.18)', stroke: C.violet, 'stroke-width': 4, filter: 'url(#softGlow)' }, prism);
      N.text(prism, 0, 34, '~120ms', { size: 22, anchor: 'middle', fill: C.violet, mono: true, weight: 700 });
      const prismLbl = N.text(g, 0, 0, N.L('前额叶意图判别', 'Prefrontal intent check'), { size: 24, anchor: 'start', fill: C.dim, weight: 650 });
      const lanes = [
        ['🔍', N.L('查询检索', 'Query')],
        ['🧬', N.L('主动铭刻', 'Remember')],
        ['📌', N.L('核心法则', 'Core rule')],
        ['🗑️', N.L('记忆抹除', 'Forget')],
      ].map(function (l) {
        return N.chip(g, l[0] + ' ' + l[1], { size: 26, stroke: C.line, w: 250 });
      });
      const laneX = [420, 790, 1130, 1500];
      const rays = laneX.map(function (x) {
        return N.el('line', { x1: 960, y1: 340, x2: x, y2: 420, stroke: C.faint, 'stroke-width': 3 }, g);
      });

      // slot strip
      const strip = N.el('g', null, g);
      const segs = [
        { id: '#1', w: 150, c: N.OWNER[0] },
        { id: '#2', w: 110, c: N.OWNER[1] },
        { id: '#3', w: 170, c: N.OWNER[2] },
        { id: '#4', w: 120, c: N.OWNER[3] },
        { id: '#5', w: 140, c: N.OWNER[4] },
        { id: '#6', w: 100, c: N.OWNER[5] },
        { id: '#7', w: 130, c: N.OWNER[6] },
        { id: '#8', w: 110, c: N.OWNER[7] },
        { id: '#9', w: 130, c: '#e879f9' },
        { id: '#9′', w: 130, c: '#e879f9' },
      ].map(function (s) {
        const sg = N.el('g', null, strip);
        s.rect = N.el('rect', { y: 0, height: 66, rx: 10, fill: s.c }, sg);
        s.ticks = N.el('g', { stroke: 'rgba(6,10,23,0.55)', 'stroke-width': 2 }, sg);
        s.label = N.text(sg, 0, 108, s.id, { size: 24, anchor: 'middle', fill: s.c, mono: true, weight: 800 });
        s.g = sg;
        return s;
      });
      const stripTitle = N.text(g, 960, 586, N.L('突触场（每一格是一个突触槽，颜色 = 所属记忆）', 'Synaptic field (each cell is a slot; colour = owning memory)'), { size: 24, anchor: 'middle', fill: C.dim });
      const note = N.chip(g, '', { size: 28, stroke: C.green, color: C.green, w: 900 });
      const noteText = note.lastChild;
      const lens = N.text(g, 0, 0, '🔍', { size: 60, anchor: 'middle' });
      const crumbs = [];
      const rnd = N.rng(3);
      for (let i = 0; i < 14; i++) crumbs.push({ el: N.el('rect', { width: 14, height: 14, rx: 3, fill: C.red }, g), dx: (rnd() - 0.5) * 160, dy: 80 + rnd() * 140, r: rnd() * 360 });

      function scaleOf(s, t) {
        if (s.id === '#9') return E.out(N.seg(t, 10.6, 11.8)) * (1 - E.in(N.seg(t, 19.4, 20.4)));
        if (s.id === '#9′') return E.out(N.seg(t, 20.8, 22));
        if (s.id === '#4') return 1 - E.inOut(N.seg(t, 28.6, 29.8));
        return 1;
      }

      return function (t) {
        N.op(g, N.env(t, 0, 36, 0.5, 0.8));
        const utter = t < 16.4
          ? N.L('🗣 「记住：生产库端口改成 5433」', '🗣 "Remember: the prod DB port is now 5433"')
          : t < 25.4
          ? N.L('🗣 「生产库端口改成 6432 了」', '🗣 "The prod DB port changed to 6432"')
          : N.L('🗣 「忘掉旧的测试账号那条」', '🗣 "Forget the old test-account note"');
        sayText.textContent = utter;
        const flip = Math.min(N.pulse(t, 16.4, 0.3), 1) + Math.min(N.pulse(t, 25.4, 0.3), 1);
        N.place(say, 960, 172, 1 - flip * 0.08, 0, N.seg(t, 0.3, 0.9) * (1 - flip * 0.6));
        N.place(prism, 960, 280, E.back(N.seg(t, 1, 1.8)), 0, N.seg(t, 1, 1.4));
        N.place(prismLbl, 1072, 286, 1, 0, N.seg(t, 1.6, 2.2));
        const active = t < 4 ? -1 : t < 25.4 ? 1 : 3;
        lanes.forEach(function (l, i) {
          const p = E.back(N.seg(t, 2 + i * 0.3, 2.6 + i * 0.3));
          const on = i === active ? 1 : 0;
          l.firstChild.setAttribute('stroke', on ? (i === 3 ? C.red : C.green) : C.line);
          l.firstChild.setAttribute('filter', on ? 'url(#glow)' : '');
          N.place(l, laneX[i], 440, p * (1 + 0.06 * on), 0, N.seg(t, 2 + i * 0.3, 2.4 + i * 0.3) * (on || active < 0 ? 1 : 0.45));
        });
        rays.forEach(function (r, i) {
          N.op(r, N.seg(t, 2, 2.6) * (i === active ? 1 : 0.25));
          r.setAttribute('stroke', i === active ? (i === 3 ? C.red : C.green) : C.faint);
        });

        // strip layout (cumulative widths so cuts close the gap)
        N.op(strip, N.seg(t, 6.6, 7.4));
        N.op(stripTitle, N.seg(t, 7, 7.6));
        let x = 0;
        const layout = [];
        segs.forEach(function (s) {
          const k = scaleOf(s, t);
          const w = s.w * k;
          layout.push([s, x, w, k]);
          x += w + (k > 0.01 ? 8 : 0);
        });
        const x0 = 960 - x / 2;
        layout.forEach(function (row) {
          const s = row[0];
          const sx = x0 + row[1];
          s.rect.setAttribute('x', sx.toFixed(1));
          s.rect.setAttribute('width', Math.max(0, row[2]).toFixed(1));
          s.label.setAttribute('x', (sx + row[2] / 2).toFixed(1));
          N.op(s.g, row[3] > 0.02 ? 1 : 0);
          while (s.ticks.firstChild) s.ticks.removeChild(s.ticks.firstChild);
          for (let tx = 22; tx < row[2] - 6; tx += 22) N.el('line', { x1: sx + tx, y1: 6, x2: sx + tx, y2: 60 }, s.ticks);
          const red = s.id === '#4' ? N.seg(t, 26.6, 27.2) : 0;
          s.rect.setAttribute('fill', red > 0 ? C.red : s.c);
          const hl = s.id === '#9' ? N.pulse(t, 18.4, 0.8) : 0;
          s.rect.setAttribute('stroke', hl > 0.05 ? '#fff' : 'none');
          s.rect.setAttribute('stroke-width', (5 * hl).toFixed(1));
        });
        N.place(strip, 0, 640, 1, 0, N.seg(t, 6.6, 7.4));
        // magnifier finds #9 during the update
        const s9 = layout[8];
        N.place(lens, x0 + s9[1] + 60, 610, 1, 0, N.pulse(t, 18.4, 1));
        // crumbs fall when #4 is excised
        const s4 = layout[3];
        crumbs.forEach(function (c, i) {
          const p = N.seg(t, 28.6, 30.2);
          c.el.setAttribute('x', (x0 + 3 * 0 + s4[1] + (i % 7) * 16 + c.dx * p).toFixed(1));
          c.el.setAttribute('y', (650 + Math.floor(i / 7) * 20 + c.dy * E.in(p)).toFixed(1));
          N.op(c.el, p > 0 && p < 1 ? 1 - p : 0);
        });
        const msg = t < 16.4
          ? N.L('⚡ 新增：原文入库 + 突触增量追加 · 不重建索引', '⚡ Add: text to the vault + synapses appended · no rebuild')
          : t < 25.4
          ? N.L('✏️ 更新：精准定位 → 切除旧突触 → 追加新版本 · 🕒 时间戳刷新', '✏️ Update: locate → excise old → append new · 🕒 timestamp refreshed')
          : N.L('🗑️ 删除：突触槽物理切除 · 原文同步删除', '🗑️ Delete: slots physically excised · original removed');
        noteText.textContent = msg;
        const nOn = t < 16.4 ? N.seg(t, 12, 12.6) : t < 25.4 ? N.seg(t, 22.2, 22.8) : N.seg(t, 30.2, 30.8);
        note.firstChild.setAttribute('stroke', t < 25.4 ? C.green : C.red);
        noteText.setAttribute('fill', t < 25.4 ? C.green : C.red);
        note.firstChild.setAttribute('width', N.measure(msg, 28) + 60);
        note.firstChild.setAttribute('x', -(N.measure(msg, 28) + 60) / 2);
        N.place(note, 960, 860, 1, 0, nOn * (1 - (t > 15.8 && t < 16.4 ? N.seg(t, 15.8, 16.3) : 0) - (t > 24.8 && t < 25.4 ? N.seg(t, 24.8, 25.3) : 0)));
      };
    },
  });
})();
