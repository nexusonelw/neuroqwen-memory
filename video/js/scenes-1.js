/* Scenes 1–4: intro · the RAG problem · the idea · chunking & consolidation. */
(function () {
  'use strict';
  const N = window.NQV;
  const C = N.C;
  const E = N.ease;

  // ==================================================================== 01 · Intro
  N.register({
    id: 'intro',
    dur: 14,
    title: { zh: '开场：搜索，还是回忆？', en: 'Intro: search, or remember?' },
    cues: [
      { t: 0.4, zh: '你有没有想过：AI 读你的笔记时，是在「搜索」，还是真的「想起来」了？', en: 'Ever wondered: when an AI reads your notes, is it searching — or actually remembering?' },
      { t: 5.2, zh: '这是 NeuroQwen —— 一个完全跑在你自己电脑上的 AI 记忆系统。', en: 'This is NeuroQwen — an AI memory system that runs entirely on your own computer.' },
      { t: 9.6, zh: '它不搜索，它回忆。下面每一步，都对照它的真实源码来讲。', en: "It doesn't search. It remembers. Every step ahead is read straight from its source code." },
    ],
    build: function (g) {
      const brain = N.makeBrain(g);
      const bubble = N.bubble(g, N.L('我是在搜索……\n还是在回忆？', 'Am I searching…\nor remembering?'), { w: 430, h: 150, size: 36 });
      const title = N.text(g, 960, 690, 'NeuroQwen Memory', { size: 104, anchor: 'middle', weight: 800, fill: 'url(#gTitle)', ls: 2 });
      const sub = N.text(g, 960, 758, N.L('让本地 AI 拥有「意识层面」的记忆', 'Memory at the level of consciousness, for local AI'), { size: 40, anchor: 'middle', fill: C.dim, weight: 600 });
      const chips = [
        N.L('0 向量库', '0 vector DB'),
        N.L('0 云端', '0 cloud'),
        N.L('1 次前向传播 = 回忆', '1 forward pass = recall'),
      ].map(function (lb, i) {
        return N.chip(g, lb, { size: 30, stroke: [C.cyan, C.violet, C.amber][i], glow: true });
      });
      const sparks = [];
      const rnd = N.rng(7);
      for (let i = 0; i < 26; i++) {
        sparks.push({ el: N.el('circle', { r: 3 + rnd() * 4, fill: rnd() > 0.5 ? C.cyan : C.violet, filter: 'url(#softGlow)' }, g), a: rnd() * 6.28, d: 200 + rnd() * 380 });
      }

      return function (t) {
        N.op(g, N.env(t, 0, 14, 0.6, 0.8));
        // sparks converge into the brain, then orbit
        const gather = E.inOut(N.seg(t, 0, 2));
        sparks.forEach(function (s, i) {
          const ang = s.a + t * 0.25 * (i % 2 ? 1 : -1);
          const r = N.lerp(s.d + 400, 230 + (i % 5) * 18, gather);
          s.el.setAttribute('cx', (960 + Math.cos(ang) * r).toFixed(1));
          s.el.setAttribute('cy', (390 + Math.sin(ang) * r * 0.55).toFixed(1));
          N.op(s.el, 0.25 + 0.6 * gather * (0.5 + 0.5 * Math.sin(t * 2 + i)));
        });
        const pop = E.back(N.seg(t, 0.6, 1.9));
        const up = E.inOut(N.seg(t, 9, 10.6));
        const think = t > 4.6 && t < 9.4;
        brain.set(960, 360 - up * 40, 0.95 * pop, {
          t: t,
          mood: t > 9.4 ? 'happy' : think ? 'think' : 'happy',
          look: think ? [14 + Math.sin(t * 3) * 6, -10] : undefined,
        });
        const bIn = E.back(N.seg(t, 4.6, 5.4)) * (1 - N.seg(t, 9, 9.6));
        N.place(bubble, 1150, 130, bIn, 0, N.clamp(bIn, 0, 1));
        N.op(title, N.seg(t, 2.2, 3.4));
        N.place(title, 0, (1 - E.out(N.seg(t, 2.2, 3.4))) * 30 - up * 30);
        N.op(sub, N.seg(t, 3.2, 4.4));
        N.place(sub, 0, -up * 30);
        chips.forEach(function (c, i) {
          const p = E.back(N.seg(t, 10.2 + i * 0.5, 11 + i * 0.5));
          const x = [610, 960, 1340][i];
          N.place(c, x, 845 - (1 - p) * 40, 0.6 + 0.4 * p, 0, N.seg(t, 10.2 + i * 0.5, 10.8 + i * 0.5));
        });
      };
    },
  });

  // ==================================================================== 02 · RAG
  N.register({
    id: 'rag',
    dur: 26,
    title: { zh: '传统做法：搜出来，再照着念', en: 'The usual way: search, then read aloud' },
    cues: [
      { t: 0.4, zh: '几乎所有「和笔记对话」的工具都是这一套：切块、算向量、存进向量库……', en: "Nearly every 'chat with your notes' tool works like this: chunk it, embed it, store the vectors…" },
      { t: 7.4, zh: '提问时，按余弦相似度找出「最像」的几段，再粘贴进提示词。', en: '…then grab the most cosine-similar chunks and paste them into the prompt.' },
      { t: 13.4, zh: '问题是：相似不等于相关。搜错了，模型就一本正经地念错。', en: "The catch: similar isn't relevant. Retrieve the wrong chunk, and the model confidently reads out the wrong thing." },
      { t: 19.6, zh: '而且模型自己什么都没学到——它只是一个被冻住的朗读者。', en: "And the model learns nothing — it's a frozen narrator reading search results." },
    ],
    build: function (g) {
      const steps = [
        ['📄', N.L('文档', 'Docs')],
        ['✂️', N.L('切块', 'Chunk')],
        ['🔢', N.L('向量化', 'Embed')],
        ['🗄️', N.L('向量库', 'Vector DB')],
        ['📏', N.L('余弦 Top-K', 'Cosine top-k')],
        ['📋', N.L('拼进提示词', 'Paste in prompt')],
      ];
      const boxes = steps.map(function (s, i) {
        const bg = N.el('g', null, g);
        N.rect(bg, -105, -75, 210, 150, { fill: C.panel2, stroke: C.line });
        N.text(bg, 0, -8, s[0], { size: 54, anchor: 'middle' });
        N.text(bg, 0, 50, s[1], { size: 28, anchor: 'middle', weight: 650 });
        return bg;
      });
      const bx = function (i) { return 170 + i * 255; };
      const arrows = [];
      for (let i = 0; i < 6; i++) {
        arrows.push(N.arrow(g, bx(i) + 112, 330, bx(i + 1) - 116, 330, { color: C.faint, sw: 5 }));
      }
      // frozen model
      const ice = N.el('g', null, g);
      N.rect(ice, -120, -120, 240, 240, { r: 34, fill: 'rgba(96,165,250,0.16)', stroke: '#93c5fd', sw: 4 });
      N.text(ice, 0, -10, '🤖', { size: 92, anchor: 'middle' });
      N.text(ice, 0, 82, N.L('冻结的模型', 'Frozen model'), { size: 26, anchor: 'middle', fill: '#bfdbfe', weight: 700 });
      const flakes = [N.text(ice, -96, -82, '❄', { size: 34, fill: '#bfdbfe' }), N.text(ice, 74, 104, '❄', { size: 30, fill: '#bfdbfe' })];

      const packet = N.el('circle', { r: 14, fill: C.cyan, filter: 'url(#glow)' }, g);

      const q = N.chip(g, N.L('❓ 上周部署为什么回滚了？', '❓ Why was last week’s deploy rolled back?'), { size: 30, stroke: C.amber });
      const results = [
        ['0.83', N.L('周五团建：部署完去吃火锅 🍲', 'Friday team outing: hotpot after the deploy 🍲'), C.red],
        ['0.81', N.L('部署脚本 v2 使用说明', 'Deploy script v2 user guide'), C.dim],
        ['0.79', N.L('回滚记录：迁移脚本超时', 'Rollback log: migration script timed out'), C.green],
      ].map(function (r) {
        const cg = N.el('g', null, g);
        N.rect(cg, 0, 0, 560, 70, { r: 14, fill: C.panel, stroke: r[2], sw: 2.5 });
        N.text(cg, 22, 46, r[0], { size: 28, fill: C.amber, mono: true, weight: 700 });
        N.text(cg, 110, 46, r[1], { size: 26, fill: C.ink });
        return cg;
      });
      const top1 = N.chip(g, 'Top-1', { size: 24, stroke: C.red, color: C.red });
      const say = N.bubble(g, N.L('根据资料：上周部署后，\n大家去吃了火锅 🍲', 'According to the sources:\neveryone went for hotpot 🍲'), { w: 470, h: 140, size: 32, tail: 380 });
      const stamps = [
        N.chip(g, N.L('相似 ≠ 相关', 'similar ≠ relevant'), { size: 40, stroke: C.red, color: C.red, fill: 'rgba(251,113,133,0.12)', sw: 4 }),
        N.chip(g, N.L('搜错 = 答错', 'wrong search = wrong answer'), { size: 40, stroke: C.red, color: C.red, fill: 'rgba(251,113,133,0.12)', sw: 4 }),
        N.chip(g, N.L('模型什么都没学到，只是在念搜索结果', 'The model learned nothing — it just reads results aloud'), { size: 34, stroke: C.amber, color: C.amber, fill: 'rgba(251,191,36,0.10)', sw: 3 }),
      ];

      return function (t) {
        N.op(g, N.env(t, 0, 26, 0.5, 0.8));
        boxes.forEach(function (b, i) {
          const p = E.back(N.seg(t, 0.4 + i * 0.8, 1.1 + i * 0.8));
          N.place(b, bx(i), 330, 0.4 + 0.6 * p, 0, N.seg(t, 0.4 + i * 0.8, 0.9 + i * 0.8));
        });
        arrows.forEach(function (a, i) {
          N.drawTo(a, N.seg(t, 1.0 + i * 0.8, 1.5 + i * 0.8));
        });
        const iceIn = E.back(N.seg(t, 5.2, 6.1));
        const shiver = t > 19.5 ? Math.sin(t * 40) * 3 * N.seg(t, 19.5, 20) * (1 - N.seg(t, 23, 24)) : 0;
        N.place(ice, 1705 + shiver, 330, 0.5 + 0.5 * iceIn, 0, N.seg(t, 5.2, 5.8));
        flakes.forEach(function (f, i) { N.op(f, 0.5 + 0.5 * Math.sin(t * 2 + i)); });
        // data packet travelling along the pipeline (loops twice)
        const lp = ((t - 2) % 3) / 3;
        const px = N.lerp(170, 1600, lp);
        N.place(packet, 0, 0, 1, 0, t > 2 && t < 7.6 ? 1 : 0);
        packet.setAttribute('cx', px.toFixed(1));
        packet.setAttribute('cy', (330 + Math.sin(lp * Math.PI * 6) * 8).toFixed(1));

        // question + results
        const qIn = E.out(N.seg(t, 7.6, 8.4));
        N.place(q, bx(4), 160 + (1 - qIn) * -40, 1, 0, qIn * (1 - N.seg(t, 24.5, 25.2)));
        results.forEach(function (r, i) {
          const p = E.out(N.seg(t, 9 + i * 0.45, 9.6 + i * 0.45));
          N.place(r, 600, 470 + i * 88 + (1 - p) * -30, 1, 0, p);
        });
        const pickP = N.seg(t, 11.2, 11.6);
        N.place(top1, 540, 505, E.back(pickP), 0, pickP * (1 - N.seg(t, 12.6, 13)));
        // the wrong card flies to the frozen model
        const fly = E.inOut(N.seg(t, 12, 13.2));
        if (t > 12) N.place(results[0], N.lerp(600, 1500, fly), N.lerp(470, 440, fly), N.lerp(1, 0.45, fly), 0, 1 - N.seg(t, 13, 13.3));
        const sIn = E.back(N.seg(t, 13.4, 14.1));
        N.place(say, 1290, 520, sIn, 0, N.clamp(sIn, 0, 1) * (1 - N.seg(t, 24.5, 25.2)));
        stamps.forEach(function (s, i) {
          const at = [15.2, 16.6, 20.2][i];
          const p = E.elastic(N.seg(t, at, at + 0.7));
          const pos = [[330, 560], [330, 660], [960, 800]][i];
          N.place(s, pos[0], pos[1], N.lerp(1.8, 1, p), i === 2 ? 0 : -4, N.seg(t, at, at + 0.2));
        });
      };
    },
  });

  // ==================================================================== 03 · The idea
  N.register({
    id: 'idea',
    dur: 22,
    title: { zh: '换个思路：把记忆长进模型里', en: 'A different idea: grow memory into the model' },
    cues: [
      { t: 0.4, zh: 'NeuroQwen 把整条流水线拿掉了：零向量、零向量库、零关键词索引、零 Top-K、零拼接。', en: 'NeuroQwen removes the whole pipeline: zero embeddings, zero vector DB, zero keyword index, zero top-k, zero prompt stuffing.' },
      { t: 7.2, zh: '记忆被直接写进模型自己的注意力层，变成常驻的「突触场」——像大脑长出了新突触。', en: "Memories are written straight into the model's own attention layers as a resident 'synaptic field' — like growing new synapses." },
      { t: 14.4, zh: '于是回忆就是一次普通的前向传播：问题流过网络，相关的记忆自己就亮了。', en: 'So recall is one ordinary forward pass: the question flows through the network and the relevant memories light up on their own.' },
    ],
    build: function (g) {
      const zeros = [
        N.L('Embedding 向量', 'Embeddings'),
        N.L('向量数据库', 'Vector database'),
        N.L('BM25 关键词', 'BM25 keywords'),
        N.L('Top-K 闸门', 'Top-k gate'),
        N.L('提示词拼接', 'Prompt stuffing'),
      ].map(function (lb) {
        const cg = N.el('g', null, g);
        N.rect(cg, -150, -80, 300, 160, { fill: C.panel, stroke: C.line });
        N.text(cg, 0, 10, '0', { size: 92, anchor: 'middle', weight: 800, fill: C.cyan });
        N.text(cg, 0, 56, lb, { size: 26, anchor: 'middle', fill: C.dim, weight: 650 });
        const strike = N.el('line', { x1: -110, y1: 46, x2: 110, y2: 46, stroke: C.red, 'stroke-width': 5, 'stroke-linecap': 'round' }, cg);
        cg.strike = strike;
        return cg;
      });

      const labels = ['L0', '', 'L7', '', 'L14', '', 'L21', 'L24', 'L28'];
      const stack = N.makeStack(g, 9, 470, 14, { h: 30, labels: labels, color: C.cyan });
      const field = N.el('g', null, g);
      N.rect(field, 0, 0, 520, 380, { fill: 'rgba(167,139,250,0.08)', stroke: C.violet, sw: 3, r: 24 });
      N.text(field, 260, 48, N.L('常驻突触场', 'Resident synaptic field'), { size: 32, anchor: 'middle', fill: C.violet, weight: 750 });
      const dots = [];
      const rnd = N.rng(31);
      for (let r = 0; r < 6; r++) {
        for (let c = 0; c < 12; c++) {
          dots.push({ el: N.el('circle', { cx: 50 + c * 38, cy: 100 + r * 44, r: 9, fill: N.OWNER[(c + r * 3) % 8] }, field), hot: rnd() });
        }
      }
      const links = [];
      for (let i = 0; i < 9; i++) links.push(N.el('path', { fill: 'none', stroke: C.violet, 'stroke-width': 2.5, 'stroke-dasharray': '6 8' }, g));
      const graft = N.text(g, 1440, 856, N.L('嫁接进注意力层：PersistentGatedDeltaNet · PersistentSynapticAttention', 'Grafted into attention: PersistentGatedDeltaNet · PersistentSynapticAttention'), {
        size: 22, anchor: 'middle', fill: C.dim, mono: true,
      });
      const eq = N.chip(g, N.L('回忆 = 1 次前向传播', 'Recall = 1 forward pass'), { size: 46, stroke: C.amber, color: C.amber, glow: true, sw: 4 });
      const q = N.chip(g, N.L('❓ 问题', '❓ Question'), { size: 28, stroke: C.cyan });

      return function (t) {
        N.op(g, N.env(t, 0, 22, 0.5, 0.8));
        const shrink = E.inOut(N.seg(t, 6.2, 7.2));
        zeros.forEach(function (z, i) {
          const p = E.back(N.seg(t, 0.5 + i * 0.7, 1.2 + i * 0.7));
          const x = 200 + i * 380;
          N.place(z, N.lerp(x, 330 + i * 315, shrink), N.lerp(300, 178, shrink), (0.5 + 0.5 * p) * N.lerp(1, 0.72, shrink), 0, N.seg(t, 0.5 + i * 0.7, 1 + i * 0.7));
          N.drawTo(z.strike, N.seg(t, 1.2 + i * 0.7, 1.6 + i * 0.7), 220);
        });
        const sIn = N.seg(t, 6.8, 7.8);
        N.place(stack.g, 330, 880, 1, 0, sIn);
        N.place(field, 1180, 420, E.back(N.seg(t, 8.4, 9.4)), 0, N.seg(t, 8.4, 9));
        // grafting links: right edge of each bar -> field
        links.forEach(function (l, i) {
          const y = 880 - i * 44 - 15;
          l.setAttribute('d', 'M800 ' + y + ' C 980 ' + y + ', 1000 ' + (510 + i * 30) + ', 1180 ' + (510 + i * 30));
          N.drawTo(l, N.seg(t, 9.6 + i * 0.18, 10.6 + i * 0.18), 520);
          N.op(l, 0.7);
        });
        N.op(graft, N.seg(t, 11, 12));
        // forward pass: a wave climbs the stack, upper layers ignite the field
        const wave = N.seg(t, 15, 19.5) * 11 - 1;
        stack.bars.forEach(function (b, i) {
          N.op(b.fill, 0.85 * N.pulse(wave, i, 1.4) + (i >= 7 ? 0.35 * N.seg(t, 18.5, 19.5) : 0));
        });
        const lit = N.seg(t, 18.2, 19.6);
        dots.forEach(function (d) {
          const on = d.hot > 0.82 ? lit : 0.15 * lit;
          N.op(d.el, 0.3 + 0.7 * on);
          d.el.setAttribute('r', (9 + 6 * on * (d.hot > 0.82 ? 1 : 0)).toFixed(1));
        });
        const qp = N.seg(t, 14.6, 15.2);
        N.place(q, 565, 940 - N.seg(t, 15, 19.5) * 0, 1, 0, qp * (1 - N.seg(t, 15.4, 15.8)));
        const eIn = E.back(N.seg(t, 19.2, 20));
        N.place(eq, 1440, 335, eIn, 0, N.clamp(eIn, 0, 1));
      };
    },
  });

  // ==================================================================== 04 · Chunking
  N.register({
    id: 'chunk',
    dur: 32,
    title: { zh: '第一步：记忆分块与固结', en: 'Step 1: chunking & consolidation' },
    cues: [
      { t: 0.4, zh: '先看记忆怎么存进去。一份文档进来，先被切成一块块带时间戳的「记忆块」。', en: 'First, how memories get in. A document arrives and is cut into timestamped memory chunks — engrams.' },
      { t: 6.8, zh: '原文一字不差地存进本地的原文金库；同时，每一块都完整地流过一次模型。', en: 'The original text goes, word for word, into a local raw vault — and every chunk also flows once through the model.' },
      { t: 12.8, zh: '模型第 24、28 层的隐藏状态，以 32 个词为一个窗口，记成一张「隐藏层地图」。', en: "The model's hidden states at layers 24 and 28 are recorded, 32 tokens per window, as a hidden-layer map." },
      { t: 19.2, zh: '注意力的 Key/Value 被压成 3 位精度的突触场，每个突触槽都记得自己属于哪条记忆。', en: 'Attention Keys and Values are compressed into a 3-bit synaptic field, and every slot remembers which memory it belongs to.' },
      { t: 26.2, zh: '时间上分开的记忆，会被分成不同的情景片段——人记事，也是一段一段的。', en: 'Memories separated in time become separate episodes — the way people remember, in scenes.' },
    ],
    build: function (g) {
      // document card
      const doc = N.el('g', null, g);
      N.rect(doc, 0, 0, 330, 470, { fill: '#f5f7ff', stroke: 'none', r: 16 });
      N.text(doc, 26, 50, N.L('📄 部署手册.md', '📄 deploy-guide.md'), { size: 28, fill: '#0b1020', weight: 800 });
      const strips = [];
      for (let k = 0; k < 5; k++) {
        const sg = N.el('g', null, doc);
        for (let j = 0; j < 3; j++) {
          N.el('rect', { x: 26, y: 84 + k * 74 + j * 20, width: 278 - ((j * 53 + k * 31) % 90), height: 11, rx: 5, fill: N.OWNER[k], opacity: 0.75 }, sg);
        }
        strips.push(sg);
      }
      const scissor = N.text(g, 0, 0, '✂️', { size: 52, anchor: 'middle' });

      const stamps = ['06-01 10:02', '06-01 10:02', '06-01 10:03', '06-03 18:40', '06-03 18:41'];
      const cards = stamps.map(function (ts, k) {
        const cg = N.el('g', null, g);
        N.rect(cg, 0, 0, 330, 74, { r: 14, fill: C.panel2, stroke: N.OWNER[k], sw: 3 });
        N.text(cg, 20, 47, '#' + (k + 1), { size: 30, fill: N.OWNER[k], weight: 800, mono: true });
        N.text(cg, 88, 47, '🕒 ' + ts, { size: 24, fill: C.dim, mono: true });
        return cg;
      });

      // raw vault cylinder
      const vault = N.el('g', null, g);
      N.el('path', { d: 'M0 30 V170 A165 30 0 0 0 330 170 V30', fill: 'url(#gVault)', stroke: C.blue, 'stroke-width': 3 }, vault);
      N.el('ellipse', { cx: 165, cy: 30, rx: 165, ry: 30, fill: '#22305e', stroke: C.blue, 'stroke-width': 3 }, vault);
      N.text(vault, 165, 104, N.L('🔒 原文金库', '🔒 Raw vault'), { size: 32, anchor: 'middle', weight: 750 });
      N.text(vault, 165, 146, 'raw_vault.sqlite3', { size: 22, anchor: 'middle', fill: C.dim, mono: true });
      const vaultNote = N.chip(g, N.L('一字不差 · 无损保存', 'word for word · lossless'), { size: 24, stroke: C.blue });
      const ghosts = [0, 1, 2, 3, 4].map(function (k) {
        return N.el('rect', { width: 120, height: 26, rx: 8, fill: N.OWNER[k] }, g);
      });

      // network stack
      const stack = N.makeStack(g, 5, 280, 22, { h: 36, labels: ['L0', 'L8', 'L16', 'L24', 'L28'], color: C.violet });
      const tokens = [];
      for (let i = 0; i < 32; i++) tokens.push(N.el('rect', { width: 11, height: 18, rx: 3, fill: N.OWNER[2] }, g));
      const tokLabel = N.text(g, 0, 0, N.L('32 词 = 1 个窗口', '32 tokens = 1 window'), { size: 22, anchor: 'middle', fill: C.green, mono: true });

      // hidden-layer map
      const hmap = N.el('g', null, g);
      N.rect(hmap, 0, 0, 420, 250, { fill: 'rgba(56,225,255,0.06)', stroke: C.cyan, sw: 3 });
      N.text(hmap, 210, 40, N.L('隐藏层地图 · L24/L28', 'Hidden-layer map · L24/L28'), { size: 26, anchor: 'middle', fill: C.cyan, weight: 750 });
      const hdots = [];
      const rnd = N.rng(99);
      for (let i = 0; i < 40; i++) {
        const owner = Math.min(4, Math.floor(i / 8));
        hdots.push(N.el('circle', { cx: 40 + rnd() * 340, cy: 80 + rnd() * 150, r: 9, fill: N.OWNER[owner] }, hmap));
      }
      // K/V synaptic field
      const kv = N.el('g', null, g);
      N.rect(kv, 0, 0, 420, 210, { fill: 'rgba(167,139,250,0.07)', stroke: C.violet, sw: 3 });
      N.text(kv, 210, 40, N.L('K/V 突触场 · 3-bit', 'K/V synaptic field · 3-bit'), { size: 26, anchor: 'middle', fill: C.violet, weight: 750 });
      const slots = [];
      for (let r = 0; r < 4; r++) {
        for (let c = 0; c < 16; c++) {
          const idx = r * 16 + c;
          const owner = Math.min(4, Math.floor(idx / 13));
          slots.push(N.el('rect', { x: 22 + c * 24.5, y: 64 + r * 34, width: 19, height: 26, rx: 4, fill: N.OWNER[owner] }, kv));
        }
      }
      const tip = N.chip(g, N.L('槽位 → 记忆 #3', 'slot → memory #3'), { size: 22, stroke: N.OWNER[2], color: N.OWNER[2], mono: true });

      // episodes timeline
      const tl = N.el('g', null, g);
      N.el('line', { x1: 0, y1: 0, x2: 1180, y2: 0, stroke: C.faint, 'stroke-width': 3 }, tl);
      const xs = [70, 150, 230, 860, 940];
      xs.forEach(function (x, k) {
        N.el('circle', { cx: x, cy: 0, r: 16, fill: N.OWNER[k] }, tl);
        N.text(tl, x, -30, '#' + (k + 1), { size: 22, anchor: 'middle', fill: N.OWNER[k], mono: true, weight: 700 });
      });
      N.el('path', { d: 'M40 28 Q40 48 60 48 H240 Q260 48 260 28', fill: 'none', stroke: C.cyan, 'stroke-width': 3 }, tl);
      N.el('path', { d: 'M830 28 Q830 48 850 48 H950 Q970 48 970 28', fill: 'none', stroke: C.pink, 'stroke-width': 3 }, tl);
      N.text(tl, 150, 88, N.L('情景片段 ①', 'Episode ①'), { size: 26, anchor: 'middle', fill: C.cyan, weight: 700 });
      N.text(tl, 900, 88, N.L('情景片段 ②', 'Episode ②'), { size: 26, anchor: 'middle', fill: C.pink, weight: 700 });
      N.text(tl, 545, -24, N.L('⏳ 时间上分开', '⏳ apart in time'), { size: 24, anchor: 'middle', fill: C.dim });

      return function (t) {
        N.op(g, N.env(t, 0, 32, 0.5, 0.8));
        const docOut = N.seg(t, 25.4, 26.2);
        N.place(doc, 110, 190, 1, 0, N.seg(t, 0.2, 0.8) * (1 - N.seg(t, 4.6, 5.2)));
        // scissors cut between strips
        const cut = N.seg(t, 1.2, 3.6);
        const sy = 190 + 84 + 70 + Math.floor(cut * 4) * 74;
        N.place(scissor, 90 + (cut * 4 % 1) * 360, sy, 1, -90, cut > 0 && cut < 1 ? 1 : 0);
        strips.forEach(function (s, k) {
          const sep = E.out(N.seg(t, 1.4 + k * 0.5, 2.2 + k * 0.5));
          N.place(s, sep * 14 * (k % 2 ? 1 : -1), sep * (k - 2) * 8);
        });
        // chunk cards
        cards.forEach(function (c, k) {
          const p = E.out(N.seg(t, 3.6 + k * 0.3, 4.6 + k * 0.3));
          N.place(c, N.lerp(150, 500, p), 190 + k * 92, 1, 0, N.seg(t, 3.6 + k * 0.3, 4 + k * 0.3) * (1 - docOut));
        });
        // ghosts drop into the vault
        N.place(vault, 500, 690, 1, 0, N.seg(t, 6.6, 7.2) * (1 - docOut));
        N.place(vaultNote, 1010, 780, 1, 0, N.seg(t, 9.4, 10) * (1 - docOut));
        ghosts.forEach(function (gh, k) {
          const p = E.in(N.seg(t, 7.2 + k * 0.35, 8.2 + k * 0.35));
          gh.setAttribute('x', (605).toFixed(1));
          gh.setAttribute('y', N.lerp(190 + k * 92 + 24, 760, p).toFixed(1));
          N.op(gh, p > 0 && p < 1 ? 0.9 : 0);
        });
        // stack + tokens flow
        N.place(stack.g, 1000, 640, 1, 0, N.seg(t, 7.4, 8.2) * (1 - docOut));
        const flow = N.seg(t, 9.6, 13.2);
        tokens.forEach(function (tk, i) {
          const startX = 860 + i * 13.5;
          const p = E.inOut(N.clamp(flow * 1.6 - i * 0.02, 0, 1));
          const x = N.lerp(startX - 120, 1020 + (i % 16) * 15.5, p);
          const y = N.lerp(190 + 2 * 92 + 28, 600 - p * 0 - Math.floor(i / 16) * 0 + (i >= 16 ? 26 : 0), p);
          tk.setAttribute('x', x.toFixed(1));
          tk.setAttribute('y', y.toFixed(1));
          N.op(tk, flow > 0 ? (1 - N.seg(t, 13.4, 14.2)) : 0);
        });
        N.place(tokLabel, 1140, 700, 1, 0, N.seg(t, 11.6, 12.2) * (1 - N.seg(t, 13.4, 14)));
        const climb = N.seg(t, 13.2, 15.6) * 6 - 1;
        stack.bars.forEach(function (b, i) {
          N.op(b.fill, 0.9 * N.pulse(climb, i, 1.3) + (i >= 3 ? 0.6 * N.seg(t, 15, 15.8) * (1 - N.seg(t, 19, 20)) : 0));
        });
        // hidden-layer map fills
        N.place(hmap, 1420, 170, 1, 0, N.seg(t, 14.4, 15) * (1 - docOut));
        hdots.forEach(function (d, i) {
          N.op(d, N.seg(t, 15 + i * 0.07, 15.4 + i * 0.07));
        });
        // K/V field fills
        N.place(kv, 1420, 450, 1, 0, N.seg(t, 19, 19.6) * (1 - docOut));
        slots.forEach(function (s, i) {
          N.op(s, N.seg(t, 19.6 + i * 0.045, 19.9 + i * 0.045) * (0.55 + 0.45 * N.pulse(t, 23.6, 1.6) * (i >= 26 && i < 39 ? 1 : 0)));
        });
        N.place(tip, 1630, 700, E.back(N.seg(t, 23, 23.6)), 0, N.seg(t, 23, 23.4) * (1 - docOut));
        // episodes
        const tIn = N.seg(t, 26.2, 27.2);
        N.place(tl, 370, 560, 1, 0, tIn);
      };
    },
  });
})();
