/* Chapters 1–6 · the thesis · the synaptic field · GDN fast weights · the gaze · the baseline · foveation. */
(function () {
  'use strict';
  const N = window.NQV;
  const C = N.C;
  const E = N.ease;
  const K = N.K;

  // Which layers of a 32-layer Qwen3.5-9B are linear (GDN) and which are full attention.
  const TAGS32 = [];
  for (let i = 0; i < 32; i++) TAGS32.push((i + 1) % 4 === 0 ? 'fa' : 'gdn');
  // Semantic gaze layers = the last four FA layers of the upper half.
  const FA_IDX = TAGS32.map(function (t, i) { return t === 'fa' ? i : -1; }).filter(function (i) { return i >= 0; });
  const GAZE = FA_IDX.slice(-4);

  // ==================================================================== 01 · the thesis
  N.register({
    id: 'intro',
    dur: 16,
    title: { zh: '开场：记忆不是检索', en: 'Intro: recall is not retrieval' },
    cues: [
      { t: 0.5, zh: '先把一件事说清楚：这套记忆里没有 embedding，没有向量库，没有余弦检索，没有 BM25。', en: 'First, one thing straight: no embeddings, no vector DB, no cosine search, no BM25.' },
      { t: 6.0, zh: '记忆在写入时就被编译成模型自己的注意力状态：量化 K/V，以及线性层的快权重。', en: 'On write, a memory is compiled into the model’s own attention state: quantized K/V and linear-layer fast weights.' },
      { t: 11.0, zh: '召回不是查表，是把这些状态挂回注意力层，跑一次前向。', en: 'Recall is not a lookup: the state is mounted back onto the attention layers and one forward pass runs.' },
    ],
    build: function (g) {
      const pipe = [
        [N.L('分词', 'tokenize'), C.dim],
        [N.L('embedding', 'embedding'), C.red],
        [N.L('向量库', 'vector DB'), C.red],
        [N.L('top-k', 'top-k'), C.red],
        [N.L('拼进 prompt', 'stuff the prompt'), C.red],
      ].map(function (d, i) {
        const tl = K.tile(g, { name: d[0], w: 250, h: 84, color: d[1], size: 25, mono: false });
        tl.x = 300 + i * 288;
        return tl;
      });
      const crosses = pipe.map(function () { return K.cross(g, 42); });
      const wires = pipe.slice(0, 4).map(function (tl, i) {
        return N.arrow(g, tl.x + 128, 300, pipe[i + 1].x - 128, 300, { color: C.faint, sw: 3 });
      });
      const noLabel = N.text(g, 960, 420, N.L('以上都没有', 'none of this is here'), {
        size: 46, anchor: 'middle', fill: C.red, weight: 800,
      });

      const stack = K.lstack(g, { tags: TAGS32, w: 250, h: 17, gap: 5 });
      const stackCap = N.text(g, 125, 56, N.L('32 层 · GDN 线性层 + 全注意力层', '32 layers · GDN linear + full attention'), {
        size: 21, anchor: 'middle', fill: C.dim, weight: 650,
      });
      const kvChips = [
        [N.L('量化 K/V 槽', 'quantized K/V slots'), C.cyan],
        [N.L('GDN 快权重', 'GDN fast weights'), C.violet],
      ].map(function (d) {
        return N.chip(g, d[0], { size: 25, stroke: d[1], color: d[1], glow: true });
      });
      const oneFwd = K.formula(g, N.L('召回 = 1 次前向', 'recall = 1 forward pass'), { size: 34, color: C.green, ink: C.green });

      const title = N.text(g, 960, 470, N.L('记忆路由 · 底层实现', 'The Memory Router · internals'), {
        size: 116, anchor: 'middle', weight: 800, fill: 'url(#gRouter)', ls: 3,
      });
      const sub = N.text(g, 960, 548, N.L('突触场 · FA / GDN · 注意力凝视 · KV 动态卸载', 'synaptic field · FA / GDN · attention gaze · dynamic KV unload'), {
        size: 36, anchor: 'middle', fill: C.dim, weight: 600,
      });

      return function (t) {
        N.op(g, N.env(t, 0, 16, 0.5, 0.8));
        const gone = N.seg(t, 10.2, 11.0);
        const phase2 = N.seg(t, 5.6, 6.4);
        const titleIn = N.seg(t, 11.0, 11.8);

        // the RAG pipeline draws itself, then gets struck out
        pipe.forEach(function (tl, i) {
          const p = E.out(N.seg(t, 0.6 + i * 0.3, 1.2 + i * 0.3));
          N.place(tl, tl.x, 300, p, 0, p * (1 - phase2));
          const xp = N.seg(t, 3.0 + i * 0.26, 3.5 + i * 0.26);
          crosses[i].set(i === 0 ? 0 : xp);
          N.place(crosses[i], tl.x, 300, 1, 0, (1 - phase2));
        });
        wires.forEach(function (w, i) {
          N.drawTo(w, N.seg(t, 0.9 + i * 0.3, 1.4 + i * 0.3));
          N.op(w, (1 - phase2) * 0.7);
        });
        N.place(noLabel, 960, 420, N.lerp(1.3, 1, E.out(N.seg(t, 4.3, 4.9))), 0, N.seg(t, 4.3, 4.7) * (1 - phase2));

        // the stack takes over: memory lands inside the layers
        const sIn = E.out(N.seg(t, 6.2, 7.0)) * (1 - gone);
        N.place(stack, 835, 900, sIn, 0, sIn);
        N.place(stackCap, 835, 112, sIn, 0, sIn);
        stack.light(function (i, L) {
          const wave = N.pulse(t, 7.2 + i * 0.055, 0.5);
          return wave * (L.tag === 'fa' ? 1 : 0.8);
        });
        kvChips.forEach(function (ch, i) {
          const p = E.back(N.seg(t, 7.8 + i * 0.5, 8.5 + i * 0.5));
          N.place(ch, 1260, 500 + i * 86, p, 0, N.seg(t, 7.8 + i * 0.5, 8.2 + i * 0.5) * (1 - gone));
        });
        N.place(oneFwd, 1260, 700, E.back(N.seg(t, 9.1, 9.8)), 0, N.seg(t, 9.1, 9.5) * (1 - gone));

        N.place(title, 960, 470, N.lerp(0.86, 1, E.out(titleIn)), 0, titleIn);
        N.op(sub, N.seg(t, 11.8, 12.6));
      };
    },
  });

  // ==================================================================== 02 · the synaptic field
  N.register({
    id: 'field',
    dur: 24,
    title: { zh: '突触场：一条记忆被编译成什么', en: 'The synaptic field: what a memory compiles into' },
    cues: [
      { t: 0.5, zh: '一条记忆写进来，会被编译成每一层的量化 K/V，形状是 (1, n_kv, M_slots, D_head)。', en: 'A memory is compiled into per-layer quantized K/V, shaped (1, n_kv, M_slots, D_head).' },
      { t: 6.5, zh: '位宽是分类级的属性，1 到 4 bit 各自取舍；3-bit 的精度已经追平 4-bit 全量 KV。', en: 'Bit-width is a per-category property, 1 to 4 bits; 3-bit already matches full 4-bit K/V.' },
      { t: 12.5, zh: '真正的枢纽是 slot_engram_ids —— int32[M_slots]，每个槽位都记着自己属于哪条记忆。', en: 'The hinge is slot_engram_ids: int32[M_slots], every slot remembers which memory owns it.' },
      { t: 18.5, zh: '值为 -1 的槽是系统头、footer 和时间戳标记。注意力落在哪个槽，就知道命中了哪条记忆。', en: 'Slots of -1 are header, footer and timestamp markers. Where attention lands says which memory was hit.' },
    ],
    build: function (g) {
      const srcCard = K.code(g, [
        ['# 用户写入的一条记忆', C.faint],
        ['"项目用 MLX，记忆落在 engram_v9.py"', C.ink],
      ], { w: 700, title: 'episodes.sqlite  ·  engram_id = 12', stroke: C.green, size: 22 });

      const arrow = N.arrow(g, 960, 300, 960, 372, { color: C.green, sw: 5 });
      const compileTag = N.chip(g, N.L('编译 · 一次前向写入', 'compile · one forward write'), {
        size: 23, stroke: C.green, color: C.green, fill: 'rgba(52,211,153,0.10)',
      });

      const shape = K.tensor(g, 'fa_qk[layer] / fa_qv[layer]', ['1', 'n_kv', 'M_slots', 'D_head'], {
        color: C.cyan, bw: 150, bh: 56,
        note: N.L('每个全注意力层各一份 · 量化权重 + scale + bias', 'one pair per full-attention layer · quantized weight + scale + bias'),
      });

      const COLS = 46;
      const ROWS = 6;
      const grid = K.slots(g, { cols: COLS, rows: ROWS, cw: 22, ch: 22, gap: 5 });
      const total = COLS * ROWS;
      // owners: 8 header slots, then runs of memories separated by single -1 timestamps, 10 footer slots
      const owners = new Array(total).fill(-1);
      let p = 8;
      let eid = 9;
      while (p < total - 10) {
        const run = 14 + ((eid * 7) % 11);
        for (let k = 0; k < run && p < total - 10; k++) owners[p++] = eid;
        p++; // timestamp marker stays -1
        eid++;
      }
      const ownerCol = function (i) {
        return owners[i] < 0 ? C.faint : N.OWNER[owners[i] % N.OWNER.length];
      };
      const idsLabel = N.text(g, 0, 0, 'slot_engram_ids : int32[M_slots]', { size: 25, fill: C.amber, mono: true, weight: 750 });
      const idRow = [];
      for (let i = 0; i < 18; i++) {
        idRow.push(N.text(g, i * 74, 0, '', { size: 21, anchor: 'middle', mono: true, weight: 700 }));
      }
      const minusNote = N.text(g, 0, 0, N.L('-1 = 系统头 / footer / 时间戳标记', '-1 = header / footer / timestamp marker'), {
        size: 22, fill: C.dim, weight: 650,
      });

      const bitRows = [
        ['1-bit', 'gs=32', '-63% disk', C.pink],
        ['2-bit', 'gs=64', '-56% disk', C.violet],
        ['3-bit', 'gs=128', N.L('= 4-bit 精度', '= 4-bit quality'), C.amber],
        ['4-bit', 'gs=64', N.L('经典全精度', 'classic'), C.blue],
      ].map(function (d, i) {
        const rg = N.el('g', null, g);
        N.rect(rg, 0, -24, 430, 48, { r: 10, fill: 'rgba(13,21,48,0.9)', stroke: d[3], sw: 2 });
        N.text(rg, 20, 8, d[0], { size: 25, mono: true, weight: 780, fill: d[3] });
        N.text(rg, 132, 8, d[1], { size: 21, mono: true, fill: C.dim });
        N.text(rg, 236, 8, d[2], { size: 21, fill: C.ink, weight: 600 });
        return rg;
      });
      const bitsTitle = N.text(g, 0, 0, N.L('kv_bits · 分类级属性', 'kv_bits · per-category'), { size: 24, fill: C.dim, weight: 700 });

      return function (t) {
        N.op(g, N.env(t, 0, 24, 0.5, 0.7));
        const toIds = N.seg(t, 12.0, 12.8);
        const srcGone = N.seg(t, 5.9, 6.6);

        const sp = E.out(N.seg(t, 0.6, 1.3));
        N.place(srcCard, 610, 150 - (1 - sp) * 26, 1, 0, sp * (1 - srcGone));
        srcCard.reveal(t, 0.8, 0.5);
        N.drawTo(arrow, N.seg(t, 1.9, 2.4));
        N.op(arrow, (1 - srcGone) * 0.9);
        N.place(compileTag, 1240, 336, E.back(N.seg(t, 2.2, 2.9)), 0, N.seg(t, 2.2, 2.6) * (1 - srcGone));

        const shIn = E.back(N.seg(t, 2.6, 3.4));
        N.place(shape, 960, N.lerp(452, 232, srcGone), shIn * N.lerp(1, 0.92, srcGone), 0, shIn);

        const grIn = E.out(N.seg(t, 3.6, 4.6));
        N.place(grid, 960 - grid.w / 2, N.lerp(600, 390, srcGone), grIn, 0, grIn);
        grid.paint(function (i) {
          // slots light up left-to-right as the memory is written
          const arrive = N.seg(t, 3.8 + (i / total) * 2.6, 4.1 + (i / total) * 2.6);
          const own = owners[i] >= 0;
          const hl = toIds * (own ? 0.9 : 0.25);
          return [ownerCol(i), arrive * (own ? 0.55 + 0.45 * hl : 0.26 + 0.2 * hl)];
        });

        // the id array under the grid
        N.place(idsLabel, 960 - grid.w / 2, 580, 1, 0, toIds);
        idRow.forEach(function (n, i) {
          const v = owners[26 + i];
          n.textContent = v < 0 ? '-1' : String(v);
          n.setAttribute('fill', v < 0 ? C.faint : N.OWNER[v % N.OWNER.length]);
          const pp = N.seg(t, 13.0 + i * 0.1, 13.3 + i * 0.1);
          N.place(n, 960 - grid.w / 2 + 28 + i * 74, 626, 1, 0, pp * toIds);
        });
        N.place(minusNote, 960 - grid.w / 2, 676, 1, 0, N.seg(t, 18.6, 19.4));

        // bit-width table (right side, early) then it steps aside
        const btIn = N.seg(t, 7.0, 7.8) * (1 - N.seg(t, 11.6, 12.3));
        N.place(bitsTitle, 745, 628, 1, 0, btIn);
        bitRows.forEach(function (rg, i) {
          const pp = E.out(N.seg(t, 7.3 + i * 0.4, 8.0 + i * 0.4));
          N.place(rg, 745 + (1 - pp) * 30, 680 + i * 58, 1, 0, pp * btIn);
        });
      };
    },
  });

  // ==================================================================== 03 · GDN vs FA
  N.register({
    id: 'gdn',
    dur: 22,
    title: { zh: '两种层，两种记忆形态', en: 'Two kinds of layer, two kinds of memory' },
    cues: [
      { t: 0.5, zh: '模型里有两种层，记忆在它们里面的形态完全不同。', en: 'There are two kinds of layer, and memory lives in them in completely different forms.' },
      { t: 4.5, zh: '全注意力层存逐 token 的 K/V，长度随记忆条数线性增长。', en: 'Full-attention layers hold per-token K/V; the length grows linearly with the memory.' },
      { t: 9.5, zh: 'GatedDeltaNet 线性层存的是快权重：一个固定大小的状态矩阵。记十条还是记十万条，它都这么大。', en: 'GatedDeltaNet linear layers hold fast weights: a fixed-size state matrix. Ten memories or a hundred thousand, same size.' },
      { t: 16.5, zh: '所以场里备了两份：body 是 footer 之前的检查点，用来 O(Δ) 增量追加；post 是可以直接挂载的那份。', en: 'So the field keeps two: body is the pre-footer checkpoint for O(delta) appends, post is the ready-to-mount one.' },
    ],
    build: function (g) {
      const stack = K.lstack(g, { tags: TAGS32, w: 190, h: 16, gap: 5 });
      const stackCap = N.text(g, 95, 54, N.L('Qwen3.5-9B · 32 层', 'Qwen3.5-9B · 32 layers'), { size: 20, anchor: 'middle', fill: C.dim, weight: 650 });

      // left: FA — per-token KV grows
      const faPanel = N.rect(g, 540, 190, 580, 300, { r: 16, fill: 'rgba(13,21,48,0.9)', stroke: C.cyan, sw: 2.5 });
      N.text(g, 566, 234, N.L('全注意力层 · FA', 'full attention · FA'), { size: 27, fill: C.cyan, weight: 780 });
      N.text(g, 566, 266, 'fa_qk / fa_qv', { size: 21, fill: C.dim, mono: true });
      const faSlots = K.slots(g, { cols: 24, rows: 4, cw: 18, ch: 18, gap: 4 });
      const faSize = N.text(g, 1094, 466, '', { size: 26, anchor: 'end', fill: C.cyan, mono: true, weight: 750 });
      const faBig = K.formula(g, 'O(M_slots)', { size: 28, color: C.cyan, ink: C.cyan });

      // right: GDN — fixed-size fast weight
      const gdnPanel = N.rect(g, 1180, 190, 580, 300, { r: 16, fill: 'rgba(13,21,48,0.9)', stroke: C.violet, sw: 2.5 });
      N.text(g, 1206, 234, N.L('GatedDeltaNet 线性层', 'GatedDeltaNet linear'), { size: 27, fill: C.violet, weight: 780 });
      N.text(g, 1206, 266, 'post_gdn_conv / post_gdn_state', { size: 21, fill: C.dim, mono: true });
      const sw = K.slots(g, { cols: 10, rows: 7, cw: 24, ch: 24, gap: 4 });
      const gdnSize = N.text(g, 1734, 466, '', { size: 26, anchor: 'end', fill: C.violet, mono: true, weight: 750 });
      const gdnBig = K.formula(g, 'O(1)', { size: 28, color: C.violet, ink: C.violet });

      const feed = N.text(g, 960, 158, '', { size: 24, anchor: 'middle', fill: C.dim, mono: true, weight: 650 });

      // bottom: body / post checkpoints on a write timeline
      const tl = N.el('line', { x1: 560, y1: 806, x2: 1740, y2: 806, stroke: C.line, 'stroke-width': 3 }, g);
      const ckBody = K.tile(g, { name: 'body_*', sub: N.L('footer 之前的检查点', 'pre-footer checkpoint'), w: 260, h: 92, color: C.amber });
      const ckPost = K.tile(g, { name: 'post_*', sub: N.L('可直接挂载', 'ready to mount'), w: 260, h: 92, color: C.green });
      const footerTag = N.chip(g, 'footer', { size: 20, stroke: C.faint, color: C.dim });
      const appendTag = N.chip(g, N.L('新记忆 → O(Δ) 追加', 'new memory → O(delta) append'), {
        size: 21, stroke: C.amber, color: C.amber, fill: 'rgba(251,191,36,0.10)',
      });

      return function (t) {
        N.op(g, N.env(t, 0, 22, 0.5, 0.7));
        const sIn = E.out(N.seg(t, 0.5, 1.3));
        N.place(stack, 200, 900, sIn, 0, sIn);
        N.place(stackCap, 200, 146, sIn, 0, sIn);
        const faFocus = N.seg(t, 4.6, 5.2) * (1 - N.seg(t, 9.4, 10.0));
        const gdFocus = N.seg(t, 9.6, 10.2);
        stack.light(function (i, L) {
          if (L.tag === 'fa') return 0.25 + 0.75 * faFocus;
          return 0.2 + 0.8 * gdFocus;
        });

        // tokens streaming in
        const nTok = Math.floor(N.seg(t, 2.2, 15.0) * 96);
        feed.textContent = N.L('写入 token: ', 'tokens written: ') + nTok * 600;
        N.op(feed, N.seg(t, 2.2, 2.8));

        const faIn = N.seg(t, 2.0, 2.8);
        N.op(faPanel, faIn * (0.5 + 0.5 * faFocus));
        faPanel.setAttribute('stroke-opacity', (0.4 + 0.6 * faFocus).toFixed(2));
        const grow = N.seg(t, 2.6, 8.6);
        N.place(faSlots, 566, 300, faIn, 0, faIn);
        faSlots.paint(function (i) {
          const vis = i / (24 * 4) <= grow ? 1 : 0;
          return [N.OWNER[Math.floor(i / 11) % N.OWNER.length], vis * (0.5 + 0.5 * faFocus)];
        });
        faSize.textContent = Math.round(grow * 57344).toLocaleString('en-US') + ' slots';
        N.op(faSize, faIn);
        N.place(faBig, 830, 548, E.back(N.seg(t, 6.6, 7.3)), 0, N.seg(t, 6.6, 7.0));

        const gdIn = N.seg(t, 2.0, 2.8);
        N.op(gdnPanel, gdIn * (0.5 + 0.5 * gdFocus));
        gdnPanel.setAttribute('stroke-opacity', (0.4 + 0.6 * gdFocus).toFixed(2));
        N.place(sw, 1206, 296, gdIn, 0, gdIn);
        sw.paint(function (i) {
          // the matrix never grows; only its values churn
          const v = 0.25 + 0.65 * Math.abs(Math.sin(t * 1.7 + i * 0.63 + Math.cos(i * 0.21) * 2.1));
          return [C.violet, v * (0.45 + 0.55 * gdFocus) * (i < 70 ? 1 : 0)];
        });
        gdnSize.textContent = N.L('状态矩阵 · 大小恒定', 'state matrix · size fixed');
        N.op(gdnSize, gdIn);
        N.place(gdnBig, 1470, 548, E.back(N.seg(t, 12.3, 13.0)), 0, N.seg(t, 12.3, 12.7));

        // checkpoints
        const ckIn = N.seg(t, 16.6, 17.4);
        N.drawTo(tl, N.seg(t, 16.6, 17.6));
        N.op(tl, ckIn);
        N.place(ckBody, 760, 806, E.back(N.seg(t, 17.0, 17.7)), 0, N.seg(t, 17.0, 17.4));
        N.place(footerTag, 1120, 806, E.back(N.seg(t, 17.6, 18.2)), 0, N.seg(t, 17.6, 18.0));
        N.place(ckPost, 1480, 806, E.back(N.seg(t, 18.2, 18.9)), 0, N.seg(t, 18.2, 18.6));
        N.place(appendTag, 760, 920, E.back(N.seg(t, 19.2, 19.9)), 0, N.seg(t, 19.2, 19.6));
      };
    },
  });

  // ==================================================================== 04 · the gaze
  N.register({
    id: 'gaze',
    dur: 28,
    title: { zh: '注意力凝视：一次前向', en: 'Attention gaze: one forward pass' },
    cues: [
      { t: 0.5, zh: '召回第一步：把场挂回模型。GDN 层 set_persistent，全注意力层 set_persistent_quantized。', en: 'Step one: mount the field back. GDN layers set_persistent, attention layers set_persistent_quantized.' },
      { t: 6.5, zh: '于是每个深度的残差流都吸收到自底向上的突触记忆 —— 不是只在最后一层拼一下。', en: 'The residual stream then absorbs synaptic memory at every depth, not just stitched onto the top layer.' },
      { t: 12.0, zh: '然后跑一次前向。只在上半全注意力层的最后四层抓 query，这几层才是语义凝视层。', en: 'Then one forward pass. Queries are tapped only in the last four upper full-attention layers: the semantic gaze layers.' },
      { t: 18.0, zh: '打分直接用 mx.quantized_matmul 在量化权重上做，零解量化。', en: 'Scoring runs straight on the quantized weights via mx.quantized_matmul: zero dequantization.' },
      { t: 22.5, zh: '槽位超过 4096 就改走精确 LogSumExp 加 Top-1024 稀疏 V 聚合，避开未加速的反向量化矩乘。', en: 'Past 4096 slots it switches to exact LogSumExp plus a Top-1024 sparse V gather, dodging the unaccelerated path.' },
    ],
    build: function (g) {
      const stack = K.lstack(g, { tags: TAGS32, w: 300, h: 19, gap: 5 });
      const mounts = TAGS32.map(function (tag, i) {
        const c = N.chip(g, tag === 'gdn' ? 'set_persistent()' : 'set_persistent_quantized()', {
          size: 15, mono: true, stroke: tag === 'gdn' ? C.violet : C.cyan, color: tag === 'gdn' ? C.violet : C.cyan, h: 28,
        });
        return c;
      });
      const resid = N.el('path', {
        d: 'M700 912 L700 236', stroke: C.amber, 'stroke-width': 9,
        fill: 'none', 'stroke-linecap': 'round', opacity: 0,
      }, g);
      const residCap = N.text(g, 726, 228, N.L('残差流 · 每层都吸收记忆', 'residual stream · absorbs memory at every depth'), {
        size: 23, fill: C.amber, weight: 700,
      });

      const q = K.code(g, [
        ['_encode_compact_gaze_ids(user_text)', C.cyan],
        ['→ p_ids, q_start, q_end', C.dim],
      ], { w: 520, title: N.L('问题编码成一段紧凑提示', 'the question, as a compact probe'), size: 21, stroke: C.cyan });

      const gazeTags = GAZE.map(function (idx, i) {
        return N.chip(g, N.L('凝视层 L', 'gaze layer L') + idx, {
          size: 20, stroke: C.amber, color: C.amber, fill: 'rgba(251,191,36,0.12)', glow: true,
        });
      });
      const qCatch = N.text(g, 0, 0, N.L('抓 query[q_start : q_end]', 'tap query[q_start : q_end]'), { size: 22, anchor: 'middle', fill: C.amber, mono: true, weight: 700 });

      const mm = K.code(g, [
        ['s1 = mx.quantized_matmul(', C.ink],
        ['      q_g, *qk, transpose=True,', C.cyan],
        ['      group_size=k_gsz, bits=k_bits)', C.cyan],
        ['# 零解量化，直接在量化权重上算', C.faint],
      ], { w: 620, title: 'layers.py  ·  _attend_single_chunk()', size: 21, stroke: C.green });

      const chart = K.chart(g, { n: 72, w: 760, h: 180, color: C.cyan });
      const chartCap = N.text(g, 0, 0, 'attn_mass[M_slots]', { size: 24, fill: C.cyan, mono: true, weight: 750 });

      const sparse = K.code(g, [
        ['M > 4096 →', C.amber],
        ['  lse = logsumexp(s1)          # 精确', C.ink],
        ['  top = argpartition(-imp)[:1024]', C.ink],
        ['  o1  = p_sub @ V[top]          # 稀疏', C.ink],
      ], { w: 600, title: N.L('大场的硬件友好路径', 'the hardware-friendly path for big fields'), size: 20, stroke: C.amber });

      const rng = N.rng(7);
      const base = [];
      for (let i = 0; i < 72; i++) base.push(0.08 + rng() * 0.17);
      const peaks = { 23: 1.0, 24: 0.82, 25: 0.6, 51: 0.72, 52: 0.55 };

      return function (t) {
        N.op(g, N.env(t, 0, 28, 0.5, 0.7));
        const sIn = E.out(N.seg(t, 0.4, 1.2));
        N.place(stack, 370, 920, sIn, 0, sIn);
        const mountP = N.seg(t, 0.9, 5.4);
        const mountGone = N.seg(t, 5.8, 6.6);
        stack.light(function (i) {
          return N.seg(mountP * 32, i, i + 1.4) * (0.6 + 0.4 * N.pulse(t, 0.9 + (i / 32) * 4.5, 0.4)) + 0.3 * N.seg(mountP * 32, i, i + 1);
        });
        mounts.forEach(function (c, i) {
          const on = N.seg(mountP * 32, i, i + 0.9) * (1 - mountGone) * (1 - N.seg(mountP * 32, i + 2.4, i + 4.2));
          N.place(c, 900, 920 - i * stack.lh - 9, 1, 0, on);
        });

        const rIn = N.seg(t, 6.6, 7.6);
        N.op(resid, rIn * 0.95);
        N.drawTo(resid, N.seg(t, 6.6, 8.4));
        N.op(residCap, N.seg(t, 7.6, 8.4));

        const qIn = N.seg(t, 12.2, 13.0) * (1 - N.seg(t, 17.4, 18.0));
        N.place(q, 1180, 300, qIn, 0, qIn);
        q.reveal(t, 12.4, 0.5);

        // one forward pass sweeps the stack
        const fwd = N.seg(t, 13.6, 15.4);
        stack.light(function (i) {
          const held = 0.3 + 0.3 * (t > 6.6 ? 1 : 0);
          const sweep = N.pulse(fwd * 34, i, 3.2);
          const isGaze = GAZE.indexOf(i) >= 0;
          return held + sweep + (isGaze ? N.seg(t, 15.0, 15.6) * 0.9 : 0);
        });
        gazeTags.forEach(function (c, i) {
          const pp = E.back(N.seg(t, 15.2 + i * 0.18, 15.9 + i * 0.18));
          N.place(c, 900, 920 - GAZE[i] * stack.lh - 9, pp, 0, N.seg(t, 15.2 + i * 0.18, 15.6 + i * 0.18));
        });
        N.place(qCatch, 900, 920 - GAZE[0] * stack.lh + 42, 1, 0, N.seg(t, 16.2, 16.9));

        const mmIn = N.seg(t, 18.2, 19.0) * (1 - N.seg(t, 22.2, 22.9));
        N.place(mm, 1180, 250, mmIn, 0, mmIn);
        mm.reveal(t, 18.4, 0.42);

        const cIn = N.seg(t, 19.8, 20.6);
        N.place(chart, 1070, 700, cIn, 0, cIn);
        N.place(chartCap, 1070, 540, 1, 0, cIn);
        chart.set(function (i) {
          const pk = peaks[i] || 0;
          return base[i] + pk * N.seg(t, 20.2, 21.4);
        }, 1.25, cIn);
        chart.tint(function (i) { return peaks[i] ? C.amber : C.cyan; });

        const spIn = N.seg(t, 22.7, 23.5);
        N.place(sparse, 1180, 250, spIn, 0, spIn);
        sparse.reveal(t, 22.9, 0.4);
      };
    },
  });

  // ==================================================================== 05 · baseline & threshold
  N.register({
    id: 'rest',
    dur: 24,
    title: { zh: '静息基线：为什么闲聊时它沉默', en: 'The resting baseline: why chit-chat gets silence' },
    cues: [
      { t: 0.5, zh: '但绝对注意力没有意义 —— 任何输入都会在某些槽上亮起来。', en: 'Absolute attention means nothing: any input lights up some slots.' },
      { t: 4.5, zh: '所以每个场在编译时就标定了静息基线：三句中性输入各跑一次前向，逐槽取上界。', en: 'So each field is calibrated at compile time: three neutral inputs, one pass each, per-slot upper bound.' },
      { t: 10.5, zh: '再除掉 RoPE 在十万槽尺度上的近因偏置，否则永远只能召回最近写的那几条。', en: 'Then RoPE recency skew is divided out, or only the newest memories would ever come back.' },
      { t: 15.5, zh: '每条记忆取最强的六个槽求和；阈值随库变大自动放宽，再叠一层 Z 分。', en: 'Each memory sums its strongest six slots; the threshold loosens as the field grows, with a Z-score on top.' },
      { t: 20.5, zh: '不过线，就是 resting_neural_equilibrium —— 一条都不注入。', en: 'Below the line it returns resting_neural_equilibrium: nothing is injected at all.' },
    ],
    build: function (g) {
      const N_S = 96;
      const rng = N.rng(21);
      const skew = [];
      const rest = [];
      const task = [];
      for (let i = 0; i < N_S; i++) {
        const recency = 0.22 + 0.55 * Math.pow(i / (N_S - 1), 2.4); // RoPE favours the newest slots
        skew.push(recency);
        rest.push(recency * (0.82 + rng() * 0.3));
        task.push(recency * (0.8 + rng() * 0.34));
      }
      // the real answer sits in the middle of the field, not at the end
      [38, 39, 40, 41, 42].forEach(function (i, k) { task[i] += [0.34, 0.5, 0.58, 0.44, 0.3][k]; });

      const axis = N.el('g', null, g);
      N.el('line', { x1: 0, y1: 0, x2: 980, y2: 0, stroke: C.line, 'stroke-width': 2 }, axis);
      N.text(axis, 0, 36, 'slot 0', { size: 20, fill: C.faint, mono: true });
      N.text(axis, 980, 36, 'slot M', { size: 20, anchor: 'end', fill: C.faint, mono: true });

      const cTask = K.curve(g, { n: N_S, w: 980, h: 250, color: C.cyan, sw: 4 });
      const cRest = K.curve(g, { n: N_S, w: 980, h: 250, color: C.red, sw: 3.5, dash: '9 7' });
      const cDiff = K.curve(g, { n: N_S, w: 980, h: 250, color: C.green, sw: 4.5 });
      const cFlat = K.curve(g, { n: N_S, w: 980, h: 250, color: C.amber, sw: 4.5 });

      const legTask = N.chip(g, N.L('本轮注意力', 'this turn'), { size: 20, stroke: C.cyan, color: C.cyan });
      const legRest = N.chip(g, N.L('静息基线', 'resting baseline'), { size: 20, stroke: C.red, color: C.red });
      const legDiff = N.chip(g, 'max(0, task − rest)', { size: 20, mono: true, stroke: C.green, color: C.green });
      const legFlat = N.chip(g, N.L('÷ 位置包络', '÷ positional envelope'), { size: 20, stroke: C.amber, color: C.amber });

      const probes = [
        '"你好"',
        '"今天天气不错随便聊聊"',
        '"请问今天星期几？随便问一下"',
      ].map(function (s, i) {
        return N.text(g, 0, 0, s, { size: 23, fill: C.red, mono: true, weight: 650 });
      });
      const probeCap = N.text(g, 0, 0, N.L('三句中性输入 · 逐槽取上界', 'three neutral inputs · per-slot upper bound'), { size: 21, fill: C.dim, weight: 650 });

      const top6 = K.formula(g, N.L('每条记忆 = 最强 6 槽之和', 'each memory = sum of its 6 strongest slots'), { size: 26, color: C.violet, ink: C.violet });
      const thr = K.code(g, [
        ['dilution = sqrt(M_slots / 6144)', C.ink],
        ['eff      = max(0.038, 0.22 / dilution)', C.amber],
        ['fire     = peak >= eff and Z >= 2.2', C.green],
      ], { w: 580, title: N.L('触发判定', 'the firing rule'), size: 21, stroke: C.amber });

      const silence = K.formula(g, 'resting_neural_equilibrium', { size: 27, color: C.faint, ink: C.dim });
      const silCap = N.text(g, 0, 0, N.L('沉默是默认行为', 'silence is the default'), { size: 25, anchor: 'middle', fill: C.dim, weight: 700 });

      return function (t) {
        N.op(g, N.env(t, 0, 24, 0.5, 0.7));
        const toRight = N.seg(t, 15.0, 15.9);
        const cx = N.lerp(470, 180, toRight);
        const cy = 640;
        N.place(axis, cx, cy, N.lerp(1, 0.78, toRight), 0, N.seg(t, 0.5, 1.2));

        const sc = N.lerp(1, 0.78, toRight);
        [cTask, cRest, cDiff, cFlat].forEach(function (c) { N.place(c, cx, cy, sc, 0, 1); });

        const showTask = N.seg(t, 0.8, 2.6);
        const showRest = N.seg(t, 5.0, 6.6);
        const showDiff = N.seg(t, 7.6, 8.8);
        const showFlat = N.seg(t, 11.4, 12.8);
        const taskOff = N.seg(t, 7.6, 8.4);
        const diffOff = N.seg(t, 11.4, 12.2);

        cTask.set(function (i) { return task[i]; }, 1.5, showTask);
        N.op(cTask, showTask * (1 - taskOff));
        cRest.set(function (i) { return rest[i]; }, 1.5, showRest);
        N.op(cRest, showRest * (1 - taskOff));
        cDiff.set(function (i) { return Math.max(0, task[i] - rest[i]); }, 0.62, showDiff);
        N.op(cDiff, showDiff * (1 - diffOff));
        cFlat.set(function (i) {
          const d = Math.max(0, task[i] - rest[i]);
          return d / Math.max(0.22, skew[i]);
        }, 1.15, showFlat);
        N.op(cFlat, showFlat);

        N.place(legTask, cx + 120, cy + 86, 1, 0, showTask * (1 - taskOff));
        N.place(legRest, cx + 370, cy + 86, 1, 0, showRest * (1 - taskOff));
        N.place(legDiff, cx + 180, cy + 86, 1, 0, showDiff * (1 - diffOff));
        N.place(legFlat, cx + 470, cy + 86, 1, 0, showFlat);

        probes.forEach(function (p, i) {
          const pp = N.seg(t, 4.8 + i * 0.5, 5.4 + i * 0.5) * (1 - N.seg(t, 9.6, 10.3));
          N.place(p, 1210, 300 + i * 46, 1, 0, pp);
        });
        N.op(probeCap, N.seg(t, 6.4, 7.1) * (1 - N.seg(t, 9.6, 10.3)));
        N.place(probeCap, 1210, 430, 1, 0, N.seg(t, 6.4, 7.1) * (1 - N.seg(t, 9.6, 10.3)));

        N.place(top6, 1310, 360, E.back(N.seg(t, 15.8, 16.5)), 0, N.seg(t, 15.8, 16.2));
        const thrIn = N.seg(t, 16.8, 17.6);
        N.place(thr, 1020, 440, thrIn, 0, thrIn);
        thr.reveal(t, 17.0, 0.5);

        const silIn = N.seg(t, 20.7, 21.5);
        N.place(silence, 1310, 760, E.back(N.seg(t, 20.7, 21.4)), 0, silIn);
        N.place(silCap, 1310, 830, 1, 0, N.seg(t, 21.4, 22.1));
      };
    },
  });

  // ==================================================================== 06 · foveation
  N.register({
    id: 'fovea',
    dur: 24,
    title: { zh: '中央凹：零重编码切片', en: 'Foveation: a slice with zero re-encoding' },
    cues: [
      { t: 0.5, zh: '命中之后怎么把记忆放进去？不是重新编码，是直接切片。', en: 'Once something is hit, how does it get in? Not by re-encoding: by slicing.' },
      { t: 5.0, zh: '用 slot_engram_ids 建一个布尔掩码：系统头、命中记忆的槽、紧邻的时间戳标记、footer。', en: 'slot_engram_ids builds a boolean mask: header, the hit memory’s slots, the adjacent timestamp marker, footer.' },
      { t: 11.0, zh: 'mx.take 取出来，反量化成 bf16 全精度塞进工作池 —— 约 6 毫秒，不重跑前向。', en: 'mx.take lifts them out, dequantized to full-precision bf16 into the working pool: about 6 ms, no second pass.' },
      { t: 17.0, zh: 'rope_base_offset 保留原场长度，所以切出来的记忆在时间轴上的相对位置一点没变。', en: 'rope_base_offset keeps the original field length, so the slice keeps its exact place in time.' },
    ],
    build: function (g) {
      const COLS = 44;
      const ROWS = 5;
      const total = COLS * ROWS;
      const grid = K.slots(g, { cols: COLS, rows: ROWS, cw: 22, ch: 22, gap: 5 });
      const owners = new Array(total).fill(-1);
      let p = 6;
      let eid = 9;
      while (p < total - 8) {
        const run = 12 + ((eid * 5) % 9);
        for (let k = 0; k < run && p < total - 8; k++) owners[p++] = eid;
        p++;
        eid++;
      }
      const HIT = [11, 14];
      const mask = owners.map(function (o, i) {
        if (i < 6 || i >= total - 8) return true;
        if (HIT.indexOf(o) >= 0) return true;
        return false;
      });
      // pull in the timestamp marker immediately before each selected run
      for (let i = 7; i < total - 8; i++) {
        if (mask[i] && !mask[i - 1] && owners[i - 1] === -1) {
          let j = i - 1;
          while (j >= 6 && owners[j] === -1) { mask[j] = true; j--; }
        }
      }
      const sel = [];
      mask.forEach(function (m, i) { if (m) sel.push(i); });

      const gridCap = N.text(g, 0, 0, N.L('磁盘上的突触场 · M_slots = 57,344', 'the field on disk · M_slots = 57,344'), { size: 22, fill: C.dim, weight: 650 });
      const maskCap = N.text(g, 0, 0, 'mask = header | hit slots | ts marker | footer', { size: 22, fill: C.amber, mono: true, weight: 700 });

      const steps = K.code(g, [
        ['sel = nonzero(mask)', C.amber],
        ['qk  = mx.take(fa_qk[idx], sel, axis=2)', C.cyan],
        ['k   = mx.dequantize(qk).astype(bfloat16)', C.green],
        ['pool.rope_base_offset = fld.total_slots', C.violet],
      ], { w: 700, title: '_try_instant_synaptic_foveation()', size: 21, stroke: C.green });

      const pool = K.slots(g, { cols: 22, rows: 3, cw: 24, ch: 24, gap: 5 });
      const poolCap = N.text(g, 0, 0, N.L('WorkingSynapsePool · bf16 全精度', 'WorkingSynapsePool · full-precision bf16'), { size: 23, fill: C.green, weight: 700 });
      const ms = K.formula(g, N.L('≈ 6 ms · 不重跑前向', '~6 ms · no second forward pass'), { size: 26, color: C.green, ink: C.green });

      const ruler = N.el('g', null, g);
      N.el('line', { x1: 0, y1: 0, x2: 900, y2: 0, stroke: C.line, 'stroke-width': 3 }, ruler);
      for (let i = 0; i <= 6; i++) {
        N.el('line', { x1: i * 150, y1: -10, x2: i * 150, y2: 10, stroke: C.faint, 'stroke-width': 2 }, ruler);
      }
      N.text(ruler, 0, 40, '0', { size: 19, fill: C.faint, mono: true });
      N.text(ruler, 900, 40, 'total_slots', { size: 19, anchor: 'end', fill: C.faint, mono: true });
      const keepers = [[0.11, C.cyan], [0.42, C.violet], [0.74, C.green]].map(function (d) {
        return N.el('rect', { x: d[0] * 900 - 26, y: -16, width: 52, height: 32, rx: 7, fill: d[1], opacity: 0 }, ruler);
      });
      const ropeCap = N.text(g, 0, 0, N.L('时间轴上的相对位置保持不变', 'relative position in time is preserved'), { size: 22, fill: C.violet, weight: 700 });

      const fallback = N.chip(g, N.L('不满足条件 → 回退：从 SQLite 取原文重编码', 'conditions unmet → fall back: re-encode from SQLite'), {
        size: 20, stroke: C.faint, color: C.dim,
      });

      return function (t) {
        N.op(g, N.env(t, 0, 24, 0.5, 0.7));
        const gIn = E.out(N.seg(t, 0.6, 1.5));
        const shrink = N.seg(t, 10.6, 11.5);
        const gx = 960 - grid.w / 2;
        const gy = N.lerp(260, 212, shrink);
        N.place(grid, gx, gy, gIn * N.lerp(1, 0.88, shrink), 0, gIn);
        N.place(gridCap, gx, gy - 24, 1, 0, gIn * (1 - shrink * 0.5));

        const dimOut = N.seg(t, 5.4, 6.8);
        const pop = N.seg(t, 6.2, 7.6);
        grid.paint(function (i) {
          const own = owners[i] >= 0;
          const col = own ? N.OWNER[owners[i] % N.OWNER.length] : C.faint;
          if (mask[i]) return [col, 0.55 + 0.45 * pop];
          return [col, 0.55 * (1 - 0.86 * dimOut)];
        });
        N.place(maskCap, gx, gy + grid.h + 42, 1, 0, N.seg(t, 6.0, 6.8) * (1 - shrink));

        const stIn = N.seg(t, 11.2, 12.0);
        N.place(steps, 180, 470, stIn, 0, stIn);
        steps.reveal(t, 11.4, 0.5);

        const poolP = N.seg(t, 12.6, 14.4);
        const pIn = N.seg(t, 12.4, 13.0);
        N.place(pool, 1020, 500, pIn, 0, pIn);
        pool.paint(function (i) {
          const src = sel[Math.floor((i / (22 * 3)) * sel.length)];
          const col = owners[src] >= 0 ? N.OWNER[owners[src] % N.OWNER.length] : C.faint;
          return [col, (i / (22 * 3) <= poolP ? 1 : 0) * pIn];
        });
        N.place(poolCap, 1020, 468, 1, 0, pIn);
        N.place(ms, 1340, 672, E.back(N.seg(t, 14.4, 15.1)), 0, N.seg(t, 14.4, 14.8));

        const rIn = N.seg(t, 17.2, 18.0);
        N.place(ruler, 1020, 830, 1, 0, rIn);
        keepers.forEach(function (k, i) {
          N.op(k, N.seg(t, 17.6 + i * 0.28, 18.1 + i * 0.28) * rIn);
        });
        N.place(ropeCap, 1020, 902, 1, 0, N.seg(t, 18.8, 19.6));
        N.place(fallback, 500, 920, 1, 0, N.seg(t, 21.0, 21.8));
      };
    },
  });
})();
