/* Chapters 7–13 · online softmax · session KV quant · MFlash tiering · dynamic unload · hidden map · routing · open source. */
(function () {
  'use strict';
  const N = window.NQV;
  const C = N.C;
  const E = N.ease;
  const K = N.K;

  // ==================================================================== 07 · online softmax
  N.register({
    id: 'online',
    dur: 22,
    title: { zh: '为什么记忆不占上下文', en: 'Why memory costs no context' },
    cues: [
      { t: 0.5, zh: '挂上去的记忆，并不进上下文窗口。', en: 'Mounted memory never enters the context window.' },
      { t: 4.0, zh: '每一层的注意力分两部分算：持久槽一份，当前会话的 KVCache 一份。', en: 'Each layer splits its attention in two: the persistent slots, and the live session KVCache.' },
      { t: 9.5, zh: '两边各算自己的 LogSumExp，再用 logaddexp 加权合并 —— 数学上和拼在一起完全等价。', en: 'Each side takes its own LogSumExp, then logaddexp merges them: mathematically identical to concatenating.' },
      { t: 16.0, zh: '但持久槽从不被 concatenate 进会话 cache。这就是「记忆不占上下文」的技术含义。', en: 'But the persistent slots are never concatenated into the session cache. That is what the claim actually means.' },
    ],
    build: function (g) {
      const pSlots = K.slots(g, { cols: 24, rows: 8, cw: 17, ch: 17, gap: 4 });
      const pBox = N.rect(g, 240, 230, 560, 300, { r: 16, fill: 'rgba(13,21,48,0.9)', stroke: C.cyan, sw: 2.5 });
      N.text(g, 266, 274, N.L('持久突触槽', 'persistent synaptic slots'), { size: 26, fill: C.cyan, weight: 780 });
      N.text(g, 266, 306, '57,344 slots · 3-bit', { size: 21, fill: C.dim, mono: true });

      const sBox = N.rect(g, 240, 590, 560, 190, { r: 16, fill: 'rgba(13,21,48,0.9)', stroke: C.violet, sw: 2.5 });
      N.text(g, 266, 634, N.L('会话 KVCache', 'session KVCache'), { size: 26, fill: C.violet, weight: 780 });
      N.text(g, 266, 666, N.L('只有本轮对话的 token', 'only this conversation’s tokens'), { size: 21, fill: C.dim });
      const sSlots = K.slots(g, { cols: 24, rows: 2, cw: 17, ch: 17, gap: 4 });

      const lse1 = K.formula(g, 'lse1 = logsumexp(q·K_persist)', { size: 23, color: C.cyan, ink: C.cyan });
      const lse2 = K.formula(g, 'lse2 = logsumexp(q·K_session)', { size: 23, color: C.violet, ink: C.violet });
      const merge = K.code(g, [
        ['lse_tot = logaddexp(lse1, lse2)', C.amber],
        ['w1 = exp(lse1 - lse_tot)', C.cyan],
        ['w2 = exp(lse2 - lse_tot)', C.violet],
        ['out = w1 * o1 + w2 * o2', C.green],
      ], { w: 580, title: 'layers.py  ·  _fused_two_part_attention()', size: 22, stroke: C.amber });
      const exact = N.chip(g, N.L('精确等价，不是近似', 'exact, not an approximation'), {
        size: 22, stroke: C.green, color: C.green, fill: 'rgba(52,211,153,0.10)', glow: true,
      });

      const w1 = N.arrow(g, 820, 380, 1230, 470, { color: C.cyan, sw: 4 });
      const w2 = N.arrow(g, 820, 680, 1230, 560, { color: C.violet, sw: 4 });

      // the forbidden concatenate
      const catArrow = N.arrow(g, 520, 540, 520, 582, { color: C.red, sw: 6 });
      const catLabel = N.text(g, 556, 568, 'mx.concatenate(...)', { size: 22, fill: C.red, mono: true, weight: 700 });
      const catCross = K.cross(g, 30);

      const ctxBar = K.gauge(g, { w: 460, h: 34, color: C.green, label: N.L('你的上下文窗口占用', 'your context window usage') });
      const ctxNote = N.text(g, 0, 0, N.L('记忆再多，这一格也不动', 'however much memory, this bar does not move'), { size: 22, fill: C.dim, weight: 650 });

      return function (t) {
        N.op(g, N.env(t, 0, 22, 0.5, 0.7));
        const pIn = E.out(N.seg(t, 0.5, 1.4));
        N.op(pBox, pIn);
        N.place(pSlots, 266, 330, pIn, 0, pIn);
        pSlots.paint(function (i) {
          return [N.OWNER[Math.floor(i / 23) % N.OWNER.length], 0.35 + 0.5 * Math.abs(Math.sin(t * 1.4 + i * 0.4)) * pIn];
        });

        const sIn = E.out(N.seg(t, 4.2, 5.0));
        N.op(sBox, sIn);
        N.place(sSlots, 266, 690, sIn, 0, sIn);
        sSlots.paint(function (i) {
          const live = i / 48 <= N.seg(t, 4.4, 9.0);
          return [C.violet, live ? 0.45 + 0.45 * Math.abs(Math.sin(t * 2.2 + i * 0.5)) : 0];
        });

        N.place(lse1, 530, 182, E.back(N.seg(t, 9.7, 10.4)), 0, N.seg(t, 9.7, 10.1));
        N.place(lse2, 530, 828, E.back(N.seg(t, 10.2, 10.9)), 0, N.seg(t, 10.2, 10.6));
        N.drawTo(w1, N.seg(t, 10.8, 11.4));
        N.op(w1, N.seg(t, 10.8, 11.1) * 0.85);
        N.drawTo(w2, N.seg(t, 11.0, 11.6));
        N.op(w2, N.seg(t, 11.0, 11.3) * 0.85);

        const mIn = N.seg(t, 11.4, 12.2);
        N.place(merge, 1240, 420, mIn, 0, mIn);
        merge.reveal(t, 11.6, 0.55);
        N.place(exact, 1530, 680, E.back(N.seg(t, 14.4, 15.1)), 0, N.seg(t, 14.4, 14.8));

        const nIn = N.seg(t, 16.2, 17.0);
        N.drawTo(catArrow, nIn);
        N.op(catArrow, nIn);
        N.op(catLabel, nIn);
        N.place(catCross, 520, 562, 1, 0, 1);
        catCross.set(N.seg(t, 17.0, 17.7));

        const cIn = N.seg(t, 18.4, 19.2);
        N.place(ctxBar, 1240, 800, 1, 0, cIn);
        ctxBar.set(0.07, '7%');
        N.place(ctxNote, 1240, 862, 1, 0, N.seg(t, 19.4, 20.2));
      };
    },
  });

  // ==================================================================== 08 · session KV quantization
  N.register({
    id: 'kvq',
    dur: 20,
    title: { zh: '会话 KV 的动态量化', en: 'Quantizing the session KV' },
    cues: [
      { t: 0.5, zh: '会话这边也要省。长思考和多轮对话的 KV 是无界增长的。', en: 'The session side needs saving too: long thinking and many turns grow the KV without bound.' },
      { t: 5.0, zh: '所以建会话 cache 时，逐层把无界的 KVCache 换成 8-bit 的 QuantizedKVCache，group 按 head_dim 选 64 或 32。', en: 'So when the cache is built, each unbounded KVCache becomes an 8-bit QuantizedKVCache, group 64 or 32 by head_dim.' },
      { t: 11.5, zh: 'GDN 的递归状态本来就是常数大小，带窗口的 RotatingKVCache 和共享 KV 的 donor 层都不动。', en: 'GDN recurrent state is already constant-size; windowed RotatingKVCache and shared-KV donor layers are left alone.' },
      { t: 17.0, zh: '换完，会话 KV 显存降 50% 到 75%。', en: 'Done, the session KV drops 50 to 75 percent.' },
    ],
    build: function (g) {
      const rows = [
        ['KVCache', N.L('无界全注意力', 'unbounded full attention'), C.cyan, true],
        ['KVCache', N.L('无界全注意力', 'unbounded full attention'), C.cyan, true],
        ['ArraysCache', N.L('GDN 递归状态 · 常数大小', 'GDN recurrent state · constant size'), C.violet, false],
        ['RotatingKVCache', N.L('滑动窗口 · 已有上限', 'sliding window · already bounded'), C.green, false],
        ['KVCache', N.L('共享 KV donor 层', 'shared-KV donor layer'), C.amber, false],
      ].map(function (d, i) {
        const rg = N.el('g', null, g);
        const body = N.rect(rg, 0, -30, 760, 60, { r: 12, fill: 'rgba(13,21,48,0.92)', stroke: d[2], sw: 2.2 });
        const name = N.text(rg, 22, 9, d[0], { size: 25, mono: true, weight: 750, fill: d[2] });
        const desc = N.text(rg, 266, 9, d[1], { size: 21, fill: C.dim, weight: 600 });
        const swap = N.chip(rg, 'QuantizedKVCache · 8-bit', {
          size: 19, mono: true, stroke: C.green, color: C.green, fill: 'rgba(52,211,153,0.14)',
        });
        const keep = N.chip(rg, N.L('不动', 'untouched'), { size: 19, stroke: C.faint, color: C.dim });
        rg.body = body;
        rg.name = name;
        rg.desc = desc;
        rg.swap = swap;
        rg.keep = keep;
        rg.doSwap = d[3];
        return rg;
      });
      const title = N.text(g, 0, 0, N.L('make_prompt_cache() 回来的每一层', 'every layer make_prompt_cache() hands back'), { size: 23, fill: C.dim, weight: 650 });

      const code = K.code(g, [
        ['gsz = 64 if hd % 64 == 0 else 32', C.cyan],
        ['cache[i] = QuantizedKVCache(', C.ink],
        ['    group_size=gsz, bits=8)', C.green],
      ], { w: 520, title: 'engram_v9.py  ·  _make_session_cache()', size: 21, stroke: C.green });

      const bar = K.gauge(g, { w: 520, h: 40, color: C.red, label: N.L('会话 KV 显存', 'session KV VRAM') });
      const drop = K.formula(g, '−50% … −75%', { size: 36, color: C.green, ink: C.green });

      return function (t) {
        N.op(g, N.env(t, 0, 20, 0.5, 0.7));
        N.place(title, 170, 236, 1, 0, N.seg(t, 0.6, 1.3));
        rows.forEach(function (rg, i) {
          const pp = E.out(N.seg(t, 0.8 + i * 0.26, 1.5 + i * 0.26));
          N.place(rg, 170 + (1 - pp) * 26, 300 + i * 78, 1, 0, pp);
          const swapAt = 5.6 + i * 0.5;
          const sOn = rg.doSwap ? N.seg(t, swapAt, swapAt + 0.4) : 0;
          const kOn = rg.doSwap ? 0 : N.seg(t, 12.0 + i * 0.3, 12.5 + i * 0.3);
          N.place(rg.swap, 558, 0, E.back(N.seg(t, swapAt, swapAt + 0.6)), 0, sOn);
          N.place(rg.keep, 650, 0, 1, 0, kOn);
          N.op(rg.name, sOn > 0.5 ? 0.3 : 1);
          N.op(rg.desc, 1 - sOn);
          rg.body.setAttribute('stroke', sOn > 0.5 ? C.green : (kOn > 0.5 ? C.faint : rg.body.getAttribute('stroke')));
        });

        const cIn = N.seg(t, 5.2, 6.0);
        N.place(code, 1030, 300, cIn, 0, cIn);
        code.reveal(t, 5.4, 0.5);

        const bIn = N.seg(t, 17.2, 18.0);
        N.place(bar, 1030, 640, 1, 0, bIn);
        bar.set(N.lerp(1, 0.32, E.out(N.seg(t, 17.6, 18.8))), '');
        bar.fillRect.setAttribute('fill', N.seg(t, 17.6, 18.4) > 0.5 ? C.green : C.red);
        N.place(drop, 1290, 760, E.back(N.seg(t, 18.4, 19.1)), 0, N.seg(t, 18.4, 18.8));
      };
    },
  });

  // ==================================================================== 09 · MFlash two-tier paging
  N.register({
    id: 'mflash',
    dur: 26,
    title: { zh: 'MFlash 两级：内存摘要 + SSD 冷页', en: 'MFlash tiering: RAM summaries, SSD cold pages' },
    cues: [
      { t: 0.5, zh: '一个 1-bit 的大分类可能有十万个槽，全部常驻内存不现实。', en: 'A big 1-bit category can hold a hundred thousand slots. Keeping all of it in RAM is not realistic.' },
      { t: 5.0, zh: '于是分两级：内存里只留 16 词一块的压缩 Key 摘要，比逐 token 小一两个数量级。', en: 'So it tiers: RAM keeps only 16-token block Key summaries, one to two orders of magnitude smaller.' },
      { t: 11.0, zh: '精确的逐 token Key 放在 4 KiB 页对齐的冷文件里，一块一条连续记录，消除读放大。', en: 'The exact per-token Keys live in a 4 KiB page-aligned cold file, one contiguous record per block, killing read amplification.' },
      { t: 17.0, zh: '凝视时先在内存里给所有块打分，同时算出精确的背景 LogSumExp 尾项，让第二阶段和全槽 softmax 对齐。', en: 'The gaze first scores every block in RAM and computes the exact background LogSumExp so stage two matches full-slot softmax.' },
      { t: 22.5, zh: '然后只 pread Top-K 块的页，后台线程顺带预取下一个凝视层要用的页。', en: 'Then it preads only the Top-K pages, while background threads prefetch what the next gaze layer will need.' },
    ],
    build: function (g) {
      const full = K.slots(g, { cols: 40, rows: 10, cw: 14, ch: 14, gap: 3 });
      const fullCap = N.text(g, 0, 0, N.L('1-bit 大分类 · 十万级槽位', '1-bit category · a hundred thousand slots'), { size: 23, fill: C.pink, weight: 700 });
      const oom = N.chip(g, N.L('全部常驻 → 内存撑不住', 'all resident → RAM blows up'), { size: 22, stroke: C.red, color: C.red });

      const ramBox = N.rect(g, 150, 250, 700, 230, { r: 16, fill: 'rgba(56,225,255,0.06)', stroke: C.cyan, sw: 2.5 });
      N.text(g, 176, 294, N.L('Tier 1 · 内存', 'Tier 1 · RAM'), { size: 26, fill: C.cyan, weight: 780 });
      N.text(g, 176, 326, N.L('16 词一块的压缩 Key 摘要', '16-token block Key summaries'), { size: 21, fill: C.dim });
      const blocks = K.slots(g, { cols: 22, rows: 3, cw: 24, ch: 24, gap: 6 });
      const ramSize = N.text(g, 824, 326, '', { size: 23, anchor: 'end', fill: C.cyan, mono: true, weight: 700 });

      const ssdBox = N.rect(g, 150, 540, 700, 300, { r: 16, fill: 'rgba(167,139,250,0.05)', stroke: C.violet, sw: 2.5 });
      N.text(g, 176, 584, N.L('Tier 2 · SSD 冷页', 'Tier 2 · SSD cold pages'), { size: 26, fill: C.violet, weight: 780 });
      N.text(g, 176, 616, 'mflash_cold_kv.bin  ·  4 KiB aligned', { size: 21, fill: C.dim, mono: true });
      const pages = [];
      for (let i = 0; i < 10; i++) {
        const pg = N.el('g', null, g);
        N.rect(pg, 0, 0, 120, 74, { r: 8, fill: 'rgba(13,21,48,0.94)', stroke: C.violet, sw: 2 });
        N.text(pg, 60, 32, 'blk ' + (i * 7), { size: 18, anchor: 'middle', mono: true, fill: C.ink, weight: 650 });
        N.text(pg, 60, 56, '4 KiB', { size: 16, anchor: 'middle', mono: true, fill: C.faint });
        pg.hit = N.rect(pg, -3, -3, 126, 80, { r: 10, fill: 'none', stroke: C.amber, sw: 3.5 });
        N.op(pg.hit, 0);
        pages.push(pg);
      }
      const lossless = N.chip(g, N.L('100% 无损逐 token Key', '100% lossless per-token Keys'), { size: 20, stroke: C.violet, color: C.violet });

      const s1 = K.code(g, [
        ['# Stage 1 · 内存里给全部块打分', C.faint],
        ['scores, lse_bg = score_blocks(q)', C.cyan],
        ['top_k = argpartition(-scores)[:K]', C.amber],
      ], { w: 600, title: N.L('阶段 1 · 1–3 ms', 'stage 1 · 1-3 ms'), size: 20, stroke: C.cyan });
      const s2 = K.code(g, [
        ['# Stage 2 · 只读命中的页', C.faint],
        ['pages = os.pread(bin, top_k)', C.violet],
        ['p = softmax_calibrated(s, lse_bg)', C.green],
      ], { w: 600, title: N.L('阶段 2 · 精确量化矩乘', 'stage 2 · exact quantized matmul'), size: 20, stroke: C.violet });

      const lru = K.tile(g, { name: 'LRU 64 MiB', sub: N.L('热页缓存', 'hot page cache'), w: 220, h: 90, color: C.green });
      const pre = K.tile(g, { name: 'lookahead', sub: N.L('预取下一个凝视层', 'prefetch the next gaze layer'), w: 280, h: 90, color: C.amber });

      return function (t) {
        N.op(g, N.env(t, 0, 26, 0.5, 0.7));
        const split = N.seg(t, 4.6, 5.6);
        const fIn = E.out(N.seg(t, 0.6, 1.5)) * (1 - split);
        N.place(full, 960 - full.w / 2, 380, fIn, 0, fIn);
        full.paint(function (i) {
          return [C.pink, 0.2 + 0.5 * Math.abs(Math.sin(t * 1.1 + i * 0.09)) * fIn];
        });
        N.place(fullCap, 960 - full.w / 2, 352, 1, 0, fIn);
        N.place(oom, 960, 640, E.back(N.seg(t, 2.6, 3.3)), 0, N.seg(t, 2.6, 3.0) * (1 - split));

        N.op(ramBox, split);
        N.place(blocks, 176, 360, split, 0, split);
        blocks.paint(function (i) {
          const sc = Math.abs(Math.sin(i * 1.7 + 0.4));
          const hot = N.seg(t, 17.4, 18.6) * (sc > 0.86 ? 1 : 0);
          return [hot > 0.3 ? C.amber : C.cyan, split * (0.3 + 0.45 * sc + 0.5 * hot)];
        });
        ramSize.textContent = N.L('≈ 常驻的 1/20', '~1/20 of resident');
        N.op(ramSize, split);

        N.op(ssdBox, N.seg(t, 11.2, 12.0));
        pages.forEach(function (pg, i) {
          const pp = E.out(N.seg(t, 11.4 + i * 0.12, 12.0 + i * 0.12));
          N.place(pg, 176 + (i % 5) * 134, 650 + Math.floor(i / 5) * 92, pp, 0, pp);
          const isTop = i === 1 || i === 4 || i === 7;
          N.op(pg.hit, isTop ? N.seg(t, 22.9, 23.5) * (0.6 + 0.4 * Math.sin(t * 5)) : 0);
        });
        N.place(lossless, 1180, 560, 1, 0, N.seg(t, 13.6, 14.4) * (1 - N.seg(t, 22.0, 22.5)));

        const s1In = N.seg(t, 17.2, 18.0);
        N.place(s1, 1000, 300, s1In, 0, s1In);
        s1.reveal(t, 17.4, 0.45);
        const s2In = N.seg(t, 22.7, 23.5);
        N.place(s2, 1000, 520, s2In, 0, s2In);
        s2.reveal(t, 22.9, 0.45);
        N.place(lru, 1130, 790, E.back(N.seg(t, 24.0, 24.6)), 0, N.seg(t, 24.0, 24.4));
        N.place(pre, 1470, 790, E.back(N.seg(t, 24.3, 24.9)), 0, N.seg(t, 24.3, 24.7));
      };
    },
  });

  // ==================================================================== 10 · dynamic unload
  N.register({
    id: 'unload',
    dur: 24,
    title: { zh: 'KV 的动态卸载', en: 'Dynamic KV unloading' },
    cues: [
      { t: 0.5, zh: '卸载分几个层次，都是为了同一件事：显存不被记忆吃掉。', en: 'Unloading happens at several levels, all for one thing: memory must not eat the VRAM.' },
      { t: 4.5, zh: '外周场超过两万个槽，GDN 快权重继续挂，全注意力层主动卸掉 —— 等凝视真的命中再挂全精度。', en: 'Past 20k slots the GDN fast weights stay mounted while the attention layers unmount, until the gaze actually hits.' },
      { t: 11.0, zh: '分类级别上，一个守护每 30 秒看一眼：没有推理在跑，且某个分类空闲满 600 秒，就整块卸掉。', en: 'Per category, a worker looks every 30 s: nothing inferring, and a category idle for 600 s goes away whole.' },
      { t: 17.0, zh: '清场、清索引、关掉 SSD 句柄，再 clear_cache 把 Metal buffer 真正还给系统。磁盘一个字节都不动。', en: 'Clear the field, the index, close the SSD handle, then clear_cache hands the Metal buffers back. Disk is untouched.' },
      { t: 21.5, zh: '只有路由记忆永远不卸。', en: 'Only the router memory is never unloaded.' },
    ],
    build: function (g) {
      const stack = K.lstack(g, { tags: (function () { const a = []; for (let i = 0; i < 32; i++) a.push((i + 1) % 4 === 0 ? 'fa' : 'gdn'); return a; })(), w: 190, h: 17, gap: 5 });
      const cap20k = K.formula(g, 'p_slots > 20480', { size: 24, color: C.amber, ink: C.amber });
      const faOff = N.chip(g, N.L('FA 层 clear_persistent()', 'FA layers clear_persistent()'), {
        size: 21, mono: true, stroke: C.red, color: C.red, fill: 'rgba(251,113,133,0.10)',
      });
      const gdnOn = N.chip(g, N.L('GDN 快权重继续挂', 'GDN fast weights stay mounted'), {
        size: 21, stroke: C.violet, color: C.violet, fill: 'rgba(167,139,250,0.10)',
      });

      const lobes = [
        [N.L('个人档案', 'personal profile'), C.cyan, 128],
        [N.L('项目 · neuroqwen', 'project · neuroqwen'), C.green, 612],
        [N.L('家庭账目', 'household ledger'), C.pink, 744],
        [N.L('核心路由记忆', 'Core Router Memory'), C.amber, -1],
      ].map(function (d, i) {
        const rg = N.el('g', null, g);
        const body = N.rect(rg, 0, -34, 560, 68, { r: 12, fill: 'rgba(13,21,48,0.92)', stroke: d[1], sw: 2.2 });
        N.text(rg, 22, -2, d[0], { size: 24, weight: 720, fill: C.ink });
        const idle = N.text(rg, 22, 24, '', { size: 19, fill: C.dim, mono: true });
        const chip = N.chip(rg, d[2] < 0 ? N.L('永久驻留', 'always resident') : N.L('已卸载', 'unloaded'), {
          size: 19, stroke: d[2] < 0 ? C.amber : C.faint, color: d[2] < 0 ? C.amber : C.dim,
        });
        rg.body = body;
        rg.idle = idle;
        rg.chip = chip;
        rg.col = d[1];
        rg.at = d[2];
        return rg;
      });
      const worker = K.code(g, [
        ['await wait_for(stop, timeout=30.0)', C.cyan],
        ['if gpu_lock.locked(): continue', C.amber],
        ['v9_engine.unload_idle_lobes(600)', C.green],
      ], { w: 600, title: 'server.py  ·  _idle_unload_worker()', size: 21, stroke: C.cyan });

      const steps = [
        ['field.clear()', C.cyan],
        ['neural_index.clear()', C.violet],
        ['mflash_store.close()', C.pink],
        ['clear_cache()', C.green],
      ].map(function (d) {
        return N.text(g, 0, 0, d[0], { size: 24, fill: d[1], mono: true, weight: 700 });
      });
      const diskSafe = N.chip(g, N.L('磁盘状态一个字节都不动', 'not one byte of disk state changes'), {
        size: 21, stroke: C.green, color: C.green, fill: 'rgba(52,211,153,0.10)',
      });
      const vram = K.gauge(g, { w: 420, h: 34, color: C.red, label: N.L('记忆占用的显存', 'VRAM held by memory') });

      return function (t) {
        N.op(g, N.env(t, 0, 24, 0.5, 0.7));
        const toLobes = N.seg(t, 10.2, 11.2);
        const sIn = E.out(N.seg(t, 4.6, 5.4)) * (1 - toLobes);
        N.place(stack, 250, 880, sIn, 0, sIn);
        const unmount = N.seg(t, 7.0, 8.4);
        stack.light(function (i, L) {
          if (L.tag === 'gdn') return 0.75;
          return 0.8 * (1 - unmount);
        });
        N.place(cap20k, 660, 250, E.back(N.seg(t, 5.4, 6.1)), 0, N.seg(t, 5.4, 5.8) * (1 - toLobes));
        N.place(faOff, 620, 420, 1, 0, N.seg(t, 7.2, 7.9) * (1 - toLobes));
        N.place(gdnOn, 620, 520, 1, 0, N.seg(t, 8.0, 8.7) * (1 - toLobes));

        const wIn = N.seg(t, 11.0, 11.8);
        N.place(worker, 170, 250, wIn, 0, wIn);
        worker.reveal(t, 11.2, 0.5);

        lobes.forEach(function (rg, i) {
          const pp = E.out(N.seg(t, 11.4 + i * 0.22, 12.0 + i * 0.22));
          N.place(rg, 170 + (1 - pp) * 24, 500 + i * 92, 1, 0, pp * wIn);
          const idleS = rg.at < 0 ? 0 : rg.at + Math.floor(N.seg(t, 11.6, 16.0) * 120);
          rg.idle.textContent = rg.at < 0 ? N.L('lobe_type = router', 'lobe_type = router') : 'idle ' + idleS + 's / 600s';
          const off = rg.at < 0 ? 0 : (idleS >= 600 ? N.seg(t, 13.4 + i * 0.5, 14.1 + i * 0.5) : 0);
          N.op(rg.chip, rg.at < 0 ? N.seg(t, 21.7, 22.4) : off);
          N.place(rg.chip, 452, 0, 1, 0, rg.at < 0 ? N.seg(t, 21.7, 22.4) : off);
          rg.body.setAttribute('stroke', off > 0.5 ? C.faint : rg.col);
          rg.body.setAttribute('stroke-opacity', (1 - 0.55 * off).toFixed(2));
          N.op(rg.idle, 1 - 0.4 * off);
        });

        steps.forEach(function (s, i) {
          const pp = N.seg(t, 17.2 + i * 0.4, 17.8 + i * 0.4);
          N.place(s, 1060, 330 + i * 56, 1, 0, pp);
        });
        N.place(diskSafe, 1280, 580, 1, 0, N.seg(t, 19.4, 20.1));
        const vIn = N.seg(t, 18.0, 18.8);
        N.place(vram, 1060, 700, 1, 0, vIn);
        vram.set(N.lerp(0.86, 0.09, E.out(N.seg(t, 18.2, 19.8))), '');
        vram.fillRect.setAttribute('fill', N.seg(t, 18.2, 19.4) > 0.6 ? C.green : C.red);
      };
    },
  });

  // ==================================================================== 11 · the hidden-state map
  N.register({
    id: 'hidden',
    dur: 22,
    title: { zh: '另一条路：隐藏态白化地图', en: 'The other engine: the whitened hidden-state map' },
    cues: [
      { t: 0.5, zh: '默认的新分类其实不走 K/V，走的是另一套：隐藏态地图。', en: 'New categories do not use K/V by default. They use another engine: the hidden-state map.' },
      { t: 4.5, zh: '在大约 0.75 和 0.875 深度的两层抓隐藏态 —— 32 层模型上就是第 24 和第 28 层。', en: 'Hidden states are tapped at roughly 0.75 and 0.875 depth: layers 24 and 28 on a 32-layer model.' },
      { t: 10.0, zh: '判别用的是静息校准差分余弦：问题的余弦，减去中性输入的余弦。', en: 'The metric is a resting-calibrated differential cosine: the question’s cosine minus the neutral input’s.' },
      { t: 15.5, zh: '再叠一层自适应白化。语料同质度超过 0.895 时一个主成分都不剥，否则会把单本书自己的主题投成零。', en: 'Adaptive whitening sits on top. Above 0.895 homogeneity it strips no PCs at all, or a single book’s own topic projects to zero.' },
    ],
    build: function (g) {
      const tags = [];
      for (let i = 0; i < 32; i++) tags.push((i + 1) % 4 === 0 ? 'fa' : 'gdn');
      const stack = K.lstack(g, { tags: tags, w: 180, h: 17, gap: 5 });
      const taps = [23, 27].map(function (idx, i) {
        return N.chip(g, 'L' + idx + N.L(' · 隐藏态抽取', ' · hidden tap'), {
          size: 20, stroke: C.pink, color: C.pink, fill: 'rgba(244,114,182,0.12)', glow: true,
        });
      });
      const depth = N.text(g, 0, 0, N.L('≈ 0.75 N  与  ≈ 0.875 N', '~0.75 N  and  ~0.875 N'), { size: 22, anchor: 'middle', fill: C.pink, mono: true, weight: 700 });

      const diskTag = K.tensor(g, 'neural_index.safetensors', ['4-bit win', 'fp16 chunk'], {
        color: C.green, bw: 190, bh: 50,
        note: N.L('288k token ≈ 21–42 MiB · 判别空间不落盘，加载时现算', '288k tokens ~ 21-42 MiB · the metric space is rebuilt in RAM, never stored'),
      });

      const cloudG = N.el('g', null, g);
      const rngc = N.rng(33);
      const pts = [];
      for (let i = 0; i < 90; i++) {
        const a = rngc() * Math.PI * 2;
        const r = 40 + rngc() * 150;
        pts.push({ x: Math.cos(a) * r * 1.5, y: Math.sin(a) * r * 0.8, k: rngc() });
      }
      const dots = pts.map(function (p) {
        return N.el('circle', { cx: p.x, cy: p.y, r: 6, fill: C.faint, opacity: 0.5 }, cloudG);
      });
      const qDot = N.el('circle', { cx: 0, cy: 0, r: 13, fill: C.cyan, filter: 'url(#glow)', opacity: 0 }, cloudG);
      const rDot = N.el('circle', { cx: 0, cy: 0, r: 13, fill: C.red, filter: 'url(#glow)', opacity: 0 }, cloudG);
      const pcArrow = N.arrow(cloudG, -220, 120, 220, -120, { color: C.amber, sw: 5 });
      const pcLabel = N.text(cloudG, 236, -128, N.L('主成分方向', 'top PC direction'), { size: 20, fill: C.amber, weight: 650 });

      const form = K.formula(g, 'DIFF_COS = cos(h_q, h_d) − cos(h_rest, h_d)', { size: 26, color: C.cyan, ink: C.ink });
      const hom = K.code(g, [
        ['hom = mean inter-chunk cosine', C.dim],
        ['hom >= 0.895  →  k_pc = 0', C.amber],
        ['hom >= 0.85   →  k_pc <= 3', C.ink],
        ['else          →  k_pc <= 8', C.ink],
      ], { w: 560, title: N.L('多样性自适应白化', 'diversity-adaptive whitening'), size: 21, stroke: C.amber });
      const homNote = N.chip(g, N.L('同质语料：一个主成分都不剥', 'homogeneous corpus: strip nothing'), {
        size: 21, stroke: C.green, color: C.green, fill: 'rgba(52,211,153,0.10)',
      });

      return function (t) {
        N.op(g, N.env(t, 0, 22, 0.5, 0.7));
        const sIn = E.out(N.seg(t, 0.5, 1.3));
        N.place(stack, 150, 900, sIn, 0, sIn);
        const tapOn = N.seg(t, 4.7, 5.5);
        stack.light(function (i) {
          const isTap = i === 23 || i === 27;
          return isTap ? 0.35 + 0.65 * tapOn * (0.7 + 0.3 * Math.sin(t * 4)) : 0.2;
        });
        taps.forEach(function (c, i) {
          const pp = E.back(N.seg(t, 4.8 + i * 0.35, 5.5 + i * 0.35));
          N.place(c, 470, 900 - [23, 27][i] * stack.lh - 8, pp, 0, N.seg(t, 4.8 + i * 0.35, 5.2 + i * 0.35));
        });
        N.place(depth, 530, 228, 1, 0, N.seg(t, 6.2, 7.0));
        const dIn = N.seg(t, 1.6, 2.4);
        N.place(diskTag, 1300, 846, dIn, 0, dIn);

        const cIn = N.seg(t, 10.2, 11.0);
        N.place(cloudG, 1340, 580, cIn, 0, cIn);
        dots.forEach(function (d, i) {
          const whiten = N.seg(t, 16.4, 17.6);
          const k = pts[i].k;
          // the raw cloud is squeezed along the top PC when whitening is on
          const sx = N.lerp(1, 0.55, whiten);
          d.setAttribute('cx', (pts[i].x * sx).toFixed(1));
          d.setAttribute('cy', (pts[i].y * N.lerp(1, 1.25, whiten)).toFixed(1));
          const lit = k > 0.86 ? N.seg(t, 12.4, 13.4) : 0;
          d.setAttribute('fill', lit > 0.3 ? C.green : C.faint);
          N.op(d, cIn * (0.35 + 0.5 * lit + 0.2 * Math.abs(Math.sin(t * 1.3 + i))));
          d.setAttribute('r', (6 + 4 * lit).toFixed(1));
        });
        const qp = N.seg(t, 11.2, 11.8);
        qDot.setAttribute('cx', -150); qDot.setAttribute('cy', -70); N.op(qDot, qp * cIn);
        rDot.setAttribute('cx', 170); rDot.setAttribute('cy', 90); N.op(rDot, N.seg(t, 11.8, 12.4) * cIn);
        N.drawTo(pcArrow, N.seg(t, 15.8, 16.6));
        N.op(pcArrow, N.seg(t, 15.8, 16.2) * 0.85);
        N.op(pcLabel, N.seg(t, 16.2, 16.9));

        N.place(form, 1000, 300, E.back(N.seg(t, 10.3, 11.0)), 0, N.seg(t, 10.3, 10.7));
        const hIn = N.seg(t, 15.7, 16.5);
        N.place(hom, 430, 530, hIn, 0, hIn);
        hom.reveal(t, 15.9, 0.45);
        N.place(homNote, 710, 800, 1, 0, N.seg(t, 18.6, 19.4));
      };
    },
  });

  // ==================================================================== 12 · routing as a memory
  N.register({
    id: 'route',
    dur: 22,
    title: { zh: '意图识别用的是同一套机制', en: 'Intent recognition runs on the same machinery' },
    cues: [
      { t: 0.5, zh: '意图识别也是同一套机制 —— 分类目录本身被编译成一块 3-bit 全量 KV 的路由记忆。', en: 'Routing uses the same machinery: the category catalog is itself compiled into a 3-bit full-KV router memory.' },
      { t: 6.0, zh: '它什么时候重编译，由一个结构签名决定：只覆盖分类 ID、名称、简介、索引模式、项目名。', en: 'When it recompiles is decided by a structural signature over only id, name, description, index mode, project name.' },
      { t: 12.0, zh: '所以往分类里加一万条记忆，路由记忆一次都不会重编译。', en: 'So adding ten thousand memories to a category never recompiles the router at all.' },
      { t: 16.0, zh: '模型吐出的 JSON 不被信任：分类 ID 必须在活目录里查得到，删改移这三个不可逆动作不接受任何启发式推断。', en: 'The model’s JSON is not trusted: every id must resolve against the live catalog, and delete / update / move never come from a heuristic.' },
    ],
    build: function (g) {
      const hub = K.hub(g, { r: 118 });
      const entries = [
        'lobe_id=v9lobe_profile | 个人档案',
        'lobe_id=v9lobe_nq     | 项目 · neuroqwen',
        'lobe_id=v9lobe_debt   | 家庭账目',
      ].map(function (s, i) {
        return N.text(g, 0, 0, s, { size: 21, fill: C.amber, mono: true, weight: 650 });
      });
      const bits = N.chip(g, 'kv_budget · uncapped · kv_bits = 3', {
        size: 21, mono: true, stroke: C.amber, color: C.amber, fill: 'rgba(251,191,36,0.12)',
      });

      const sig = K.code(g, [
        ['sig = sha256(json([', C.ink],
        ['  (lobe_id, name, description,', C.cyan],
        ['   index_mode, project_name)', C.cyan],
        ['  for c in catalog ]))', C.ink],
      ], { w: 580, title: 'sync_router_catalog()  ·  结构签名', size: 21, stroke: C.cyan });
      const notIn = N.text(g, 0, 0, N.L('签名里没有：记忆条数 · 时间戳', 'not in the signature: memory counts, timestamps'), { size: 22, fill: C.green, weight: 700 });
      const noRebuild = K.formula(g, N.L('+10,000 条记忆 → 0 次重编译', '+10,000 memories → 0 recompiles'), { size: 26, color: C.green, ink: C.green });

      const json = K.code(g, [
        ['{"action": "delete_memory",', C.ink],
        [' "target_lobe_ids": ["v9lobe_ghost"],', C.red],
        [' "target_engram_id": 7}', C.ink],
      ], { w: 600, title: N.L('阶段 1 模型输出', 'what the model emitted'), size: 21, stroke: C.violet });
      const checks = [
        [N.L('目录里查不到 v9lobe_ghost → 丢弃', 'v9lobe_ghost not in catalog → dropped'), C.red],
        [N.L('delete / update / move 不接受启发式', 'delete / update / move take no heuristic'), C.amber],
        [N.L('项目作用域独占分类列表', 'a declared project owns the list alone'), C.cyan],
      ].map(function (d) {
        return N.text(g, 0, 0, d[0], { size: 22, fill: d[1], weight: 680 });
      });
      const verify = N.chip(g, '_finalize_decision()  ·  _resolve_valid_lobe_ids()', {
        size: 20, mono: true, stroke: C.green, color: C.green, fill: 'rgba(52,211,153,0.10)',
      });

      return function (t) {
        N.op(g, N.env(t, 0, 22, 0.5, 0.7));
        const moveLeft = N.seg(t, 11.6, 12.6);
        hub.set(t, {
          x: N.lerp(520, 330, moveLeft), y: N.lerp(500, 540, moveLeft),
          s: E.back(N.seg(t, 0.5, 1.4)) * N.lerp(1, 0.78, moveLeft),
          o: N.seg(t, 0.5, 1.0), beam: N.seg(t, 1.6, 2.4), sweep: Math.sin(t * 0.6) * 0.5,
        });
        entries.forEach(function (e, i) {
          const pp = N.seg(t, 1.8 + i * 0.35, 2.4 + i * 0.35) * (1 - moveLeft);
          N.place(e, 760, 420 + i * 40, 1, 0, pp);
        });
        N.place(bits, 760, 596, 1, 0, N.seg(t, 3.6, 4.4) * (1 - moveLeft));

        const sIn = N.seg(t, 6.2, 7.0) * (1 - N.seg(t, 15.4, 16.1));
        N.place(sig, 1060, 260, sIn, 0, sIn);
        sig.reveal(t, 6.4, 0.45);
        N.place(notIn, 1060, 520, 1, 0, N.seg(t, 9.4, 10.2) * (1 - N.seg(t, 15.4, 16.1)));
        N.place(noRebuild, 1340, 620, E.back(N.seg(t, 12.2, 12.9)), 0, N.seg(t, 12.2, 12.6) * (1 - N.seg(t, 15.4, 16.1)));

        const jIn = N.seg(t, 16.2, 17.0);
        N.place(json, 760, 240, jIn, 0, jIn);
        json.reveal(t, 16.4, 0.4);
        checks.forEach(function (c, i) {
          const pp = N.seg(t, 17.6 + i * 0.5, 18.3 + i * 0.5);
          N.place(c, 760 + (1 - pp) * 20, 470 + i * 50, 1, 0, pp);
        });
        N.place(verify, 1120, 680, 1, 0, N.seg(t, 19.6, 20.4));
      };
    },
  });

  // ==================================================================== 13 · open source
  N.register({
    id: 'open',
    dur: 16,
    title: { zh: '开源：每一条都能翻到行号', en: 'Open source: every claim has a line number' },
    cues: [
      { t: 0.5, zh: '这些都不是 PPT —— 每一条都在仓库里能翻到行号。', en: 'None of this is a slide: every claim has a line number in the repo.' },
      { t: 5.5, zh: 'engram_v9.py 的突触场与凝视，layers.py 的持久注意力，mflash_kv.py 的两级分页。', en: 'The field and the gaze in engram_v9.py, persistent attention in layers.py, the tiering in mflash_kv.py.' },
      { t: 10.5, zh: 'MIT 开源，全部在本机跑。', en: 'MIT licensed, and all of it runs on your own machine.' },
    ],
    build: function (g) {
      const panel = N.rect(g, 300, 220, 1320, 440, { r: 20, fill: 'rgba(8,14,34,0.92)', stroke: C.green, sw: 2.5 });
      const head = N.text(g, 332, 272, 'neuroqwen/', { size: 28, fill: C.green, mono: true, weight: 780 });
      const tree = K.tree(g, [
        ['engram_v9.py:2356', N.L('_ensure_lobe_field_loaded · 懒加载与冷启动', '_ensure_lobe_field_loaded · lazy load'), C.cyan],
        ['engram_v9.py:1977', N.L('_compute_field_attention_mass · 凝视的那一次前向', '_compute_field_attention_mass · the one pass'), C.cyan],
        ['engram_v9.py:5977', N.L('_try_instant_synaptic_foveation · 零重编码切片', '_try_instant_synaptic_foveation · zero re-encode'), C.violet],
        ['engram_v9.py:2850', N.L('unload_idle_lobes · 空闲卸载', 'unload_idle_lobes · idle unload'), C.amber],
        ['layers.py:1172', N.L('_fused_two_part_attention · 在线 softmax 合并', '_fused_two_part_attention · online softmax'), C.pink],
        ['mflash_kv.py', N.L('MFlashKVStore · 16 词块索引 + 4 KiB 冷页', 'MFlashKVStore · block index + 4 KiB pages'), C.green],
      ], { size: 24, lh: 48, gap: 400 });

      const mit = N.chip(g, 'MIT', { size: 30, stroke: C.green, color: C.green, glow: true });
      const repo = N.text(g, 960, 790, 'github.com/nexusonelw/neuroqwen-memory', {
        size: 42, anchor: 'middle', fill: 'url(#gOpen)', mono: true, weight: 750,
      });
      const local = N.chip(g, N.L('全程本机 · macOS / Apple Silicon · MLX', 'fully local · macOS / Apple Silicon · MLX'), {
        size: 24, stroke: C.cyan, color: C.cyan,
      });

      return function (t) {
        N.op(g, N.env(t, 0, 16, 0.5, 1.0));
        const pIn = E.out(N.seg(t, 0.5, 1.3));
        N.op(panel, pIn);
        N.op(head, pIn);
        N.place(tree, 332, 330, 1, 0, pIn);
        tree.set(t, 1.0, 0.42);
        N.place(mit, 1540, 272, E.back(N.seg(t, 10.6, 11.3)), 0, N.seg(t, 10.6, 11.0));
        N.place(repo, 960, 790, N.lerp(0.9, 1, E.out(N.seg(t, 11.0, 11.8))), 0, N.seg(t, 11.0, 11.6));
        N.place(local, 960, 880, 1, 0, N.seg(t, 12.0, 12.8));
      };
    },
  });
})();
