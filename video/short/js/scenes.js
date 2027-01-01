/*
 * Vertical cut · the chapters.
 *
 * One narrative: a single real request walks the whole pipeline, in the order the
 * code actually runs it —
 *
 *   MCP 调用 → 异步任务号 → 阶段 1 判意图 → 核验 → 挂载 → 一次前向(召回)
 *   → 静息基线判定 → 中央凹注入 → 在线 softmax 生成 → 卸载 → 写回 / 开源
 *
 * Each chapter is one station on the rail down the left edge, so the viewer can
 * always see how far along the request is. Every chapter is
 * `{ dur, title, cues, build(g) }`; build runs once and returns update(t).
 */
(function () {
  'use strict';
  const N = window.NQV;
  const C = N.C;
  const E = N.ease;
  const K = N.K;
  const CX = 600;
  const STATIONS = 10;

  /** The rail, with this chapter's station lighting as the chapter plays. */
  function station(g, i) {
    const r = K.rail(g, STATIONS);
    return function (t, dur) {
      N.op(r, N.seg(t, 0.15, 1.0) * (1 - N.seg(t, dur - 0.5, dur)));
      r.set(i, N.seg(t, 0.4, Math.max(1, dur - 1.6)));
    };
  }

  const TAGS32 = [];
  for (let i = 0; i < 32; i++) TAGS32.push((i + 1) % 4 === 0 ? 'fa' : 'gdn');
  const GAZE = [19, 23, 27, 31];

  // ==================================================================== 01 · hook
  N.register({
    id: 'hook',
    dur: 14,
    title: { zh: '一次请求', en: 'One request' },
    cues: [
      { t: 0.5, zh: '你问 AI 一句话，它去哪儿找你的记忆？', en: 'You ask the AI something. Where does it go looking for your memory?' },
      { t: 4.5, zh: '这套系统里没有向量库、没有余弦、没有 top-k 拼提示词。', en: 'No vector store here. No cosine search. No top-k stuffed into the prompt.' },
      { t: 9.0, zh: '记忆早就是模型自己的注意力状态。下面十步，是一次真实请求走过的路。', en: 'Memory is already the model’s own attention state. These ten steps are one real request.' },
    ],
    build: function (g) {
      const ask = K.card(g, { w: 820, h: 130, color: C.cyan, fill: 'rgba(10,17,40,0.96)' });
      const askT = N.text(ask, 36, 82, N.L('「上次我们定的那个方案是什么来着？」', '"What was the plan we settled on last time?"'), {
        size: 34, fill: C.ink, weight: 700,
      });

      const rag = [
        N.L('把问题向量化', 'embed the question'),
        N.L('在向量库里找相似', 'search a vector store'),
        N.L('top-k 拼进提示词', 'stuff top-k in the prompt'),
      ].map(function (s) {
        return K.step(g, { w: 680, h: 96, name: s, color: C.faint, ink: C.dim, center: true, size: 30 });
      });
      const crosses = rag.map(function () { return K.cross(g, 42); });

      const title = K.headline(g, N.L('一次请求\n走完整条记忆流水线', 'One request,\nthe whole memory pipeline'), {
        size: 62, kicker: N.L('NEUROQWEN MEMORY V9 · 本机运行 · MIT', 'NEUROQWEN MEMORY V9 · ALL LOCAL · MIT'), ksize: 24,
      });
      const rail = K.rail(g, STATIONS);

      return function (t) {
        N.op(g, N.env(t, 0, 14, 0.4, 0.7));
        const aIn = E.out(N.seg(t, 0.3, 1.1));
        const aOut = N.seg(t, 8.4, 9.1);
        N.place(ask, 130, 420 - (1 - aIn) * 30, 1, 0, aIn * (1 - aOut));
        N.op(askT, N.seg(t, 0.6, 1.4));

        rag.forEach(function (s, i) {
          const pp = E.out(N.seg(t, 4.3 + i * 0.3, 5.0 + i * 0.3));
          const out = N.seg(t, 8.4 + i * 0.12, 9.2 + i * 0.12);
          N.place(s, CX, 700 + i * 130, pp, 0, pp * (1 - out));
          crosses[i].set(N.seg(t, 6.4 + i * 0.26, 7.1 + i * 0.26) * (1 - out));
          N.place(crosses[i], CX + 290, 700 + i * 130, 1, 0, 1 - out);
        });

        const tIn = E.out(N.seg(t, 9.2, 10.2));
        N.place(title, CX, 760 + (1 - tIn) * 40, 1, 0, tIn);

        const rIn = N.seg(t, 10.6, 11.4);
        N.op(rail, rIn);
        rail.set(Math.min(STATIONS - 1, Math.floor(N.seg(t, 10.8, 13.4) * STATIONS)), 1);
      };
    },
  });

  // ==================================================================== 02 · the call arrives
  N.register({
    id: 'enter',
    dur: 16,
    title: { zh: '请求进来：先发一张票', en: 'The call arrives: a ticket first' },
    cues: [
      { t: 0.5, zh: '请求从 MCP 客户端进来，先被登记成一个任务号，立刻返回。', en: 'The call comes in from the MCP client, is registered as a task id, and returns at once.' },
      { t: 5.5, zh: '因为本机跑一次完整推理可能几十秒，远超客户端的工具超时。', en: 'A full local inference can take tens of seconds, far past the client’s tool timeout.' },
      { t: 10.5, zh: '结果留 60 分钟。超时了只能重新领结果，重发请求会写重。', en: 'Results are held for 60 minutes. Re-fetch the result; never resend the request, or it writes twice.' },
    ],
    build: function (g) {
      const rail = station(g, 0);
      const client = K.step(g, {
        w: 700, h: 118, name: N.L('MCP 客户端', 'MCP client'), sub: 'memory_query(request, project)',
        color: C.violet, subMono: true,
      });
      const l1 = K.link(g, CX, 400, 486, { color: C.violet });
      const submit = K.step(g, {
        w: 700, h: 118, name: 'submit_async()', sub: N.L('登记 → 立刻返回', 'register → return immediately'),
        color: C.cyan, mono: true, size: 29,
      });
      const ticket = K.tile(g, { w: 420, h: 96, name: 'nqtask_8f3c…', sub: N.L('任务号 · 立刻拿到', 'task id · handed back at once'), color: C.amber, color2: C.amber });

      const qCap = N.text(g, 170, 810, N.L('本机队列 · 严格到达顺序 · 并发 1', 'local queue · strict arrival order · concurrency 1'), { size: 25, fill: C.dim, weight: 660 });
      const slots = [0, 1, 2, 3].map(function (i) {
        return K.tile(g, { w: 180, h: 84, name: '#' + (i + 1), color: i === 0 ? C.green : C.faint, color2: i === 0 ? C.green : C.dim, size: 26 });
      });

      const bars = N.el('g', null, g);
      N.text(bars, 0, -14, N.L('客户端工具超时', 'client tool timeout'), { size: 24, fill: C.red, weight: 680 });
      const b1 = N.rect(bars, 0, 4, 250, 26, { r: 13, fill: C.red, stroke: 'none', sw: 0, opacity: 0.85 });
      N.text(bars, 0, 92, N.L('本机一次完整推理', 'one full local inference'), { size: 24, fill: C.cyan, weight: 680 });
      const b2 = N.rect(bars, 0, 110, 620, 26, { r: 13, fill: C.cyan, stroke: 'none', sw: 0, opacity: 0.85 });

      const ttl = K.tile(g, { w: 720, h: 96, name: N.L('结果保留 60 分钟', 'results held for 60 minutes'), sub: 'memory_result(task_id)', color: C.green, color2: C.green, mono: false, size: 29 });
      const warn = N.text(g, CX, 0, N.L('重发原请求 = 写重', 'resending the request writes it twice'), { size: 27, anchor: 'middle', fill: C.red, weight: 720 });
      const warnX = K.cross(g, 26);

      return function (t) {
        N.op(g, N.env(t, 0, 16, 0.4, 0.7));
        rail(t, 16);
        const cIn = E.out(N.seg(t, 0.4, 1.2));
        N.place(client, CX, 340, cIn, 0, cIn);
        l1.set(N.seg(t, 1.3, 1.9));
        const sIn = E.back(N.seg(t, 1.8, 2.6));
        N.place(submit, CX, 545, sIn, 0, N.seg(t, 1.8, 2.3));
        const kIn = E.back(N.seg(t, 2.9, 3.7));
        N.place(ticket, CX, 690, kIn, 0, N.seg(t, 2.9, 3.4));

        N.op(qCap, N.seg(t, 4.0, 4.7));
        slots.forEach(function (s, i) {
          const pp = E.out(N.seg(t, 4.2 + i * 0.2, 4.9 + i * 0.2));
          N.place(s, 268 + i * 196, 900, pp, 0, pp);
        });

        const bIn = N.seg(t, 5.6, 6.4);
        N.place(bars, 230, 1040, 1, 0, bIn);
        b1.setAttribute('width', (250 * E.out(N.seg(t, 6.0, 6.9))).toFixed(1));
        b2.setAttribute('width', (620 * E.out(N.seg(t, 7.0, 8.4))).toFixed(1));

        const tIn = E.back(N.seg(t, 10.6, 11.4));
        N.place(ttl, CX, 1300, tIn, 0, N.seg(t, 10.6, 11.1));
        const wIn = N.seg(t, 12.6, 13.3);
        N.place(warn, 0, 1420, 1, 0, wIn);
        N.place(warnX, 250, 1412, 1, 0, wIn);
        warnX.set(N.seg(t, 13.0, 13.8));
      };
    },
  });

  // ==================================================================== 03 · stage 1 · intent
  N.register({
    id: 'intent',
    dur: 16,
    title: { zh: '阶段 1：先判意图', en: 'Stage 1: what are we doing' },
    cues: [
      { t: 0.5, zh: '阶段 1 不碰记忆内容，只定两件事：做什么，去哪块。', en: 'Stage 1 touches no memory content. It settles two things: what to do, and which memory.' },
      { t: 5.0, zh: '依据是一块常驻的核心路由记忆 —— 分类目录本身就被编译成了记忆。', en: 'It leans on a resident Core Router Memory: the catalog itself, compiled into a memory.' },
      { t: 10.5, zh: '对它做一次受约束的问答，只输出一个 JSON，思考预算压到 0。', en: 'One constrained Q&A against it, emitting a single JSON, with the thinking budget cut to zero.' },
    ],
    build: function (g) {
      const rail = station(g, 1);
      const hub = N.el('g', null, g);
      N.el('circle', { cx: 0, cy: 0, r: 300, fill: 'url(#gCore)' }, hub);
      const ring = N.el('circle', { cx: 0, cy: 0, r: 150, fill: 'none', stroke: C.cyan, 'stroke-width': 2, 'stroke-dasharray': '6 20', opacity: 0.55 }, hub);
      N.el('circle', { cx: 0, cy: 0, r: 110, fill: 'rgba(8,14,34,0.92)', stroke: 'url(#gRouter)', 'stroke-width': 6 }, hub);
      const core = N.el('circle', { cx: 0, cy: 0, r: 44, fill: 'url(#gRouter)', filter: 'url(#bigGlow)' }, hub);
      const hubName = N.text(g, CX, 0, N.L('核心路由记忆', 'Core Router Memory'), {
        size: 36, anchor: 'middle', fill: C.amber, weight: 820,
      });
      const hubTag = N.text(g, CX, 0, N.L('3-bit · 全量 KV · 永久驻留', '3-bit · uncapped full KV · always resident'), {
        size: 25, anchor: 'middle', fill: C.dim, mono: false, weight: 680,
      });

      const cat = [
        ['v9lobe_profile', N.L('个人档案', 'personal profile'), C.cyan],
        ['v9lobe_nq', N.L('项目 · neuroqwen', 'project · neuroqwen'), C.green],
        ['v9lobe_debt', N.L('家庭账目', 'household ledger'), C.pink],
      ].map(function (d) {
        return K.step(g, { w: 700, h: 82, name: d[1], sub: d[0], color: d[2], size: 27, ssize: 21, subMono: true, badge: N.L('简介 200 字', 'description ≤200'), bsize: 20 });
      });

      const json = K.lines(g, [
        ['{"action": "query",', C.ink],
        [' "target_lobe_ids": ["v9lobe_nq"],', C.green],
        [' "query_text": "上次定的方案"}', C.ink],
      ], { w: 760, title: N.L('阶段 1 唯一的输出', 'the only thing stage 1 emits'), size: 25, stroke: C.cyan });

      const fast = K.tile(g, { w: 640, h: 92, name: N.L('0 个思考 token · 快 5~10 倍', '0 CoT tokens · 5-10× faster'), color: C.amber, color2: C.amber, mono: false, size: 27 });

      return function (t) {
        N.op(g, N.env(t, 0, 16, 0.4, 0.7));
        rail(t, 16);
        const hIn = E.back(N.seg(t, 0.4, 1.4));
        const small = N.seg(t, 9.4, 10.2);
        N.place(hub, CX, 400, hIn * N.lerp(1, 0.84, small), 0, N.seg(t, 0.4, 1.0));
        core.setAttribute('r', (40 + 7 * Math.sin(t * 3.1)).toFixed(1));
        ring.setAttribute('transform', 'rotate(' + ((-t * 20) % 360).toFixed(1) + ')');
        N.place(hubName, 0, 572, 1, 0, N.seg(t, 1.1, 1.8));
        N.place(hubTag, 0, 618, 1, 0, N.seg(t, 1.4, 2.1));

        cat.forEach(function (c, i) {
          const pp = E.out(N.seg(t, 5.0 + i * 0.35, 5.8 + i * 0.35));
          N.place(c, CX, 730 + i * 104, pp, 0, pp * (0.4 + 0.6 * (1 - small)));
        });

        const jIn = N.seg(t, 10.6, 11.4);
        N.place(json, 160, 1010, jIn, 0, jIn);
        json.reveal(t, 10.8, 0.5);

        const fIn = E.back(N.seg(t, 13.4, 14.2));
        N.place(fast, CX, 1320, fIn, 0, N.seg(t, 13.4, 13.9));
      };
    },
  });

  // ==================================================================== 04 · validation
  N.register({
    id: 'verify',
    dur: 14,
    title: { zh: '模型说的不算', en: 'The model does not get the last word' },
    cues: [
      { t: 0.5, zh: '模型吐出的 JSON 不被信任，要对着活目录逐项核验。', en: 'That JSON is not trusted. Every field is checked against the live catalog.' },
      { t: 4.5, zh: '分类 ID 查不到就丢掉 —— 幻觉出来的分类进不了下游。', en: 'An id that does not resolve is dropped: a hallucinated category never reaches the next stage.' },
      { t: 9.0, zh: '删改移三个不可逆动作，永远不会由关键词启发式产生。', en: 'Delete, update and move — the irreversible three — never come from a keyword heuristic.' },
    ],
    build: function (g) {
      const rail = station(g, 2);
      const bad = K.lines(g, [
        ['"action": "delete_memory"', C.ink],
        ['"target_lobe_ids": ["v9lobe_ghost"]', C.red],
      ], { w: 760, title: N.L('模型刚刚吐出来的', 'what the model just emitted'), size: 25, stroke: C.violet });

      const gates = [
        [N.L('分类 ID 必须在活目录里查得到', 'ids must resolve in the live catalog'), C.cyan],
        [N.L('删 / 改 / 移 只能由模型明确要求', 'delete / update / move: model must ask'), C.amber],
        [N.L('声明了项目，就只看得见这个项目', 'a declared project sees only its own list'), C.green],
      ].map(function (d) {
        return K.step(g, { w: 780, h: 104, name: d[0], color: d[1], size: 28, center: true });
      });
      const gx = gates.map(function () { return K.cross(g, 30); });

      const drop = K.tile(g, { w: 700, h: 100, name: N.L('v9lobe_ghost → 丢弃', 'v9lobe_ghost → dropped'), color: C.red, color2: C.red, mono: false, size: 30 });
      const note = N.text(g, CX, 0, N.L('小模型可以出错，但出错不能变成误删', 'a small model may err; an error must not become a wrong delete'), {
        size: 25, anchor: 'middle', fill: C.dim, weight: 660,
      });

      return function (t) {
        N.op(g, N.env(t, 0, 14, 0.4, 0.7));
        rail(t, 14);
        const bIn = N.seg(t, 0.4, 1.2);
        N.place(bad, 160, 300, bIn, 0, bIn);
        bad.reveal(t, 0.6, 0.5);

        gates.forEach(function (s, i) {
          const pp = E.out(N.seg(t, 4.4 + i * 0.55, 5.2 + i * 0.55));
          N.place(s, CX, 640 + i * 128, pp, 0, pp);
          const hit = i === 0 ? N.seg(t, 6.6, 7.3) : 0;
          N.place(gx[i], 940, 640 + i * 128, 1, 0, hit > 0 ? 1 : 0);
          gx[i].set(hit);
        });

        const dIn = E.back(N.seg(t, 7.4, 8.2));
        N.place(drop, CX, 1120, dIn, 0, N.seg(t, 7.4, 7.9));
        N.place(note, 0, 1300, 1, 0, N.seg(t, 10.4, 11.2));
      };
    },
  });

  // ==================================================================== 05 · mount
  N.register({
    id: 'mount',
    dur: 16,
    title: { zh: '阶段 2：把记忆挂回模型', en: 'Stage 2: mounting the memory' },
    cues: [
      { t: 0.5, zh: '目标定了才开始加载。没人用过的分类，一个字节都不读。', en: 'Only now does anything load. A category nobody touched is not read at all.' },
      { t: 5.0, zh: '加载的同时打一个访问时间戳，它决定这块记忆多久后被卸掉。', en: 'Loading also stamps an access time: that is what decides when it gets unloaded.' },
      { t: 10.0, zh: '场被灌进每一层：线性层挂常数大小的快权重，注意力层挂量化 K/V。', en: 'The field goes into every layer: constant-size fast weights on the linear ones, quantized K/V on attention.' },
    ],
    build: function (g) {
      const rail = station(g, 3);
      const disk = K.card(g, {
        w: 740, h: 150, color: C.violet,
        title: 'cortical_synapses.safetensors',
        sub: N.L('磁盘上的突触场 · 57,344 槽', 'the synaptic field on disk · 57,344 slots'), ts: 27, ss: 23,
      });
      const lazy = K.tile(g, { w: 220, h: 72, name: N.L('懒加载', 'lazy'), color: C.amber, color2: C.amber, mono: false, size: 26 });
      const touch = K.tile(g, { w: 460, h: 76, name: N.L('打访问时间戳', 'stamp access time'), color: C.green, color2: C.green, mono: false, size: 25 });
      const l1 = K.link(g, CX, 460, 600, { color: C.violet });

      const stack = K.lstack(g, { tags: TAGS32, w: 560, h: 14, gap: 4 });
      const gdnTag = K.tile(g, { w: 430, h: 92, name: N.L('GDN 线性层', 'GDN linear layers'), sub: N.L('常数大小的快权重', 'constant-size fast weights'), color: C.violet, color2: C.violet, mono: false, size: 26 });
      const faTag = K.tile(g, { w: 430, h: 92, name: N.L('FA 注意力层', 'FA attention layers'), sub: N.L('逐 token 量化 K/V', 'per-token quantized K/V'), color: C.cyan, color2: C.cyan, mono: false, size: 26 });
      const every = N.text(g, CX, 0, N.L('每一个深度都吸收到记忆，不是只在最后一层拼一下', 'every depth absorbs it — not stitched onto the top layer'), {
        size: 25, anchor: 'middle', fill: C.amber, weight: 700,
      });

      return function (t) {
        N.op(g, N.env(t, 0, 16, 0.4, 0.7));
        rail(t, 16);
        const dIn = E.out(N.seg(t, 0.4, 1.2));
        N.place(disk, 170, 310, dIn, 0, dIn);
        N.place(lazy, 798, 352, E.back(N.seg(t, 1.6, 2.3)), 0, N.seg(t, 1.6, 2.1));
        N.place(touch, 700, 520, E.back(N.seg(t, 5.2, 6.0)), 0, N.seg(t, 5.2, 5.7) * (1 - N.seg(t, 9.6, 10.2)));
        l1.set(N.seg(t, 9.8, 10.5));

        const sIn = E.out(N.seg(t, 10.2, 11.0));
        N.place(stack, 290, 1432, sIn, 0, sIn);
        const fill = N.seg(t, 10.8, 14.2);
        stack.light(function (i) {
          return N.seg(fill * 34, i, i + 1.4) * (0.65 + 0.35 * N.pulse(t, 10.9 + (i / 32) * 3.4, 0.45));
        });
        N.place(gdnTag, 300, 560, E.back(N.seg(t, 12.0, 12.8)), 0, N.seg(t, 12.0, 12.5));
        N.place(faTag, 780, 560, E.back(N.seg(t, 12.6, 13.4)), 0, N.seg(t, 12.6, 13.1));
        N.place(every, 0, 690, 1, 0, N.seg(t, 13.8, 14.6));
      };
    },
  });

  // ==================================================================== 06 · the single forward pass
  N.register({
    id: 'gaze',
    dur: 18,
    title: { zh: '召回 = 一次前向', en: 'Recall = one forward pass' },
    cues: [
      { t: 0.5, zh: '这里没有检索。挂好之后，只跑一次前向。', en: 'There is no search here. Once mounted, it runs a single forward pass.' },
      { t: 4.5, zh: '在最靠上的 4 个注意力层抓出问题的 query，直接在量化权重上打分。', en: 'The query is tapped in the top four attention layers and scored straight on the quantized weights.' },
      { t: 9.5, zh: '得到一条能量分布：模型自己的注意力落在了哪些槽位上。', en: 'Out comes an energy map: which slots the model’s own attention landed on.' },
      { t: 14.0, zh: '再用 slot_engram_ids 把槽位翻译成记忆编号，每条取最强 6 个槽。', en: 'slot_engram_ids turns slots back into memory ids; each memory keeps its six strongest slots.' },
    ],
    build: function (g) {
      const rail = station(g, 4);
      const stack = K.lstack(g, { tags: TAGS32, w: 300, h: 13, gap: 4 });
      const sweep = N.el('path', {
        d: 'M' + (CX + 60) + ' 1000 L' + (CX + 60) + ' 420', stroke: C.amber, 'stroke-width': 8,
        fill: 'none', 'stroke-linecap': 'round', opacity: 0,
      }, g);
      const once = N.text(g, CX + 46, 404, N.L('一次前向', 'one forward pass'), { size: 27, anchor: 'end', fill: C.amber, weight: 760 });
      const gazeTags = GAZE.map(function (idx) {
        return K.tile(g, { w: 250, h: 62, name: N.L('凝视层 L', 'gaze L') + idx, color: C.amber, color2: C.amber, mono: false, size: 23 });
      });
      const zeroDq = K.tile(g, {
        w: 560, h: 92, name: N.L('量化权重上直接打分', 'scored on the quantized weights'),
        sub: N.L('零解量化', 'zero dequantization'), color: C.green, color2: C.green, mono: false, size: 26,
      });

      const chart = K.chart(g, { n: 52, w: 760, h: 230, color: C.cyan });
      const chartCap = N.text(g, 170, 0, 'attn_mass[M_slots]', { size: 27, fill: C.cyan, mono: true, weight: 760 });
      const map = [
        ['slot 23,24,25 …', '#12', C.amber],
        ['slot 51,52 …', '#7', C.cyan],
      ].map(function (d) {
        return K.step(g, { w: 700, h: 76, name: d[0], badge: '→  ' + d[1], color: d[2], size: 24, mono: true, bsize: 26 });
      });
      const top6 = N.text(g, CX, 0, N.L('每条记忆取最强 6 个槽求和 · 约 0.15 毫秒', 'each memory sums its six strongest slots · ~0.15 ms'), {
        size: 24, anchor: 'middle', fill: C.dim, weight: 660,
      });

      const rng = N.rng(11);
      const base = [];
      for (let i = 0; i < 52; i++) base.push(0.08 + rng() * 0.16);
      const peaks = { 23: 1.0, 24: 0.84, 25: 0.58, 51: 0.7 };

      return function (t) {
        N.op(g, N.env(t, 0, 18, 0.4, 0.7));
        rail(t, 18);
        const sIn = E.out(N.seg(t, 0.4, 1.2));
        const sOut = N.seg(t, 8.8, 9.6);
        N.place(stack, 300, 1000, sIn * N.lerp(1, 0.9, sOut), 0, sIn * (1 - sOut));
        const fwd = N.seg(t, 2.0, 4.2);
        stack.light(function (i) {
          const isGaze = GAZE.indexOf(i) >= 0;
          return 0.3 + N.pulse(fwd * 34, i, 3.0) + (isGaze ? N.seg(t, 4.6, 5.2) * 0.85 : 0);
        });
        N.op(sweep, N.seg(t, 2.0, 2.4) * (1 - sOut));
        N.drawTo(sweep, N.seg(t, 2.0, 4.2), 580);
        N.op(once, N.seg(t, 3.0, 3.7) * (1 - sOut));
        gazeTags.forEach(function (c, i) {
          const pp = E.back(N.seg(t, 4.7 + i * 0.2, 5.4 + i * 0.2));
          N.place(c, 845, 1000 - GAZE[i] * stack.lh - 7, pp, 0, N.seg(t, 4.7 + i * 0.2, 5.2 + i * 0.2) * (1 - sOut));
        });
        N.place(zeroDq, CX, 1160, E.back(N.seg(t, 6.6, 7.4)), 0, N.seg(t, 6.6, 7.1) * (1 - N.seg(t, 8.8, 9.4)));

        const cIn = N.seg(t, 9.8, 10.5);
        N.place(chart, 170, 980, 1, 0, cIn);
        N.place(chartCap, 0, 700, 1, 0, cIn);
        const grow = E.out(N.seg(t, 10.0, 11.6));
        chart.set(function (i) { return base[i] + (peaks[i] || 0) * grow; }, 1.12, cIn);
        chart.tint(function (i) { return peaks[i] ? C.amber : C.cyan; });

        map.forEach(function (m, i) {
          const pp = E.out(N.seg(t, 14.0 + i * 0.4, 14.8 + i * 0.4));
          N.place(m, CX, 1130 + i * 100, pp, 0, pp);
        });
        N.place(top6, 0, 1330, 1, 0, N.seg(t, 15.4, 16.2));
      };
    },
  });

  // ==================================================================== 07 · the silent default
  N.register({
    id: 'silent',
    dur: 16,
    title: { zh: '不过线就沉默', en: 'Below the line, it stays silent' },
    cues: [
      { t: 0.5, zh: '但大多数时候，正确答案是「不召回」。', en: 'Most of the time, though, the right answer is: do not recall.' },
      { t: 4.0, zh: '每块记忆在写入时就跑过三句中性闲聊，存下一条静息基线。', en: 'Every memory ran three neutral small-talk probes at write time, leaving a resting baseline.' },
      { t: 9.0, zh: '判定用的是任务减静息，抹掉位置带来的近因偏置，再看 Z 分。', en: 'The test is task minus resting, with positional recency divided out, then a Z score.' },
      { t: 13.0, zh: '不过线，一条都不注入。', en: 'Below the line, nothing is injected at all.' },
    ],
    build: function (g) {
      const rail = station(g, 5);
      const probes = [N.L('「你好」', '"hi"'), N.L('「今天天气不错随便聊聊」', '"nice weather, just chatting"'), N.L('「请问今天星期几？」', '"what day is it today?"')].map(function (s) {
        return K.tile(g, { w: 820, h: 72, name: s, color: C.faint, color2: C.dim, mono: false, size: 25 });
      });
      const pCap = N.text(g, 170, 0, N.L('写入时跑过的三句中性输入 → resting_attn_mass', 'three neutral probes at write time → resting_attn_mass'), { size: 24, fill: C.dim, weight: 660 });

      const task = K.curve(g, { n: 64, w: 760, h: 210, color: C.cyan, sw: 5 });
      const rest = K.curve(g, { n: 64, w: 760, h: 210, color: C.faint, sw: 4, dash: '10 10' });
      const diff = K.curve(g, { n: 64, w: 760, h: 210, color: C.amber, sw: 6 });
      const thr = N.el('line', { x1: 170, y1: 0, x2: 930, y2: 0, stroke: C.red, 'stroke-width': 3, 'stroke-dasharray': '14 12', opacity: 0 }, g);
      const thrCap = N.text(g, 940, 0, N.L('阈值', 'threshold'), { size: 23, fill: C.red, weight: 700 });
      const lgTask = N.text(g, 170, 0, N.L('任务注意力', 'task attention'), { size: 23, fill: C.cyan, weight: 700 });
      const lgRest = N.text(g, 430, 0, N.L('静息基线', 'resting baseline'), { size: 23, fill: C.faint, weight: 700 });
      const lgDiff = N.text(g, 700, 0, N.L('差分', 'the difference'), { size: 23, fill: C.amber, weight: 700 });

      const quiet = K.tile(g, { w: 760, h: 104, name: 'resting_neural_equilibrium', sub: N.L('0 条记忆注入 · 这是常态', '0 memories injected — the normal case'), color: C.faint, color2: C.dim, size: 27 });
      const fire = K.tile(g, { w: 760, h: 104, name: N.L('峰值过线 且 Z ≥ 2.2 → 召回', 'peak over the line and Z ≥ 2.2 → recall'), color: C.green, color2: C.green, mono: false, size: 27 });

      const rng = N.rng(5);
      const noise = [];
      for (let i = 0; i < 64; i++) noise.push(rng());

      return function (t) {
        N.op(g, N.env(t, 0, 16, 0.4, 0.7));
        rail(t, 16);
        probes.forEach(function (p, i) {
          const pp = E.out(N.seg(t, 4.0 + i * 0.3, 4.7 + i * 0.3));
          N.place(p, 580, 350 + i * 88, pp, 0, pp * N.lerp(1, 0.55, N.seg(t, 9.0, 9.8)));
        });
        N.op(pCap, N.seg(t, 4.4, 5.1));
        pCap.setAttribute('y', 300);

        const cIn = N.seg(t, 9.0, 9.8);
        const taskF = function (i) { return 0.34 + 0.2 * Math.sin(i * 0.5) + 0.12 * noise[i] + (i > 28 && i < 36 ? 0.5 : 0); };
        const restF = function (i) { return 0.30 + 0.2 * Math.sin(i * 0.5) + 0.1 * noise[i]; };
        task.set(taskF, 1.1, cIn);
        rest.set(restF, 1.1, cIn);
        N.place(task, 170, 900, 1, 0, cIn * (1 - N.seg(t, 11.0, 11.6)));
        N.place(rest, 170, 900, 1, 0, cIn * (1 - N.seg(t, 11.0, 11.6)));
        N.place(lgTask, 0, 660, 1, 0, cIn * (1 - N.seg(t, 11.0, 11.6)));
        N.place(lgRest, 0, 660, 1, 0, cIn * (1 - N.seg(t, 11.0, 11.6)));

        const dIn = N.seg(t, 11.2, 12.0);
        diff.set(function (i) { return Math.max(0, taskF(i) - restF(i)) * 1.9; }, 1.1, dIn);
        N.place(diff, 170, 900, 1, 0, dIn);
        N.place(lgDiff, 0, 660, 1, 0, dIn);
        N.op(thr, dIn);
        thr.setAttribute('y1', 790);
        thr.setAttribute('y2', 790);
        N.place(thrCap, 0, 798, 1, 0, dIn);

        const qIn = N.seg(t, 13.0, 13.7);
        N.place(quiet, CX, 1080, E.back(N.seg(t, 13.0, 13.8)), 0, qIn);
        N.place(fire, CX, 1220, E.back(N.seg(t, 14.2, 15.0)), 0, N.seg(t, 14.2, 14.8));
      };
    },
  });

  // ==================================================================== 08 · foveation
  N.register({
    id: 'fovea',
    dur: 14,
    title: { zh: '命中：零重编码切片', en: 'A hit: slicing with no re-encode' },
    cues: [
      { t: 0.5, zh: '命中之后不重新编码，也不再跑一次前向。', en: 'After a hit nothing is re-encoded, and no second forward pass runs.' },
      { t: 4.5, zh: '按槽位做一个掩码：系统头、命中记忆的槽、紧邻的时间戳、footer。', en: 'A mask over the slots: the header, the hit memory’s slots, the adjacent timestamp, the footer.' },
      { t: 9.5, zh: '切出来反量化成 bf16 进工作池，约 6 毫秒，时序位置保持原样。', en: 'The slice dequantizes to bf16 into the working pool in ~6 ms, keeping its original position.' },
    ],
    build: function (g) {
      const rail = station(g, 6);
      const cap = N.text(g, 170, 380, N.L('磁盘上的突触场 · 57,344 槽', 'the field on disk · 57,344 slots'), { size: 25, fill: C.dim, weight: 660 });
      const slots = K.slots(g, { cols: 30, rows: 8, cw: 22, ch: 22, gap: 5 });
      const maskCap = N.text(g, 170, 0, N.L('mask = 系统头 | 命中槽 | 时间戳 | footer', 'mask = header | hit slots | timestamp | footer'), {
        size: 25, fill: C.amber, mono: false, weight: 720,
      });
      const l1 = K.link(g, CX, 0, 0, { color: C.amber });
      const pool = K.card(g, {
        w: 740, h: 170, color: C.green,
        title: N.L('工作池 · bf16 全精度', 'working pool · full-precision bf16'),
        sub: N.L('mx.take → 反量化 → 挂回各层', 'mx.take → dequantize → mount back'), ts: 29, ss: 23, subMono: false,
      });
      const ms = K.tile(g, { w: 260, h: 84, name: '≈ 6 ms', color: C.amber, color2: C.amber, size: 30 });
      const rope = N.text(g, CX, 0, N.L('位置偏移保持原场长度 · 记忆在时间轴上不移位', 'the position offset is kept, so the memory does not shift in time'), {
        size: 24, anchor: 'middle', fill: C.dim, weight: 660,
      });

      const mask = {};
      for (let i = 0; i < 30; i++) mask[i] = 1;             // header row
      for (let i = 93; i <= 112; i++) mask[i] = 1;          // the hit memory
      mask[92] = 2;                                          // its timestamp marker
      for (let i = 210; i < 240; i++) mask[i] = 1;          // footer row

      return function (t) {
        N.op(g, N.env(t, 0, 14, 0.4, 0.7));
        rail(t, 14);
        const sIn = E.out(N.seg(t, 0.4, 1.2));
        N.op(cap, sIn);
        N.place(slots, 170, 420, sIn, 0, sIn);
        const dim = N.seg(t, 4.6, 5.6);
        const pop = N.seg(t, 5.0, 6.0);
        slots.paint(function (i) {
          const m = mask[i];
          if (m) return [m === 2 ? C.amber : N.OWNER[i % 3], 0.55 + 0.45 * pop];
          return [C.faint, 0.5 * (1 - 0.85 * dim)];
        });
        N.op(maskCap, N.seg(t, 5.6, 6.3));
        maskCap.setAttribute('y', 700);

        l1.set(N.seg(t, 9.4, 10.0));
        l1.setAttribute('d', 'M' + CX + ' 740 L' + (CX + 0.01) + ' 840');
        l1.len = 100;

        const pIn = E.out(N.seg(t, 9.6, 10.4));
        N.place(pool, 170, 870, pIn, 0, pIn);
        N.place(ms, 856, 786, E.back(N.seg(t, 10.6, 11.4)), 0, N.seg(t, 10.6, 11.1));
        N.place(rope, 0, 1150, 1, 0, N.seg(t, 11.6, 12.4));
      };
    },
  });

  // ==================================================================== 09 · generation
  N.register({
    id: 'merge',
    dur: 14,
    title: { zh: '生成：记忆不占上下文', en: 'Generation: memory costs no context' },
    cues: [
      { t: 0.5, zh: '生成时，每一层的注意力分成两份：挂上去的记忆槽，和本轮的会话 KV。', en: 'While generating, each layer attends to two things: the mounted slots, and this turn’s KV.' },
      { t: 5.5, zh: '两份各算各的，再精确合并 —— 数学上和拼在一起完全等价。', en: 'Each side is computed on its own, then merged exactly — identical to concatenating them.' },
      { t: 10.0, zh: '但记忆槽从来没有被拼进会话缓存。记忆再多，上下文窗口都不动。', en: 'But the slots are never concatenated into the session cache. However much memory, the window does not move.' },
    ],
    build: function (g) {
      const rail = station(g, 7);
      const a = K.card(g, { w: 420, h: 220, color: C.cyan, title: N.L('持久记忆槽', 'persistent slots'), sub: '57,344', ts: 27, ss: 30 });
      const aSlots = K.slots(g, { cols: 12, rows: 4, cw: 20, ch: 20, gap: 5 });
      const b = K.card(g, { w: 420, h: 220, color: C.violet, title: N.L('会话 KV', 'session KV'), sub: N.L('本轮 token', 'this turn only'), ts: 27, ss: 24, subMono: false });
      const bSlots = K.slots(g, { cols: 12, rows: 2, cw: 20, ch: 20, gap: 5 });
      const la = K.link(g, 0, 0, 0, { color: C.cyan });
      const lb = K.link(g, 0, 0, 0, { color: C.violet });
      const merge = K.formula(g, 'logaddexp(lse1, lse2)', { size: 32, color: C.green, ink: C.green });
      const mNote = N.text(g, CX, 0, N.L('在线 softmax · 精确合并', 'online softmax · exact merge'), { size: 25, anchor: 'middle', fill: C.dim, weight: 680 });

      const nope = K.step(g, { w: 740, h: 96, name: N.L('把记忆槽拼进会话缓存', 'concatenate the slots into the session cache'), color: C.red, ink: C.red, center: true, size: 26 });
      const nopeX = K.cross(g, 34);
      const ctx = K.gauge(g, { w: 620, h: 40, color: C.green, label: N.L('上下文窗口占用', 'context window used') });

      return function (t) {
        N.op(g, N.env(t, 0, 14, 0.4, 0.7));
        rail(t, 14);
        const aIn = E.out(N.seg(t, 0.5, 1.3));
        N.place(a, 170, 420, aIn, 0, aIn);
        N.place(aSlots, 196, 530, aIn, 0, aIn);
        aSlots.paint(function (i) { return [N.OWNER[i % 5], 0.35 + 0.5 * Math.abs(Math.sin(t * 1.3 + i * 0.3)) * aIn]; });
        const bIn = E.out(N.seg(t, 1.1, 1.9));
        N.place(b, 640, 420, bIn, 0, bIn);
        N.place(bSlots, 666, 530, bIn, 0, bIn);
        bSlots.paint(function (i) { return [C.violet, 0.3 + 0.4 * Math.abs(Math.sin(t * 1.1 + i * 0.4)) * bIn]; });

        la.setAttribute('d', 'M380 650 L' + (CX - 10) + ' 770');
        la.len = 250;
        lb.setAttribute('d', 'M850 650 L' + (CX + 10) + ' 770');
        lb.len = 250;
        la.set(N.seg(t, 5.6, 6.3));
        lb.set(N.seg(t, 5.8, 6.5));
        const mIn = E.back(N.seg(t, 6.4, 7.2));
        N.place(merge, CX, 830, mIn, 0, N.seg(t, 6.4, 6.9));
        N.place(mNote, 0, 900, 1, 0, N.seg(t, 7.4, 8.1));

        const nIn = E.out(N.seg(t, 10.2, 11.0));
        N.place(nope, CX, 1040, nIn, 0, nIn);
        N.place(nopeX, CX + 288, 1040, 1, 0, nIn);
        nopeX.set(N.seg(t, 10.8, 11.6));

        const cIn = N.seg(t, 11.8, 12.5);
        N.place(ctx, 230, 1230, 1, 0, cIn);
        ctx.set(0.07, '7%');
      };
    },
  });

  // ==================================================================== 10 · giving the VRAM back
  N.register({
    id: 'unload',
    dur: 16,
    title: { zh: '用完之后：显存还回去', en: 'Afterwards: the VRAM goes back' },
    cues: [
      { t: 0.5, zh: '一次请求结束，显存要还回去。', en: 'When the request is done, the VRAM has to go back.' },
      { t: 3.5, zh: '会话这边：无界增长的 KV 逐层换成 8-bit，长对话省一半以上。', en: 'Session side: each unbounded KV becomes 8-bit, saving more than half on long chats.' },
      { t: 8.0, zh: '分类这边：守护每 30 秒看一眼，空闲满 600 秒就整块卸掉。', en: 'Category side: a worker looks every 30 s and drops anything idle for 600 s, whole.' },
      { t: 12.5, zh: '只有路由记忆永不卸。磁盘一个字节都不动。', en: 'Only the router memory is never dropped. The disk is not touched by a single byte.' },
    ],
    build: function (g) {
      const rail = station(g, 8);
      const kvCap = N.text(g, 170, 300, N.L('会话 KV · 无界增长', 'session KV · grows without bound'), { size: 25, fill: C.dim, weight: 660 });
      const kv = K.gauge(g, { w: 620, h: 40, color: C.red });
      const kvChip = K.tile(g, { w: 420, h: 80, name: 'QuantizedKVCache · 8-bit', color: C.green, color2: C.green, size: 23 });
      const drop = K.formula(g, '−50% … −75%', { size: 34, color: C.green, ink: C.green });

      const lobes = [
        [N.L('个人档案', 'personal profile'), C.cyan, 128],
        [N.L('项目 · neuroqwen', 'project · neuroqwen'), C.green, 612],
        [N.L('家庭账目', 'household ledger'), C.pink, 744],
        [N.L('核心路由记忆', 'Core Router Memory'), C.amber, -1],
      ].map(function (d) {
        return K.step(g, {
          w: 780, h: 92, name: d[0], sub: d[2] < 0 ? 'lobe_type = router' : 'idle ' + d[2] + 's / 600s',
          color: d[1], size: 27, ssize: 21, subMono: true,
          badge: d[2] < 0 ? N.L('永久驻留', 'always resident') : N.L('已卸载', 'unloaded'), bsize: 22,
        });
      });
      const worker = N.text(g, 170, 0, N.L('守护每 30 秒看一眼 · 有推理在跑就不动手', 'a worker looks every 30 s · never while something is inferring'), { size: 24, fill: C.dim, weight: 660 });
      const diskSafe = K.tile(g, { w: 700, h: 88, name: N.L('磁盘状态一个字节都不动', 'not one byte of disk state changes'), color: C.green, color2: C.green, mono: false, size: 27 });

      return function (t) {
        N.op(g, N.env(t, 0, 16, 0.4, 0.7));
        rail(t, 16);
        const kIn = N.seg(t, 0.5, 1.2);
        N.op(kvCap, kIn * (1 - N.seg(t, 7.4, 8.0)));
        N.place(kv, 230, 380, 1, 0, kIn * (1 - N.seg(t, 7.4, 8.0)));
        const q = E.out(N.seg(t, 4.4, 5.6));
        kv.set(N.lerp(1, 0.3, q), '');
        kv.fillRect.setAttribute('fill', q > 0.5 ? C.green : C.red);
        N.place(kvChip, CX, 480, E.back(N.seg(t, 3.8, 4.6)), 0, N.seg(t, 3.8, 4.3) * (1 - N.seg(t, 7.4, 8.0)));
        N.place(drop, CX, 580, E.back(N.seg(t, 5.4, 6.2)), 0, N.seg(t, 5.4, 5.9) * (1 - N.seg(t, 7.4, 8.0)));

        N.place(worker, 0, 420, 1, 0, N.seg(t, 8.2, 8.9));
        lobes.forEach(function (L, i) {
          const pp = E.out(N.seg(t, 8.4 + i * 0.3, 9.2 + i * 0.3));
          N.place(L, CX, 550 + i * 116, pp, 0, pp);
          const isRouter = i === 3;
          const gone = isRouter ? 0 : N.seg(t, 10.4 + i * 0.4, 11.2 + i * 0.4);
          N.op(L.name, 1 - 0.65 * gone);
          if (L.sub) N.op(L.sub, 1 - 0.7 * gone);
          if (L.badge) N.op(L.badge, isRouter ? N.seg(t, 12.6, 13.3) : gone);
          L.body.setAttribute('stroke-opacity', (1 - 0.6 * gone).toFixed(2));
        });
        N.place(diskSafe, CX, 1160, E.back(N.seg(t, 14.0, 14.8)), 0, N.seg(t, 14.0, 14.5));
      };
    },
  });

  // ==================================================================== 11 · write back · open source
  N.register({
    id: 'open',
    dur: 12,
    title: { zh: '写回，然后开源', en: 'Writing back, and open source' },
    cues: [
      { t: 0.5, zh: '写入走同一条路：原文进 SQLite，再增量追加进索引。删除是物理切除。', en: 'Writes take the same road: the text into SQLite, then appended into the index. Deletes excise.' },
      { t: 6.0, zh: '全部在这台电脑里跑，MIT 开源。', en: 'All of it runs on this machine. MIT licensed.' },
    ],
    build: function (g) {
      const rail = station(g, 9);
      const flow = [
        [N.L('原文', 'the raw text'), 'episodes.sqlite', C.cyan],
        [N.L('增量追加进索引', 'appended into the index'), '_append_engram_to_*', C.violet],
        [N.L('删除 = 把槽位剜掉', 'delete = the slots are excised'), N.L('不是打标记', 'not a tombstone'), C.red],
      ].map(function (d) {
        return K.step(g, { w: 760, h: 104, name: d[0], sub: d[1], color: d[2], size: 28, ssize: 21, subMono: true });
      });
      const links = [K.link(g, CX, 0, 0, { color: C.faint }), K.link(g, CX, 0, 0, { color: C.faint })];

      const end = K.headline(g, N.L('全部在本机\n开源 · MIT', 'All on your own machine\nopen source · MIT'), { size: 56 });
      const repo = K.tile(g, { w: 820, h: 92, name: 'github.com/nexusonelw/neuroqwen-memory', color: C.green, color2: C.green, size: 25 });

      return function (t) {
        N.op(g, N.env(t, 0, 12, 0.4, 0.7));
        rail(t, 12);
        flow.forEach(function (s, i) {
          const pp = E.out(N.seg(t, 0.5 + i * 0.5, 1.3 + i * 0.5));
          const out = N.seg(t, 5.8 + i * 0.1, 6.6 + i * 0.1);
          N.place(s, CX, 330 + i * 150, pp, 0, pp * (1 - out));
          if (i < 2) {
            links[i].setAttribute('d', 'M' + CX + ' ' + (382 + i * 150) + ' L' + (CX + 0.01) + ' ' + (428 + i * 150));
            links[i].len = 46;
            links[i].set(N.seg(t, 1.3 + i * 0.5, 1.8 + i * 0.5) * (1 - out));
          }
        });
        const eIn = E.out(N.seg(t, 6.2, 7.2));
        N.place(end, CX, 640 + (1 - eIn) * 40, 1, 0, eIn);
        N.place(repo, CX, 900, E.back(N.seg(t, 7.6, 8.4)), 0, N.seg(t, 7.6, 8.1));
      };
    },
  });
})();
