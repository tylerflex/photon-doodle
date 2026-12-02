/* bench-worker.js : times the FDFD engines (js / wasm / wasm32 / webgpu) on a game level at
 * several grid refinements r. webgpu: one batched solve of the forward and the adjoint
 * source (wall time, readback included; factor ms is the GPU time when timestamps exist). Messages in:  {type:'run', li, rs, engines, reps}, {type:'cancel'}.
 * Messages out: {type:'ready', backends, wasm, note}, {type:'point', ...}, {type:'done'|'cancelled'}.
 */
let wasmNote = '';
try { importScripts('engine/fdfd.js'); } catch (e) { postMessage({ type: 'fatal', error: 'engine/fdfd.js: ' + e }); throw e; }
try { importScripts('engine/fdfd_wasm.js'); } catch (e) { wasmNote = 'engine/fdfd_wasm.js not available (' + (e.message || e) + ')'; }
try { importScripts('engine/fdfd_webgpu.js'); } catch (e) { /* no WebGPU backend */ }
importScripts('engine/levelset.js', 'levels.js');

const CL = self.COMPONENT_LEVELS, LS = self.LS || (typeof globalThis !== 'undefined' && globalThis.LS);
let cancelled = false, running = false;

// fallback when COMPONENT_LEVELS.scale is missing: scale cell-index fields by r
function scaleLevel(L, r) {
  if (typeof CL.scale === 'function') return CL.scale(L, r);
  const S = (v) => Math.round(v * r), o = JSON.parse(JSON.stringify(L));
  o.nx = S(L.nx); o.ny = S(L.ny);
  o.design = L.design.map(S);
  o.ports = L.ports.map((p) => {
    const q = Object.assign({}, p);
    for (const k of ['idx', 'lo', 'hi', 'ref']) if (p[k] != null) q[k] = S(p[k]);
    return q;
  });
  o.D = CL.D / r; o.r = r;
  return o;
}

// eps of the level's starting design at cell size d (as worker.js setup does)
function buildEps(L, d) {
  const { NC, NS } = CL, EC = NC * NC, ES = NS * NS, HW = 0.75 * d;
  const nx = L.nx, ny = L.ny, N = nx * ny, [i0, i1, j0, j1] = L.design;
  const mask = new Uint8Array(N), phiFixed = new Float64Array(N), phi = new Float64Array(N);
  for (let i = i0; i < i1; i++) for (let j = j0; j < j1; j++) mask[j + i * ny] = 1;
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
    const k = j + i * ny;
    phiFixed[k] = LS.sdShapes((i + 0.5) * d, (j + 0.5) * d, L.fixed);
    phi[k] = phiFixed[k];
  }
  const m = 0.25;
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
    const k = j + i * ny;
    if (!mask[k]) continue;
    const x = (i + 0.5) * d, y = (j + 0.5) * d;
    if (L.init === 'empty') {
      const inner = LS.sdBox(x, y, i0 * d + m, j0 * d + m, i1 * d - m, j1 * d - m);
      phi[k] = Math.min(phiFixed[k], -inner);
    } else phi[k] = LS.sdShapes(x, y, L.init);
  }
  LS.reinit(phi, nx, ny, d, mask);
  const eps = new Float64Array(N), deps = new Float64Array(N);
  LS.raster(phi, ES, EC, HW, eps, deps);
  return eps;
}

const median = (a) => { const s = a.slice().sort((x, y) => x - y), n = s.length; return n % 2 ? s[(n - 1) / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2]); };
const tick = () => new Promise((r) => setTimeout(r, 0));

function measure(engine, L0, r, reps) {
  if (typeof FDFD.setBackend === 'function') FDFD.setBackend(engine); else if (engine !== 'js') throw new Error('no backend ' + engine);
  const L = scaleLevel(L0, r), d = L.D || CL.D / r;
  const eps = buildEps(L, d), [i0, i1] = L.design;
  const prob = new FDFD.Problem({
    x: { n: L.nx, d }, y: { n: L.ny, d }, lambda: L.lambdas[0],
    pml: { x0: CL.PML, x1: CL.PML, y0: CL.PML, y1: CL.PML }, nref: CL.NS,
  });
  const pm = prob.portMode(L.ports[0], eps), src = prob.sourceVec(pm);
  const solver = prob.twistedSolver(i0, i1);
  const f = [], s = [], a = [];
  for (let n = -1; n < reps; n++) {           // n = -1: warm-up
    let t0 = performance.now();
    solver.setEps(eps);
    const t1 = performance.now();
    solver.solve(src);
    const t2 = performance.now();
    solver.solve(src);                        // adjoint solve: same cost, the factor is symmetric
    const t3 = performance.now();
    if (n >= 0) { f.push(t1 - t0); s.push(t2 - t1); a.push(t3 - t2); }
  }
  const fm = median(f), sm = median(s), am = median(a);
  return { engine, r, d, nx: L.nx, ny: L.ny, unknowns: L.nx * L.ny, factorMs: fm, fwdMs: sm, adjMs: am, stepMs: fm + sm + am };
}

// webgpu: the GPU solver with the forward and an adjoint right-hand side, one job per solve
async function measureGpu(L0, r, reps) {
  const L = scaleLevel(L0, r), d = L.D || CL.D / r;
  const eps = buildEps(L, d), [i0, i1] = L.design;
  const prob = new FDFD.Problem({
    x: { n: L.nx, d }, y: { n: L.ny, d }, lambda: L.lambdas[0],
    pml: { x0: CL.PML, x1: CL.PML, y0: CL.PML, y1: CL.PML }, nref: CL.NS,
  });
  const pm = prob.portMode(L.ports[0], eps), src = prob.sourceVec(pm);
  const adj = prob.addOverlapVec(prob.portMode(L.ports[1], eps), [1, 0], new Float64Array(src.length));
  FDFD.gpuProfile = true;
  const gs = new FDFD.GpuSolver([prob], i0, i1, [[src, adj]], 1);
  try {
    await gs.init(eps);
    const w = [], g = [];
    for (let n = -3; n < reps; n++) {         // n < 0: warm-up (pipelines, clocks)
      const t0 = performance.now();
      await gs.solve([{ l: 0, eps }]);
      if (n >= 0) { w.push(performance.now() - t0); g.push(gs.gpuMs); }
    }
    const wm = median(w), gm = g.every(x => x > 0) ? median(g) : NaN;
    return { engine: 'webgpu', r, d, nx: L.nx, ny: L.ny, unknowns: L.nx * L.ny, factorMs: gm, fwdMs: isNaN(gm) ? wm : wm - gm, adjMs: 0, stepMs: wm };
  } finally { gs.free(); FDFD.gpuProfile = false; }
}

async function run(msg) {
  running = true; cancelled = false;
  const L0 = CL.LEVELS[msg.li || 0], rs = msg.rs || [1], engines = msg.engines || ['js'], reps = Math.max(1, msg.reps | 0 || 5);
  const total = engines.length * rs.length;
  let k = 0;
  for (const engine of engines) {
    for (const r of rs) {
      if (cancelled) { postMessage({ type: 'cancelled' }); running = false; return; }
      postMessage({ type: 'start', engine, r, k, total });
      await tick();
      try {
        const res = engine === 'webgpu' ? await measureGpu(L0, r, reps) : measure(engine, L0, r, reps);
        res.type = 'point'; res.k = ++k; res.total = total; res.level = L0.id;
        postMessage(res);
      } catch (e) {
        postMessage({ type: 'point', engine, r, k: ++k, total, error: String((e && e.message) || e) });
      }
      await tick();
    }
  }
  running = false;
  postMessage({ type: 'done' });
}

self.onmessage = (ev) => {
  const m = ev.data;
  if (m.type === 'cancel') cancelled = true;
  else if (m.type === 'run' && !running) run(m).catch((e) => { running = false; postMessage({ type: 'fatal', error: String(e && e.stack || e) }); });
};

(async () => {
  let note = wasmNote;
  if (typeof FDFD.initWasm === 'function') {
    try { await FDFD.initWasm(); } catch (e) { note = 'initWasm failed: ' + (e.message || e); }
  } else if (!note) note = 'FDFD.initWasm missing';
  if (typeof FDFD.initWebGPU === 'function') await FDFD.initWebGPU();
  const backends = typeof FDFD.backends === 'function' ? FDFD.backends() : ['js'];
  postMessage({
    type: 'ready', backends, note: backends.length > 1 ? '' : (note || 'wasm backends not loaded'),
    levels: CL.LEVELS.map((l) => ({ id: l.id, title: l.title, nx: l.nx, ny: l.ny })), D: CL.D,
    hasScale: typeof CL.scale === 'function',
  });
})();
