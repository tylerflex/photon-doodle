/* worker.js : physics thread for the component designer.
 *
 * Owns the level set phi (the design), the FDFD problems (one per
 * wavelength) and their twisted factorizations. Every iteration rasterizes
 * phi, refactors only the design columns, solves forward, and when needed
 * solves one adjoint per wavelength for dF/deps. Optimization moves the
 * boundary with the adjoint shape gradient (normal velocity = Delta eps *
 * dF/deps on the boundary, smoothed), then reinitializes phi to a signed
 * distance. Edits from the page are applied between iterations.
 *
 * Levels with fabrication rules (L.rules) are also solved at etch corners:
 * the design box etched rules.etch narrower and wider (phi -/+ etch), one
 * factorization per corner and wavelength. The score is the worst corner,
 * and the worst-case optimizer mode takes the smooth minimum over corners.
 * An assessment (all corners, the 150 nm width and gap check, the layout
 * class) goes to the page whenever the design settles, and every few steps
 * while optimizing.
 *
 * On the 'webgpu' backend one GpuSolver per level solves every wavelength
 * and etch corner of an iteration in one batch, with the adjoint sources as
 * fixed right-hand sides (one per target port; the adjoint field is their
 * combination). An iteration then awaits the GPU, and messages that arrive
 * meanwhile wait in a queue.
 *
 * Levels with a sym group (see LS.SYM) keep the design symmetric: every
 * stroke and zone is applied at all of its images, the shape velocity (and
 * the sensitivity shown to the player) is averaged over the images of each
 * cell, and phi is re-averaged after each change to stop round-off drift.
 */
importScripts('engine/fdfd.js?v=6f8f303061', 'engine/fdfd_wasm.js?v=2', 'engine/fdfd_webgpu.js?v=1', 'engine/levelset.js?v=1a18f655e6', 'levels.js?v=2');

const { NC, NS, LEVELS } = self.COMPONENT_LEVELS;
const EC = NC * NC, ES = NS * NS, DE = EC - ES;
// Grid resolution r: the level runs on cells D = 0.05 / r um (levels.js
// scale()). D, HW and PML follow the current level; every length the
// optimizer uses (step sizes, smoothing, the boundary half-width) is in
// units of D, so a finer grid takes the same physical steps.
let D = self.COMPONENT_LEVELS.D, PML = self.COMPONENT_LEVELS.PML;
let HW = 0.75 * D;                 // smoothstep half-width for the boundary
const TAU = 0.5;                   // soft-min temperature of the objective (dB)
const ASSESS_EVERY = 6;            // nominal-mode optimization: assess every n steps
const EDGE = 0.2;                  // um: on fab-rule levels the fixed guides' profile at the box
                                   // edge carries into the box and blends into the design over this band

let S = null;
let pending = false, assessTimer = 0;

// the level's starting design: its init shapes, or only short stubs of the
// fixed guides inside the box when init is 'empty'
function startPhi(L, mask, phiFixed, phi, nx, ny) {
  const [i0, i1, j0, j1] = L.design, m = 0.25;
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
    const k = j + i * ny;
    if (!mask[k]) continue;
    const x = (i + 0.5) * D, y = (j + 0.5) * D;
    if (L.init === 'empty') {
      const inner = LS.sdBox(x, y, i0 * D + m, j0 * D + m, i1 * D - m, j1 * D - m);
      phi[k] = Math.min(phiFixed[k], -inner);
    } else phi[k] = LS.sdShapes(x, y, L.init);
  }
  LS.reinit(phi, nx, ny, D, mask);
}

function setup(levelIndex, res, carry) {
  const r = typeof res === 'number' ? res : pickR(LEVELS[levelIndex]);
  if (typeof res !== 'number') res = 'auto';
  const L = self.COMPONENT_LEVELS.scale(LEVELS[levelIndex], r);
  D = L.D; HW = 0.75 * D; PML = L.pml;
  if (S) freeSolvers(S);
  const nx = L.nx, ny = L.ny, N = nx * ny;
  const [i0, i1, j0, j1] = L.design;
  const mask = new Uint8Array(N);
  for (let i = i0; i < i1; i++) for (let j = j0; j < j1; j++) mask[j + i * ny] = 1;
  const phiFixed = new Float64Array(N), phi = new Float64Array(N);
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
    const k = j + i * ny;
    phiFixed[k] = LS.sdShapes((i + 0.5) * D, (j + 0.5) * D, L.fixed);
    phi[k] = phiFixed[k];
  }
  startPhi(L, mask, phiFixed, phi, nx, ny);
  const orbits = L.sym ? LS.symOrbits(L.design, ny, L.sym) : null;
  if (orbits) LS.symAverage(phi, orbits);
  const R = L.rules || null;
  // the profile of the fixed geometry just outside the nearest box edge,
  // extruded inward, and a weight that is 1 at the edge and 0 at EDGE
  const edgeW = new Float64Array(N), edgePhi = new Float64Array(N);
  if (R) for (let i = i0; i < i1; i++) for (let j = j0; j < j1; j++) {
    const x = (i + 0.5) * D, y = (j + 0.5) * D;
    const ds = [x - i0 * D, i1 * D - x, y - j0 * D, j1 * D - y];
    const e = ds.indexOf(Math.min(...ds)), t = Math.min(1, ds[e] / EDGE), k = j + i * ny;
    edgeW[k] = 1 - t * t * (3 - 2 * t);
    const o = [j + (i0 - 1) * ny, j + i1 * ny, (j0 - 1) + i * ny, j1 + i * ny][e];
    edgePhi[k] = phiFixed[o];
  }
  // where two box edges are equally near, rounding picks one of them, and a
  // cell and its mirror image can pick differently: average over the images
  if (R && orbits) { LS.symAverage(edgeW, orbits); LS.symAverage(edgePhi, orbits); }
  const deltas = R ? [-R.etch, 0, R.etch] : [0];
  const nom = deltas.indexOf(0);
  const epsC = deltas.map(() => new Float64Array(N)), depsC = deltas.map(() => new Float64Array(N));
  const eps = epsC[nom], deps = depsC[nom];
  LS.raster(phi, ES, EC, HW, eps, deps);

  const probs = [], solvers = [], ports = [], src = [], P0 = [];
  for (const lam of L.lambdas) {
    const prob = new FDFD.Problem({
      x: { n: nx, d: D }, y: { n: ny, d: D }, lambda: lam,
      pml: { x0: PML, x1: PML, y0: PML, y1: PML }, nref: NS,
    });
    probs.push(prob);
    // one factorization per etch corner, so every corner's adjoint can reuse it
    if (FDFD.backend !== 'webgpu') solvers.push(deltas.map(() => prob.twistedSolver(i0, i1)));
    // port modes from the fixed geometry (port lines lie outside the design)
    const pms = L.ports.map(p => prob.portMode(p, eps));
    ports.push(pms);
    const pin = pms[0];
    src.push(prob.sourceVec(pin));
    P0.push(prob.modalPower(pin, pin.G));
    if (L.ports[0].ref != null) {
      pin.refPm = prob.portMode(Object.assign({}, L.ports[0], { idx: L.ports[0].ref }), eps);
    }
  }
  S = {
    li: levelIndex, L, nx, ny, N, mask, phiFixed, phi, eps, deps, epsC, depsC,
    probs, solvers, ports, src, P0, rules: R, deltas, nom, robust: false,
    optimizing: false, alpha: 0.4 * D, alphaMax: 0.6 * D, speed: 0.6, smooth: L.smooth ?? 0.3, sigma: 1.2, bestF: null, stall: 0,
    iter: 0, lastF: null, dirty: true, wantSens: false, viewLam: L.lambdas.length - 1,
    seq: 0, hist: [],
    lockLS: new Float64Array(N).fill(-1), keepLS: new Float64Array(N).fill(-1), anyKeep: false, 
    drawing: false, assessDue: !!R, sinceAssess: 0, assessId: 0, lastRes: null,
    edgeW, edgePhi, orbits,
    r, res: res ?? 'auto', auto: typeof res !== 'number', times: [], overSince: 0, D,
  };
  // a grid change carries the design (resampled) and the run state over
  if (carry) {
    resamplePhi(carry.phi, carry.r);
    for (const k of ['optimizing', 'robust', 'wantSens', 'viewLam', 'speed', 'smooth', 'sigma', 'iter']) S[k] = carry[k];
    S.alphaMax = S.speed * D; S.alpha = Math.min(0.4 * D, S.alphaMax);
  }
  applyEdge();
  LS.raster(phi, ES, EC, HW, eps, deps);
  if (FDFD.backend === 'webgpu') makeGpu();
  // incident field peak, for a fixed display gain
  const amp = ports.map(pms => {
    const pm = pms[0];
    let m = 0; for (const v of pm.phi) m = Math.max(m, Math.abs(v));
    return Math.sqrt(FDFD.cabs2(pm.G)) * m;
  });
  self.postMessage({
    type: 'level', li: levelIndex, nx, ny, d: D, pml: PML, design: L.design,
    lambdas: L.lambdas, amp, deltas,
    neff: ports.map(pms => pms.map(pm => pm.neff)),
    r, res: S.res, backend: FDFD.backend, backends: FDFD.backends(), budgetMs,
    gpuError: FDFD.backend === 'webgpu' ? null : FDFD.gpuError || null,
  });
  schedule();
}

// eps (and d eps / d phi) of etch corner c: phi shifted by deltas[c] inside the box
function rasterCorner(c, withDeps) {
  const { phi, mask, N } = S, dl = S.deltas[c], eps = S.epsC[c], deps = S.depsC[c];
  for (let k = 0; k < N; k++) {
    const p = mask[k] ? phi[k] + dl : phi[k];
    eps[k] = ES + DE * LS.H(p, HW);
    if (withDeps) deps[k] = DE * LS.dH(p, HW);
  }
}

// port powers and scores of corner c from its fields U (one per wavelength)
function scoreCorner(c, U) {
  const { L, probs, ports, P0 } = S;
  const T = [], R = [], A = [];
  for (let l = 0; l < L.lambdas.length; l++) {
    const u = U[l], pms = ports[l];
    const Tl = [], Al = [];
    for (let p = 0; p < pms.length; p++) {
      if (p === 0) { Tl.push(1); Al.push([0, 0]); continue; }
      const a = probs[l].overlap(pms[p], u);
      Al.push(a);
      Tl.push(probs[l].modalPower(pms[p], a) / P0[l]);
    }
    const pin = pms[0];
    let Rl = 0;
    if (pin.refPm) {
      const ab = probs[l].overlap(pin.refPm, u);
      const inc = FDFD.cmul(pin.G, FDFD.cexp(pin.theta * Math.abs(pin.idx - pin.refPm.idx)));
      Rl = FDFD.cabs2([ab[0] - inc[0], ab[1] - inc[1]]) / FDFD.cabs2(pin.G);
    }
    T.push(Tl); R.push(Rl); A.push(Al);
  }
  // per-target scores 10 log10(T / share); the level score is the worst
  const sc = L.targets.map(t => 10 * Math.log10(Math.max(1e-6, T[t.lam][t.port] / t.share)));
  return { c, T, R, A, U, sc, score: Math.min(...sc), tf: 0, ts: 0 };
}

// forward solves of corners cs at every wavelength, with port powers and
// scores. CPU: one factorization per corner and wavelength. GPU: one batch,
// which also returns the adjoint basis fields (r.B[l][q] is the field of the
// overlap source of target port S.tports[l][q]).
async function solveCorners(cs, withDeps) {
  for (const c of cs) rasterCorner(c, withDeps);
  const { L } = S, nl = L.lambdas.length;
  if (S.gpu) {
    await withTimeout(S.gpuInit, 30000, 'GPU set-up (compiling the solver)');
    const t0 = FDFD.now();
    const out = await withTimeout(S.gpu.solve(cs.flatMap(c => L.lambdas.map((_, l) => ({ l, eps: S.epsC[c] })))), 10000, 'GPU solve');
    // jobs whose GPU refinement did not converge: solve them on the CPU
    for (const k of out.bad) {
      const c = cs[Math.floor(k / nl)], l = k % nl, sv = cpuSolver(l, c);
      sv.setEps(S.epsC[c]);
      out[k] = S.gpu.rhs[l].map(f => sv.solve(f));
    }
    const ts = (FDFD.now() - t0) / cs.length;
    return cs.map((c, k) => {
      const o = out.slice(k * nl, (k + 1) * nl);
      return Object.assign(scoreCorner(c, o.map(x => x[0])), { B: o.map(x => x.slice(1)), ts });
    });
  }
  return cs.map(c => {
    let tf = 0, ts = 0;
    const U = L.lambdas.map((_, l) => {
      const t0 = FDFD.now();
      S.solvers[l][c].setEps(S.epsC[c]);
      const t1 = FDFD.now();
      const u = S.solvers[l][c].solve(S.src[l]);
      ts += FDFD.now() - t1; tf += t1 - t0;
      return u;
    });
    return Object.assign(scoreCorner(c, U), { tf, ts });
  });
}

// forward solves of corners cs (and adjoints when grad); the objective is a
// smooth minimum (temperature TAU dB) over every corner and target score, so
// the optimizer pushes the worst port of the worst corner like the score
async function evaluate(grad, cs, extra = []) {
  cs = cs || (S.robust ? S.deltas.map((_, c) => c) : [S.nom]);
  const { L, probs, ports, solvers, P0, N } = S;
  // extra corners are only solved (for an assessment), in the same batch
  const all = await solveCorners(cs.concat(extra), grad);
  const res = all.filter(r => cs.includes(r.c));
  let tf = 0, ts = 0;
  for (const r of all) { tf += r.tf; ts += r.ts; }
  const flat = [];
  res.forEach((r, ri) => r.sc.forEach((v, ti) => flat.push({ ri, ti, v })));
  const worst = Math.min(...flat.map(f => f.v));
  const ex = flat.map(f => Math.exp(-(f.v - worst) / TAU));
  const Z = ex.reduce((a, b) => a + b, 0);
  const Fv = worst - TAU * Math.log(Z);
  let g = null, gphi = null;
  if (grad) {
    g = new Float64Array(N); gphi = new Float64Array(N);
    const nt = L.targets.length;
    res.forEach((r, ri) => {
      const gc = new Float64Array(N);
      for (let l = 0; l < L.lambdas.length; l++) {
        // adjoint source sum_t coef_t c_t (c_t: the overlap vector of the
        // target's port); on the GPU the adjoint field is sum_t coef_t B_t
        const lam = new Float64Array(2 * N);
        let any = false;
        L.targets.forEach((t, ti) => {
          if (t.lam !== l) return;
          const w = ex[ri * nt + ti] / Z;
          const pm = ports[l][t.port], a = r.A[l][t.port];
          // dF/dT = w 10 / (ln 10 T), dT = 2 Re(conj(a) da) (sin/h) / P0
          const dFdT = w * 10 / Math.LN10 / Math.max(1e-6, r.T[l][t.port]);
          const s = dFdT * 2 * (pm.sin / pm.hp) / P0[l];
          const cr = s * a[0], ci = -s * a[1];
          if (r.B) {
            const b = r.B[l][S.tports[l].indexOf(t.port)];
            for (let k = 0; k < 2 * N; k += 2) { lam[k] += cr * b[k] - ci * b[k + 1]; lam[k + 1] += cr * b[k + 1] + ci * b[k]; }
          } else probs[l].addOverlapVec(pm, [cr, ci], lam);
          any = true;
        });
        if (!any) continue;
        const t1 = FDFD.now();
        const lm = r.B ? lam : solvers[l][r.c].solve(lam);
        ts += FDFD.now() - t1;
        probs[l].gradEps(r.U[l], lm, gc);
      }
      const dp = S.depsC[r.c];
      for (let k = 0; k < N; k++) { g[k] += gc[k]; gphi[k] += gc[k] * dp[k]; }
    });
  }
  const nr = res.find(r => r.c === S.nom) || res[0];
  return {
    T: nr.T, R: nr.R, U: nr.U, F: Fv, score: nr.score, g, gphi, tf, ts, corners: all,
    worst: cs.length === S.deltas.length ? worst : null,
  };
}

// a CPU solver for wavelength l, corner c (made on first use: the GPU path
// falls back to it for the rare design whose refinement does not converge)
function cpuSolver(l, c) {
  const row = S.cpu || (S.cpu = S.probs.map(() => []));
  return row[l][c] || (row[l][c] = S.probs[l].twistedSolver(S.L.design[0], S.L.design[1]));
}

// the GPU solver of the current level: right-hand sides per wavelength are
// the source and the overlap vector of each target port at that wavelength
function makeGpu() {
  const { L, probs, ports, src, N } = S;
  const [i0, i1] = L.design;
  S.tports = L.lambdas.map((_, l) => [...new Set(L.targets.filter(t => t.lam === l).map(t => t.port))]);
  const rhs = probs.map((prob, l) => [src[l], ...S.tports[l].map(p => prob.addOverlapVec(ports[l][p], [1, 0], new Float64Array(2 * N)))]);
  S.gpu = new FDFD.GpuSolver(probs, i0, i1, rhs, L.lambdas.length * S.deltas.length);
  S.gpuInit = S.gpu.init(S.eps);
}

// near the box edge the design follows the fixed guides' profile, so every
// port enters the box straight and meets the design without a step
function applyEdge() {
  if (!S.rules) return;
  const { phi, edgeW, edgePhi, N } = S;
  for (let k = 0; k < N; k++) { const w = edgeW[k]; if (w > 0) phi[k] = (1 - w) * phi[k] + w * edgePhi[k]; }
}

// symmetric levels: average an array over each cell's images, and the
// images of an edit segment
function applySym(a = S.phi) { if (S.orbits) LS.symAverage(a, S.orbits); }
const editSegs = m => (S.orbits ? LS.symSegments(S.L.design, D, S.L.sym, m.ax, m.ay, m.bx, m.by) : [[m.ax, m.ay, m.bx, m.by]]);

// keep-out zones hold oxide: phi <= -(signed distance into the zone)
function applyKeep() {
  if (!S.anyKeep) return;
  const { phi, mask, keepLS, N } = S;
  for (let k = 0; k < N; k++) if (mask[k] && keepLS[k] > -0.3) phi[k] = Math.min(phi[k], -keepLS[k]);
}

// keep the best design of an Optimize run (on fab-rule levels, the best that
// passes the fab check): the optimizer wobbles a little from step to step and
// may pass through designs that fail the check, so when the run stops on a
// worse or failing design, the best one comes back. Any edit starts over.
function keepBest(worst, clean, phi = S.phi) {
  if (S.optimizing && clean && (!S.keep || worst > S.keep.worst)) S.keep = { phi: Float64Array.from(phi), worst };
}
function restoreBest() {
  const k = S.keep;
  S.keep = null;
  if (!k) return;
  // the design now: does it fail the fab check, and how does it score (the
  // latest assessment on fab-rule levels, the latest solve otherwise)
  let failing = false, now = S.lastRes ? S.lastRes.score : -Infinity;
  if (S.rules) {
    const fc = LS.fabCheck(S.phi, S.nx, S.ny, D, S.L.design, S.rules.minFeature / 2, S.rules.cornerTol);
    failing = fc.nThin + fc.nGap > 0;
    now = S.lastWorst ?? -Infinity;
  }
  if (!failing && now >= k.worst - 1e-3) return;
  S.phi.set(k.phi);
  S.dirty = true; S.lastF = null; S.bestF = null;
  self.postMessage({ type: 'restored', li: S.li, worst: k.worst, failing });
}

// move the boundary along the adjoint shape gradient
function step(res) {
  const { nx, ny, mask, phi, lockLS } = S;
  // step size: cut on a drop, grow slowly otherwise, and cut when the best
  // objective has not improved for 20 steps (stops two-port oscillation)
  if (S.lastF != null) {
    if (res.F < S.lastF - 0.02) S.alpha = Math.max(0.05 * D, S.alpha * 0.6);   // F in dB
    else S.alpha = Math.min(S.alphaMax, S.alpha * 1.06);
  }
  if (S.bestF == null || res.F > S.bestF + 1e-3) { S.bestF = res.F; S.stall = 0; }
  else if (++S.stall >= 20) { S.alphaMax = Math.max(0.05 * D, S.alphaMax * 0.7); S.alpha = Math.min(S.alpha, S.alphaMax); S.stall = 0; }
  S.lastF = res.F;
  const V = LS.blur(res.g, nx, ny, S.sigma, mask);
  applySym(V);
  const band = 3 * D;
  let vmax = 0;
  for (let k = 0; k < S.N; k++) if (mask[k] && Math.abs(phi[k]) < band && !(lockLS[k] > 0)) vmax = Math.max(vmax, Math.abs(V[k]));
  if (!(vmax > 0)) return;
  const curv = LS.curvFlow(phi, nx, ny, D, mask);
  const beta = S.smooth * 0.25 * D * D;   // curvature smoothing coefficient (um^2)
  // worst-etch mode takes half-size steps under a cap that adapts to the
  // etch cases: they are only 10 nm apart, and a step that overshoots makes
  // the worst case flip between the narrower and the wider etch. Each flip
  // cuts the cap by 30%; while the same case stays worst it grows 5% a step
  // (15 nm to start, 2.5 to 20 nm)
  if (S.robust && res.corners && res.corners.length > 1) {
    const sc = res.corners.map(c => c.score), w = sc.indexOf(Math.min(...sc));
    if (S.capR == null) S.capR = 0.3 * D;
    if (S.lastWorstC != null && w !== S.lastWorstC) S.capR = Math.max(0.05 * D, S.capR * 0.7);
    else S.capR = Math.min(0.4 * D, S.capR * 1.05);
    S.lastWorstC = w;
  }
  const a = S.robust ? Math.min(0.5 * S.alpha, S.capR ?? 0.3 * D) : S.alpha;
  for (let k = 0; k < S.N; k++) {
    if (!mask[k] || Math.abs(phi[k]) >= band || lockLS[k] > 0) continue;
    phi[k] += a * V[k] / vmax + beta * curv[k];
  }
  S.iter++;
  if (S.iter % 4 === 0) LS.reinit(phi, nx, ny, D, mask);
  applySym();
  applyEdge(); applyKeep();
}

function post(res) {
  const l = S.viewLam, u = res.U[l], N = S.N;
  const re = new Float32Array(N), im = new Float32Array(N);
  for (let k = 0; k < N; k++) { re[k] = u[2 * k]; im[k] = u[2 * k + 1]; }
  const phi = Float32Array.from(S.phi);
  const msg = {
    type: 'state', li: S.li, seq: S.seq, phi, re, im, viewLam: l,
    T: res.T, R: res.R, F: res.F, score: res.score, worst: res.worst, iter: S.iter,
    optimizing: S.optimizing, robust: S.robust, tf: res.tf, ts: res.ts, alpha: S.alpha,
    backend: FDFD.backend, d: D, r: S.r, stepMs: median(S.times), budgetMs, parts: S.parts,
    gpuError: FDFD.backend === 'webgpu' ? null : FDFD.gpuError || null, wasmError: FDFD.wasmError || null,
    gpuWarming: !!gpuWarm && wantGpu, backends: FDFD.backends(),
  };
  const tr = [phi.buffer, re.buffer, im.buffer];
  if (res.g && S.wantSens) {
    const gs = new Float32Array(N), g = S.orbits ? Float64Array.from(res.g) : res.g;
    applySym(g);
    for (let k = 0; k < N; k++) gs[k] = S.mask[k] ? g[k] : 0;
    msg.sens = gs; tr.push(gs.buffer);
  }
  self.postMessage(msg, tr);
}

// every etch corner of the current design (reusing corners already solved
// for it), the minimum width and gap check, and the layout class
// The width / gap check and layout class (fabcheck.js) of a design snapshot.
// With a helper worker they run in parallel with the optimizer (one at a
// time: fabBusy); without one (no nested workers) they run inline.
let fabW = null, fabBusy = false, fabSeq = 0;
const fabWait = new Map();
try {
  if (typeof Worker !== 'undefined') {
    fabW = new Worker('fabcheck.js?v=1');
    fabW.onmessage = e => { const f = fabWait.get(e.data.id); fabWait.delete(e.data.id); fabBusy = false; if (f) f(e.data); };
    fabW.onerror = () => { fabW = null; fabBusy = false; for (const f of fabWait.values()) f(null); fabWait.clear(); };
  }
} catch (e) { fabW = null; }
function fabCheck(phi, then) {
  const R = S.rules, a = [S.nx, S.ny, D, S.L.design, R.minFeature / 2, R.cornerTol];
  const inline = () => { const fc = LS.fabCheck(phi, ...a); then({ fc, topo: LS.topology(fc.sil, fc.W, fc.H, fc.F * fc.F) }); };
  if (!fabW) { inline(); return; }
  const id = ++fabSeq;
  fabBusy = true;
  fabWait.set(id, r => (r ? then(r) : inline()));
  fabW.postMessage({ id, phi, nx: a[0], ny: a[1], d: a[2], box: a[3], r: a[4], tol: a[5] });
}

// every etch corner of the current design (reusing corners already solved
// for it), the minimum width and gap check, and the layout class. The
// assessment is of this design even when the check finishes later.
async function assess(res) {
  const have = new Map();
  if (res) for (const r of res.corners) have.set(r.c, r);
  const todo = S.deltas.map((_, c) => c).filter(c => !have.has(c));
  if (todo.length) for (const r of await solveCorners(todo, false)) have.set(r.c, r);
  const cs = S.deltas.map((_, c) => have.get(c));
  const worst = Math.min(...cs.map(r => r.score));
  const st = S, snap = Float64Array.from(S.phi), seq = S.seq, iter = S.iter;
  fabCheck(Float64Array.from(snap), ({ fc, topo }) => {
    if (S !== st) return;                      // the level changed meanwhile
    keepBest(worst, fc.nThin + fc.nGap === 0, snap);
    S.lastWorst = worst;
    const phi = Float32Array.from(snap);
    self.postMessage({
      type: 'assess', li: S.li, seq, iter, id: ++S.assessId, phi,
      nominal: cs[S.nom].score, worst,
      corners: cs.map(r => ({ delta: S.deltas[r.c], score: r.score, T: r.T })),
      fab: {
        W: fc.W, H: fc.H, F: fc.F, ci0: fc.ci0, cj0: fc.cj0, flags: fc.flags,
        nThin: fc.nThin, nGap: fc.nGap, thinSpots: fc.thinSpots, gapSpots: fc.gapSpots,
      },
      topo,
    }, [phi.buffer, fc.flags.buffer]);
  });
}

// one iteration at a time: while one awaits the GPU, messages queue (busy)
function run() {
  pending = false;
  if (!S || busy) return;
  exclusive(iterate);
}
async function iterate() {
  if (S.dirty || S.optimizing) {
    const t0 = FDFD.now();
    S.dirty = false;
    // worst-case mode solves every corner only while optimizing or showing
    // its gradient; edits are previewed at the nominal design
    const grad = S.optimizing || S.wantSens;
    const cs = S.robust && grad ? S.deltas.map((_, c) => c) : [S.nom];
    // an assessment due at this step: its other corners join this solve
    const due = S.rules && S.optimizing && !fabBusy && (cs.length === S.deltas.length || S.sinceAssess + 1 >= ASSESS_EVERY);
    const res = await evaluate(grad, cs, due ? S.deltas.map((_, c) => c).filter(c => !cs.includes(c)) : []);
    const t1 = FDFD.now();
    S.lastRes = res;
    if (!S.rules) keepBest(res.score, true);
    post(res);
    const t2 = FDFD.now();
    if (S.rules) {
      if (S.optimizing) {
        // worst-case mode already solved every corner, so its assessment is cheap
        if (due) { await assess(res); S.sinceAssess = 0; S.assessDue = false; } else S.sinceAssess++;
      } else S.assessDue = true;
    }
    const t3 = FDFD.now();
    if (S.optimizing) { step(res); S.dirty = true; }
    const t4 = FDFD.now();
    // time per part of this iteration (ms), reported with the next state
    S.parts = { eval: t1 - t0, solve: res.tf + res.ts, post: t2 - t1, assess: t3 - t2, step: t4 - t3 };
    track(t4 - t0);
    schedule();
  }
  if (S.rules && S.assessDue && !S.optimizing && !S.drawing && !assessTimer) {
    assessTimer = setTimeout(function due() {
      if (busy || fabBusy) { assessTimer = setTimeout(due, 40); return; }
      assessTimer = 0;
      if (!S || S.dirty || S.optimizing || S.drawing || !S.assessDue) return;
      S.assessDue = false;
      exclusive(() => assess(S.lastRes));
    }, 40);
  }
}
// a GPU that never answers (a driver stuck compiling, a hung queue) must not
// hang the game: past ms the promise rejects and the engine falls back
function withTimeout(p, ms, what) {
  let t;
  return Promise.race([p, new Promise((_, rej) => { t = setTimeout(() => rej(new Error(`${what} took over ${ms / 1000} s`)), ms); })]).finally(() => clearTimeout(t));
}
let busy = false;
function exclusive(fn) {
  busy = true;
  Promise.resolve().then(fn).catch(engineError).finally(() => {
    busy = false;
    while (!busy && queue.length) handle(queue.shift());
  });
}
// a failing GPU (device lost, out of memory) drops the level to wasm32
function engineError(e) {
  if (FDFD.backend !== 'webgpu' || !S) { console.error(e); return; }
  console.warn('FDFD webgpu failed, falling back to wasm32:', e);
  FDFD.gpuError = String(e && e.message || e); wantGpu = false;
  FDFD.setBackend(FDFD.backends().includes('wasm32') ? 'wasm32' : 'js');
  newSolvers();
  S.dirty = true;
  self.postMessage({ type: 'engineError', li: S.li, backend: FDFD.backend, message: String(e && e.message || e) });
  schedule();
}
function schedule() {
  if (!pending) { pending = true; setTimeout(run, 0); }
}

// fields of every etch corner, for the fab-run view
async function fabRun() {
  const l = S.viewLam;
  const rs = await solveCorners(S.deltas.map((_, c) => c), false);
  const out = S.deltas.map((dl, c) => {
    const r = rs[c], u = r.U[l];
    const re = new Float32Array(S.N), im = new Float32Array(S.N);
    for (let k = 0; k < S.N; k++) { re[k] = u[2 * k]; im[k] = u[2 * k + 1]; }
    return { delta: dl, score: r.score, T: r.T, R: r.R, re, im };
  });
  self.postMessage({ type: 'fab', li: S.li, seq: S.seq, viewLam: l, phi: Float32Array.from(S.phi), corners: out });
}

// Port transmission over wavelength for a design (phi, or the current one).
// The page runs this in a second worker so the live spectrum never slows the
// optimizer; one wavelength per task, and a newer request (seq) cancels the
// rest of an older sweep.
let specSeq = 0;
function spectrum(phi, seq = ++specSeq, n) {
  const { L, nx, ny } = S;
  if (phi) S.phi.set(phi);
  LS.raster(S.phi, ES, EC, HW, S.eps, S.deps);
  const eps = Float64Array.from(S.eps);
  const lo = Math.min(...L.lambdas) - 0.08, hi = Math.max(...L.lambdas) + 0.08;
  n = n || (L.lambdas.length > 1 ? 21 : 13);
  const lams = [], rows = [];
  // mode windows see only the fixed waveguides
  const fixedEps = new Float64Array(S.N);
  LS.raster(S.phiFixed, ES, EC, HW, fixedEps, null);
  const one = m => {
    if (seq !== specSeq) return;
    const lam = lo + (hi - lo) * m / (n - 1);
    const prob = new FDFD.Problem({
      x: { n: nx, d: D }, y: { n: ny, d: D }, lambda: lam,
      pml: { x0: PML, x1: PML, y0: PML, y1: PML }, nref: NS,
    });
    const pms = L.ports.map(p => prob.portMode(p, fixedEps));
    const sol = prob.fullSolver();
    sol.setEps(eps);
    const u = sol.solve(prob.sourceVec(pms[0]));
    sol.free();
    const P0 = prob.modalPower(pms[0], pms[0].G);
    const row = pms.map((pm, p) => p === 0 ? null : prob.modalPower(pm, prob.overlap(pm, u)) / P0);
    lams.push(lam); rows.push(row);
    self.postMessage({ type: 'spectrum', li: S.li, seq, lams, rows, done: m === n - 1 });
    if (m < n - 1) setTimeout(() => one(m + 1), 0);
  };
  one(0);
}

const restartOpt = () => { S.capR = null; S.lastWorstC = null; S.lastF = null; S.bestF = null; S.alphaMax = S.speed * D; S.alpha = Math.min(S.alpha, S.alphaMax); };

// ------------------------------------------------------------- engine, grid
// The wasm engine and the WebGPU device load before the first message is
// handled (messages wait in a queue); without them the worker runs on 'js'.
// The default backend is the first of DEFAULT_BACKENDS that is available.
// WebGPU is not among them: its kernels take seconds to compile on some
// GPUs, so the game starts on the CPU and moves to the GPU once the kernels
// are compiled and timed in the background (warmGpu). The spectrum worker
// (name 'spec') stays on the CPU and never opens a GPU device.
const DEFAULT_BACKENDS = ['wasm32'];
const isSpec = self.name === 'spec';
let wantGpu = false;                   // move to webgpu once it is warm (no other engine picked)
let pickedEngine = false;              // the game sent a saved or clicked engine choice
let gpuWarm = null;                    // the background warm-up, while it runs
const RS = [1, 1.25, 1.5, 2];          // grid refinements auto resolution picks from
let budgetMs = 110;                    // step-time budget for auto resolution (ms)
let ready = false;
const queue = [];
const cal = {};                        // per backend: timing coefficients (see calibrate)
// the level starts as soon as the CPU engine is in; the GPU device (which
// can take seconds to find) and its warm-up follow in the background
// (the wasm is found next to fdfd_wasm.js; if that guess fails, at the path
// relative to this worker)
FDFD.initWasm().catch(() => FDFD.initWasm('engine/fdfd.wasm')).catch(e => { FDFD.wasmError = String(e && e.message || e); console.warn('FDFD wasm failed:', e); }).then(() => {
  const be = DEFAULT_BACKENDS.find(b => FDFD.backends().includes(b));
  if (be) FDFD.setBackend(be);
  ready = true;
  while (!busy && queue.length) handle(queue.shift());
  if (!isSpec) {
    gpuWarm = Promise.resolve();     // (shows as warming up meanwhile)
    if (!pickedEngine) wantGpu = true;
    FDFD.initWebGPU().then(ok => { gpuWarm = null; if (ok && wantGpu) warmGpu(); else if (S) { S.dirty = true; schedule(); } });
  }
});
// background: compile the kernels (the current level's grid), then switch to
// the GPU if no other engine was picked meanwhile (a failing first GPU step
// falls back to the CPU through engineError). Steps keep running on the CPU until then.
function warmGpu() {
  gpuWarm = (async () => {
    for (let n = 0; S && n !== S.ny;) { n = S.ny; await withTimeout(FDFD.gpuCompile(n), 120000, 'GPU set-up (compiling the solver)'); }
    await new Promise((res, rej) => exclusive(async () => {
      try {
        if (wantGpu && FDFD.backend !== 'webgpu' && FDFD.backends().includes('webgpu')) {
          FDFD.setBackend('webgpu');
          if (S) { newSolvers(); S.dirty = true; schedule(); }
        }
        res();
      } catch (e) { rej(e); }
    }));
    // the other levels' grids at this cell size, so a level change does not wait
    if (S) for (const L0 of LEVELS) await FDFD.gpuCompile(self.COMPONENT_LEVELS.scale(L0, S.r).ny).catch(() => {});
  })().catch(e => {
    console.warn('FDFD webgpu warm-up failed, staying on the CPU:', e);
    FDFD.gpuError = String(e && e.message || e); wantGpu = false;
    if (S) { S.dirty = true; schedule(); }
  }).finally(() => { gpuWarm = null; if (S) { S.dirty = true; schedule(); } });
}

const median = a => { if (!a.length) return null; const b = a.slice().sort((x, y) => x - y); return b[b.length >> 1]; };
function freeSolvers(st) {
  for (const row of st.solvers.concat(st.cpu || [])) for (const s of row) if (s && s.free) s.free();
  st.solvers = []; st.cpu = null;
  if (st.gpu) { const g = st.gpu; st.gpu = null; Promise.resolve(st.gpuInit).catch(() => {}).then(() => g.free()); }
}

// Timing model of one optimizer step at nominal: per wavelength one twisted
// factor (variable columns x ny pivots, ny^2 work each) and two solves (N ny),
// plus the level-set work (N). The coefficients come from timing the first
// level at r = 1 on the current backend, once per backend.
function calLevel() {
  const L = LEVELS[0], nx = L.nx, ny = L.ny, N = nx * ny, d = self.COMPONENT_LEVELS.D;
  const prob = new FDFD.Problem({ x: { n: nx, d }, y: { n: ny, d }, lambda: L.lambdas[0], pml: { x0: 12, x1: 12, y0: 12, y1: 12 }, nref: NS });
  const phi = new Float64Array(N), eps = new Float64Array(N), deps = new Float64Array(N), mask = new Uint8Array(N);
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) phi[j + i * ny] = LS.sdShapes((i + 0.5) * d, (j + 0.5) * d, L.fixed);
  for (let i = L.design[0]; i < L.design[1]; i++) for (let j = L.design[2]; j < L.design[3]; j++) mask[j + i * ny] = 1;
  LS.raster(phi, ES, EC, 0.75 * d, eps, deps);
  const f = new Float64Array(2 * N);
  f[2 * (N >> 1)] = 1;
  return { L, nx, ny, N, d, prob, phi, eps, deps, mask, f };
}
// level-set work of one step per cell (ms)
function lsMs(c) {
  const { nx, ny, N, d, phi, eps, deps, mask } = c, tl = [];
  for (let q = 0; q < 3; q++) {
    const t = FDFD.now();
    LS.raster(phi, ES, EC, 0.75 * d, eps, deps);
    LS.blur(deps, nx, ny, 1.2, mask); LS.curvFlow(phi, nx, ny, d, mask);
    const t1 = FDFD.now();
    LS.reinit(phi.slice(), nx, ny, d, mask);   // every 4th step
    tl.push(t1 - t + 0.25 * (FDFD.now() - t1));
  }
  return median(tl) / N;
}
// WebGPU: a nominal step costs a + b m ny^3 per job (the dense block work)
// plus readback; a scales with ny (the sequential pivots). Measured on the
// first level at r = 1 with one and three jobs, once.
async function calibrateGpu() {
  if (cal.webgpu) return;
  const c = calLevel(), L = c.L, m = L.design[1] - L.design[0], w = m * c.ny ** 3;
  const gs = new FDFD.GpuSolver([c.prob], L.design[0], L.design[1], [[c.f, c.f, c.f]], 3);
  try {
    await gs.init(c.eps);
    const time = async nj => {
      const jobs = Array.from({ length: nj }, () => ({ l: 0, eps: c.eps })), t = [];
      for (let q = 0; q < 6; q++) { const t0 = FDFD.now(); await gs.solve(jobs); t.push(FDFD.now() - t0); }
      return median(t.slice(1));
    };
    const t1 = await time(1), t3 = await time(3);
    const b = Math.max(0, (t3 - t1) / (2 * w));
    cal.webgpu = { a: Math.max(0, t1 - b * w) / c.ny, b, kl: lsMs(c) };
  } finally { gs.free(); }
}
function calibrate() {
  const be = FDFD.backend;
  if (cal[be]) return cal[be];
  const { L, ny, N, prob, eps, f } = calLevel();
  const sol = prob.twistedSolver(L.design[0], L.design[1]);
  sol.setEps(eps);                     // the first call also factors the fixed parts
  const tf = [], ts = [];
  for (let q = 0; q < 3; q++) {
    eps[(N >> 1) + 3] += 1e-3;
    let t = FDFD.now(); sol.setEps(eps); tf.push(FDFD.now() - t);
    t = FDFD.now(); sol.solve(f); ts.push(FDFD.now() - t);
  }
  if (sol.free) sol.free();
  const piv = (L.design[1] - L.design[0]) * ny;
  return (cal[be] = { kf: median(tf) / (piv * ny * ny), ks: median(ts) / (N * ny), kl: lsMs(calLevel()) });
}
function predictMs(L0, r) {
  const L = self.COMPONENT_LEVELS.scale(L0, r), N = L.nx * L.ny, m = L.design[1] - L.design[0];
  if (FDFD.backend === 'webgpu' && cal.webgpu) {
    const c = cal.webgpu;
    return c.a * L.ny + c.b * L.lambdas.length * m * L.ny ** 3 + c.kl * N;
  }
  const c = calibrate(), piv = m * L.ny;
  return L.lambdas.length * (c.kf * piv * L.ny * L.ny + 2 * c.ks * N * L.ny) + c.kl * N;
}
// the finest grid whose predicted step fits the budget
function pickR(L0) {
  let best = RS[0];
  for (const r of RS) if (predictMs(L0, r) <= budgetMs) best = r;
  return best;
}

// wall time of run(); in auto mode a median more than 25% over budget for
// 3 s steps the grid down (never up within a level)
function track(ms) {
  const t = S.times;
  t.push(ms); if (t.length > 8) t.shift();
  if (!S.auto || t.length < 8) return;
  const now = FDFD.now();
  if (median(t) > 1.25 * budgetMs) {
    if (!S.overSince) S.overSince = now;
    else if (now - S.overSince > 3000) lowerR();
  } else S.overSince = 0;
}
function lowerR() {
  const i = RS.indexOf(S.r);
  if (i <= 0) { S.overSince = 0; S.times = []; return; }
  const from = S.r, to = RS[i - 1];
  self.postMessage({ type: 'autoLowered', li: S.li, from, to });
  rebuild(to, 'auto');
}
// set the level up again at grid r, carrying the design and run state
function rebuild(r, res) {
  const c = {
    phi: Float64Array.from(S.phi), r: S.r, optimizing: S.optimizing, robust: S.robust, wantSens: S.wantSens,
    viewLam: S.viewLam, speed: S.speed, smooth: S.smooth, sigma: S.sigma, iter: S.iter,
  };
  setup(S.li, r, c);
  if (res === 'auto') { S.res = 'auto'; S.auto = true; }
}
// phi from grid r0 (nx0 x ny0 cells of D0) onto the current grid, design
// box cells only; bilinear, then reinitialized
function resamplePhi(src, r0) {
  if (r0 === S.r && src.length === S.N) { for (let k = 0; k < S.N; k++) if (S.mask[k]) S.phi[k] = src[k]; return; }
  const L0 = self.COMPONENT_LEVELS.scale(LEVELS[S.li], r0), nx0 = L0.nx, ny0 = L0.ny, d0 = L0.D;
  if (src.length !== nx0 * ny0) return;
  const { nx, ny, mask, phi } = S;
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
    const k = j + i * ny;
    if (!mask[k]) continue;
    const u = Math.max(0, Math.min(nx0 - 1, (i + 0.5) * D / d0 - 0.5)), v = Math.max(0, Math.min(ny0 - 1, (j + 0.5) * D / d0 - 0.5));
    const a = Math.min(nx0 - 2, Math.floor(u)), b = Math.min(ny0 - 2, Math.floor(v)), fu = u - a, fv = v - b;
    phi[k] = (1 - fu) * ((1 - fv) * src[b + a * ny0] + fv * src[b + 1 + a * ny0]) + fu * ((1 - fv) * src[b + (a + 1) * ny0] + fv * src[b + 1 + (a + 1) * ny0]);
  }
  LS.reinit(phi, nx, ny, D, mask);
  applySym();
}
// new solvers on the current backend (the factorization is redone on the next solve)
function newSolvers() {
  freeSolvers(S);
  const [i0, i1] = S.L.design;
  if (FDFD.backend === 'webgpu') makeGpu();
  else S.solvers = S.probs.map(prob => S.deltas.map(() => prob.twistedSolver(i0, i1)));
  S.times = []; S.overSince = 0;
}

self.onmessage = e => { if (ready && !busy) handle(e.data); else queue.push(e.data); };

function handle(m) {
  if (m.type === 'level') {
    const res = typeof m.res === 'number' ? m.res : 'auto';
    if (res === 'auto' && FDFD.backend === 'webgpu' && !cal.webgpu) {
      exclusive(async () => {
        try { await withTimeout(calibrateGpu(), 60000, 'GPU set-up (compiling the solver)'); } catch (e) {
          console.warn('FDFD webgpu calibration failed:', e);
          FDFD.gpuError = String(e && e.message || e);
          FDFD.setBackend(FDFD.backends().includes('wasm32') ? 'wasm32' : 'js');
        }
        setup(m.li, res);
      });
    }
    else setup(m.li, res);
    return;
  }
  if (m.type === 'budget') { if (m.ms > 0) budgetMs = +m.ms; if (S) { S.times = []; S.overSince = 0; } return; }
  if (m.type === 'backend') {
    // a pick of webgpu before it is warm: switch when the warm-up is done
    wantGpu = m.name === 'webgpu'; pickedEngine = true;
    if (wantGpu && gpuWarm) { if (S) { S.dirty = true; schedule(); } return; }
    if (!FDFD.backends().includes(m.name) || m.name === FDFD.backend) { if (S) { S.dirty = true; schedule(); } return; }
    FDFD.setBackend(m.name);
    if (S) { newSolvers(); S.dirty = true; schedule(); }
    return;
  }
  if (!S) return;
  switch (m.type) {
    case 'stroke':
      S.keep = null;
      for (const [ax, ay, bx, by] of editSegs(m)) LS.stroke(S.phi, S.nx, S.ny, D, S.mask, ax, ay, bx, by, m.r, m.add);
      applySym(); applyEdge(); applyKeep();
      S.seq = m.seq; S.dirty = true; S.drawing = true;
      break;
    case 'strokeEnd':
      LS.reinit(S.phi, S.nx, S.ny, D, S.mask);
      applySym(); applyEdge(); applyKeep();
      S.seq = m.seq; S.dirty = true; S.drawing = false; S.alphaMax = S.speed * D; S.lastF = null; S.bestF = null;
      break;
    case 'setPhi':
      S.keep = null;
      if (m.r != null && m.r !== S.r) resamplePhi(m.phi, m.r);
      else for (let k = 0; k < S.N; k++) if (S.mask[k]) S.phi[k] = m.phi[k];
      if (m.reinit) LS.reinit(S.phi, S.nx, S.ny, D, S.mask);
      applySym(); applyEdge(); applyKeep();
      S.seq = m.seq; S.dirty = true; S.lastF = null; S.bestF = null;
      break;
    case 'reset':
      S.keep = null;
      startPhi(S.L, S.mask, S.phiFixed, S.phi, S.nx, S.ny);
      applySym(); applyEdge(); applyKeep();
      S.iter = 0; S.seq = m.seq; S.dirty = true; S.lastF = null; S.bestF = null; S.alpha = 0.4 * D; S.alphaMax = S.speed * D;
      break;
    case 'clear': {
      S.keep = null;
      startPhi(Object.assign({}, S.L, { init: 'empty' }), S.mask, S.phiFixed, S.phi, S.nx, S.ny);
      applySym(); applyEdge(); applyKeep();
      S.iter = 0; S.seq = m.seq; S.dirty = true; S.lastF = null; S.bestF = null;
      break;
    }
    case 'zone': {
      // lock (the optimizer leaves these cells alone) or keep-out (no silicon)
      const z = m.kind === 'lock' ? S.lockLS : S.keepLS;
      for (const [ax, ay, bx, by] of editSegs(m)) LS.stroke(z, S.nx, S.ny, D, S.mask, ax, ay, bx, by, m.r, m.add);
      applySym(z);
      if (m.kind === 'keep') { S.anyKeep = true; applyEdge(); applyKeep(); S.dirty = true; }
      break;
    }
    case 'zonesClear':
      S.lockLS.fill(-1); S.keepLS.fill(-1); S.anyKeep = false;
      break;
    case 'opt':
      if (!m.on && S.optimizing) restoreBest();
      S.optimizing = m.on;
      if (m.on) { restartOpt(); S.keep = null; }
      S.dirty = true;
      break;
    case 'robust':
      S.robust = !!m.on && !!S.rules;
      restartOpt();
      S.dirty = true;
      break;
    case 'params':
      if (m.speed != null) { S.speed = m.speed; S.alphaMax = m.speed * D; S.alpha = Math.min(S.alpha, S.alphaMax); }
      if (m.smooth != null) S.smooth = m.smooth;
      if (m.sigma != null) S.sigma = m.sigma;
      break;
    case 'sens': S.wantSens = m.on; S.dirty = true; break;
    case 'view': S.viewLam = m.lam; S.dirty = true; break;
    case 'spectrum': spectrum(m.phi, ++specSeq, m.n); break;
    case 'fab': if (S.rules) exclusive(fabRun); break;
  }
  schedule();
}
