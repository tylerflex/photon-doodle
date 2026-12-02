/* fdfd_wasm.js : WebAssembly backends for engine/fdfd.js (load it after fdfd.js).
 *
 * Plain script. Loads in a page, in a Web Worker (importScripts) and in Node.
 * Adds to globalThis.FDFD:
 *   FDFD.initWasm(src?)   loads fdfd.wasm (URL, ArrayBuffer or Uint8Array;
 *                         default: next to this script). Resolves once ready.
 *   FDFD.setBackend(name) 'js' | 'wasm' | 'wasm32'; solvers made after the
 *                         call use it. FDFD.backend is the current name.
 *   FDFD.backends()       the available names (['js'] until initWasm resolves).
 *
 * 'wasm' runs the band LDL^T of fdfd.js in WebAssembly (f64, SIMD), with the
 * same operation order, so it matches the JS solvers to round-off. 'wasm32'
 * factors in f32 and refines every solve in f64 against the 5-point matrix
 * (wasm/src/lib.rs). The JS classes are untouched: with backend 'js',
 * Problem.fullSolver / twistedSolver return them as before.
 *
 * The wasm solvers own their band storage in wasm memory. Every call takes
 * fresh views of memory.buffer, since a memory.grow detaches the old ones.
 * Call solver.free() when a solver is dropped (a FinalizationRegistry frees
 * forgotten ones eventually).
 */
(function (g) {
  'use strict';
  const FDFD = g.FDFD;
  if (!FDFD) throw new Error('fdfd_wasm.js: load engine/fdfd.js first');

  // URL (or path) of this script, from the stack of a throw at load time
  const here = (() => {
    if (typeof document !== 'undefined' && document.currentScript) return document.currentScript.src;
    try { throw new Error(); } catch (e) {
      const m = /((?:https?|file|blob):\/\/[^\s)]*?|\/[^\s):]*?)fdfd_wasm\.js/.exec(e.stack || '');
      if (m) return m[1] + 'fdfd_wasm.js';
    }
    return null;
  })();

  let ex = null;                     // wasm exports
  let initP = null;
  FDFD.backend = 'js';
  FDFD.backends = () => (ex ? ['js', 'wasm', 'wasm32'] : ['js']);
  FDFD.setBackend = name => {
    if (!FDFD.backends().includes(name)) throw new Error('FDFD: backend ' + name + ' not available');
    FDFD.backend = name;
  };

  const isNode = typeof process !== 'undefined' && !!(process.versions && process.versions.node);
  async function bytesOf(src) {
    if (src instanceof ArrayBuffer || ArrayBuffer.isView(src)) return src;
    if (isNode && (src == null || !/^https?:/.test(src))) {
      if (typeof require !== 'function') throw new Error('FDFD.initWasm: pass the wasm bytes (no require here)');
      const req = require;
      const fs = req('fs'), path = req('path'), url = req('url');
      let p = src;
      if (p == null) {
        const h = here && here.startsWith('file:') ? url.fileURLToPath(here) : here;
        p = path.join(h ? path.dirname(h) : (typeof __dirname !== 'undefined' ? __dirname : '.'), 'fdfd.wasm');
      }
      return fs.readFileSync(p);
    }
    const u = src || (here ? new URL('fdfd.wasm', here).href : 'engine/fdfd.wasm');
    const r = await fetch(u);
    if (!r.ok) throw new Error('FDFD: fetch ' + u + ': ' + r.status);
    return r.arrayBuffer();
  }
  FDFD.initWasm = src => {
    if (ex) return Promise.resolve();
    if (initP && src == null) return initP;
    initP = (async () => {
      const { instance } = await WebAssembly.instantiate(await bytesOf(src), {});
      ex = instance.exports;
      FDFD.wasm = ex;
    })();
    initP.catch(() => { initP = null; });
    return initP;
  };

  const f64 = (p, n) => new Float64Array(ex.memory.buffer, p, n);
  const gone = typeof FinalizationRegistry !== 'undefined'
    ? new FinalizationRegistry(h => { ex.solver_free(h.s); ex.dealloc(h.e, 8 * h.N); ex.dealloc(h.x, 16 * h.N); })
    : null;

  // A wasm solver with the FullSolver / TwistedSolver interface:
  // setEps(eps) factors (tFactor in ms), solve(f) returns a new x.
  class WasmSolver {
    constructor(prob, kind, c1, c2, prec) {
      if (kind === 'twisted' && c2 >= prob.nx) throw new Error('TwistedSolver: c2 must be < nx');
      this.prob = prob; this.c1 = c1; this.c2 = c2; this.prec = prec;
      const N = this.N = prob.N;
      // problem arrays: copied into wasm for the solver, then released
      const tmp = ex.alloc(4 * 16 * N);
      const T = f64(tmp, 8 * N);
      T.set(prob.base, 0); T.set(prob.w, 2 * N); T.set(prob.cx, 4 * N); T.set(prob.cy, 6 * N);
      const ph = ex.prob_new(prob.nx, prob.ny, tmp, tmp + 16 * N, tmp + 32 * N, tmp + 48 * N);
      ex.dealloc(tmp, 4 * 16 * N);
      this.h = { N, s: kind === 'twisted' ? ex.twisted_new(ph, c1, c2, prec) : ex.full_new(ph, prec), e: ex.alloc(8 * N), x: ex.alloc(16 * N) };
      ex.prob_free(ph);
      if (gone) gone.register(this, this.h, this);
      this.iters = 0;
    }
    setEps(eps) {
      const t0 = FDFD.now(), h = this.h;
      f64(h.e, this.N).set(eps);
      const st = ex.solver_set_eps(h.s, h.e);
      if (st === 1) throw new Error('FDFD: zero pivot');
      if (st === 2) throw new Error('FDFD: zero pivot in window');
      this.tFactor = FDFD.now() - t0;
    }
    solve(f) {
      const h = this.h;
      f64(h.x, 2 * this.N).set(f);
      this.iters = ex.solver_solve(h.s, h.x);
      return f64(h.x, 2 * this.N).slice();
    }
    free() {
      const h = this.h;
      if (!h) return;
      if (gone) gone.unregister(this);
      ex.solver_free(h.s); ex.dealloc(h.e, 8 * h.N); ex.dealloc(h.x, 16 * h.N);
      this.h = null;
    }
  }
  FDFD.WasmSolver = WasmSolver;

  // the Problem factories pick the backend; JS solvers get a no-op free()
  const P = FDFD.Problem.prototype, jsFull = P.fullSolver, jsTwisted = P.twistedSolver;
  // f32 factors for 'wasm32', and for the synchronous solvers under 'webgpu'
  const prec = () => (FDFD.backend === 'wasm' ? 64 : 32);
  P.fullSolver = function () {
    return FDFD.backend === 'js' || !ex ? jsFull.call(this) : new WasmSolver(this, 'full', 0, 0, prec());
  };
  P.twistedSolver = function (c1, c2) {
    return FDFD.backend === 'js' || !ex ? jsTwisted.call(this, c1, c2) : new WasmSolver(this, 'twisted', c1, c2, prec());
  };
  if (!FDFD.FullSolver.prototype.free) FDFD.FullSolver.prototype.free = function () {};
  if (!FDFD.TwistedSolver.prototype.free) FDFD.TwistedSolver.prototype.free = function () {};
})(typeof self !== 'undefined' ? self : globalThis);
