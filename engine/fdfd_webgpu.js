/* fdfd_webgpu.js : WebGPU backend for engine/fdfd.js (load it after fdfd.js
 * and fdfd_wasm.js).
 *
 * Plain script. Loads in a page, in a Web Worker and in Deno (tests).
 * Adds to globalThis.FDFD:
 *   FDFD.initWebGPU()     requests a device and compiles the kernels.
 *                         Resolves true when 'webgpu' is available.
 *   FDFD.GpuSolver        batched direct solver, see below.
 * and 'webgpu' to FDFD.backends() once the device is up. The synchronous
 * factories (Problem.fullSolver / twistedSolver) keep returning CPU solvers
 * under 'webgpu' (wasm32); the GPU path is the asynchronous GpuSolver.
 *
 * Method (all f32 on the GPU). Unknowns are grouped by grid column: the
 * matrix is block tridiagonal with tridiagonal diagonal blocks T_i (ny x ny)
 * and diagonal couplings C_i = diag(cx of column i) between columns i, i+1.
 * eps changes only in the design columns [c1, c2).
 *  - Once per wavelength (init): block LDL^T sweeps through the exterior
 *    from both ends, S_i = T_i - C S_{i-1}^{-1} C, keeping every S_i^{-1}
 *    (dense). The fixed right-hand sides are condensed through the
 *    exterior on the same sweeps.
 *  - Every solve: the design columns form a block tridiagonal system whose
 *    end blocks carry the exterior Schur complements. It is solved by block
 *    cyclic reduction: each level eliminates every other block (dense
 *    Gauss-Jordan inverses and batched complex matmuls, one workgroup per
 *    block), so the sequential depth is log2(c2 - c1) levels instead of
 *    c2 - c1 columns. The exterior is filled in by back substitution.
 *  The system is complex symmetric, so the reduced systems stay symmetric
 *  and only the upper couplings are stored. No pivoting, like the CPU LDL^T.
 *  Jacobi-like iterative solvers (jaxwell's COCG) need thousands of
 *  iterations on these Helmholtz problems; this direct method needs none.
 *
 * Right-hand sides are fixed per wavelength (the source, and one adjoint
 * source per target port: the adjoint field is linear in its coefficient,
 * so the basis solutions are combined on the CPU). One solve() call runs
 * any number of (wavelength, eps) jobs in one submission and one readback.
 */
(function (g) {
  'use strict';
  const FDFD = g.FDFD;
  if (!FDFD) throw new Error('fdfd_webgpu.js: load engine/fdfd.js first');

  let dev = null, K = null, initP = null;
  const WG = 256, RMAX = 8, NMAX = 256, NONE = 0xffffffff;

  const prevBackends = FDFD.backends || (() => ['js']);
  FDFD.backends = () => (dev ? [...prevBackends(), 'webgpu'] : prevBackends());
  FDFD.gpuInfo = null;

  // ------------------------------------------------------------- kernels
  // Bindings shared by every kernel: M (all matrices and vectors, complex
  // f32 as vec2), T (the dispatch's task table), Pst (base, w, cx, cy per
  // wavelength), E (eps per job slot, and the init eps), P (sizes).
  // ------------------------------------------------------------- kernels
  // Bindings shared by every kernel: M (all matrices and vectors, complex
  // f32 as vec2), T (the dispatch's task table), Pst (base, w, cx, cy per
  // wavelength), E (eps per job slot, and the init eps), P (sizes).
  //
  // No kernel reads storage written by another invocation of the same
  // dispatch: values that pass between invocations go through workgroup
  // memory (storageBarrier does not make storage writes visible on every
  // stack; wgpu on NVIDIA Vulkan returns stale reads). Matrices being
  // inverted live in registers, split over a TS x TS thread tile: thread
  // (tx, ty) holds rows ty + TS a and columns tx + TS b.
  const head = (n, TS) => /* wgsl */`
struct Prm { n: u32, m: u32, nx: u32, c1: u32, c2: u32, R: u32, N: u32, n2: u32 };
@group(0) @binding(0) var<storage, read_write> M: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> T: array<u32>;
@group(0) @binding(2) var<storage, read> Pst: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> E: array<f32>;
@group(0) @binding(4) var<uniform> P: Prm;
const WG = ${WG}u;
const NONE = ${NONE}u;
const NN = ${n}u;
const TS = ${TS}u;
const B = ${Math.ceil(n / TS)}u;
fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> { return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
fn cinv(a: vec2<f32>) -> vec2<f32> { let d = dot(a, a); return vec2<f32>(a.x / d, -a.y / d); }
// diagonal-block entry (p, q) of column i: T_i from eps
fn tij(pb: u32, eb: u32, i: u32, p: u32, q: u32) -> vec2<f32> {
  let N = P.N;
  if (p == q) { let k = p + i * NN; return Pst[pb + k] + Pst[pb + N + k] * E[eb + k]; }
  if (q == p + 1u) { return Pst[pb + 3u * N + p + i * NN]; }
  if (p == q + 1u) { return Pst[pb + 3u * N + q + i * NN]; }
  return vec2<f32>(0.0);
}
fn cxk(pb: u32, k: u32) -> vec2<f32> { return Pst[pb + 2u * P.N + k]; }
`;
  // Code for the register-held matrix of one thread: elements a<k>, k = u B + v
  // at row ty + TS u, column tx + TS v (tx = l.x, ty = l.y). Fully unrolled,
  // so that the matrix stays in registers.
  const each = (n, TS, f) => {
    const B = Math.ceil(n / TS);
    let c = '';
    for (let u = 0; u < B; u++) for (let v = 0; v < B; v++) c += f(u * B + v, `(l.y + ${TS * u}u)`, `(l.x + ${TS * v}u)`, u, v);
    return c;
  };
  // A thread's elements k < nReg(n, TS) live in registers; when the matrix
  // does not fit the register file (n = 190: 72k floats) the others stay in
  // the matrix in storage, where each thread only touches its own elements.
  const REGS = 128, REG_OVERHEAD = 40;
  const nReg = (n, TS) => Math.min(Math.ceil(n / TS) ** 2, Math.max(0, Math.floor((Math.min(REGS, 65536 / (TS * TS)) - REG_OVERHEAD) / 2)));
  const inReg = (n, TS, k) => k < nReg(n, TS);
  // element k: register a<k>, or M at off (the matrix in storage)
  const at = (n, TS, k, i, j, off) => (inReg(n, TS, k) ? `a${k}` : `M[${off} + ${i} * NN + ${j}]`);
  const decl = (n, TS) => each(n, TS, k => (inReg(n, TS, k) ? `  var a${k} = vec2<f32>(0.0);\n` : ''));
  const gjShared = (n, TS) => `
var<workgroup> prow: array<vec2<f32>, ${Math.ceil(n / TS) * TS}>;
var<workgroup> pcol: array<vec2<f32>, ${Math.ceil(n / TS) * TS}>;
`;
  // in-place Gauss-Jordan inverse of the thread-held matrix (no pivoting);
  // off: the matrix in storage (for the elements not in registers).
  // (A blocked variant, 4 pivots per synchronization, was slower: the
  // pivot-block algebra per thread costs more than the barriers it saves.)
  const gj = (n, TS, off) => {
    const B = Math.ceil(n / TS);
    const ok = (k, i, j) => (inReg(n, TS, k) ? '' : `${i} < NN && ${j} < NN && `);
    let c = `  for (var p = 0u; p < P.n; p++) {\n`;
    c += each(n, TS, (k, i, j) => `    if (${ok(k, i, j)}${i} == p) { prow[${j}] = ${at(n, TS, k, i, j, off)}; }\n`);
    c += each(n, TS, (k, i, j) => `    if (${ok(k, i, j)}${j} == p) { pcol[${i}] = ${at(n, TS, k, i, j, off)}; }\n`);
    c += `    workgroupBarrier();\n    let d = cinv(prow[p]);\n`;
    // one formula for every element, y = x - pc_i pr_j, with the pivot
    // row's pc = 1 - d and the pivot column's pr = a_pp + 1
    for (let u = 0; u < B; u++) {
      c += `    let pr${u} = prow[l.x + ${TS * u}u] + select(vec2<f32>(0.0), vec2<f32>(1.0, 0.0), l.x + ${TS * u}u == p);\n`;
      c += `    let pc${u} = select(cmul(pcol[l.y + ${TS * u}u], d), vec2<f32>(1.0, 0.0) - d, l.y + ${TS * u}u == p);\n`;
    }
    c += each(n, TS, (k, i, j, u, v) => (inReg(n, TS, k)
      ? `    a${k} -= cmul(pc${u}, pr${v});\n`
      : `    if (${i} < NN && ${j} < NN) { let q = ${off} + ${i} * NN + ${j}; M[q] -= cmul(pc${u}, pr${v}); }\n`));
    c += `    workgroupBarrier();\n  }\n`;
    return c;
  };
  const SRC = {
    // task: one matrix offset per workgroup
    inv: (n, TS) => head(n, TS) + gjShared(n, TS) + /* wgsl */`
@compute @workgroup_size(TS, TS)
fn main(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let off = T[w.x + w.y * 65535u];
${decl(n, TS)}${each(n, TS, (k, i, j) => (inReg(n, TS, k) ? `  if (${i} < NN && ${j} < NN) { a${k} = M[off + ${i} * NN + ${j}]; }\n` : ''))}
${gj(n, TS, 'off')}
${each(n, TS, (k, i, j) => (inReg(n, TS, k) ? `  if (${i} < NN && ${j} < NN) { M[off + ${i} * NN + ${j}] = a${k}; }\n` : ''))}
}`,
    // C (n x nc) = C0 + sum_t s_t op(A_t) diag(c_t) op(B_t), 16 x 16 tiles;
    // task of 16 u32: c, c0, nc, nt, then per term a, ta, b, tb, s, bs
    // (s: 1 = minus; bs: Pst offset of the row scaling c_t, or NONE)
    mm: (n, TS) => head(n, TS) + /* wgsl */`
var<workgroup> As: array<vec2<f32>, 256>;
var<workgroup> Bs: array<vec2<f32>, 256>;
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let tb = 16u * w.z;
  let nc = T[tb + 2u];
  if (w.x * 16u >= nc) { return; }
  let i = w.y * 16u + l.y; let jc = w.x * 16u + l.x;
  let nt = T[tb + 3u];
  var acc = vec2<f32>(0.0);
  for (var t = 0u; t < nt; t++) {
    let q = tb + 4u + 6u * t;
    let a = T[q]; let ta = T[q + 1u]; let b = T[q + 2u]; let tbb = T[q + 3u]; let bs = T[q + 5u];
    var part = vec2<f32>(0.0);
    for (var k0 = 0u; k0 < NN; k0 += 16u) {
      let ka = k0 + l.x;
      var av = vec2<f32>(0.0);
      if (i < NN && ka < NN) { av = M[a + select(i * NN + ka, ka * NN + i, ta == 1u)]; }
      As[l.y * 16u + l.x] = av;
      let kb = k0 + l.y;
      var bv = vec2<f32>(0.0);
      if (kb < NN && jc < nc) {
        bv = M[b + select(kb * nc + jc, jc * NN + kb, tbb == 1u)];
        if (bs != NONE) { bv = cmul(bv, Pst[bs + kb]); }
      }
      Bs[l.y * 16u + l.x] = bv;
      workgroupBarrier();
      for (var kk = 0u; kk < 16u; kk++) { part += cmul(As[l.y * 16u + kk], Bs[kk * 16u + l.x]); }
      workgroupBarrier();
    }
    acc += select(part, -part, T[q + 4u] == 1u);
  }
  if (i < NN && jc < nc) {
    let c0 = T[tb + 1u];
    var v = acc;
    if (c0 != NONE) { v += M[c0 + i * nc + jc]; }
    M[T[tb] + i * nc + jc] = v;
  }
}`,
    // the same with 32 x 32 tiles, 2 x 2 outputs per thread (rows l.y and
    // l.y + 16, columns l.x and l.x + 16): half the workgroup-memory traffic
    // per multiply-add, for the n x n products
    mm32: (n, TS) => head(n, TS) + /* wgsl */`
var<workgroup> As: array<vec2<f32>, 512>;
var<workgroup> Bs: array<vec2<f32>, 512>;
fn ldA(a: u32, ta: u32, i: u32, k: u32) -> vec2<f32> {
  if (i >= NN || k >= NN) { return vec2<f32>(0.0); }
  return M[a + select(i * NN + k, k * NN + i, ta == 1u)];
}
fn ldB(b: u32, tb: u32, bs: u32, k: u32, j: u32, nc: u32) -> vec2<f32> {
  if (k >= NN || j >= nc) { return vec2<f32>(0.0); }
  var v = M[b + select(k * nc + j, j * NN + k, tb == 1u)];
  if (bs != NONE) { v = cmul(v, Pst[bs + k]); }
  return v;
}
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let tb = 16u * w.z;
  let nc = T[tb + 2u];
  if (w.x * 32u >= nc) { return; }
  let i0 = w.y * 32u + l.y; let i1 = i0 + 16u;
  let j0 = w.x * 32u + l.x; let j1 = j0 + 16u;
  let nt = T[tb + 3u];
  var c00 = vec2<f32>(0.0); var c01 = vec2<f32>(0.0); var c10 = vec2<f32>(0.0); var c11 = vec2<f32>(0.0);
  for (var t = 0u; t < nt; t++) {
    let q = tb + 4u + 6u * t;
    let a = T[q]; let ta = T[q + 1u]; let b = T[q + 2u]; let tbb = T[q + 3u]; let bs = T[q + 5u];
    var p00 = vec2<f32>(0.0); var p01 = vec2<f32>(0.0); var p10 = vec2<f32>(0.0); var p11 = vec2<f32>(0.0);
    for (var k0 = 0u; k0 < NN; k0 += 16u) {
      As[l.y * 16u + l.x] = ldA(a, ta, i0, k0 + l.x);
      As[(l.y + 16u) * 16u + l.x] = ldA(a, ta, i1, k0 + l.x);
      Bs[l.y * 32u + l.x] = ldB(b, tbb, bs, k0 + l.y, j0, nc);
      Bs[l.y * 32u + l.x + 16u] = ldB(b, tbb, bs, k0 + l.y, j1, nc);
      workgroupBarrier();
      for (var kk = 0u; kk < 16u; kk++) {
        let a0 = As[l.y * 16u + kk]; let a1 = As[(l.y + 16u) * 16u + kk];
        let b0 = Bs[kk * 32u + l.x]; let b1 = Bs[kk * 32u + l.x + 16u];
        p00 += cmul(a0, b0); p01 += cmul(a0, b1); p10 += cmul(a1, b0); p11 += cmul(a1, b1);
      }
      workgroupBarrier();
    }
    if (T[q + 4u] == 1u) { p00 = -p00; p01 = -p01; p10 = -p10; p11 = -p11; }
    c00 += p00; c01 += p01; c10 += p10; c11 += p11;
  }
  let C = T[tb]; let c0 = T[tb + 1u];
  if (i0 < NN && j0 < nc) { var v = c00; if (c0 != NONE) { v += M[c0 + i0 * nc + j0]; } M[C + i0 * nc + j0] = v; }
  if (i0 < NN && j1 < nc) { var v = c01; if (c0 != NONE) { v += M[c0 + i0 * nc + j1]; } M[C + i0 * nc + j1] = v; }
  if (i1 < NN && j0 < nc) { var v = c10; if (c0 != NONE) { v += M[c0 + i1 * nc + j0]; } M[C + i1 * nc + j0] = v; }
  if (i1 < NN && j1 < nc) { var v = c11; if (c0 != NONE) { v += M[c0 + i1 * nc + j1]; } M[C + i1 * nc + j1] = v; }
}`,
    // per job slot (w.y): the design blocks D_t (T_t minus the exterior
    // Schur complements at both ends) and the condensed right-hand sides.
    // Info (16 u32): lam, eps, D, -, G, X, Y, SL, SR, pst, H, XP
    fill: (n, TS) => head(n, TS) + /* wgsl */`
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let ib = 16u * gid.y;
  let eb = T[ib + 1u]; let D = T[ib + 2u]; let G = T[ib + 4u];
  let Y = T[ib + 6u]; let SL = T[ib + 7u]; let SR = T[ib + 8u]; let pb = T[ib + 9u];
  let n2 = NN * NN; let m = P.m; let c1 = P.c1; let c2 = P.c2;
  let e = gid.x;
  if (e < m * n2) {
    let t = e / n2; let r = e - t * n2; let p = r / NN; let q = r - p * NN;
    let i = c1 + t;
    var v = tij(pb, eb, i, p, q);
    if (t == 0u) { v -= cmul(cmul(cxk(pb, p + (c1 - 1u) * NN), M[SL + (c1 - 1u) * n2 + r]), cxk(pb, q + (c1 - 1u) * NN)); }
    if (t == m - 1u) { v -= cmul(cmul(cxk(pb, p + (c2 - 1u) * NN), M[SR + r]), cxk(pb, q + (c2 - 1u) * NN)); }
    M[D + e] = v;
  }
  if (e < m * NN * P.R) { M[G + e] = M[Y + c1 * NN * P.R + e]; }
}`,
    // the first reduction level, where the couplings are still diagonal
    // (Up_t = C_{c1+t}): elementwise updates of each surviving block e from
    // the inverses of its neighbours jl, jr. Task (16 u32): D_e, Dinv_jl,
    // Dinv_jr, Up'_e, G_e, xg_jl, xg_jr, and the cx columns c_jl, c_e, c_jr
    // (Pst offsets); NONE where a neighbour is missing.
    //   D_e -= C_jl Dinv_jl C_jl + C_e Dinv_jr C_e,  Up'_e = -C_e Dinv_jr C_jr
    //   G_e -= C_jl xg_jl + C_e xg_jr
    lv1: (n, TS) => head(n, TS) + /* wgsl */`
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let tb = 16u * gid.y;
  let D = T[tb]; let Jl = T[tb + 1u]; let Jr = T[tb + 2u]; let U = T[tb + 3u]; let G = T[tb + 4u];
  let gl = T[tb + 5u]; let gr = T[tb + 6u]; let cl = T[tb + 7u]; let ce = T[tb + 8u]; let cr = T[tb + 9u];
  let e = gid.x;
  if (D != NONE && e < NN * NN) {
    let p = e / NN; let q = e - p * NN;
    var v = M[D + e];
    if (Jl != NONE) { v -= cmul(cmul(Pst[cl + p], M[Jl + e]), Pst[cl + q]); }
    if (Jr != NONE) {
      let x = cmul(Pst[ce + p], M[Jr + e]);
      v -= cmul(x, Pst[ce + q]);
      if (U != NONE) { M[U + e] = -cmul(x, Pst[cr + q]); }
    }
    M[D + e] = v;
  }
  let nR = NN * P.R;
  if (e < nR) {
    let p = e / P.R;
    var g = M[G + e];
    if (gl != NONE) { g -= cmul(Pst[cl + p], M[gl + e]); }
    if (gr != NONE) { g -= cmul(Pst[ce + p], M[gr + e]); }
    M[G + e] = g;
  }
}`,
    // refinement, per job slot (gid.y): the residual of the design system,
    // G_t = Y_t - T_t X_t - C_{t-1} X_{t-1} - C_t X_{t+1}, plus the exterior
    // terms C W at the end blocks (W = S^-1 C X there, from an mm step).
    resid: (n, TS) => head(n, TS) + /* wgsl */`
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let ib = 16u * gid.y;
  let eb = T[ib + 1u]; let G = T[ib + 4u]; let X = T[ib + 5u]; let Y = T[ib + 6u]; let pb = T[ib + 9u]; let W = T[ib + 13u];
  let R = P.R; let nR = NN * R; let m = P.m; let N = P.N;
  let e = gid.x;
  if (e >= m * nR) { return; }
  let t = e / nR; let rr = e - t * nR; let p = rr / R;
  let i = P.c1 + t; let k = p + i * NN; let xb = X + i * nR;
  var v = M[Y + i * nR + rr] - cmul(Pst[pb + k] + Pst[pb + N + k] * E[eb + k], M[xb + rr]);
  if (p + 1u < NN) { v -= cmul(Pst[pb + 3u * N + k], M[xb + rr + R]); }
  if (p > 0u) { v -= cmul(Pst[pb + 3u * N + k - 1u], M[xb + rr - R]); }
  if (t > 0u) { v -= cmul(cxk(pb, k - NN), M[xb - nR + rr]); }
  if (t + 1u < m) { v -= cmul(cxk(pb, k), M[xb + nR + rr]); }
  if (t == 0u) { v += cmul(cxk(pb, p + (P.c1 - 1u) * NN), M[W + rr]); }
  if (t + 1u == m) { v += cmul(cxk(pb, p + (P.c2 - 1u) * NN), M[W + nR + rr]); }
  M[G + t * nR + rr] = v;
}`,
    // refinement: X (design columns) += the correction Dl
    addx: (n, TS) => head(n, TS) + /* wgsl */`
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let ib = 16u * gid.y;
  let X = T[ib + 5u]; let Dl = T[ib + 12u];
  let nR = NN * P.R;
  if (gid.x < P.m * nR) { M[X + P.c1 * nR + gid.x] += M[Dl + gid.x]; }
}`,
    // per job slot: the fields one right-hand side after the other,
    // O[r N + k] = X[k R + r], for the readback
    outx: (n, TS) => head(n, TS) + /* wgsl */`
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let ib = 16u * gid.y;
  let X = T[ib + 5u]; let O = T[ib + 14u];
  let R = P.R; let e = gid.x;
  if (e < P.N * R) { let k = e / R; M[O + (e - k * R) * P.N + k] = M[X + e]; }
}`,
    // once per wavelength (w.y), w.x = side: the exterior block LDL^T.
    // Left: S_i = T_i - C_{i-1} S_{i-1}^-1 C_{i-1}, i = 0 .. c1-1, each
    // inverse stored at SL + i n2. Right: from nx-1 down to c2, at
    // SR + (i - c2) n2. S_{i-1}^-1 stays in registers for the next column.
    extS: (n, TS) => head(n, TS) + gjShared(n, TS) + /* wgsl */`
@compute @workgroup_size(TS, TS)
fn main(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let ib = 16u * w.y;
  let eb = T[ib + 1u]; let SL = T[ib + 7u]; let SR = T[ib + 8u]; let pb = T[ib + 9u];
  let n2 = NN * NN;
  let left = w.x == 0u;
  let cnt = select(P.nx - P.c2, P.c1, left);
${decl(n, TS)}
  for (var s = 0u; s < cnt; s++) {
    let i = select(P.nx - 1u - s, s, left);
    let S = select(SR + (i - P.c2) * n2, SL + i * n2, left);
    let ci = select(i, i - 1u, left);     // coupling column toward the previous one
    let Sp = select(S + n2, S - n2, left);  // the previous column's inverse (elements not in registers)
${each(n, TS, (k, p, q) => `    if (${p} < NN && ${q} < NN) { var x = tij(pb, eb, i, ${p}, ${q}); if (s > 0u) { x -= cmul(cmul(cxk(pb, ${p} + ci * NN), ${at(n, TS, k, p, q, 'Sp')}), cxk(pb, ${q} + ci * NN)); } ${at(n, TS, k, p, q, 'S')} = x; }\n`)}
${gj(n, TS, 'S')}
${each(n, TS, (k, p, q) => (inReg(n, TS, k) ? `    if (${p} < NN && ${q} < NN) { M[S + ${p} * NN + ${q}] = a${k}; }\n` : ''))}
  }
}`,
    // once per wavelength, after extS: condense the right-hand sides.
    // Left: Y_{i+1} -= C_i S_i^-1 Y_i, i = 0 .. c1-1 (the last one lands on
    // the first design column); right: Y_{i-1} -= C_{i-1} S_i^-1 Y_i, i =
    // nx-1 .. c2. The running Y column is kept in workgroup memory.
    extY: (n, TS) => head(n, TS) + /* wgsl */`
var<workgroup> yv: array<vec2<f32>, ${RMAX * NMAX}>;
@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
  let ib = 16u * w.y;
  let Y = T[ib + 6u]; let SL = T[ib + 7u]; let SR = T[ib + 8u]; let pb = T[ib + 9u];
  let n2 = NN * NN; let R = P.R; let nR = NN * R;
  let left = w.x == 0u;
  let cnt = select(P.nx - P.c2, P.c1, left);
  let i0 = select(P.nx - 1u, 0u, left);
  for (var e = tid; e < nR; e += WG) { yv[e] = M[Y + i0 * nR + e]; }
  for (var s = 0u; s < cnt; s++) {
    let i = select(P.nx - 1u - s, s, left);
    let S = select(SR + (i - P.c2) * n2, SL + i * n2, left);
    let j = select(i - 1u, i + 1u, left);
    let cj = select(j, i, left);
    workgroupBarrier();
    var nv: array<vec2<f32>, ${RMAX * NMAX / WG}>;
    for (var u = 0u; u < ${RMAX * NMAX / WG}u; u++) {
      let e = tid + WG * u;
      if (e < nR) {
        let p = e / R; let r = e - p * R;
        var acc = vec2<f32>(0.0);
        for (var q = 0u; q < NN; q++) { acc += cmul(M[S + q * NN + p], yv[q * R + r]); }   // S^-1 is symmetric: coalesced reads
        nv[u] = M[Y + j * nR + e] - cmul(cxk(pb, p + cj * NN), acc);
      }
    }
    workgroupBarrier();
    for (var u = 0u; u < ${RMAX * NMAX / WG}u; u++) {
      let e = tid + WG * u;
      if (e < nR) { yv[e] = nv[u]; M[Y + j * nR + e] = nv[u]; }
    }
  }
}`,
    // per job slot (w.y), w.x = side: back substitution into the exterior.
    // Left, i = c1-1 .. 0: X_i = S_i^-1 (Y_i - C_i X_{i+1}); right, i = c2 ..
    // nx-1: X_i = S_i^-1 (Y_i - C_{i-1} X_{i-1}). The bracket is kept in
    // workgroup memory.
    back: (n, TS) => head(n, TS) + /* wgsl */`
var<workgroup> tv: array<vec2<f32>, ${RMAX * NMAX}>;
@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
  let ib = 16u * w.y;
  let X = T[ib + 5u]; let Y = T[ib + 6u]; let SL = T[ib + 7u]; let SR = T[ib + 8u]; let pb = T[ib + 9u];
  let n2 = NN * NN; let R = P.R; let nR = NN * R;
  let left = w.x == 0u;
  let cnt = select(P.nx - P.c2, P.c1, left);
  // the design column next to the exterior, solved by earlier dispatches
  let i1 = select(P.c2, P.c1 - 1u, left);
  let x0 = select(P.c2 - 1u, P.c1, left);
  let c0 = select(P.c2 - 1u, P.c1 - 1u, left);
  for (var e = tid; e < nR; e += WG) { tv[e] = M[Y + i1 * nR + e] - cmul(cxk(pb, e / R + c0 * NN), M[X + x0 * nR + e]); }
  for (var s = 0u; s < cnt; s++) {
    let i = select(P.c2 + s, P.c1 - 1u - s, left);
    let S = select(SR + (i - P.c2) * n2, SL + i * n2, left);
    let inext = select(i + 1u, i - 1u, left);           // the next column outward
    let cn = select(i, i - 1u, left);                    // its coupling to i
    workgroupBarrier();
    var nv: array<vec2<f32>, ${RMAX * NMAX / WG}>;
    for (var u = 0u; u < ${RMAX * NMAX / WG}u; u++) {
      let e = tid + WG * u;
      if (e < nR) {
        let p = e / R; let r = e - p * R;
        var acc = vec2<f32>(0.0);
        for (var q = 0u; q < NN; q++) { acc += cmul(M[S + q * NN + p], tv[q * R + r]); }   // S^-1 is symmetric: coalesced reads
        nv[u] = acc;
        M[X + i * nR + e] = acc;
      }
    }
    workgroupBarrier();
    if (s + 1u < cnt) {
      for (var u = 0u; u < ${RMAX * NMAX / WG}u; u++) {
        let e = tid + WG * u;
        if (e < nR) { tv[e] = M[Y + inext * nR + e] - cmul(cxk(pb, e / R + cn * NN), nv[u]); }
      }
    }
  }
}`,
  };

  // tile side of the inverses: 24 (fastest measured) when registers hold the whole
  // matrix, else the one with the fewest elements in storage
  function tileSide(n) {
    const ts = [24, 32, 16].filter(t => t * t <= K.maxInv);
    const fit = ts.find(t => nReg(n, t) >= Math.ceil(n / t) ** 2);
    if (fit) return fit;
    const spill = t => t * t * (Math.ceil(n / t) ** 2 - nReg(n, t));
    return ts.reduce((a, b) => (spill(b) < spill(a) ? b : a));
  }
  FDFD.gpuTileSide = n => tileSide(n);

  // pipelines specialized for column height n (compiled once per n)
  FDFD._src = (k, n, TS) => SRC[k](n, TS || tileSide(n));
  async function kernels(n) {
    if (K.byN.has(n)) return K.byN.get(n);
    const p = (async () => {
      // tile side of the register-held inverses: 16 x 16 threads up to n = 112
      const TS = globalThis.__TS || tileSide(n);
      // all kernels at once: the browser compiles async pipelines in parallel
      const pipes = {};
      await Promise.all(Object.keys(SRC).map(async k => {
        const module = dev.createShaderModule({ code: SRC[k](n, TS) });
        if (module.getCompilationInfo) {
          const info = await module.getCompilationInfo();
          const errs = info.messages.filter(m => m.type === 'error');
          if (errs.length) throw new Error('FDFD webgpu: ' + k + ': ' + errs.map(m => m.lineNum + ': ' + m.message).join('; '));
        }
        pipes[k] = await dev.createComputePipelineAsync({ layout: K.pl, compute: { module, entryPoint: 'main' } });
      }));
      return pipes;
    })();
    K.byN.set(n, p);
    p.catch(() => K.byN.delete(n));
    return p;
  }

  // compile the kernels for column height n ahead of use (resolves when done)
  FDFD.gpuCompile = n => (K ? kernels(n).then(() => true) : Promise.resolve(false));

  FDFD.initWebGPU = () => {
    if (dev) return Promise.resolve(true);
    if (initP) return initP;
    initP = (async () => {
      const gpu = typeof navigator !== 'undefined' && navigator.gpu;
      if (!gpu) { FDFD.gpuError = 'WebGPU is not available here (navigator.gpu missing)'; return false; }
      // (some platforms answer null to a power preference they cannot honor)
      const ad = await gpu.requestAdapter({ powerPreference: 'high-performance' }) || await gpu.requestAdapter();
      if (!ad) { FDFD.gpuError = 'no WebGPU adapter (GPU blocked or unsupported)'; return false; }
      // a software adapter (SwiftShader) runs on the CPU, slower than wasm32
      if (ad.isFallbackAdapter || (ad.info && ad.info.isFallbackAdapter)) { FDFD.gpuError = 'only a software WebGPU adapter (no GPU access)'; return false; }
      const lim = ad.limits, ai = ad.info || {};     // (info: read before requestDevice)
      const info = { vendor: ai.vendor, description: ai.description, architecture: ai.architecture };
      const maxInv = Math.min(lim.maxComputeInvocationsPerWorkgroup, 1024);
      // timestamps: for FDFD.gpuProfile (solve() then reports gpuMs)
      const feats = ad.features && ad.features.has('timestamp-query') ? ['timestamp-query'] : [];
      const d = await ad.requestDevice({
        requiredFeatures: feats,
        requiredLimits: {
          maxStorageBufferBindingSize: Math.min(lim.maxStorageBufferBindingSize, 2 ** 31 - 4),
          maxBufferSize: Math.min(lim.maxBufferSize, 2 ** 31 - 4),
          maxComputeWorkgroupStorageSize: Math.max(16384, Math.min(lim.maxComputeWorkgroupStorageSize, 32768)),
          maxComputeInvocationsPerWorkgroup: maxInv,
          maxComputeWorkgroupSizeX: Math.min(lim.maxComputeWorkgroupSizeX, 1024),
          maxComputeWorkgroupSizeY: Math.min(lim.maxComputeWorkgroupSizeY, 1024),
        },
      });
      const layout = d.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
          { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
          { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        ],
      });
      K = { layout, pl: d.createPipelineLayout({ bindGroupLayouts: [layout] }), byN: new Map(), maxInv: d.limits.maxComputeInvocationsPerWorkgroup };
      dev = d;
      FDFD.gpuInfo = info;
      d.lost.then(() => { if (dev === d) { dev = null; K = null; initP = null; } });
      return true;
    })().catch(e => { initP = null; FDFD.gpuError = String(e && e.message || e); return false; });
    return initP;
  };


  // ------------------------------------------------------------- solver
  // probs: one Problem per wavelength (same grid); design columns [c1, c2);
  // rhs[l]: the fixed right-hand sides of problem l (Float64Array 2N each);
  // maxSlots: most jobs per solve().
  class GpuSolver {
    constructor(probs, c1, c2, rhs, maxSlots) {
      if (!dev) throw new Error('FDFD webgpu: call initWebGPU first');
      const p0 = probs[0], n = p0.ny, nx = p0.nx, N = p0.N, m = c2 - c1;
      if (c1 < 1 || c2 > nx - 1 || m < 2) throw new Error('GpuSolver: need 1 <= c1, c2 <= nx - 1, c2 - c1 >= 2');
      if (n > NMAX) throw new Error('GpuSolver: ny > ' + NMAX);
      if (K.maxInv < 1024 && n > 160) throw new Error('GpuSolver: ny too large for this device');
      const R = Math.max(...rhs.map(r => r.length));
      if (R > RMAX || n * R > RMAX * NMAX) throw new Error('GpuSolver: too many right-hand sides');
      Object.assign(this, { probs, c1, c2, n, nx, N, m, R, n2: n * n, nl: probs.length, maxSlots });
      const n2 = n * n, nR = n * R;
      // M layout (vec2 units): an identity block I; per wavelength the
      // exterior inverses SL, SR, the condensed right-hand sides Y, the
      // exterior transfer matrices H and particular solutions XP; per slot
      // D, UA, UB, XR, G, X
      let off = 0;
      const take = len => { const o = off; off += len; return o; };
      this.I = take(n2);
      const ne = c1 + nx - c2;
      this.lam = probs.map(() => ({ SL: take(c1 * n2), SR: take((nx - c2) * n2), Y: take(nx * nR), H: take(ne * n2), XP: take(nx * nR) }));
      this.rec = 2 * n2 + nR;                  // XL, XU, xg of an eliminated block
      this.slots = [];
      for (let s = 0; s < maxSlots; s++) {
        this.slots.push({ D: take(m * n2), UA: take(m * n2), UB: take(m * n2), XR: take(m * this.rec), G: take(m * nR), X: take(nx * nR), Dl: take(m * nR), W: take(2 * nR), O: take(R * N) });
      }
      this.Mlen = off;
      if (8 * off > dev.limits.maxStorageBufferBindingSize) throw new Error('GpuSolver: problem too large for the GPU buffer limit');
      const B = (size, usage) => dev.createBuffer({ size: Math.max(16, Math.ceil(size / 16) * 16), usage });
      const S = GPUBufferUsage;
      this.M = B(8 * off, S.STORAGE | S.COPY_SRC | S.COPY_DST);
      this.Pst = B(8 * 4 * N * this.nl, S.STORAGE | S.COPY_DST);
      this.E = B(4 * N * (maxSlots + 1), S.STORAGE | S.COPY_DST);
      this.Pu = B(32, S.UNIFORM | S.COPY_DST);
      dev.queue.writeBuffer(this.Pu, 0, new Uint32Array([n, m, nx, c1, c2, R, N, n2]));
      const pst = new Float32Array(8 * N * this.nl);
      probs.forEach((p, l) => { pst.set(p.base, 8 * N * l); pst.set(p.w, 8 * N * l + 2 * N); pst.set(p.cx, 8 * N * l + 4 * N); pst.set(p.cy, 8 * N * l + 6 * N); });
      dev.queue.writeBuffer(this.Pst, 0, pst);
      // the right-hand sides, column blocks of n x R: Y[(i n + j) R + r] = f_r[k = j + i n]
      for (let l = 0; l < this.nl; l++) {
        const y = new Float32Array(2 * nx * nR);
        rhs[l].forEach((f, r) => { for (let k = 0; k < N; k++) { y[2 * (k * R + r)] = f[2 * k]; y[2 * (k * R + r) + 1] = f[2 * k + 1]; } });
        dev.queue.writeBuffer(this.M, 8 * this.lam[l].Y, y);
      }
      const eye = new Float32Array(2 * n2);
      for (let j = 0; j < n; j++) eye[2 * (j * n + j)] = 1;
      dev.queue.writeBuffer(this.M, 8 * this.I, eye);
      this.rhs = rhs;
      this.nrhs = rhs.map(r => r.length);
      this.plans = new Map();
      this.refine = 1;                         // refinement steps in every solve (see _plan)
      this.refineTol = 1e-3;                   // more steps while a correction is larger (relative;
                                               // the error after a step is about its square)
      this.maxRefine = 12;
      this.badTol = 1e-2;                      // a last correction above this: the job is bad
      this.staging = [];
      this.ready = false;
    }

    // info record (16 u32) of slot s running wavelength l; slot -1: init
    _info(s, l) {
      const L = this.lam[l], st = s >= 0 ? this.slots[s] : {}, N = this.N;
      return [l, N * (s + 1), st.D || 0, 0, st.G || 0, s >= 0 ? st.X : L.XP, L.Y, L.SL, L.SR, 4 * N * l, L.H, L.XP, st.Dl || 0, st.W || 0, st.O || 0, 0];
    }
    // offsets: Pst of cx column i of wavelength l; H of exterior column i
    _cx(l, i) { return 4 * this.N * l + 2 * this.N + i * this.n; }
    _H(l, i) { return this.lam[l].H + (i < this.c1 ? i : i - this.c2 + this.c1) * this.n2; }
    _mmTask(c, c0, nc, terms) {
      const t = [c, c0 == null ? NONE : c0, nc, terms.length];
      for (const [a, ta, b, tb, s, bs] of terms) t.push(a, ta, b, tb, s, bs == null ? NONE : bs);
      while (t.length < 16) t.push(0);
      return t;
    }
    // tasks with nc up to 16 (right-hand sides) on 16 x 16 tiles, wider on 32 x 32
    _mmStep(steps, tasks, nc) {
      if (!tasks.length) return;
      const t = nc > 16 ? 32 : 16;
      steps.push({ p: t === 32 ? 'mm32' : 'mm', bg: this._bind(tasks.flat()), d: [Math.ceil(nc / t), Math.ceil(this.n / t), tasks.length] });
    }
    _bind(tasks) {
      const a = new Uint32Array(Math.max(16, tasks.length));
      a.set(tasks);
      const buf = dev.createBuffer({ size: a.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      dev.queue.writeBuffer(buf, 0, a);
      return dev.createBindGroup({
        layout: K.layout,
        entries: [
          { binding: 0, resource: { buffer: this.M } }, { binding: 1, resource: { buffer: buf } },
          { binding: 2, resource: { buffer: this.Pst } }, { binding: 3, resource: { buffer: this.E } },
          { binding: 4, resource: { buffer: this.Pu } },
        ],
      });
    }

    // exterior factorization and right-hand side condensation, from eps
    // (only the exterior columns are read)
    async init(eps) {
      this.pipes = await kernels(this.n);
      dev.queue.writeBuffer(this.E, 0, Float32Array.from(eps));
      const info = [];
      for (let l = 0; l < this.nl; l++) info.push(...this._info(-1, l));
      const bg = this._bind(info), steps = [];
      steps.push({ p: 'extS', bg, d: [2, this.nl] }, { p: 'extY', bg, d: [2, this.nl] });
      // particular exterior solutions XP: back substitution from a zero design
      steps.push({ p: 'back', bg, d: [2, this.nl] });
      // transfer matrices: left H_i = -S_i^-1 C_i H_{i+1} (H_c1 = I), right
      // H_i = -S_i^-1 C_{i-1} H_{i-1} (H_{c2-1} = I), one column per dispatch
      const { c1, c2, nx, n2, n } = this;
      for (let s = 0; s < Math.max(c1, nx - c2); s++) {
        const tasks = [];
        for (let l = 0; l < this.nl; l++) {
          const L = this.lam[l];
          if (s < c1) {
            const i = c1 - 1 - s;
            tasks.push(this._mmTask(this._H(l, i), null, n, [[L.SL + i * n2, 0, s ? this._H(l, i + 1) : this.I, 0, 1, this._cx(l, i)]]));
          }
          if (s < nx - c2) {
            const i = c2 + s;
            tasks.push(this._mmTask(this._H(l, i), null, n, [[L.SR + (i - c2) * n2, 0, s ? this._H(l, i - 1) : this.I, 0, 1, this._cx(l, i - 1)]]));
          }
        }
        this._mmStep(steps, tasks, n);
      }
      const enc = dev.createCommandEncoder(), pass = enc.beginComputePass();
      for (const st of steps) { pass.setPipeline(this.pipes[st.p]); pass.setBindGroup(0, st.bg); pass.dispatchWorkgroups(...st.d); }
      pass.end();
      dev.queue.submit([enc.finish()]);
      await dev.queue.onSubmittedWorkDone();
      this.ready = true;
    }

    // the dispatch list for a job pattern (the wavelength of each slot)
    _plan(key, lams) {
      let pl = this.plans.get(key);
      if (pl) return pl;
      const { n, n2, m, R, nR, rec } = Object.assign({ nR: this.n * this.R }, this);
      const ns = lams.length, steps = [];
      const info = [];
      lams.forEach((l, s) => info.push(...this._info(s, l)));
      const bInfo = this._bind(info);
      steps.push({ p: 'fill', bg: bInfo, d: [Math.ceil(m * n2 / WG), ns] });
      const mmTask = this._mmTask.bind(this), mmStep = (tasks, nc) => this._mmStep(steps, tasks, nc);
      const invStep = offs => {
        if (offs.length) steps.push({ p: 'inv', bg: this._bind(offs), d: [Math.min(offs.length, 65535), Math.ceil(offs.length / 65535)] });
      };
      const sl = this.slots.slice(0, ns), c1 = this.c1, NO = NONE;
      const XL = (st, t) => st.XR + t * rec, XU = (st, t) => st.XR + t * rec + n2, XG = (st, t) => st.XR + t * rec + 2 * n2;
      const Dm = (st, t) => st.D + t * n2, Gv = (st, t) => st.G + t * nR, Xv = (st, t) => st.X + (c1 + t) * nR;
      const Dv = (st, t) => st.Dl + t * nR;
      const cx = (s, t) => this._cx(lams[s], c1 + t);
      const lvUpd = rows => { if (rows.length) steps.push({ p: 'lv1', bg: this._bind(rows.flat()), d: [Math.ceil(n2 / WG), rows.length] }); };
      const lvRow = (...a) => { while (a.length < 16) a.push(0); return a; };
      // the reduction schedule: per level the eliminated blocks (j, a, b)
      // and the survivors (e, jl, jr, whether jr has a right neighbour)
      const levels = [];
      let cur = Array.from({ length: m }, (_, t) => t);
      while (cur.length > 1) {
        const el = [], sv = [];
        for (let q = 1; q < cur.length; q += 2) el.push([cur[q], cur[q - 1], q + 1 < cur.length ? cur[q + 1] : null]);
        for (let q = 0; q < cur.length; q += 2) sv.push([cur[q], q > 0 ? cur[q - 1] : null, q + 1 < cur.length ? cur[q + 1] : null, q + 2 < cur.length]);
        levels.push({ el, sv });
        cur = cur.filter((_, q) => q % 2 === 0);
      }
      const last = cur[0];
      // back substitution of level k into the vectors V (Xv, or Dv for a correction)
      const backSub = V => {
        for (let k = levels.length - 1; k >= 0; k--) {
          const tasks = [];
          sl.forEach((st, s) => {
            for (const [j, a, b] of levels[k].el) {
              // level 0: x_j = xg_j - Dinv_j C_a x_a - Dinv_j C_j x_b; above: XL_j, XU_j
              const tb = k === 0 ? [[Dm(st, j), 0, V(st, a), 0, 1, cx(s, a)]] : [[XL(st, j), 0, V(st, a), 0, 1]];
              if (b != null) tb.push(k === 0 ? [Dm(st, j), 0, V(st, b), 0, 1, cx(s, j)] : [XU(st, j), 0, V(st, b), 0, 1]);
              tasks.push(mmTask(V(st, j), XG(st, j), R, tb));
            }
          });
          mmStep(tasks, R);
        }
      };
      // the solve: matrices and right-hand sides together
      levels.forEach(({ el, sv }, k) => {
        const inv = [], m1 = [], m2 = [], rows = [];
        const up = k % 2 ? 'UB' : 'UA', other = k % 2 ? 'UA' : 'UB';
        const U = (st, t) => st[up] + t * n2, U2 = (st, t) => st[other] + t * n2;
        sl.forEach((st, s) => {
          for (const [j, a, b] of el) {
            inv.push(Dm(st, j));
            m1.push(mmTask(XG(st, j), null, R, [[Dm(st, j), 0, Gv(st, j), 0, 0]]));
            if (k > 0) {
              m1.push(mmTask(XL(st, j), null, n, [[Dm(st, j), 0, U(st, a), 1, 0]]));
              if (b != null) m1.push(mmTask(XU(st, j), null, n, [[Dm(st, j), 0, U(st, j), 0, 0]]));
            }
          }
          for (const [e, jl, jr, more] of sv) {
            if (k === 0) {
              // the couplings are still diagonal: elementwise updates
              rows.push(lvRow(Dm(st, e), jl != null ? Dm(st, jl) : NO, jr != null ? Dm(st, jr) : NO,
                jr != null && more ? U2(st, e) : NO, Gv(st, e), jl != null ? XG(st, jl) : NO, jr != null ? XG(st, jr) : NO,
                jl != null ? cx(s, jl) : 0, cx(s, e), jr != null && more ? cx(s, jr) : 0));
              continue;
            }
            const td = [], tg = [];
            if (jl != null) { td.push([U(st, jl), 1, XU(st, jl), 0, 1]); tg.push([U(st, jl), 1, XG(st, jl), 0, 1]); }
            if (jr != null) { td.push([U(st, e), 0, XL(st, jr), 0, 1]); tg.push([U(st, e), 0, XG(st, jr), 0, 1]); }
            if (td.length) { m2.push(mmTask(Dm(st, e), Dm(st, e), n, td)); m2.push(mmTask(Gv(st, e), Gv(st, e), R, tg)); }
            if (jr != null && more) m2.push(mmTask(U2(st, e), null, n, [[U(st, e), 0, XU(st, jr), 0, 1]]));
          }
        });
        invStep(inv);
        mmStep(m1, k > 0 ? n : R);
        if (k === 0) lvUpd(rows); else mmStep(m2, n);
      });
      invStep(sl.map(st => Dm(st, last)));
      mmStep(sl.map(st => mmTask(Xv(st, last), null, R, [[Dm(st, last), 0, Gv(st, last), 0, 0]])), R);
      backSub(Xv);
      // Iterative refinement (f32 residual). Cyclic reduction eliminates
      // interior chunks of columns between fixed neighbours, and a chunk near
      // a cavity resonance amplifies the f32 round-off (the sequential LDL^T
      // on the CPU always includes the lossy PML and does not see this).
      // Refinement removes it; solve() runs more steps (plan.more) while the
      // corrections stay large.
      const main = steps.splice(0), more = [];
      const refineStep = () => {
        mmStep(sl.flatMap((st, s) => [
          mmTask(st.W, null, R, [[this.lam[lams[s]].SL + (c1 - 1) * n2, 0, Xv(st, 0), 0, 0, cx(s, -1)]]),
          mmTask(st.W + nR, null, R, [[this.lam[lams[s]].SR, 0, Xv(st, m - 1), 0, 0, cx(s, m - 1)]]),
        ]), R);
        steps.push({ p: 'resid', bg: bInfo, d: [Math.ceil(m * nR / WG), ns] });
        levels.forEach(({ el, sv }, k) => {
          const m1 = [], rows = [];
          sl.forEach((st, s) => {
            for (const [j] of el) m1.push(mmTask(XG(st, j), null, R, [[Dm(st, j), 0, Gv(st, j), 0, 0]]));
            for (const [e, jl, jr] of sv) {
              if (k === 0) {
                rows.push(lvRow(NO, NO, NO, NO, Gv(st, e), jl != null ? XG(st, jl) : NO, jr != null ? XG(st, jr) : NO,
                  jl != null ? cx(s, jl) : 0, cx(s, e), 0));
                continue;
              }
              // G_e -= Up_jl^T Dinv_jl G_jl + Up_e Dinv_jr G_jr = XU_jl^T G_jl + XL_jr^T G_jr
              const tg = [];
              if (jl != null) tg.push([XU(st, jl), 1, Gv(st, jl), 0, 1]);
              if (jr != null) tg.push([XL(st, jr), 1, Gv(st, jr), 0, 1]);
              if (tg.length) m1.push(mmTask(Gv(st, e), Gv(st, e), R, tg));
            }
          });
          mmStep(m1, R);
          if (k === 0) lvUpd(rows);
        });
        mmStep(sl.map(st => mmTask(Dv(st, last), null, R, [[Dm(st, last), 0, Gv(st, last), 0, 0]])), R);
        backSub(Dv);
        steps.push({ p: 'addx', bg: bInfo, d: [Math.ceil(m * nR / WG), ns] });
      };
      // the exterior from the design's end columns: X_i = XP_i + H_i X_{c1 | c2-1}
      const ext = [];
      sl.forEach((st, s) => {
        const l = lams[s], L = this.lam[l];
        for (let i = 0; i < this.nx; i++) {
          if (i >= c1 && i < this.c2) continue;
          const xb = i < c1 ? Xv(st, 0) : Xv(st, m - 1);
          ext.push(mmTask(st.X + i * nR, L.XP + i * nR, R, [[this._H(l, i), 0, xb, 0, 0]]));
        }
      });
      const out = { p: 'outx', bg: bInfo, d: [Math.ceil(this.N * R / WG), ns] };
      for (let it = 0; it < this.refine; it++) refineStep();
      mmStep(ext, R);
      main.push(...steps.splice(0), out);
      refineStep();
      mmStep(ext, R);
      more.push(...steps.splice(0), out);
      pl = { main, more, ns };
      this.plans.set(key, pl);
      return pl;
    }

    // jobs: [{ l, eps }]. Resolves to one array per job: the solutions of
    // problem l's right-hand sides (Float32Array 2N each, CPU layout). The
    // array's bad lists the jobs whose refinement did not converge (their
    // fields are less accurate: solve them elsewhere); refined counts the
    // refinement steps taken.
    async solve(jobs) {
      if (!this.ready) throw new Error('GpuSolver: init first');
      const ns = jobs.length;
      if (ns > this.maxSlots) throw new Error('GpuSolver: more jobs than slots');
      const N = this.N, R = this.R, nR = this.n * R, m = this.m;
      const e32 = new Float32Array(N * ns);
      jobs.forEach((j, s) => { for (let k = 0; k < N; k++) e32[s * N + k] = j.eps[k]; });
      dev.queue.writeBuffer(this.E, 4 * N, e32);
      const pl = this._plan(jobs.map(j => j.l).join(','), jobs.map(j => j.l));
      // per slot: the fields O (one right-hand side after the other), then the last correction Dl
      const bx = 8 * N * R, bd = 8 * m * nR, per = bx + bd;
      let stg = this.staging.pop();
      if (!stg || stg.size < per * ns) stg = dev.createBuffer({ size: per * ns, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const prof = FDFD.gpuProfile && dev.features.has('timestamp-query');
      if (prof && !this.qs) {
        this.qs = dev.createQuerySet({ type: 'timestamp', count: 2 });
        this.qb = dev.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
        this.qr = dev.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      }
      let f, rel, refined = this.refine, gpuMs = 0;
      for (let pass0 = true; ; pass0 = false) {
        const enc = dev.createCommandEncoder();
        const pass = enc.beginComputePass(prof ? { timestampWrites: { querySet: this.qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : undefined);
        for (const st of pass0 ? pl.main : pl.more) { pass.setPipeline(this.pipes[st.p]); pass.setBindGroup(0, st.bg); pass.dispatchWorkgroups(...st.d); }
        pass.end();
        for (let s = 0; s < ns; s++) {
          enc.copyBufferToBuffer(this.M, 8 * this.slots[s].O, stg, per * s, bx);
          enc.copyBufferToBuffer(this.M, 8 * this.slots[s].Dl, stg, per * s + bx, bd);
        }
        if (prof) { enc.resolveQuerySet(this.qs, 0, 2, this.qb, 0); enc.copyBufferToBuffer(this.qb, 0, this.qr, 0, 16); }
        dev.queue.submit([enc.finish()]);
        if (prof) {
          await this.qr.mapAsync(GPUMapMode.READ);
          const t = new BigUint64Array(this.qr.getMappedRange());
          gpuMs += Number(t[1] - t[0]) / 1e6;
          this.qr.unmap();
        }
        await stg.mapAsync(GPUMapMode.READ, 0, per * ns);
        f = new Float32Array(stg.getMappedRange(0, per * ns)).slice();
        stg.unmap();
        // size of the last correction relative to the design-column field
        rel = jobs.map((j, s) => {
          const o = s * per / 4, d0 = o + bx / 4, k0 = 2 * this.c1 * this.n, k1 = 2 * this.c2 * this.n;
          let dd = 0, xx = 0;
          for (let q = 0; q < 2 * m * nR; q++) dd += f[d0 + q] * f[d0 + q];
          for (let r = 0; r < R; r++) for (let q = o + 2 * r * N + k0, e = o + 2 * r * N + k1; q < e; q++) xx += f[q] * f[q];
          return Math.sqrt(dd / Math.max(xx, 1e-300));
        });
        if (!this.refine || refined >= this.maxRefine || Math.max(...rel) <= this.refineTol) break;
        refined++;
      }
      this.staging.push(stg);
      if (prof) this.gpuMs = gpuMs;
      const out = jobs.map((j, s) => {
        const res = [];
        for (let r = 0; r < this.nrhs[j.l]; r++) res.push(f.subarray((s * per + r * 8 * N) / 4, (s * per + (r + 1) * 8 * N) / 4));
        return res;
      });
      out.bad = rel.map((v, s) => (v > this.badTol ? s : -1)).filter(s => s >= 0);
      out.refined = refined;
      this.refined = refined;
      return out;
    }

    // len complex values of M from offset off (tests, debugging)
    async read(off, len) {
      const b = dev.createBuffer({ size: 8 * len, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const enc = dev.createCommandEncoder();
      enc.copyBufferToBuffer(this.M, 8 * off, b, 0, 8 * len);
      dev.queue.submit([enc.finish()]);
      await b.mapAsync(GPUMapMode.READ);
      const f = new Float32Array(b.getMappedRange()).slice();
      b.destroy();
      return f;
    }

    free() {
      for (const b of [this.M, this.Pst, this.E, this.Pu, ...this.staging]) if (b) b.destroy();
      this.staging = []; this.plans.clear(); this.ready = false;
    }
  }
  FDFD.GpuSolver = GpuSolver;
  FDFD.gpuDebug = () => ({ dev, K, kernels });
})(typeof self !== 'undefined' ? self : globalThis);
