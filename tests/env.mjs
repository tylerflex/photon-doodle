// tests/env.mjs : loads the engine scripts into Node's global scope (as a
// page or worker would) and builds level problems the way worker.js does.
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
const require = createRequire(import.meta.url);
export const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
for (const f of ['engine/fdfd.js', 'engine/fdfd_wasm.js', 'engine/fdfd_webgpu.js', 'engine/levelset.js', 'levels.js']) require(path.join(ROOT, f));
export const FDFD = globalThis.FDFD, LS = globalThis.LS, CL = globalThis.COMPONENT_LEVELS;

export const median = a => { const b = a.slice().sort((x, y) => x - y); return b[b.length >> 1]; };
export const relErr = (x, y) => { let n = 0, d = 0; for (let k = 0; k < x.length; k++) { n += (x[k] - y[k]) ** 2; d += y[k] ** 2; } return Math.sqrt(n / d); };

// level li at grid r: eps of a design (the sketch, else init shapes, else
// the fixed guides), the problems and port modes per wavelength
export function levelProblem(li, r, which = 'sketch') {
  const L = CL.scale(CL.LEVELS[li], r), { nx, ny } = L, N = nx * ny, D = L.D;
  const EC = CL.NC ** 2, ES = CL.NS ** 2;
  const [i0, i1, j0, j1] = L.design;
  const shapes = (which === 'sketch' && L.sketch) || (Array.isArray(L.init) && L.init) || [];
  const phi = new Float64Array(N), eps = new Float64Array(N), mask = new Uint8Array(N);
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
    const k = j + i * ny, x = (i + 0.5) * D, y = (j + 0.5) * D;
    const f = LS.sdShapes(x, y, L.fixed);
    const inBox = i >= i0 && i < i1 && j >= j0 && j < j1;
    if (inBox) mask[k] = 1;
    phi[k] = inBox && shapes.length ? Math.max(f, LS.sdShapes(x, y, shapes)) : f;
  }
  LS.raster(phi, ES, EC, 0.75 * D, eps, null);
  const fixedEps = new Float64Array(N);
  const phiF = new Float64Array(N);
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) phiF[j + i * ny] = LS.sdShapes((i + 0.5) * D, (j + 0.5) * D, L.fixed);
  LS.raster(phiF, ES, EC, 0.75 * D, fixedEps, null);
  const probs = L.lambdas.map(lam => {
    const prob = new FDFD.Problem({ x: { n: nx, d: D }, y: { n: ny, d: D }, lambda: lam, pml: { x0: L.pml, x1: L.pml, y0: L.pml, y1: L.pml }, nref: CL.NS });
    const pms = L.ports.map(p => prob.portMode(p, fixedEps));
    return { prob, pms, src: prob.sourceVec(pms[0]) };
  });
  return { L, N, eps, phi, mask, probs };
}
