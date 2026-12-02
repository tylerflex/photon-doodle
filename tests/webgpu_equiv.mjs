// tests/webgpu_equiv.mjs : the WebGPU solver against the f64 JS solver on
// every level (forward solve from the input port and one adjoint solve per
// output port, all wavelengths in one batch), and its timing.
// Pass: rel. error < 1e-4 (f32 on the GPU, no refinement).
// Needs a WebGPU runtime, e.g. Deno:
//   deno run --unstable-webgpu -A tests/webgpu_equiv.mjs [r,...] [reps]
import { FDFD, CL, levelProblem, relErr, median } from './env.mjs';
if (!(await FDFD.initWebGPU())) { console.log('no WebGPU:', FDFD.gpuError || 'no adapter'); process.exit(2); }
console.log('device:', JSON.stringify(FDFD.gpuInfo));
const RS = (process.argv[2] || '1,1.5,2').split(',').map(Number), reps = +(process.argv[3] || 10);
const TOL = 1e-4;
let fail = 0, worst = 0;
for (const r of RS) for (let li = 0; li < CL.LEVELS.length; li++) {
  const { L, eps, probs } = levelProblem(li, r);
  const [c1, c2] = L.design;
  const rhs = probs.map(({ prob, pms, src }) => [src, ...pms.slice(1).map(pm => prob.addOverlapVec(pm, [1, 0], new Float64Array(src.length)))]);
  const t0 = FDFD.now();
  const gs = new FDFD.GpuSolver(probs.map(p => p.prob), c1, c2, rhs, probs.length * 3);
  await gs.init(eps);
  const tInit = FDFD.now() - t0;
  const jobs = probs.map((_, l) => ({ l, eps }));
  let out = await gs.solve(jobs);
  const errs = [];
  probs.forEach(({ prob }, l) => {
    const ref = prob.fullSolver(); ref.setEps(eps);
    rhs[l].forEach((f, q) => errs.push(relErr(out[l][q], ref.solve(f))));
    if (ref.free) ref.free();
  });
  const e = Math.max(...errs);
  worst = Math.max(worst, e);
  if (!(e < TOL)) fail++;
  // timing: the nominal batch (one job per wavelength) and three etch corners per wavelength
  const time = async js => { const t = []; for (let q = 0; q < reps; q++) { const a = FDFD.now(); out = await js(); t.push(FDFD.now() - a); } return median(t); };
  const t1 = await time(() => gs.solve(jobs));
  const j3 = [0, 1, 2].flatMap(() => jobs);
  const t3 = await time(() => gs.solve(j3));
  console.log(`${L.id.padEnd(9)} r=${String(r).padEnd(4)} N=${String(probs[0].prob.N).padEnd(6)} ny=${probs[0].prob.ny} m=${c2 - c1} nl=${probs.length} rhs=${gs.R}  err ${e.toExponential(2)}${e < TOL ? '' : ' FAIL'}  init ${tInit.toFixed(1)} ms  solve ${t1.toFixed(2)} ms  x3 corners ${t3.toFixed(2)} ms`);
  gs.free();
}
console.log(`worst rel err ${worst.toExponential(2)}`);
console.log(fail ? `FAIL (${fail})` : 'PASS');
process.exit(fail ? 1 : 0);
