// tests/wasm_equiv.mjs : the wasm backends against the JS solvers on every
// level at r = 1, 1.5, 2 (forward solve from the input port, adjoint solve
// from the output ports; twisted and full solvers).
// Pass: rel. error < 1e-12 for 'wasm', < 1e-10 for 'wasm32' (refined).
// usage: node tests/wasm_equiv.mjs [r,...] [full|twisted]
import { FDFD, CL, levelProblem, relErr } from './env.mjs';
await FDFD.initWasm();
const RS = (process.argv[2] || '1,1.5,2').split(',').map(Number);
const kinds = process.argv[3] ? [process.argv[3]] : ['twisted', 'full'];
const TOL = { wasm: 1e-12, wasm32: 1e-10 };
let fail = 0, worst = { wasm: 0, wasm32: 0 }, its = [];
for (const r of RS) for (let li = 0; li < CL.LEVELS.length; li++) {
  const { L, eps, probs } = levelProblem(li, r);
  probs.forEach(({ prob, pms, src }, l) => {
    // adjoint source: overlap vectors of every output port
    const adj = new Float64Array(src.length);
    pms.slice(1).forEach((pm, p) => prob.addOverlapVec(pm, [1 + p, 0.5 - p], adj));
    for (const kind of kinds) {
      const mk = () => kind === 'full' ? prob.fullSolver() : prob.twistedSolver(L.design[0], L.design[1]);
      FDFD.setBackend('js');
      const ref = mk(); ref.setEps(eps);
      const uf = ref.solve(src), ua = ref.solve(adj);
      const row = [];
      for (const be of ['wasm', 'wasm32']) {
        FDFD.setBackend(be);
        const s = mk(); s.setEps(eps);
        const ef = relErr(s.solve(src), uf); const itf = s.iters;
        const ea = relErr(s.solve(adj), ua); const ita = s.iters;
        s.free();
        const e = Math.max(ef, ea);
        worst[be] = Math.max(worst[be], e);
        if (be === 'wasm32') its.push(itf, ita);
        const ok = e < TOL[be];
        if (!ok) fail++;
        row.push(`${be} ${ef.toExponential(1)}/${ea.toExponential(1)}${be === 'wasm32' ? ` it ${itf}/${ita}` : ''}${ok ? '' : ' FAIL'}`);
      }
      console.log(`${L.id.padEnd(9)} r=${String(r).padEnd(4)} lam=${L.lambdas[l]} ${kind.padEnd(7)} N=${prob.N}  ${row.join('   ')}`);
    }
  });
}
console.log(`worst rel err: wasm ${worst.wasm.toExponential(2)}, wasm32 ${worst.wasm32.toExponential(2)} (refinement steps ${Math.min(...its)}..${Math.max(...its)})`);
console.log(fail ? `FAIL (${fail})` : 'PASS');
process.exit(fail ? 1 : 0);
