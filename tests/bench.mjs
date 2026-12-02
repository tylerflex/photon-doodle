// tests/bench.mjs : step time vs grid refinement r for each engine.
//  kernel: twisted factor + forward + adjoint solve of the splitter (median of 5)
//  step:   the whole worker iteration while optimizing (worker.js in a vm,
//          the median of 8 run() wall times, as the worker reports stepMs)
// Writes tests/bench_results.json and prints the finest r inside the budget.
// Then a score check: bend and demux after 40 optimizer steps at r = 1 and
// at the r the default engine picks.
// usage: node tests/bench.mjs [budgetMs=110] [--quick]
import fs from 'fs';
import path from 'path';
import { FDFD, CL, ROOT, levelProblem, median } from './env.mjs';
import { makeWorker } from './worker_harness.mjs';
await FDFD.initWasm();
const budget = +(process.argv[2] || 110), quick = process.argv.includes('--quick');
const RS = [1, 1.25, 1.5, 2, 2.5], ENG = ['js', 'wasm', 'wasm32'];
const out = { budgetMs: budget, machine: process.version + ' ' + (await import('os')).cpus()[0].model, kernel: [], step: [], scores: [] };

for (const r of RS) {
  const { L, eps, probs } = levelProblem(0, r);
  const { prob, pms, src } = probs[0];
  const adj = new Float64Array(src.length);
  prob.addOverlapVec(pms[1], [1, 0.3], adj);
  for (const be of ENG) {
    FDFD.setBackend(be);
    const s = prob.twistedSolver(L.design[0], L.design[1]);
    s.setEps(eps);
    const tf = [], ts = [];
    const n = be === 'js' && r > 2 ? 3 : 5;
    for (let q = 0; q < n; q++) {
      eps[L.design[0] * L.ny + L.design[2] + q] += 1e-3;
      let t = FDFD.now(); s.setEps(eps); tf.push(FDFD.now() - t);
      t = FDFD.now(); s.solve(src); s.solve(adj); ts.push(FDFD.now() - t);
    }
    s.free();
    const row = { engine: be, r, nm: +(50 / r).toFixed(1), N: prob.N, factorMs: median(tf), solve2Ms: median(ts) };
    row.kernelMs = row.factorMs + row.solve2Ms;
    out.kernel.push(row);
    console.log(`kernel ${be.padEnd(6)} r=${String(r).padEnd(4)} N=${String(prob.N).padEnd(6)} factor ${row.factorMs.toFixed(1).padStart(7)}  fwd+adj ${row.solve2Ms.toFixed(1).padStart(6)}  sum ${row.kernelMs.toFixed(1).padStart(7)} ms`);
  }
}

// whole worker steps (optimizing the splitter from its sketch-free start)
function workerRun(li, res, backend, steps, onState) {
  return new Promise(resolve => {
    let n = 0, last = null;
    const w = makeWorker(m => {
      if (m.type !== 'state' || m.li !== li) return;
      last = m; n++;
      if (onState) onState(m);
      if (n >= steps) { w.send({ type: 'opt', on: false }); resolve(last); }
    });
    w.send({ type: 'backend', name: backend });
    w.send({ type: 'level', li, res });
    w.send({ type: 'opt', on: true });
  });
}
for (const r of RS) for (const be of ENG) {
  if (quick && r > 2) continue;
  if (be === 'js' && r > 2) continue;     // ~2.5 s per step
  const m = await workerRun(0, r, be, 10);
  out.step.push({ engine: be, r, nm: +(50 / r).toFixed(1), stepMs: m.stepMs });
  console.log(`step   ${be.padEnd(6)} r=${String(r).padEnd(4)} ${m.stepMs.toFixed(1).padStart(7)} ms`);
}
out.maxR = {};
for (const be of ENG) {
  const ok = out.step.filter(s => s.engine === be && s.stepMs <= budget).map(s => s.r);
  out.maxR[be] = ok.length ? Math.max(...ok) : null;
  const js1 = out.step.find(s => s.engine === 'js' && s.r === 1).stepMs;
  const sp = out.step.filter(s => s.engine === be).map(s => `r${s.r} ${(js1 / s.stepMs).toFixed(2)}x`).join(', ');
  console.log(`max r within ${budget} ms: ${be.padEnd(6)} ${out.maxR[be]} (${out.maxR[be] ? (50 / out.maxR[be]).toFixed(1) + ' nm' : '-'})  step speedup vs js r=1: ${sp}`);
}

// score shift: 40 optimizer steps at r = 1 and at the finest r in budget
const rPick = out.maxR.wasm32 || out.maxR.wasm || 1;
for (const li of [1, 4]) for (const r of [...new Set([1, rPick])]) {
  const m = await workerRun(li, r, 'wasm32', 40);
  out.scores.push({ level: CL.LEVELS[li].id, r, score: m.score, steps: 40 });
  console.log(`score  ${CL.LEVELS[li].id.padEnd(6)} r=${r}: ${m.score.toFixed(3)} dB after 40 steps`);
}
fs.writeFileSync(path.join(ROOT, 'tests/bench_results.json'), JSON.stringify(out, null, 1));
process.exit(0);
