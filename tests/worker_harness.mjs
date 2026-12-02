// tests/worker_harness.mjs : runs worker.js in Node or Deno (a vm context
// with self / importScripts / postMessage shims; under Deno with WebGPU the
// context also gets navigator.gpu). send(msg) posts to the worker; messages
// from it go to onmsg.
import vm from 'node:vm';
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { ROOT } from './env.mjs';
export function makeWorker(onmsg) {
  const ctx = { console, performance, setTimeout, clearTimeout, fetch, WebAssembly, structuredClone, process, require: createRequire(path.join(ROOT, 'engine/x.js')), Float64Array, Float32Array, Uint8Array, Int32Array, Math, FinalizationRegistry };
  for (const k of ['navigator', 'GPUBufferUsage', 'GPUShaderStage', 'GPUMapMode', 'Uint32Array', 'BigUint64Array']) if (globalThis[k] !== undefined) ctx[k] = globalThis[k];
  ctx.self = ctx; ctx.globalThis = ctx;
  ctx.postMessage = m => onmsg(m);
  ctx.importScripts = (...fs_) => { for (const f of fs_) { const p = path.join(ROOT, f.split('?')[0]); vm.runInContext(fs.readFileSync(p, 'utf8'), ctx, { filename: p }); } };
  vm.createContext(ctx);
  ctx.importScripts('worker.js');
  return { send: m => ctx.onmessage({ data: m }), ctx };
}
