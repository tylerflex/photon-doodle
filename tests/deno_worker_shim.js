// tests/deno_worker_shim.js : runs a classic worker script (worker.js by
// default, else ?script=<url>) as a real Deno Web Worker: a module worker
// with an importScripts shim, so that the worker's own code runs at full
// speed (the vm harness slows global lookups several times). Classic workers
// the script starts (fabcheck.js) go through this shim too.
//   new Worker(new URL('tests/deno_worker_shim.js', root), { type: 'module' })
const base = new URL('../', import.meta.url);
// a Deno worker has Node's process: hide it, so fdfd_wasm.js fetches its wasm like a browser
delete globalThis.process;
self.importScripts = (...urls) => {
  for (const u of urls) {
    const url = new URL(u.split('?')[0], base);
    // sourceURL: scripts that locate files next to themselves (fdfd_wasm.js) see their URL
    (0, eval)(Deno.readTextFileSync(url) + '\n//# sourceURL=' + url.href);
  }
};
const DW = globalThis.Worker;
globalThis.Worker = class extends DW {
  constructor(url, opts) {
    if (opts && opts.type === 'module') { super(url, opts); return; }
    const u = new URL(String(url).split('?')[0], base);
    super(new URL('deno_worker_shim.js?script=' + encodeURIComponent(u.href), import.meta.url), { type: 'module' });
  }
};
self.importScripts(new URL(import.meta.url).searchParams.get('script') || 'worker.js');
