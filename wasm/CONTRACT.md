# Engine ↔ UI contract (wasm branch)

Fixed before the work is split up. Engine side: engine/*, wasm/*, worker.js, levels.js, tests/*.
UI side: game.js, index.html, assets/*.css, bench.html, bench-worker.js.

## Engine JS API (engine/fdfd_wasm.js, loaded after engine/fdfd.js)
- `FDFD.initWasm(src?) : Promise<void>` loads engine/fdfd.wasm. `src` is a URL, ArrayBuffer or
  Uint8Array; the default URL resolves next to fdfd_wasm.js. Works in page, Worker and Node.
- `FDFD.setBackend(name)` takes `'js' | 'wasm' | 'wasm32'`. Solvers created after the call use it.
  `wasm32` means an f32 factor with f64 iterative refinement.
- `FDFD.backend` is the current name. `FDFD.backends()` lists the available names; it is `['js']`
  until initWasm resolves.

## Levels (levels.js)
- `COMPONENT_LEVELS.D` stays 0.05, the authoring cell size.
- `COMPONENT_LEVELS.scale(L, r) -> L'` is a deep copy with every cell-index field scaled by r and
  `L'.D = 0.05 / r`. Shapes are in µm and stay unchanged. Supported r: 1, 1.25, 1.5, 2
  (50, 40, 33.3, 25 nm). `L'.r = r`.

## Worker messages (page -> worker)
- `{type:'level', li, res}`: `res` is a number r, or `'auto'` (the default when missing).
- `{type:'backend', name}`: switches the engine, rebuilds the solvers, re-solves.
- `{type:'budget', ms}`: the step-time budget for auto resolution. Default 110.
- All other messages are unchanged. Stroke/zone coordinates stay in µm.

## Worker messages (worker -> page)
- `level`: the existing fields (with `d` now = the actual cell size in µm), plus
  `{ r, res, backend, backends, budgetMs }`. `res` echoes what was requested; `r` is what was picked.
- `state`: the existing fields plus `{ backend, d, r, stepMs, budgetMs }`. `stepMs` is the
  median of the last 8 iterations (wall time of run()).
- `{type:'autoLowered', li, from, to}`: auto resolution stepped r down mid-level. A `level`
  message follows with the new geometry, and phi is resampled by the worker.
- `phi`/`re`/`im`/`sens` arrays are nx*ny at the current resolution.

## Page responsibilities
- Use `geo.d` (from the `level` message) everywhere the page now uses the global D for
  grid<->µm conversion. Never assume 50 nm.
- Saved best designs (bestDesign) and share grids are stored at r=1. When restoring at r≠1, resample
  phi bilinearly to the current grid (or send it with `{type:'setPhi', phi, seq, reinit:true, r:1}`;
  the worker resamples when `r` is present and differs from the current one).

## Clarifications (after UI pass)
- `autoLowered.from/to` are r values.
- `level` with a numeric `res` skips auto timing. The spectrum worker always gets the picked r.
- `backend` re-solves and posts `state` (with `backend`). It never posts `level`.
- `setPhi` with `r` equal to the current r is a plain setPhi.
- A `backend` message that arrives before initWasm resolves is applied after init.
- Lock and keep-out zones reset on a grid change.
