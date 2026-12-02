/* fabcheck.js : helper worker of worker.js for the fabrication check.
 *
 * LS.fabCheck and LS.topology on the 8x supersampled design take tens of ms,
 * more than an optimizer step on a fast engine; worker.js runs them here, in
 * parallel with the optimizer, and finishes the assessment when the result
 * comes back. Message: { id, phi, nx, ny, d, box, r, tol } -> { id, fc, topo }
 * (fc without the silicon image).
 */
importScripts('engine/levelset.js?v=1a18f655e6');

self.onmessage = e => {
  const { id, phi, nx, ny, d, box, r, tol } = e.data;
  const fc = LS.fabCheck(phi, nx, ny, d, box, r, tol);
  const topo = LS.topology(fc.sil, fc.W, fc.H, fc.F * fc.F);
  delete fc.sil;
  self.postMessage({ id, fc, topo }, [fc.flags.buffer]);
};
