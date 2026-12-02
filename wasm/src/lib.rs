//! fdfd.wasm : the banded LDL^T kernels of engine/fdfd.js in WebAssembly.
//!
//! Mirrors fdfd.js (FullSolver, TwistedSolver) operation by operation, so the
//! f64 path matches the JS reference to round-off. Complex numbers are
//! interleaved [re, im]; one f64x2 holds one complex, one f32x4 holds two.
//!
//! Two precisions share the same solvers:
//!  - f64: band entries in f64, the reference path ('wasm').
//!  - f32: band entries in f32 (half the memory traffic, twice the SIMD
//!    width); the solves run in f64 with the f32 factors and are refined
//!    against the f64 5-point matrix until the update stalls ('wasm32').
//!
//! The JS loader (engine/fdfd_wasm.js) owns no matrices: it copies the
//! problem arrays and eps into buffers from `alloc`, and calls the
//! solver_* exports with pointers into linear memory.
#![allow(clippy::missing_safety_doc, clippy::too_many_arguments)]

use core::arch::wasm32::*;

// ------------------------------------------------------------- memory
#[no_mangle]
pub extern "C" fn alloc(bytes: usize) -> *mut u8 {
    let mut v: Vec<f64> = Vec::with_capacity((bytes + 7) / 8);
    let p = v.as_mut_ptr() as *mut u8;
    core::mem::forget(v);
    p
}
#[no_mangle]
pub unsafe extern "C" fn dealloc(p: *mut u8, bytes: usize) {
    drop(Vec::<f64>::from_raw_parts(p as *mut f64, 0, (bytes + 7) / 8));
}

// Trailing-update kernel of the band factor: 2, 4, 6, 8 = that many pivots
// per block, one trailing row at a time; 12, 13, 14 = 2, 3, 4 pivots and two
// rows at a time (each panel load feeds both rows). Measured (V8, i7-8700,
// twisted factor at r = 1.5): f64 4: 149 ms, 6: 134, 12: 125, 13: 121;
// f32 4: 96, 6: 79, 12: 65, 13: 70, 14: 90. set_nb(0) restores the defaults.
static mut NB64: usize = 13;
static mut NB32: usize = 12;
#[no_mangle]
pub unsafe extern "C" fn set_nb(nb: usize) {
    match nb { 2 | 4 | 6 | 8 | 12 | 13 | 14 => { NB64 = nb; NB32 = nb; } _ => { NB64 = 13; NB32 = 12; } }
}

// ------------------------------------------------------------- scalars
pub trait Real: Copy + Default + PartialEq
    + core::ops::Add<Output = Self> + core::ops::Sub<Output = Self>
    + core::ops::Mul<Output = Self> + core::ops::Div<Output = Self>
    + core::ops::Neg<Output = Self> + core::ops::AddAssign + core::ops::SubAssign {
    fn of(x: f64) -> Self;
    fn f(self) -> f64;
    fn kernel() -> usize;
    // trailing rank-nb update of the band (see Band::factor)
    unsafe fn trail(bd: &mut Band<Self>, k: usize, nb: usize);
    // x[base + stride (k + o)] -= L_{k+o,k} x[base + stride k], f64 vector x
    unsafe fn fwd(bd: &Band<Self>, x: *mut f64, k0: usize, k1: usize, base: isize, stride: isize);
    unsafe fn back(bd: &Band<Self>, x: *mut f64, k0: usize, k1: usize, base: isize, stride: isize);
    // a whole solve in the band precision (f32: the refinement's correction
    // solves); false when the precision has none
    fn solve_twisted(_t: &mut Twisted<Self>, _x: &mut [f64]) -> bool { false }
    fn solve_full(_t: &mut Full<Self>, _x: &mut [f64]) -> bool { false }
}

// ------------------------------------------------------------- problem
// copies of Problem's interleaved arrays (scaled rows): couplings cx, cy,
// base diagonal and eps weight w
pub struct Prob { nx: usize, ny: usize, n: usize, base: Vec<f64>, w: Vec<f64>, cx: Vec<f64>, cy: Vec<f64> }

#[no_mangle]
pub unsafe extern "C" fn prob_new(nx: usize, ny: usize, base: *const f64, w: *const f64, cx: *const f64, cy: *const f64) -> *mut Prob {
    let n = nx * ny;
    let cp = |p: *const f64| core::slice::from_raw_parts(p, 2 * n).to_vec();
    Box::into_raw(Box::new(Prob { nx, ny, n, base: cp(base), w: cp(w), cx: cp(cx), cy: cp(cy) }))
}
#[no_mangle]
pub unsafe extern "C" fn prob_free(p: *mut Prob) { drop(Box::from_raw(p)); }

impl Prob {
    // r = f - A x, the natural-order 5-point matrix with eps on the diagonal
    fn residual(&self, eps: &[f64], x: &[f64], f: &[f64], r: &mut [f64]) {
        let (ny, n) = (self.ny, self.n);
        let (base, w, cx, cy) = (&self.base, &self.w, &self.cx, &self.cy);
        let cm = |ar: f64, ai: f64, br: f64, bi: f64| (ar * br - ai * bi, ar * bi + ai * br);
        for k in 0..n {
            let (xr, xi) = (x[2 * k], x[2 * k + 1]);
            let (dr, di) = (base[2 * k] + w[2 * k] * eps[k], base[2 * k + 1] + w[2 * k + 1] * eps[k]);
            let (mut sr, mut si) = cm(dr, di, xr, xi);
            let j = k % ny;
            if j + 1 < ny { let t = cm(cy[2 * k], cy[2 * k + 1], x[2 * k + 2], x[2 * k + 3]); sr += t.0; si += t.1; }
            if j > 0 { let t = cm(cy[2 * k - 2], cy[2 * k - 1], x[2 * k - 2], x[2 * k - 1]); sr += t.0; si += t.1; }
            if k + ny < n { let t = cm(cx[2 * k], cx[2 * k + 1], x[2 * (k + ny)], x[2 * (k + ny) + 1]); sr += t.0; si += t.1; }
            if k >= ny { let t = cm(cx[2 * (k - ny)], cx[2 * (k - ny) + 1], x[2 * (k - ny)], x[2 * (k - ny) + 1]); sr += t.0; si += t.1; }
            r[2 * k] = f[2 * k] - sr; r[2 * k + 1] = f[2 * k + 1] - si;
        }
    }
}

// ------------------------------------------------------------- band LDL^T
// Upper band storage: entry (r, r+o), o = 0..b, at a[2 (r W + o)], W = b+1.
// After factor(k0, k1): pivot rows hold d_k at o = 0 and L_{k+o,k} at o > 0.
pub struct Band<T> {
    n: usize, b: usize, w: usize, st: usize,
    a: Vec<T>,
    u: Vec<T>,   // panel: unscaled pivot rows [ur, ui]
    us: Vec<T>,  // the same rows as [-ui, ur], so l u = lr [ur, ui] + li [-ui, ur]
}

impl<T: Real> Band<T> {
    fn new(n: usize, b: usize) -> Self {
        let (w, st) = (b + 1, 8 + b + 2);   // panel rows padded for 2-complex loads
        Band { n, b, w, st, a: vec![T::default(); 2 * n * w + 8], u: vec![T::default(); 2 * 8 * st], us: vec![T::default(); 2 * 8 * st] }
    }
    #[inline(always)] fn at(&self, i: usize) -> (f64, f64) { (self.a[2 * i].f(), self.a[2 * i + 1].f()) }

    // Blocked right-looking LDL^T over pivots [k0, k1), NB pivots at a time:
    // the pivots are factored against each other first (in the band rows,
    // as fdfd.js), then the trailing rows take one rank-NB update.
    fn factor(&mut self, k0: usize, k1: usize) -> Result<(), usize> {
        let nbmax = match T::kernel() { 12 => 2, 13 => 3, 14 => 4, v => v };
        let (b, n, w, st) = (self.b, self.n, self.w, self.st);
        let mut k = k0;
        while k < k1 {
            let nb = nbmax.min(k1 - k);
            self.u.iter_mut().for_each(|v| *v = T::default());
            self.us.iter_mut().for_each(|v| *v = T::default());
            for j in 0..nb {
                let p = k + j;
                let pb = 2 * p * w;
                let (dr, di) = (self.a[pb], self.a[pb + 1]);
                let den = dr * dr + di * di;
                if !(den.f() > 0.0) { return Err(p); }
                let (ir, ii) = (dr / den, -di / den);
                let omax = b.min(n - 1 - p);
                let ub = 2 * (j * st + j);
                for o in 0..=omax {
                    let (ur, ui) = (self.a[pb + 2 * o], self.a[pb + 2 * o + 1]);
                    self.u[ub + 2 * o] = ur; self.u[ub + 2 * o + 1] = ui;
                    self.us[ub + 2 * o] = -ui; self.us[ub + 2 * o + 1] = ur;
                }
                let o1max = omax.min(nb - 1 - j);
                for o1 in 1..=o1max {
                    let (ar, ai) = (self.u[ub + 2 * o1], self.u[ub + 2 * o1 + 1]);
                    let (lr, li) = (ar * ir - ai * ii, ar * ii + ai * ir);
                    let mut q = 2 * ((p + o1) * w);
                    for o2 in o1..=omax {
                        let (ur, ui) = (self.u[ub + 2 * o2], self.u[ub + 2 * o2 + 1]);
                        self.a[q] -= lr * ur - li * ui; self.a[q + 1] -= lr * ui + li * ur;
                        q += 2;
                    }
                }
                for o in 1..=omax {
                    let (ar, ai) = (self.u[ub + 2 * o], self.u[ub + 2 * o + 1]);
                    self.a[pb + 2 * o] = ar * ir - ai * ii; self.a[pb + 2 * o + 1] = ar * ii + ai * ir;
                }
            }
            unsafe { T::trail(self, k, nb); }
            k += nb;
        }
        Ok(())
    }
    // x[px] /= d_k
    fn diag(&self, x: &mut [f64], k0: usize, k1: usize, base: isize, stride: isize) {
        for k in k0..k1 {
            let px = 2 * (base + stride * k as isize) as usize;
            let (dr, di) = self.at(k * self.w);
            let den = dr * dr + di * di;
            let (xr, xi) = (x[px], x[px + 1]);
            x[px] = (xr * dr + xi * di) / den;
            x[px + 1] = (xi * dr - xr * di) / den;
        }
    }
}

// trailing rank-nb update of rows k+nb .. k+nb-1+b (f64: one complex per
// vector; the sum over the NB pivots keeps fdfd.js's order, so NB = 4 is
// bit-identical to the JS kernel)
#[inline(always)]
unsafe fn trail64<const M: usize>(bd: &mut Band<f64>, k: usize, nb: usize) {
    let (b, n, w, st) = (bd.b, bd.n, bd.w, bd.st);
    let a = bd.a.as_mut_ptr();
    let (u, us) = (bd.u.as_ptr(), bd.us.as_ptr());
    let r_end = (n - 1).min(k + nb - 1 + b);
    let m_end = (nb - 1 + b).min(n - 1 - k);
    let z = f64x2_splat(0.0);
    for r in k + nb..=r_end {
        let mut lr = [z; M];
        let mut li = [z; M];
        for j in 0..M {
            if j < nb && r - k - j <= b {
                let s = 2 * ((k + j) * w + r - k - j);
                lr[j] = f64x2_splat(*a.add(s)); li[j] = f64x2_splat(*a.add(s + 1));
            }
        }
        let mut q = a.add(2 * r * w);
        for m in r - k..=m_end {
            let mut acc = f64x2_add(f64x2_mul(lr[0], v128_load(u.add(2 * m) as *const v128)),
                                    f64x2_mul(li[0], v128_load(us.add(2 * m) as *const v128)));
            for j in 1..M {
                let o = 2 * (j * st + m);
                acc = f64x2_add(acc, f64x2_add(f64x2_mul(lr[j], v128_load(u.add(o) as *const v128)),
                                               f64x2_mul(li[j], v128_load(us.add(o) as *const v128))));
            }
            v128_store(q as *mut v128, f64x2_sub(v128_load(q as *const v128), acc));
            q = q.add(2);
        }
    }
}

// two trailing rows at a time: each panel load feeds both rows
#[inline(always)]
unsafe fn trail64r2<const M: usize>(bd: &mut Band<f64>, k: usize, nb: usize) {
    let (b, n, w, st) = (bd.b, bd.n, bd.w, bd.st);
    let a = bd.a.as_mut_ptr();
    let (u, us) = (bd.u.as_ptr(), bd.us.as_ptr());
    let r_end = (n - 1).min(k + nb - 1 + b);
    let m_end = (nb - 1 + b).min(n - 1 - k);
    let z = f64x2_splat(0.0);
    let ld = |r: usize, lr: &mut [v128; M], li: &mut [v128; M]| {
        for j in 0..M {
            if j < nb && r - k - j <= b {
                let s = 2 * ((k + j) * w + r - k - j);
                lr[j] = f64x2_splat(*a.add(s)); li[j] = f64x2_splat(*a.add(s + 1));
            } else { lr[j] = z; li[j] = z; }
        }
    };
    let one = |q: *mut f64, m: usize, lr: &[v128; M], li: &[v128; M]| {
        let mut acc = f64x2_add(f64x2_mul(lr[0], v128_load(u.add(2 * m) as *const v128)),
                                f64x2_mul(li[0], v128_load(us.add(2 * m) as *const v128)));
        for j in 1..M {
            let o = 2 * (j * st + m);
            acc = f64x2_add(acc, f64x2_add(f64x2_mul(lr[j], v128_load(u.add(o) as *const v128)),
                                           f64x2_mul(li[j], v128_load(us.add(o) as *const v128))));
        }
        v128_store(q as *mut v128, f64x2_sub(v128_load(q as *const v128), acc));
    };
    let mut r = k + nb;
    let (mut lr, mut li, mut lr2, mut li2) = ([z; M], [z; M], [z; M], [z; M]);
    while r <= r_end {
        ld(r, &mut lr, &mut li);
        let q0 = a.add(2 * r * w);
        if r + 1 > r_end {
            for m in r - k..=m_end { one(q0.add(2 * (m + k - r)), m, &lr, &li); }
            break;
        }
        ld(r + 1, &mut lr2, &mut li2);
        one(q0, r - k, &lr, &li);
        let mut qa = q0.add(2);
        let mut qb = a.add(2 * (r + 1) * w);
        for m in r + 1 - k..=m_end {
            let (v, vs) = (v128_load(u.add(2 * m) as *const v128), v128_load(us.add(2 * m) as *const v128));
            let mut acc = f64x2_add(f64x2_mul(lr[0], v), f64x2_mul(li[0], vs));
            let mut ac2 = f64x2_add(f64x2_mul(lr2[0], v), f64x2_mul(li2[0], vs));
            for j in 1..M {
                let o = 2 * (j * st + m);
                let (v, vs) = (v128_load(u.add(o) as *const v128), v128_load(us.add(o) as *const v128));
                acc = f64x2_add(acc, f64x2_add(f64x2_mul(lr[j], v), f64x2_mul(li[j], vs)));
                ac2 = f64x2_add(ac2, f64x2_add(f64x2_mul(lr2[j], v), f64x2_mul(li2[j], vs)));
            }
            v128_store(qa as *mut v128, f64x2_sub(v128_load(qa as *const v128), acc));
            v128_store(qb as *mut v128, f64x2_sub(v128_load(qb as *const v128), ac2));
            qa = qa.add(2); qb = qb.add(2);
        }
        r += 2;
    }
}

// f32, two trailing rows at a time: row r's diagonal entry alone, then both
// rows over the same column pairs, so each panel load feeds both
#[inline(always)]
unsafe fn trail32r2<const M: usize>(bd: &mut Band<f32>, k: usize, nb: usize) {
    let (b, n, w, st) = (bd.b, bd.n, bd.w, bd.st);
    let a = bd.a.as_mut_ptr();
    let (u, us) = (bd.u.as_ptr(), bd.us.as_ptr());
    let r_end = (n - 1).min(k + nb - 1 + b);
    let m_end = (nb - 1 + b).min(n - 1 - k);
    let z = f32x4_splat(0.0);
    let ld = |r: usize, lr: &mut [v128; M], li: &mut [v128; M]| {
        for j in 0..M {
            if j < nb && r - k - j <= b {
                let s = 2 * ((k + j) * w + r - k - j);
                lr[j] = f32x4_splat(*a.add(s)); li[j] = f32x4_splat(*a.add(s + 1));
            } else { lr[j] = z; li[j] = z; }
        }
    };
    let pair = |m: usize, lr: &[v128; M], li: &[v128; M]| -> v128 {
        let mut acc = f32x4_add(f32x4_mul(lr[0], v128_load(u.add(2 * m) as *const v128)),
                                f32x4_mul(li[0], v128_load(us.add(2 * m) as *const v128)));
        for j in 1..M {
            let o = 2 * (j * st + m);
            acc = f32x4_add(acc, f32x4_add(f32x4_mul(lr[j], v128_load(u.add(o) as *const v128)),
                                           f32x4_mul(li[j], v128_load(us.add(o) as *const v128))));
        }
        acc
    };
    let (mut lr, mut li, mut lr2, mut li2) = ([z; M], [z; M], [z; M], [z; M]);
    let mut r = k + nb;
    while r <= r_end {
        ld(r, &mut lr, &mut li);
        let q0 = a.add(2 * r * w);
        if r == r_end {
            let (mut m, mut q) = (r - k, q0);
            while m <= m_end { v128_store(q as *mut v128, f32x4_sub(v128_load(q as *const v128), pair(m, &lr, &li))); q = q.add(4); m += 2; }
            break;
        }
        ld(r + 1, &mut lr2, &mut li2);
        let d = f32x4_sub(v128_load(q0 as *const v128), pair(r - k, &lr, &li));
        v128_store64_lane::<0>(d, q0 as *mut u64);
        let (mut qa, mut qb) = (q0.add(2), a.add(2 * (r + 1) * w));
        let mut m = r + 1 - k;
        while m <= m_end {
            let (v, vs) = (v128_load(u.add(2 * m) as *const v128), v128_load(us.add(2 * m) as *const v128));
            let mut acc = f32x4_add(f32x4_mul(lr[0], v), f32x4_mul(li[0], vs));
            let mut ac2 = f32x4_add(f32x4_mul(lr2[0], v), f32x4_mul(li2[0], vs));
            for j in 1..M {
                let o = 2 * (j * st + m);
                let (v, vs) = (v128_load(u.add(o) as *const v128), v128_load(us.add(o) as *const v128));
                acc = f32x4_add(acc, f32x4_add(f32x4_mul(lr[j], v), f32x4_mul(li[j], vs)));
                ac2 = f32x4_add(ac2, f32x4_add(f32x4_mul(lr2[j], v), f32x4_mul(li2[j], vs)));
            }
            v128_store(qa as *mut v128, f32x4_sub(v128_load(qa as *const v128), acc));
            v128_store(qb as *mut v128, f32x4_sub(v128_load(qb as *const v128), ac2));
            qa = qa.add(4); qb = qb.add(4); m += 2;
        }
        r += 2;
    }
}

// f32: two complexes per vector; the panel rows are padded with zeros so an
// odd tail updates one entry past the row end by exactly 0
#[inline(always)]
unsafe fn trail32<const M: usize>(bd: &mut Band<f32>, k: usize, nb: usize) {
    let (b, n, w, st) = (bd.b, bd.n, bd.w, bd.st);
    let a = bd.a.as_mut_ptr();
    let (u, us) = (bd.u.as_ptr(), bd.us.as_ptr());
    let r_end = (n - 1).min(k + nb - 1 + b);
    let m_end = (nb - 1 + b).min(n - 1 - k);
    let z = f32x4_splat(0.0);
    for r in k + nb..=r_end {
        let mut lr = [z; M];
        let mut li = [z; M];
        for j in 0..M {
            if j < nb && r - k - j <= b {
                let s = 2 * ((k + j) * w + r - k - j);
                lr[j] = f32x4_splat(*a.add(s)); li[j] = f32x4_splat(*a.add(s + 1));
            }
        }
        let mut q = a.add(2 * r * w);
        let mut m = r - k;
        while m <= m_end {
            let mut acc = f32x4_add(f32x4_mul(lr[0], v128_load(u.add(2 * m) as *const v128)),
                                    f32x4_mul(li[0], v128_load(us.add(2 * m) as *const v128)));
            for j in 1..M {
                let o = 2 * (j * st + m);
                acc = f32x4_add(acc, f32x4_add(f32x4_mul(lr[j], v128_load(u.add(o) as *const v128)),
                                               f32x4_mul(li[j], v128_load(us.add(o) as *const v128))));
            }
            v128_store(q as *mut v128, f32x4_sub(v128_load(q as *const v128), acc));
            q = q.add(4); m += 2;
        }
    }
}

impl Real for f64 {
    #[inline(always)] fn of(x: f64) -> Self { x }
    fn kernel() -> usize { unsafe { NB64 } }
    #[inline(always)] fn f(self) -> f64 { self }
    unsafe fn trail(bd: &mut Band<f64>, k: usize, nb: usize) {
        match NB64 { 2 => trail64::<2>(bd, k, nb), 6 => trail64::<6>(bd, k, nb), 8 => trail64::<8>(bd, k, nb), 12 => trail64r2::<2>(bd, k, nb), 13 => trail64r2::<3>(bd, k, nb), 14 => trail64r2::<4>(bd, k, nb), _ => trail64::<4>(bd, k, nb) }
    }
    unsafe fn fwd(bd: &Band<f64>, x: *mut f64, k0: usize, k1: usize, base: isize, stride: isize) {
        let (b, n, w) = (bd.b, bd.n, bd.w);
        let a = bd.a.as_ptr();
        for k in k0..k1 {
            let px = x.offset(2 * (base + stride * k as isize));
            let (yr, yi) = (*px, *px.add(1));
            if yr == 0.0 && yi == 0.0 { continue; }
            // l y = [lr, li] yr + [li, lr] [-yi, yi]
            let (y1, y2) = (f64x2_splat(yr), f64x2(-yi, yi));
            let omax = b.min(n - 1 - k);
            let kb = a.add(2 * k * w);
            for o in 1..=omax {
                let l = v128_load(kb.add(2 * o) as *const v128);
                let ls = i64x2_shuffle::<1, 0>(l, l);
                let q = px.offset(2 * stride * o as isize) as *mut v128;
                v128_store(q, f64x2_sub(v128_load(q), f64x2_add(f64x2_mul(l, y1), f64x2_mul(ls, y2))));
            }
        }
    }
    unsafe fn back(bd: &Band<f64>, x: *mut f64, k0: usize, k1: usize, base: isize, stride: isize) {
        let (b, n, w) = (bd.b, bd.n, bd.w);
        let a = bd.a.as_ptr();
        for k in (k0..k1).rev() {
            let px = x.offset(2 * (base + stride * k as isize));
            let omax = b.min(n - 1 - k);
            let kb = a.add(2 * k * w);
            // s1 = sum [lr xr, li xi], s2 = sum [li xr, lr xi]
            let (mut s1, mut s2) = (f64x2_splat(0.0), f64x2_splat(0.0));
            for o in 1..=omax {
                let l = v128_load(kb.add(2 * o) as *const v128);
                let xv = v128_load(px.offset(2 * stride * o as isize) as *const v128);
                s1 = f64x2_add(s1, f64x2_mul(l, xv));
                s2 = f64x2_add(s2, f64x2_mul(i64x2_shuffle::<1, 0>(l, l), xv));
            }
            *px -= f64x2_extract_lane::<0>(s1) - f64x2_extract_lane::<1>(s1);
            *px.add(1) -= f64x2_extract_lane::<0>(s2) + f64x2_extract_lane::<1>(s2);
        }
    }
}

// f32 solves on f32 vectors with natural stride: two complexes per vector
unsafe fn fwd32(bd: &Band<f32>, x: *mut f32, k0: usize, k1: usize) {
    let (b, n, w) = (bd.b, bd.n, bd.w);
    let a = bd.a.as_ptr();
    for k in k0..k1 {
        let px = x.add(2 * k);
        let (yr, yi) = (*px, *px.add(1));
        if yr == 0.0 && yi == 0.0 { continue; }
        let (y1, y2) = (f32x4_splat(yr), f32x4(-yi, yi, -yi, yi));
        let omax = b.min(n - 1 - k);
        let kb = a.add(2 * k * w);
        let mut o = 1;
        while o + 1 <= omax {
            let l = v128_load(kb.add(2 * o) as *const v128);
            let q = px.add(2 * o) as *mut v128;
            v128_store(q, f32x4_sub(v128_load(q), f32x4_add(f32x4_mul(l, y1), f32x4_mul(i32x4_shuffle::<1, 0, 3, 2>(l, l), y2))));
            o += 2;
        }
        if o <= omax {
            let (lr, li) = (*kb.add(2 * o), *kb.add(2 * o + 1));
            let q = px.add(2 * o);
            *q -= lr * yr - li * yi; *q.add(1) -= lr * yi + li * yr;
        }
    }
}
unsafe fn back32(bd: &Band<f32>, x: *mut f32, k0: usize, k1: usize) {
    let (b, n, w) = (bd.b, bd.n, bd.w);
    let a = bd.a.as_ptr();
    for k in (k0..k1).rev() {
        let px = x.add(2 * k);
        let omax = b.min(n - 1 - k);
        let kb = a.add(2 * k * w);
        let (mut s1, mut s2) = (f32x4_splat(0.0), f32x4_splat(0.0));
        let mut o = 1;
        while o + 1 <= omax {
            let l = v128_load(kb.add(2 * o) as *const v128);
            let xv = v128_load(px.add(2 * o) as *const v128);
            s1 = f32x4_add(s1, f32x4_mul(l, xv));
            s2 = f32x4_add(s2, f32x4_mul(i32x4_shuffle::<1, 0, 3, 2>(l, l), xv));
            o += 2;
        }
        let mut sr = f32x4_extract_lane::<0>(s1) - f32x4_extract_lane::<1>(s1) + f32x4_extract_lane::<2>(s1) - f32x4_extract_lane::<3>(s1);
        let mut si = f32x4_extract_lane::<0>(s2) + f32x4_extract_lane::<1>(s2) + f32x4_extract_lane::<2>(s2) + f32x4_extract_lane::<3>(s2);
        if o <= omax {
            let (lr, li) = (*kb.add(2 * o), *kb.add(2 * o + 1));
            let (xr, xi) = (*px.add(2 * o), *px.add(2 * o + 1));
            sr += lr * xr - li * xi; si += lr * xi + li * xr;
        }
        *px -= sr; *px.add(1) -= si;
    }
}
fn diag32(bd: &Band<f32>, x: &mut [f32], k0: usize, k1: usize) {
    for k in k0..k1 {
        let (dr, di) = (bd.a[2 * k * bd.w], bd.a[2 * k * bd.w + 1]);
        let den = dr * dr + di * di;
        let (xr, xi) = (x[2 * k], x[2 * k + 1]);
        x[2 * k] = (xr * dr + xi * di) / den; x[2 * k + 1] = (xi * dr - xr * di) / den;
    }
}

impl Real for f32 {
    fn solve_full(t: &mut Full<f32>, x: &mut [f64]) -> bool {
        let n = t.p.n;
        if t.xt.len() < 2 * n + 4 { t.xt = vec![0.0; 2 * n + 4]; }
        for m in 0..2 * n { t.xt[m] = x[m] as f32; }
        unsafe { fwd32(&t.band, t.xt.as_mut_ptr(), 0, n); }
        diag32(&t.band, &mut t.xt, 0, n);
        unsafe { back32(&t.band, t.xt.as_mut_ptr(), 0, n); }
        for m in 0..2 * n { x[m] = t.xt[m] as f64; }
        true
    }
    // T rows natural in xt (with the window), B rows reversed in xb; the
    // window gets both sweeps' updates (B's collected from zero), the dense
    // window solve runs in f64
    fn solve_twisted(tw: &mut Twisted<f32>, x: &mut [f64]) -> bool {
        let (b, t, n) = (tw.b, tw.t, tw.p.n);
        let nbot = n - t;
        if tw.xt.len() < 2 * (t + b) + 4 { tw.xt = vec![0.0; 2 * (t + b) + 4]; tw.xb = vec![0.0; 2 * nbot + 4]; }
        let (xt, xb) = (&mut tw.xt, &mut tw.xb);
        for m in 0..2 * (t + b) { xt[m] = x[m] as f32; }
        for r in 0..nbot - b { let k = n - 1 - r; xb[2 * r] = x[2 * k] as f32; xb[2 * r + 1] = x[2 * k + 1] as f32; }
        for m in 2 * (nbot - b)..2 * nbot { xb[m] = 0.0; }
        unsafe {
            fwd32(&tw.top, xt.as_mut_ptr(), 0, t);
            fwd32(&tw.bot, xb.as_mut_ptr(), 0, nbot - b);
        }
        diag32(&tw.top, xt, 0, t);
        diag32(&tw.bot, xb, 0, nbot - b);
        for p in 0..b {
            let r = nbot - 1 - p;
            x[2 * (t + p)] = (xt[2 * (t + p)] + xb[2 * r]) as f64;
            x[2 * (t + p) + 1] = (xt[2 * (t + p) + 1] + xb[2 * r + 1]) as f64;
        }
        dense_solve(&tw.s, b, x, 2 * t);
        for p in 0..b {
            let r = nbot - 1 - p;
            let (re, im) = (x[2 * (t + p)] as f32, x[2 * (t + p) + 1] as f32);
            xt[2 * (t + p)] = re; xt[2 * (t + p) + 1] = im; xb[2 * r] = re; xb[2 * r + 1] = im;
        }
        unsafe {
            back32(&tw.top, xt.as_mut_ptr(), 0, t);
            back32(&tw.bot, xb.as_mut_ptr(), 0, nbot - b);
        }
        for m in 0..2 * t { x[m] = xt[m] as f64; }
        for r in 0..nbot - b { let k = n - 1 - r; x[2 * k] = xb[2 * r] as f64; x[2 * k + 1] = xb[2 * r + 1] as f64; }
        true
    }
    #[inline(always)] fn of(x: f64) -> Self { x as f32 }
    fn kernel() -> usize { unsafe { NB32 } }
    #[inline(always)] fn f(self) -> f64 { self as f64 }
    unsafe fn trail(bd: &mut Band<f32>, k: usize, nb: usize) {
        match NB32 { 2 => trail32::<2>(bd, k, nb), 6 => trail32::<6>(bd, k, nb), 8 => trail32::<8>(bd, k, nb), 12 => trail32r2::<2>(bd, k, nb), 13 => trail32r2::<3>(bd, k, nb), 14 => trail32r2::<4>(bd, k, nb), _ => trail32::<4>(bd, k, nb) }
    }
    // f32 factors, f64 vector: the factors are widened as they are loaded
    unsafe fn fwd(bd: &Band<f32>, x: *mut f64, k0: usize, k1: usize, base: isize, stride: isize) {
        let (b, n, w) = (bd.b, bd.n, bd.w);
        let a = bd.a.as_ptr();
        for k in k0..k1 {
            let px = x.offset(2 * (base + stride * k as isize));
            let (yr, yi) = (*px, *px.add(1));
            if yr == 0.0 && yi == 0.0 { continue; }
            let (y1, y2) = (f64x2_splat(yr), f64x2(-yi, yi));
            let omax = b.min(n - 1 - k);
            let kb = a.add(2 * k * w);
            let mut o = 1;
            while o + 1 <= omax {
                let l2 = v128_load(kb.add(2 * o) as *const v128);
                let la = f64x2_promote_low_f32x4(l2);
                let lb = f64x2_promote_low_f32x4(i64x2_shuffle::<1, 1>(l2, l2));
                let qa = px.offset(2 * stride * o as isize) as *mut v128;
                let qb = px.offset(2 * stride * (o + 1) as isize) as *mut v128;
                v128_store(qa, f64x2_sub(v128_load(qa), f64x2_add(f64x2_mul(la, y1), f64x2_mul(i64x2_shuffle::<1, 0>(la, la), y2))));
                v128_store(qb, f64x2_sub(v128_load(qb), f64x2_add(f64x2_mul(lb, y1), f64x2_mul(i64x2_shuffle::<1, 0>(lb, lb), y2))));
                o += 2;
            }
            if o <= omax {
                let l = f64x2((*kb.add(2 * o)) as f64, (*kb.add(2 * o + 1)) as f64);
                let q = px.offset(2 * stride * o as isize) as *mut v128;
                v128_store(q, f64x2_sub(v128_load(q), f64x2_add(f64x2_mul(l, y1), f64x2_mul(i64x2_shuffle::<1, 0>(l, l), y2))));
            }
        }
    }
    unsafe fn back(bd: &Band<f32>, x: *mut f64, k0: usize, k1: usize, base: isize, stride: isize) {
        let (b, n, w) = (bd.b, bd.n, bd.w);
        let a = bd.a.as_ptr();
        for k in (k0..k1).rev() {
            let px = x.offset(2 * (base + stride * k as isize));
            let omax = b.min(n - 1 - k);
            let kb = a.add(2 * k * w);
            let (mut s1, mut s2) = (f64x2_splat(0.0), f64x2_splat(0.0));
            let mut o = 1;
            while o + 1 <= omax {
                let l2 = v128_load(kb.add(2 * o) as *const v128);
                let la = f64x2_promote_low_f32x4(l2);
                let lb = f64x2_promote_low_f32x4(i64x2_shuffle::<1, 1>(l2, l2));
                let xa = v128_load(px.offset(2 * stride * o as isize) as *const v128);
                let xb = v128_load(px.offset(2 * stride * (o + 1) as isize) as *const v128);
                s1 = f64x2_add(s1, f64x2_add(f64x2_mul(la, xa), f64x2_mul(lb, xb)));
                s2 = f64x2_add(s2, f64x2_add(f64x2_mul(i64x2_shuffle::<1, 0>(la, la), xa), f64x2_mul(i64x2_shuffle::<1, 0>(lb, lb), xb)));
                o += 2;
            }
            if o <= omax {
                let l = f64x2((*kb.add(2 * o)) as f64, (*kb.add(2 * o + 1)) as f64);
                let xv = v128_load(px.offset(2 * stride * o as isize) as *const v128);
                s1 = f64x2_add(s1, f64x2_mul(l, xv));
                s2 = f64x2_add(s2, f64x2_mul(i64x2_shuffle::<1, 0>(l, l), xv));
            }
            *px -= f64x2_extract_lane::<0>(s1) - f64x2_extract_lane::<1>(s1);
            *px.add(1) -= f64x2_extract_lane::<0>(s2) + f64x2_extract_lane::<1>(s2);
        }
    }
}

// fill band rows [r0, r1) of a natural-order band with the matrix of prob
// (entries limited to columns < band.n), eps on the diagonal
fn fill_natural<T: Real>(bd: &mut Band<T>, p: &Prob, eps: &[f64], r0: usize, r1: usize) {
    let (ny, w, nb) = (p.ny, bd.w, bd.n);
    bd.a[2 * r0 * w..2 * r1 * w].iter_mut().for_each(|v| *v = T::default());
    for k in r0..r1 {
        let kb = 2 * k * w;
        let e = eps[k];
        bd.a[kb] = T::of(p.base[2 * k] + p.w[2 * k] * e); bd.a[kb + 1] = T::of(p.base[2 * k + 1] + p.w[2 * k + 1] * e);
        if k + 1 < nb && k % ny != ny - 1 { bd.a[kb + 2] = T::of(p.cy[2 * k]); bd.a[kb + 3] = T::of(p.cy[2 * k + 1]); }
        if k + ny < nb { bd.a[kb + 2 * ny] = T::of(p.cx[2 * k]); bd.a[kb + 2 * ny + 1] = T::of(p.cx[2 * k + 1]); }
    }
}
// reversed order: band row r is unknown k = N - 1 - r; entry (r, r+o) is A(k, k-o)
fn fill_reversed<T: Real>(bd: &mut Band<T>, p: &Prob, eps: &[f64], r0: usize, r1: usize) {
    let (ny, n, w, nb) = (p.ny, p.n, bd.w, bd.n);
    bd.a[2 * r0 * w..2 * r1 * w].iter_mut().for_each(|v| *v = T::default());
    for r in r0..r1 {
        let k = n - 1 - r;
        let kb = 2 * r * w;
        let e = eps[k];
        bd.a[kb] = T::of(p.base[2 * k] + p.w[2 * k] * e); bd.a[kb + 1] = T::of(p.base[2 * k + 1] + p.w[2 * k + 1] * e);
        if r + 1 < nb && k % ny != 0 { bd.a[kb + 2] = T::of(p.cy[2 * (k - 1)]); bd.a[kb + 3] = T::of(p.cy[2 * (k - 1) + 1]); }
        if r + ny < nb { bd.a[kb + 2 * ny] = T::of(p.cx[2 * (k - ny)]); bd.a[kb + 2 * ny + 1] = T::of(p.cx[2 * (k - ny) + 1]); }
    }
}

// ------------------------------------------------------------- dense window
// complex-symmetric LDL^T in place (full storage, lower part used); the
// column below the pivot is copied to a contiguous panel so the row update
// vectorizes (same arithmetic and order as fdfd.js's denseLDL)
fn dense_ldl(s: &mut [f64], n: usize, col: &mut [f64], cols: &mut [f64]) -> bool {
    for k in 0..n {
        let kk = 2 * (k * n + k);
        let (dr, di) = (s[kk], s[kk + 1]);
        let den = dr * dr + di * di;
        if !(den > 0.0) { return false; }
        let (ir, ii) = (dr / den, -di / den);
        for j in k + 1..n {
            let jk = 2 * (j * n + k);
            col[2 * j] = s[jk]; col[2 * j + 1] = s[jk + 1];
            cols[2 * j] = -s[jk + 1]; cols[2 * j + 1] = s[jk];
        }
        unsafe {
            let sp = s.as_mut_ptr();
            for i in k + 1..n {
                let ik = 2 * (i * n + k);
                let (ar, ai) = (s[ik], s[ik + 1]);
                let (lr, li) = (ar * ir - ai * ii, ar * ii + ai * ir);
                let (vr, vi) = (f64x2_splat(lr), f64x2_splat(li));
                let row = sp.add(2 * i * n);
                for j in k + 1..=i {
                    let q = row.add(2 * j) as *mut v128;
                    let t = f64x2_add(f64x2_mul(vr, v128_load(col.as_ptr().add(2 * j) as *const v128)),
                                      f64x2_mul(vi, v128_load(cols.as_ptr().add(2 * j) as *const v128)));
                    v128_store(q, f64x2_sub(v128_load(q), t));
                }
            }
        }
        for i in k + 1..n {
            let ik = 2 * (i * n + k);
            let (ar, ai) = (s[ik], s[ik + 1]);
            s[ik] = ar * ir - ai * ii; s[ik + 1] = ar * ii + ai * ir;
        }
    }
    true
}
// solve with the factored S on the slice x[off .. off + 2n)
fn dense_solve(s: &[f64], n: usize, x: &mut [f64], off: usize) {
    for k in 0..n {
        let (yr, yi) = (x[off + 2 * k], x[off + 2 * k + 1]);
        for i in k + 1..n {
            let ik = 2 * (i * n + k);
            let (lr, li) = (s[ik], s[ik + 1]);
            x[off + 2 * i] -= lr * yr - li * yi; x[off + 2 * i + 1] -= lr * yi + li * yr;
        }
    }
    for k in 0..n {
        let kk = 2 * (k * n + k);
        let (dr, di) = (s[kk], s[kk + 1]);
        let den = dr * dr + di * di;
        let (xr, xi) = (x[off + 2 * k], x[off + 2 * k + 1]);
        x[off + 2 * k] = (xr * dr + xi * di) / den; x[off + 2 * k + 1] = (xi * dr - xr * di) / den;
    }
    for k in (0..n).rev() {
        let (mut sr, mut si) = (0.0, 0.0);
        for i in k + 1..n {
            let ik = 2 * (i * n + k);
            let (lr, li) = (s[ik], s[ik + 1]);
            let (xr, xi) = (x[off + 2 * i], x[off + 2 * i + 1]);
            sr += lr * xr - li * xi; si += lr * xi + li * xr;
        }
        x[off + 2 * k] -= sr; x[off + 2 * k + 1] -= si;
    }
}

// ------------------------------------------------------------- solvers
trait Solve {
    fn set_eps(&mut self, eps: &[f64]) -> i32;
    fn solve_raw(&mut self, x: &mut [f64]);
}

pub struct Full<T> { p: Box<Prob>, band: Band<T>, xt: Vec<f32> }
impl<T: Real> Solve for Full<T> {
    fn set_eps(&mut self, eps: &[f64]) -> i32 {
        let n = self.p.n;
        fill_natural(&mut self.band, &self.p, eps, 0, n);
        if self.band.factor(0, n).is_err() { 1 } else { 0 }
    }
    fn solve_raw(&mut self, x: &mut [f64]) {
        if fast() && T::solve_full(self, x) { return; }
        let (n, bd, xp) = (self.p.n, &self.band, x.as_mut_ptr());
        unsafe { T::fwd(bd, xp, 0, n, 0, 1); }
        bd.diag(x, 0, n, 0, 1);
        unsafe { T::back(bd, xp, 0, n, 0, 1); }
    }
}

// Twisted factorization for problems where eps changes only in columns
// [c1, c2): T = columns [0, c2) factored from the top (the exterior [0, c1)
// once), B = columns (c2, nx) from the bottom (once), and the dense Schur
// complement on the window column c2:
//   S = A_WW - A_WT A_TT^-1 A_TW - A_WB A_BB^-1 A_BW.
pub struct Twisted<T> {
    p: Box<Prob>, c1: usize, b: usize, t: usize,
    top: Band<T>, bot: Band<T>,
    s: Vec<f64>, wbot: Vec<f64>, aww: Vec<f64>, ckpt: Vec<T>, top_ext: Vec<T>,
    col: Vec<f64>, cols: Vec<f64>, ready: bool, xt: Vec<f32>, xb: Vec<f32>,
}
impl<T: Real> Twisted<T> {
    fn new(p: Box<Prob>, c1: usize, c2: usize) -> Self {
        let (ny, n) = (p.ny, p.n);
        let t = c2 * ny;
        Twisted {
            c1, b: ny, t, top: Band::new(t + ny, ny), bot: Band::new(n - t, ny),
            s: vec![0.0; 2 * ny * ny], wbot: vec![], aww: vec![], ckpt: vec![], top_ext: vec![],
            col: vec![0.0; 2 * ny], cols: vec![0.0; 2 * ny], ready: false, xt: vec![], xb: vec![], p,
        }
    }
    fn set(m: &mut [f64], b: usize, p: usize, q: usize, re: f64, im: f64) {
        m[2 * (p * b + q)] = re; m[2 * (p * b + q) + 1] = im;
        m[2 * (q * b + p)] = re; m[2 * (q * b + p) + 1] = im;
    }
    fn init(&mut self, eps: &[f64]) -> i32 {
        let (b, t, n, ny) = (self.b, self.t, self.p.n, self.p.ny);
        let nbot = n - t;
        // bottom: reversed rows [0, nbot), pivots [0, nbot - b)
        fill_reversed(&mut self.bot, &self.p, eps, 0, nbot);
        if self.bot.factor(0, nbot - b).is_err() { return 1; }
        // W block from the bottom sweep, as a dense natural-index matrix
        self.wbot = vec![0.0; 2 * b * b];
        for p in 0..b {
            let r = nbot - 1 - p;
            for o in 0..=p {
                let (re, im) = self.bot.at(r * self.bot.w + o);
                Self::set(&mut self.wbot, b, p, p - o, re, im);
            }
        }
        // A_WW (natural, unswept): W is one full column, so it is tridiagonal
        self.aww = vec![0.0; 2 * b * b];
        for p in 0..b {
            let k = t + p;
            let pr = &self.p;
            Self::set(&mut self.aww, b, p, p, pr.base[2 * k] + pr.w[2 * k] * eps[k], pr.base[2 * k + 1] + pr.w[2 * k + 1] * eps[k]);
            if p < b - 1 { let (cr, ci) = (pr.cy[2 * k], pr.cy[2 * k + 1]); Self::set(&mut self.aww, b, p, p + 1, cr, ci); }
        }
        // top exterior once, then checkpoint the partially updated rows as deltas
        let k1 = self.c1 * ny;
        fill_natural(&mut self.top, &self.p, eps, 0, t + b);
        if k1 > 0 {
            let w = self.top.w;
            let raw = self.top.a[2 * k1 * w..2 * (k1 + b) * w].to_vec();
            if self.top.factor(0, k1).is_err() { return 1; }
            let after = &self.top.a[2 * k1 * w..2 * (k1 + b) * w];
            self.ckpt = after.iter().zip(raw.iter()).map(|(&x, &y)| x - y).collect();
            // pivots [0, k1) stay factored for good: save them
            self.top_ext = self.top.a[..2 * k1 * w].to_vec();
        }
        self.ready = true;
        0
    }
}
impl<T: Real> Solve for Twisted<T> {
    fn set_eps(&mut self, eps: &[f64]) -> i32 {
        if !self.ready { let e = self.init(eps); if e != 0 { return e; } }
        let (b, t, ny) = (self.b, self.t, self.p.ny);
        let k1 = self.c1 * ny;
        let w = self.top.w;
        // refill and refactor the variable part of T
        if k1 > 0 { let l = self.top_ext.len(); self.top.a[..l].copy_from_slice(&self.top_ext); }
        fill_natural(&mut self.top, &self.p, eps, k1, t + b);
        if k1 > 0 {
            let off = 2 * k1 * w;
            for (m, &c) in self.ckpt.iter().enumerate() { self.top.a[off + m] += c; }
        }
        if self.top.factor(k1, t).is_err() { return 1; }
        // S = Wtop + Wbot - Aww, then dense LDL^T
        for p in 0..b {
            for o in 0..b - p {
                let (re0, im0) = self.top.at((t + p) * w + o);
                let q = p + o;
                let m = 2 * (p * b + q);
                let re = re0 + self.wbot[m] - self.aww[m];
                let im = im0 + self.wbot[m + 1] - self.aww[m + 1];
                Self::set(&mut self.s, b, p, q, re, im);
            }
        }
        if !dense_ldl(&mut self.s, b, &mut self.col, &mut self.cols) { return 2; }
        0
    }
    fn solve_raw(&mut self, x: &mut [f64]) {
        if fast() && T::solve_twisted(self, x) { return; }
        let (b, t, n) = (self.b, self.t, self.p.n);
        let nbot = n - t;
        let rb = (n - 1) as isize;
        let xp = x.as_mut_ptr();
        unsafe {
            T::fwd(&self.top, xp, 0, t, 0, 1);
            T::fwd(&self.bot, xp, 0, nbot - b, rb, -1);
        }
        self.top.diag(x, 0, t, 0, 1);
        self.bot.diag(x, 0, nbot - b, rb, -1);
        dense_solve(&self.s, b, x, 2 * t);
        unsafe {
            T::back(&self.top, xp, 0, t, 0, 1);
            T::back(&self.bot, xp, 0, nbot - b, rb, -1);
        }
    }
}

// a solver of either kind and precision; f32 solves are refined in f64
pub struct Solver { s: Box<dyn Solve>, f32: bool, eps: Vec<f64>, p: Box<Prob>, f: Vec<f64>, r: Vec<f64>, pub iters: i32 }

unsafe fn prob_copy(p: *const Prob) -> Box<Prob> {
    let p = &*p;
    Box::new(Prob { nx: p.nx, ny: p.ny, n: p.n, base: p.base.clone(), w: p.w.clone(), cx: p.cx.clone(), cy: p.cy.clone() })
}
fn wrap(s: Box<dyn Solve>, f32: bool, p: Box<Prob>) -> *mut Solver {
    let n = p.n;
    let (e, v) = if f32 { (vec![0.0; n], vec![0.0; 2 * n]) } else { (vec![], vec![]) };
    Box::into_raw(Box::new(Solver { s, f32, eps: e, p, f: v.clone(), r: v, iters: 0 }))
}

// prec: 64 or 32
#[no_mangle]
pub unsafe extern "C" fn full_new(p: *const Prob, prec: i32) -> *mut Solver {
    let pb = prob_copy(p);
    let n = pb.n; let ny = pb.ny;
    if prec == 32 { wrap(Box::new(Full::<f32> { p: prob_copy(p), band: Band::new(n, ny), xt: vec![] }), true, pb) }
    else { wrap(Box::new(Full::<f64> { p: prob_copy(p), band: Band::new(n, ny), xt: vec![] }), false, pb) }
}
#[no_mangle]
pub unsafe extern "C" fn twisted_new(p: *const Prob, c1: usize, c2: usize, prec: i32) -> *mut Solver {
    let pb = prob_copy(p);
    if prec == 32 { wrap(Box::new(Twisted::<f32>::new(prob_copy(p), c1, c2)), true, pb) }
    else { wrap(Box::new(Twisted::<f64>::new(prob_copy(p), c1, c2)), false, pb) }
}
#[no_mangle]
pub unsafe extern "C" fn solver_free(s: *mut Solver) { drop(Box::from_raw(s)); }

// 0 ok, 1 zero pivot in a band, 2 zero pivot in the window
#[no_mangle]
pub unsafe extern "C" fn solver_set_eps(s: *mut Solver, eps: *const f64) -> i32 {
    let s = &mut *s;
    let e = core::slice::from_raw_parts(eps, s.p.n);
    if s.f32 { s.eps.copy_from_slice(e); }
    s.s.set_eps(e)
}

// iterative refinement: stop when the update is below TOL of the solution
// (max norm), or after MAXIT corrections
static mut TOL: f64 = 1e-12;
// f32 vectors in the correction solves (else f64 vectors with f32 factors)
static mut FAST_: bool = true;
#[no_mangle]
pub unsafe extern "C" fn set_fast(on: i32) { FAST_ = on != 0; }
#[inline(always)] fn fast() -> bool { unsafe { FAST_ } }
static mut MAXIT: i32 = 10;
#[no_mangle]
pub unsafe extern "C" fn set_refine(tol: f64, maxit: i32) { TOL = tol; MAXIT = maxit; }

// solves A x = f in place (x holds f on entry); returns the number of
// refinement steps (0 for f64)
#[no_mangle]
pub unsafe extern "C" fn solver_solve(s: *mut Solver, x: *mut f64) -> i32 {
    let s = &mut *s;
    let n = s.p.n;
    let x = core::slice::from_raw_parts_mut(x, 2 * n);
    if !s.f32 { s.s.solve_raw(x); return 0; }
    s.f.copy_from_slice(x);
    s.s.solve_raw(x);
    let mut it = 0;
    let mut last = f64::INFINITY;
    while it < MAXIT {
        s.p.residual(&s.eps, x, &s.f, &mut s.r);
        s.s.solve_raw(&mut s.r);
        let (mut dm, mut xm) = (0.0f64, 0.0f64);
        for m in 0..2 * n { x[m] += s.r[m]; dm = dm.max(s.r[m].abs()); xm = xm.max(x[m].abs()); }
        it += 1;
        // done when the update, or the next one predicted from the
        // contraction so far, is below TOL
        let rho = dm / last;
        last = dm;
        if !(dm > TOL * xm) || (it >= 2 && rho < 0.1 && rho * dm <= TOL * xm) { break; }
    }
    s.iters = it;
    it
}
