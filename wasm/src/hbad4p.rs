//! HBAD4P, the stand-level process cohort model: src/plugins/HBAD4P/HBAD4P.jl (the kernel), the parts the scenario runs. A cell = key k x FIA
//! 2-inch class j x lane v; up to NATOM diameter atoms a cell, a mean height and age. Indices here count from 0: local cell li = (k NCLS + j) NL + v.
//! Left out (they feed the likelihood only, never the dynamics): the v1 subplot shares V / VX and the observation blur (finish_site!).

pub const NCLS: usize = 16;
pub const NATOM: usize = 16;
pub const NL: usize = 3;
const MBIN: f64 = 1e6;
pub const RSCALE: f64 = 185.2;
pub const DSEED: f64 = 12.7;
pub const SEED_MIN: f64 = 1.0;
pub const D_REC: f64 = 2.54;
pub const A_REC: f64 = 4.5;
pub const CREF: f64 = 390.1;
const DH_OT: f64 = 1.0;
const CAPB: usize = 4 * NATOM;
const PI: f64 = std::f64::consts::PI;

/// CLS_LO[1] (cm)
const CLS_LO1: f64 = 2.54;

#[inline] fn sq(x: f64) -> f64 { x * x }

/// Julia `dclass`: class 1..16 of a diameter (cm), 0 below 1 in
#[inline]
pub fn dclass(d: f64) -> usize {
    if d < CLS_LO1 - 1e-9 { 0 } else { NCLS.min(((d / 2.54 + 1.0) / 2.0 + 1e-9).floor() as usize) }
}

/// Julia `lanes(mode)`: nodes and weights
pub fn lanes(mode: &str) -> Result<([f64; 3], [f64; 3]), String> {
    match mode {
        "sym" => Ok(([0.0, -(2f64.sqrt()), 2f64.sqrt()], [0.5, 0.25, 0.25])),
        "fvs" => {
            let z = [-0.14228, 1.271, -1.549]; let w = [0.60, 0.25, 0.15];
            let m = z[0] * w[0] + z[1] * w[1] + z[2] * w[2];
            let sd = (w[0] * sq(z[0] - m) + w[1] * sq(z[1] - m) + w[2] * sq(z[2] - m)).sqrt();
            Ok(([(z[0] - m) / sd, (z[1] - m) / sd, (z[2] - m) / sd], w))
        }
        _ => Err(format!("lane mode {mode}: :sym | :fvs")),
    }
}

/// Julia `SpP4`
#[derive(Clone, Copy, Debug)]
pub struct SpP4 { pub ln_eps: f64, pub ln_f: f64, pub hmax: f64, pub st: f64, pub longevity: f64, pub tref: f64 }
pub const SPP4_FIELDS: [&str; 6] = ["lnε", "lnF", "Hmax", "ST", "longevity", "Tref"];

/// Julia `GlobP4`, the fields in their order
#[derive(Clone, Copy, Debug, Default)]
pub struct GlobP4 {
    pub b: f64, pub a: f64, pub g_r: f64, pub theta: f64, pub omega: f64,
    pub s: f64, pub c: f64, pub eta: f64, pub lambda: f64, pub mu: f64, pub kh: f64,
    pub m0: f64, pub ms: f64, pub sigma_st: f64, pub beta: f64, pub zeta: f64, pub m_w: f64, pub m_a: f64,
    pub p_d: f64, pub p_h: f64, pub p_m: f64, pub sigma_v: f64, pub sdimax: f64, pub am: f64, pub rho: f64, pub f0: f64,
    pub beta_t: f64, pub beta_c: f64, pub kappa: f64,
    pub lambda0: f64, pub lambda1: f64, pub eps0: f64, pub omega_r: f64,
    pub sd_m: f64, pub beta_s: f64, pub beta_sm: f64,
}
pub const GLOB_FIELDS: [&str; 36] = ["b", "a", "gR", "θ", "ω", "s", "c", "η", "λ", "μ", "kh", "m0", "ms", "σST", "β", "ζ", "mW", "mA", "pD", "pH", "pM", "σv",
    "sdimax", "am", "ρ", "f0", "βT", "βC", "κ", "λ0", "λ1", "ε0", "ωR", "sdM", "βS", "βSm"];
impl GlobP4 {
    pub fn from_vec(v: &[f64]) -> GlobP4 {
        GlobP4 { b: v[0], a: v[1], g_r: v[2], theta: v[3], omega: v[4], s: v[5], c: v[6], eta: v[7], lambda: v[8], mu: v[9], kh: v[10],
            m0: v[11], ms: v[12], sigma_st: v[13], beta: v[14], zeta: v[15], m_w: v[16], m_a: v[17], p_d: v[18], p_h: v[19], p_m: v[20], sigma_v: v[21],
            sdimax: v[22], am: v[23], rho: v[24], f0: v[25], beta_t: v[26], beta_c: v[27], kappa: v[28], lambda0: v[29], lambda1: v[30], eps0: v[31],
            omega_r: v[32], sd_m: v[33], beta_s: v[34], beta_sm: v[35] }
    }
}

/// Julia `hstar`
#[inline]
pub fn hstar(p: &SpP4, g: &GlobP4, d: f64) -> f64 { let h = p.hmax - 1.37; 1.37 + h * (1.0 - (-g.s * d / h).exp()).powf(g.c) }
#[inline] fn qmd(n: f64, b: f64) -> f64 { if n > 0.0 { 100.0 * (4.0 * b / (PI * n)).sqrt() } else { 0.0 } }
#[inline] pub fn ba(n: f64, d: f64) -> f64 { n * PI / 4.0 * sq(d / 100.0) }
#[inline] fn ft_rel(p: &SpP4, g: &GlobP4, t: f64) -> f64 { if t.is_nan() { 1.0 } else { (g.beta_t * (t - p.tref)).exp() } }

// ---------------------------------------------------------------- lookup tables (Julia `Tabs`)
const TD: f64 = 0.02; const TN: usize = 12_501; const TH: f64 = 1e-4; const THN: usize = 10_001;
pub struct Tabs { ht: Vec<f64>, pb: Vec<f64>, pz: Vec<f64>, ps: Vec<f64>, hy: Vec<f64> }
impl Tabs {
    pub fn new(p: &[SpP4], g: &GlobP4) -> Tabs {
        let d = |i: usize| i as f64 * TD;
        let mut ht = Vec::with_capacity(TN * p.len());
        for q in p { for i in 0..TN { ht.push(hstar(q, g, d(i))); } }
        Tabs { ht, pb: (0..TN).map(|i| (d(i) / 20.0).powf(g.b)).collect(), pz: (0..TN).map(|i| if d(i) > 0.0 { (d(i) / 20.0).powf(g.zeta) } else { f64::INFINITY }).collect(),
            ps: (0..TN).map(|i| (d(i) / 25.4).powf(1.605)).collect(), hy: (0..THN).map(|i| (i as f64 * TH).powf(g.theta)).collect() }
    }
}
/// Julia `lut` (linear interpolation; beyond the table the exact function)
#[inline]
fn lut(v: &[f64], x: f64, step: f64, f: impl Fn(f64) -> f64) -> f64 {
    let u = x / step;
    if u < 0.0 || u >= (v.len() as f64) - 1.0 { return f(x); }
    let i = u.floor(); let w = u - i; let i = i as usize;
    (1.0 - w) * v[i] + w * v[i + 1]
}
#[inline] fn ht(t: &Tabs, p: &SpP4, g: &GlobP4, k: usize, d: f64) -> f64 { lut(&t.ht[k * TN..(k + 1) * TN], d, TD, |x| hstar(p, g, x)) }
#[inline] fn pw_b(t: &Tabs, g: &GlobP4, d: f64) -> f64 { lut(&t.pb, d, TD, |x| (x / 20.0).powf(g.b)) }
#[inline] fn pw_z(t: &Tabs, g: &GlobP4, d: f64) -> f64 { if d < TD { (d / 20.0).powf(g.zeta) } else { lut(&t.pz, d, TD, |x| (x / 20.0).powf(g.zeta)) } }
#[inline] fn sdi_t(t: &Tabs, n: f64, d: f64) -> f64 { n * lut(&t.ps, d, TD, |x| (x / 25.4).powf(1.605)) }
#[inline] fn hyd_t(t: &Tabs, g: &GlobP4, x: f64) -> f64 { lut(&t.hy, x, TH, |y| y.powf(g.theta)) }
pub fn ht_pub(t: &Tabs, p: &SpP4, g: &GlobP4, k: usize, d: f64) -> f64 { ht(t, p, g, k, d) }

// ---------------------------------------------------------------- atom buffers
#[inline] fn gapbin(x: f64) -> f64 { (x.max(0.0) * MBIN).floor() }
#[inline] fn gapint(x: f64) -> i64 { gapbin(x) as i64 }
#[inline]
fn mrg(bn: &mut [f64], bd: &mut [f64], x: usize, y: usize) { let m = bn[x] + bn[y]; bd[x] = ((bn[x] * sq(bd[x]) + bn[y] * sq(bd[y])) / m).sqrt(); bn[x] = m; }

/// Julia `buf_add!` (slots base .. base + cap; returns the count)
#[inline]
pub fn buf_add(bn: &mut [f64], bd: &mut [f64], base: usize, c: usize, cap: usize, n: f64, d: f64) -> usize {
    if !(n > 0.0) { return c; }
    if c < cap { bn[base + c] = n; bd[base + c] = d; return c + 1; }
    let mut q = 0; let mut best = f64::INFINITY;
    for t in 0..c { let e = gapbin((bd[base + t] - d).abs()); if e < best { best = e; q = t; if e == 0.0 { break; } } }
    let m = bn[base + q] + n; bd[base + q] = ((bn[base + q] * sq(bd[base + q]) + n * sq(d)) / m).sqrt(); bn[base + q] = m;
    c
}

/// Julia `MergeWS` (1-based slots kept: index 0 unused)
pub struct MergeWS { g: Vec<i64>, nxt: Vec<usize>, prv: Vec<usize> }
impl MergeWS { pub fn new(n: usize) -> MergeWS { MergeWS { g: vec![0; n + 1], nxt: vec![0; n + 2], prv: vec![0; n + 2] } } }

/// Julia `compact!`: sort by D (stable insertion sort), merge the closest adjacent pair while more than natom atoms or a pair bins to 0.
/// Up to CAPB atoms the merging runs on packed arrays (`merge_packed`, the same merges in the same order), beyond on Julia's linked slots.
pub fn compact(bn: &mut [f64], bd: &mut [f64], base: usize, c: usize, natom: usize, w: &mut MergeWS) -> usize {
    for u in 1..c {
        let n = bn[base + u]; let d = bd[base + u]; let mut t = u;
        while t >= 1 && bd[base + t - 1] > d { bn[base + t] = bn[base + t - 1]; bd[base + t] = bd[base + t - 1]; t -= 1; }
        bn[base + t] = n; bd[base + t] = d;
    }
    if c < 2 { return c; }
    if c <= CAPB { return merge_packed(&mut bn[base..base + c], &mut bd[base..base + c], natom); }
    merge_linked(bn, bd, base, c, natom, w)
}

/// `compact!`'s merging for up to CAPB sorted atoms, the atoms left in place and linked: the pair to merge is the smallest key gap << 6 | slot
/// (Julia's first smallest gap), found from the keys' minima by blocks of 8 slots. One merge a `step`, so that independent buffers can go in step.
struct Mg { k: [u64; CAPB], bm: [u64; CAPB / 8], nxt: [u8; CAPB], prv: [u8; CAPB], c: usize, cc: usize, nb: usize, natom: usize, on: bool }
impl Mg {
    const NEW: Mg = Mg { k: [u64::MAX; CAPB], bm: [u64::MAX; CAPB / 8], nxt: [0; CAPB], prv: [0; CAPB], c: 0, cc: 0, nb: 0, natom: 0, on: false };
    #[inline(always)] fn key(g: i64, u: usize) -> u64 { ((g as u64) << 6) | u as u64 }
    #[inline(always)] fn bmin(&self, b: usize) -> u64 { let s = &self.k[8 * b..8 * b + 8]; let mut m = s[0]; for &x in &s[1..] { m = m.min(x); } m }
    /// a new key; the block's minimum found again only where it went up
    #[inline(always)] fn set(&mut self, u: usize, v: u64) { let (o, b) = (self.k[u], u / 8); self.k[u] = v; if v <= self.bm[b] { self.bm[b] = v; } else if o == self.bm[b] { self.bm[b] = self.bmin(b); } }
    #[inline(always)]
    fn start(&mut self, d: &[f64], natom: usize) {
        let c = d.len(); self.c = c; self.cc = c; self.natom = natom; self.on = false;
        if c < 2 || (c <= natom && (0..c - 1).all(|u| gapint(d[u + 1] - d[u]) != 0)) { return; }      // nothing to merge
        self.on = true; let nb = (c + 7) / 8; self.nb = nb;
        for u in 0..c - 1 { self.k[u] = Mg::key(gapint(d[u + 1] - d[u]), u); self.nxt[u] = (u + 1) as u8; self.prv[u] = u.wrapping_sub(1) as u8; }
        for u in c - 1..8 * nb { self.k[u] = u64::MAX; }
        self.nxt[c - 1] = c as u8; self.prv[c - 1] = c.wrapping_sub(2) as u8;
        for b in 0..nb { self.bm[b] = self.bmin(b); }
    }
    #[inline(always)]
    fn step(&mut self, n: &mut [f64], d: &mut [f64]) {
        if self.cc < 2 { self.on = false; return; }
        let mut m = self.bm[0]; for &x in &self.bm[1..self.nb] { m = m.min(x); }
        let best = (m >> 6) as i64; let p = (m & 63) as usize;
        if m == u64::MAX || !(self.cc > self.natom || best == 0) { self.on = false; return; }
        let c = self.c; let x = self.nxt[p] as usize & 63; mrg(n, d, p, x);
        let nn = self.nxt[x] as usize; self.nxt[p] = nn as u8; if nn < c { self.prv[nn & 63] = p as u8; } self.cc -= 1;
        self.set(x, u64::MAX);
        self.set(p, if nn < c { Mg::key(gapint(d[nn] - d[p]), p) } else { u64::MAX });
        if p > 0 { let q = self.prv[p] as usize & 63; self.set(q, Mg::key(gapint(d[p] - d[q]), q)); }
    }
    #[inline(always)]
    fn finish(&self, n: &mut [f64], d: &mut [f64]) -> usize {
        if self.cc == self.c { return self.c; }
        let mut t = 0; let mut u = 0;
        while u < self.c { n[t] = n[u]; d[t] = d[u]; t += 1; u = self.nxt[u] as usize; }
        self.cc
    }
}
fn merge_packed(n: &mut [f64], d: &mut [f64], natom: usize) -> usize {
    let mut m = Mg::NEW; m.start(d, natom);
    while m.on { m.step(n, d); }
    m.finish(n, d)
}
/// `compact!` (sort, merge) of three buffers of CAPB slots side by side, counts `c` each at most CAPB: their merges in step
fn compact3(bn: &mut [f64], bd: &mut [f64], c: [usize; 3], natom: usize) -> [usize; 3] {
    let (n0, r) = bn.split_at_mut(CAPB); let (n1, n2) = r.split_at_mut(CAPB); let (d0, r) = bd.split_at_mut(CAPB); let (d1, d2) = r.split_at_mut(CAPB);
    let (n0, n1, n2, d0, d1, d2) = (&mut n0[..c[0]], &mut n1[..c[1]], &mut n2[..c[2]], &mut d0[..c[0]], &mut d1[..c[1]], &mut d2[..c[2]]);
    for (n, d) in [(&mut *n0, &mut *d0), (&mut *n1, &mut *d1), (&mut *n2, &mut *d2)] {
        for u in 1..n.len() { let x = n[u]; let y = d[u]; let mut t = u; while t >= 1 && d[t - 1] > y { n[t] = n[t - 1]; d[t] = d[t - 1]; t -= 1; } n[t] = x; d[t] = y; }
    }
    let (mut a, mut b, mut e) = (Mg::NEW, Mg::NEW, Mg::NEW); a.start(d0, natom); b.start(d1, natom); e.start(d2, natom);
    while a.on || b.on || e.on { if a.on { a.step(n0, d0); } if b.on { b.step(n1, d1); } if e.on { e.step(n2, d2); } }
    [a.finish(n0, d0), b.finish(n1, d1), e.finish(n2, d2)]
}

/// `compact!`'s merging on Julia's linked slots (sorted atoms in base .. base + c)
pub fn merge_linked(bn: &mut [f64], bd: &mut [f64], base: usize, c: usize, natom: usize, w: &mut MergeWS) -> usize {
    if w.g.len() < c + 1 { *w = MergeWS::new(c); }
    // slots 1..=c (Julia's), slot s is base + s - 1
    let s = |x: usize| base + x - 1;
    let m = i64::MAX; let mut cc = c; let mut l = c - 1;
    for u in 1..=l { w.g[u] = gapint(bd[s(u + 1)] - bd[s(u)]); w.nxt[u] = u + 1; w.prv[u] = u - 1; }
    w.nxt[c] = c + 1; w.prv[c] = c - 1;
    while cc >= 2 {
        let mut best = m;
        for u in 1..=l { best = best.min(w.g[u]); }
        if !(cc > natom || best == 0) { break; }
        let mut p = 1; while w.g[p] != best { p += 1; }
        let x = w.nxt[p]; mrg(bn, bd, s(p), s(x));
        let nn = w.nxt[x]; w.nxt[p] = nn; if nn <= c { w.prv[nn] = p; } w.g[x] = m; cc -= 1;
        w.g[p] = if nn <= c { gapint(bd[s(nn)] - bd[s(p)]) } else { m };
        let q = w.prv[p]; if q >= 1 { w.g[q] = gapint(bd[s(p)] - bd[s(q)]); }
        while l >= 1 && w.g[l] == m { l -= 1; }
    }
    if cc == c { return c; }
    let mut t = 0; let mut u = 1;
    while u <= c { t += 1; bn[s(t)] = bn[s(u)]; bd[s(t)] = bd[s(u)]; u = w.nxt[u]; }
    cc
}

// ---------------------------------------------------------------- one site (a stand) and its scratch
/// One stand's working state (Julia `Sites4` for one site + the thread's `Scratch`): every array has a slot per local cell.
pub struct Site {
    pub nk: usize, pub nc: usize,
    pub n: Vec<f64>, pub b: Vec<f64>, pub h: Vec<f64>, pub a: Vec<f64>,
    pub planted: bool, pub w: f64, pub wn: f64, pub t: f64, pub c: f64, pub q: f64, pub cap: f64,
    pub seed0: Vec<bool>, pub lz: [f64; 3], pub lw: [f64; 3],
    // scratch
    pub an: Vec<f64>, pub ad: Vec<f64>, pub ac: Vec<usize>, pub occ: Vec<usize>, pub no: usize,
    nl: Vec<usize>, nn: usize, stamp: Vec<u64>, st: u64,
    sd: Vec<f64>, o: Vec<f64>, g: Vec<f64>, dd: Vec<f64>, dh: Vec<f64>, ord: Vec<usize>, act: Vec<usize>,
    add_: Vec<f64>, asv: Vec<f64>, in_h: Vec<f64>, in_a: Vec<f64>, in_g: Vec<f64>, ps: Vec<f64>, ks: Vec<f64>,
    bn: Vec<f64>, bd: Vec<f64>, bc: Vec<usize>, gn: [f64; NCLS], gb: [f64; NCLS], gt: [usize; NCLS], ws: MergeWS, mo: [(usize, usize); 3 * NATOM], tmp: Vec<usize>,
}

#[inline] pub fn cell(k: usize, j: usize, v: usize) -> usize { (k * NCLS + j) * NL + v }

impl Site {
    pub fn new(nk: usize) -> Site {
        let n = nk * NCLS * NL;
        Site { nk, nc: n, n: vec![0.0; n], b: vec![0.0; n], h: vec![0.0; n], a: vec![0.0; n], planted: false, w: 0.0, wn: 0.0, t: 0.0, c: 0.0, q: 0.0, cap: f64::INFINITY,
            seed0: vec![false; nk], lz: [0.0; 3], lw: [0.0; 3],
            an: vec![0.0; n * NATOM], ad: vec![0.0; n * NATOM], ac: vec![0; n], occ: vec![0; n], no: 0, nl: vec![0; n], nn: 0, stamp: vec![0; n], st: 0,
            sd: vec![0.0; n], o: vec![0.0; n], g: vec![1.0; n], dd: vec![0.0; n], dh: vec![0.0; n], ord: vec![0; n], act: vec![0; n],
            add_: vec![0.0; n * NATOM], asv: vec![0.0; n * NATOM], in_h: vec![0.0; n], in_a: vec![0.0; n], in_g: vec![0.0; n], ps: vec![0.0; n + 1], ks: vec![0.0; nk],
            bn: vec![0.0; n * CAPB], bd: vec![0.0; n * CAPB], bc: vec![0; n], gn: [0.0; NCLS], gb: [0.0; NCLS], gt: [0; NCLS], ws: MergeWS::new(CAPB), mo: [(0, 0); 3 * NATOM], tmp: vec![0; n] }
    }
    #[inline] fn key(&self, li: usize) -> usize { li / (NCLS * NL) }
    #[inline] fn class(&self, li: usize) -> usize { (li / NL) % NCLS + 1 }
    #[inline] fn lane(&self, li: usize) -> usize { li % NL }

    /// Julia `make_sites4` + `load_site!` for one site: `cells` = the occupied cells' atoms (any order); atoms of N 0 are dropped, a cell's atoms sorted by D.
    /// H and A (every cell) are the stand's own.
    pub fn load(&mut self, cells: &std::collections::BTreeMap<usize, Vec<(f64, f64)>>, h: &[f64], a: &[f64]) -> Result<(), String> {
        for q in 0..self.no { let li = self.occ[q]; self.ac[li] = 0; }
        self.no = 0;
        self.n.iter_mut().for_each(|x| *x = 0.0); self.b.iter_mut().for_each(|x| *x = 0.0);
        self.h.copy_from_slice(h); self.a.copy_from_slice(a);
        for (&li, at) in cells {
            if !at.iter().any(|x| x.0 > 0.0) { continue; }
            if at.len() > NATOM { return Err(format!("make_sites4: cell {} has {} > NATOM atoms", li + 1, at.len())); }
            let mut s = [(0.0, 0.0); NATOM]; s[..at.len()].copy_from_slice(at); let s = &mut s[..at.len()];
            for u in 1..s.len() { let x = s[u]; let mut t = u; while t >= 1 && s[t - 1].1 > x.1 { s[t] = s[t - 1]; t -= 1; } s[t] = x; }
            let mut c = 0;
            for &(n, d) in s.iter() { if !(n > 0.0) { continue; } self.an[li * NATOM + c] = n; self.ad[li * NATOM + c] = d; c += 1; self.n[li] += n; self.b[li] += ba(n, d); }
            self.ac[li] = c; self.occ[self.no] = li; self.no += 1;
        }
        Ok(())
    }
    /// the occupied cells' atoms of N > 0 (Julia: what `_h4_grow!` writes back into the stand)
    pub fn store(&self, out: &mut std::collections::BTreeMap<usize, Vec<(f64, f64)>>) {
        out.clear();
        for q in 0..self.no {
            let li = self.occ[q];
            let at: Vec<(f64, f64)> = (0..self.ac[li]).filter(|&m| self.an[li * NATOM + m] > 0.0).map(|m| (self.an[li * NATOM + m], self.ad[li * NATOM + m])).collect();
            if !at.is_empty() { out.insert(li, at); }
        }
    }

    #[inline]
    fn touch(&mut self, li: usize) {
        if self.stamp[li] != self.st {
            self.stamp[li] = self.st; self.bc[li] = 0; self.in_h[li] = 0.0; self.in_a[li] = 0.0; self.in_g[li] = 0.0; self.nl[self.nn] = li; self.nn += 1;
        }
    }

    /// Julia `overtopping!`
    fn overtopping(&mut self, na: usize, sdimax: f64) {
        sort_by_h(&self.act[..na], &mut self.ord[..na], &mut self.tmp[..na], &self.h);
        self.ps[0] = 0.0;
        for q in 0..na { self.ps[q + 1] = self.ps[q] + self.sd[self.ord[q]]; }
        let tot = self.ps[na]; let mut qa = 0; let mut qb = 0;
        for q in 0..na {
            let hq = self.h[self.ord[q]];
            while qa < na && self.h[self.ord[qa]] < hq - DH_OT { qa += 1; }
            while qb < na && self.h[self.ord[qb]] <= hq + DH_OT { qb += 1; }
            let mut o = tot - self.ps[qb];
            for t in qa..qb { let j = self.ord[t]; o += self.sd[j] * (0.5 + (self.h[j] - hq) / (2.0 * DH_OT)).clamp(0.0, 1.0); }
            self.o[self.ord[q]] = o / sdimax;
        }
    }
    /// Julia `competition!`: returns (na, RD)
    fn competition(&mut self, g: &GlobP4, tb: &Tabs) -> (usize, f64) {
        let mut na = 0; let mut tot = 0.0;
        for q in 0..self.no {
            let li = self.occ[q];
            if self.n[li] > 1e-9 { self.act[na] = li; na += 1; self.sd[li] = sdi_t(tb, self.n[li], qmd(self.n[li], self.b[li])); tot += self.sd[li]; }
        }
        self.overtopping(na, g.sdimax);
        (na, tot / g.sdimax)
    }

    /// Julia `step_site!` (one site, step Δ)
    pub fn step(&mut self, p: &[SpP4], g: &GlobP4, dt: f64, tb: &Tabs) {
        let (na, rd) = self.competition(g, tb);
        let pl = self.planted; let w = self.w; let wn = self.wn; let tt = self.t;
        let f_h = if pl { g.p_h.exp() } else { 1.0 }; let f_d = if pl { g.p_d.exp() } else { 1.0 };
        let f_m = (if pl { g.p_m.exp() } else { 1.0 }) * (g.m_w * (wn - w) / 0.1).exp();
        let ww = w.powf(g.omega); let cr = (g.g_r * rd).exp(); let f_c = 1.0 + g.beta_c * (self.c / CREF).ln(); let f_s = (g.beta_sm * self.q).exp(); let f_sg = ((g.beta_s - g.beta_sm) * self.q).exp();
        self.st += 1; self.nn = 0;
        for q in 0..self.no {
            let li = self.occ[q];
            if !(self.n[li] <= 1e-9) { continue; }
            self.touch(li); let mut c = 0; let base = li * CAPB;
            for m in 0..self.ac[li] { let k = li * NATOM + m; c = buf_add(&mut self.bn, &mut self.bd, base, c, CAPB, self.an[k], self.ad[k]); }
            self.bc[li] = c; self.in_h[li] = self.n[li] * self.h[li]; self.in_a[li] = self.n[li] * self.a[li]; self.in_g[li] = self.n[li];
        }
        // rates
        for q in 0..na {
            let li = self.act[q]; let k = self.key(li); let pk = &p[k]; let hi = self.h[li]; let o = self.o[li];
            let c_ = cr * ww * f_s * ft_rel(pk, g, tt) * (g.sigma_v * self.lz[self.lane(li)]).exp();
            let gg = (g.f0 + (1.0 - g.f0) * (-g.a * o).exp()) * c_; self.g[li] = gg.min(1.0);
            let gm = (-g.am * o).exp() * c_;
            let hyd = (1.0 - hyd_t(tb, g, (hi / (1.1 * pk.hmax)).min(1.0))).max(0.0);
            let gr = pk.ln_eps.exp() * 122.98 * gg * f_c * hyd * f_d * f_sg; let hm = 2.0 * hi.max(1.37);
            let h0 = f_m * g.m0 / pk.longevity + (g.m_a * (self.a[li] / pk.longevity - 1.0)).exp(); let hs_ = f_m * g.ms * (g.sigma_st * (pk.st - 3.0)).exp() * (-g.beta * gm).exp();
            let (mut n_, mut d2, mut g2) = (0.0, 0.0, 0.0);
            for m in 0..self.ac[li] {
                let kk = li * NATOM + m; let d = self.ad[kk]; let n = self.an[kk];
                let dd = (gr * pw_b(tb, g, d) - g.rho * sq(d) * hi).max(0.0) / (d * hm) * dt;
                let sv = (-(h0 + hs_ * pw_z(tb, g, d)) * dt).exp();
                self.add_[kk] = dd; self.asv[kk] = sv; n_ += n; d2 += n * sq(d); g2 += n * dd * (2.0 * d + dd);
            }
            let dq = (d2 / n_).sqrt(); let dq2 = ((d2 + g2) / n_).sqrt(); self.dd[li] = g2 / n_ / (dq2 + dq);
            let lh = (-g.kh * o).exp(); let hs = ht(tb, pk, g, k, dq);
            self.dh[li] = ((ht(tb, pk, g, k, dq2) - hs) * (1.0 + g.eta * (1.0 - lh)) + g.lambda * dt * (hs * (1.0 + g.mu * (1.0 - lh)) - hi)).max(0.0) * f_h;
        }
        // apply
        for q in 0..na {
            let li = self.act[q]; let k = self.key(li); let pk = &p[k]; let j = self.class(li); let hn = self.h[li] + self.dh[li]; let ai = self.a[li]; let gi = self.g[li];
            let mut ng = 0; let mut nt = 0.0; let mut b2 = 0.0;
            for m in 0..self.ac[li] {
                let kk = li * NATOM + m; let n = self.an[kk] * self.asv[kk]; if !(n > 0.0) { continue; }
                let d = self.ad[kk] + self.add_[kk]; let t = if j == NCLS { NCLS } else { j.max(dclass(d)) };
                let mut g_ = usize::MAX; for u in 0..ng { if self.gt[u] == t { g_ = u; break; } }
                if g_ == usize::MAX { g_ = ng; ng += 1; self.gt[g_] = t; self.gn[g_] = 0.0; self.gb[g_] = 0.0; }
                self.gn[g_] += n; self.gb[g_] += n * sq(d); nt += n; b2 += n * sq(d);
                let lc = li + (t - j) * NL; self.touch(lc);
                self.bc[lc] = buf_add(&mut self.bn, &mut self.bd, lc * CAPB, self.bc[lc], CAPB, n, d);
            }
            if !(nt > 0.0) { continue; }
            let hd = ht(tb, pk, g, k, (b2 / nt).sqrt()); let mut sh = 0.0;
            for u in 0..ng { sh += self.gn[u] * (hn + ht(tb, pk, g, k, (self.gb[u] / self.gn[u]).sqrt()) - hd); }
            let f = if sh > 0.0 { nt * hn / sh } else { 1.0 };
            for u in 0..ng {
                let lc = li + (self.gt[u] - j) * NL; let n = self.gn[u];
                self.in_h[lc] += n * (hn + ht(tb, pk, g, k, (self.gb[u] / n).sqrt()) - hd) * f; self.in_a[lc] += n * ai; self.in_g[lc] += n * gi;
            }
        }
        for q in 0..self.no {
            let li = self.occ[q];
            if self.stamp[li] != self.st { self.ac[li] = 0; self.n[li] = 0.0; self.b[li] = 0.0; self.g[li] = 1.0; }
        }
        sortints(&mut self.nl, self.nn); let mut no = 0;
        for q in 0..self.nn {
            let li = self.nl[q]; let c = self.bc[li]; let base = li * CAPB;
            if c == 0 { self.ac[li] = 0; self.n[li] = 0.0; self.b[li] = 0.0; self.g[li] = 1.0; continue; }
            let c = compact(&mut self.bn, &mut self.bd, base, c, NATOM, &mut self.ws); let mut n = 0.0; let mut b = 0.0;
            for m in 0..c { let kk = li * NATOM + m; self.an[kk] = self.bn[base + m]; self.ad[kk] = self.bd[base + m]; n += self.an[kk]; b += ba(self.an[kk], self.ad[kk]); }
            self.ac[li] = c; self.n[li] = n; self.b[li] = b; self.occ[no] = li; no += 1;
            self.h[li] = self.in_h[li] / n; self.a[li] = self.in_a[li] / n; self.g[li] = self.in_g[li] / n;
        }
        self.no = no;
        // self-thinning
        for _ in 0..6 {
            let mut tot = 0.0; let mut ws = 0.0;
            for q in 0..self.no {
                let li = self.occ[q]; self.sd[li] = if self.n[li] > 1e-12 { sdi_t(tb, self.n[li], qmd(self.n[li], self.b[li])) } else { 0.0 };
                tot += self.sd[li]; ws += self.sd[li] * (1.0 - self.g[li]) + 1e-9 * self.sd[li];
            }
            let lim = g.sdimax.min(self.cap); let ex = tot - lim;
            if ex <= 1e-6 * lim { break; }
            for q in 0..self.no {
                let li = self.occ[q]; let sd_ = self.sd[li];
                if !(sd_ > 0.0) { continue; }
                let r = sd_.min(ex * (sd_ * (1.0 - self.g[li]) + 1e-9 * sd_) / ws); let f = 1.0 - r / sd_;
                for m in 0..self.ac[li] { self.an[li * NATOM + m] *= f; }
                self.n[li] *= f; self.b[li] *= f;
            }
        }
        // lane mixing
        if g.kappa > 0.0 {
            let k_ = (g.kappa * dt).min(1.0); self.st += 1; let mut no = 0; let nold = self.no; let lw = self.lw;
            for q in 0..nold {
                let l0 = self.occ[q] - self.lane(self.occ[q]);
                if self.stamp[l0] == self.st { continue; }
                self.stamp[l0] = self.st; let i = l0;
                let tn = self.n[i] + self.n[i + 1] + self.n[i + 2];
                if tn > 0.0 {
                    let th = self.n[i] * self.h[i] + self.n[i + 1] * self.h[i + 1] + self.n[i + 2] * self.h[i + 2];
                    let ta = self.n[i] * self.a[i] + self.n[i + 1] * self.a[i + 1] + self.n[i + 2] * self.a[i + 2];
                    // the three lanes' atoms in order of D (lane 0 first at ties), the same order for every lane; each lane takes them at its weights
                    let (mut m0, mut m1, mut m2) = (0, 0, 0); let (e0, e1, e2) = (self.ac[l0], self.ac[l0 + 1], self.ac[l0 + 2]);
                    let (b0, b1, b2) = (l0 * NATOM, (l0 + 1) * NATOM, (l0 + 2) * NATOM); let mut ne = 0;
                    while m0 < e0 || m1 < e1 || m2 < e2 {
                        let d0 = if m0 < e0 { self.ad[b0 + m0] } else { f64::INFINITY }; let d1 = if m1 < e1 { self.ad[b1 + m1] } else { f64::INFINITY }; let d2 = if m2 < e2 { self.ad[b2 + m2] } else { f64::INFINITY };
                        if m0 < e0 && d0 <= d1 && d0 <= d2 { self.mo[ne] = (0, b0 + m0); m0 += 1; }
                        else if m1 < e1 && d1 <= d2 { self.mo[ne] = (1, b1 + m1); m1 += 1; }
                        else { self.mo[ne] = (2, b2 + m2); m2 += 1; }
                        ne += 1;
                    }
                    for v in 0..3 {
                        let base = (l0 + v) * CAPB; let mut c = 0;
                        let wv = [k_ * lw[v] + if v == 0 { 1.0 - k_ } else { 0.0 }, k_ * lw[v] + if v == 1 { 1.0 - k_ } else { 0.0 }, k_ * lw[v] + if v == 2 { 1.0 - k_ } else { 0.0 }];
                        for &(u, kk) in &self.mo[..ne] { c = buf_add(&mut self.bn, &mut self.bd, base, c, CAPB, wv[u] * self.an[kk], self.ad[kk]); }
                        self.bc[l0 + v] = c;
                    }
                    let hs = [self.h[i], self.h[i + 1], self.h[i + 2]]; let as_ = [self.a[i], self.a[i + 1], self.a[i + 2]]; let ns = [self.n[i], self.n[i + 1], self.n[i + 2]];
                    let cs = compact3(&mut self.bn[l0 * CAPB..(l0 + 3) * CAPB], &mut self.bd[l0 * CAPB..(l0 + 3) * CAPB], [self.bc[l0], self.bc[l0 + 1], self.bc[l0 + 2]], NATOM);
                    for v in 0..3 {
                        let t = i + v; let lt = l0 + v; let base = lt * CAPB; let c = cs[v];
                        let mut n = 0.0; let mut b = 0.0;
                        for m in 0..c { let kk = lt * NATOM + m; self.an[kk] = self.bn[base + m]; self.ad[kk] = self.bd[base + m]; n += self.an[kk]; b += ba(self.an[kk], self.ad[kk]); }
                        self.ac[lt] = c; self.n[t] = n; self.b[t] = b;
                        if !(n > 0.0) { continue; }
                        self.h[t] = ((1.0 - k_) * ns[v] * hs[v] + k_ * lw[v] * th) / n; self.a[t] = ((1.0 - k_) * ns[v] * as_[v] + k_ * lw[v] * ta) / n;
                    }
                }
                for v in 0..3 { if self.ac[l0 + v] > 0 { self.nl[no] = l0 + v; no += 1; } }
            }
            for q in 0..no { self.occ[q] = self.nl[q]; }
            self.no = no;
        }
        // recruitment into class 1
        for k in 0..self.nk { self.ks[k] = 0.0; }
        for q in 0..self.no { let i = self.occ[q]; if self.class(i) >= 3 { let k = self.key(i); self.ks[k] += self.n[i]; } }
        let nold = self.no;
        for k in 0..self.nk {
            let pk = &p[k]; let seed = self.seed0[k] || self.ks[k] >= SEED_MIN;
            let rate = RSCALE * (pk.ln_f - g.lambda0 * (g.lambda1 * (pk.st - 3.0)).exp() * rd).exp() * w.powf(g.omega_r) * (if seed { 1.0 } else { g.eps0 }) * dt;
            if !(rate > 0.0) { continue; }
            let h0 = ht(tb, pk, g, k, D_REC);
            for v in 0..NL {
                let t = cell(k, 0, v); let add = rate * self.lw[v]; let n0 = self.n[t]; let nt = n0 + add; let base = t * CAPB; let mut c = 0;
                if self.ac[t] == 0 { self.occ[self.no] = t; self.no += 1; }
                for m in 0..self.ac[t] { let kk = t * NATOM + m; c = buf_add(&mut self.bn, &mut self.bd, base, c, CAPB, self.an[kk], self.ad[kk]); }
                c = buf_add(&mut self.bn, &mut self.bd, base, c, CAPB, add, D_REC); c = compact(&mut self.bn, &mut self.bd, base, c, NATOM, &mut self.ws);
                for m in 0..c { let kk = t * NATOM + m; self.an[kk] = self.bn[base + m]; self.ad[kk] = self.bd[base + m]; }
                self.ac[t] = c;
                self.h[t] = (n0 * self.h[t] + add * h0) / nt; self.a[t] = (n0 * self.a[t] + add * (A_REC - dt)) / nt; self.n[t] = nt; self.b[t] += ba(add, D_REC);
            }
        }
        if self.no > nold { sortints(&mut self.occ, self.no); }
        for q in 0..self.no { let i = self.occ[q]; if self.n[i] > 0.0 { self.a[i] += dt; } }
    }
}

/// Julia's insertion sort of the cells by H (`overtopping!`): a stable sort, done here by merging runs (by insertion where an H is NaN)
fn sort_by_h(act: &[usize], ord: &mut [usize], tmp: &mut [usize], h: &[f64]) {
    let n = act.len();
    if act.iter().any(|&i| h[i].is_nan()) {
        for q in 0..n { let i = act[q]; let hh = h[i]; let mut t = q; while t >= 1 && h[ord[t - 1]] > hh { ord[t] = ord[t - 1]; t -= 1; } ord[t] = i; }
        return;
    }
    ord.copy_from_slice(act);
    let mut w = 1; let (mut src, mut dst) = (ord, tmp); let mut flip = false;
    while w < n {
        let mut lo = 0;
        while lo < n {
            let mid = (lo + w).min(n); let hi = (lo + 2 * w).min(n); let (mut a, mut b, mut t) = (lo, mid, lo);
            while a < mid && b < hi { if h[src[b]] < h[src[a]] { dst[t] = src[b]; b += 1; } else { dst[t] = src[a]; a += 1; } t += 1; }
            while a < mid { dst[t] = src[a]; a += 1; t += 1; }
            while b < hi { dst[t] = src[b]; b += 1; t += 1; }
            lo = hi;
        }
        std::mem::swap(&mut src, &mut dst); flip = !flip; w *= 2;
    }
    if flip { dst.copy_from_slice(src); }
}

#[inline]
fn sortints(v: &mut [usize], n: usize) {
    for u in 1..n { let x = v[u]; let mut t = u; while t >= 1 && v[t - 1] > x { v[t] = v[t - 1]; t -= 1; } v[t] = x; }
}

/// Julia `_h4_merge` (scenario_hbad4p.jl): trees merged down to the kernel's atoms (buf_add! into a buffer of max(1024, n + 1), then compact!)
pub fn merge_trees(trees: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let cap = 1024.max(trees.len() + 1); let mut bn = vec![0.0; cap]; let mut bd = vec![0.0; cap]; let mut c = 0;
    for &(n, d) in trees { if !(n > 0.0) { continue; } c = buf_add(&mut bn, &mut bd, 0, c, cap, n, d); }
    let mut ws = MergeWS::new(c.max(1));
    let c = compact(&mut bn, &mut bd, 0, c, NATOM, &mut ws);
    (0..c).map(|m| (bn[m], bd[m])).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    /// the merge sort of the cells by H is Julia's insertion sort
    #[test]
    fn sort_by_h_is_insertion() {
        let mut r = crate::rng::Rng::keyed(&["sort"]);
        for case in 0..3000 {
            let n = (r.f64() * 300.0) as usize; let h: Vec<f64> = (0..400).map(|_| (r.f64() * if case % 2 == 0 { 5.0 } else { 40.0 }).floor() * 0.5).collect();
            let act: Vec<usize> = (0..n).map(|_| (r.f64() * 400.0) as usize).collect();
            let mut o1 = vec![0; n]; let mut t = vec![0; n]; sort_by_h(&act, &mut o1, &mut t, &h);
            let mut o2 = vec![0; n];
            for q in 0..n { let i = act[q]; let hh = h[i]; let mut t = q; while t >= 1 && h[o2[t - 1]] > hh { o2[t] = o2[t - 1]; t -= 1; } o2[t] = i; }
            assert_eq!(o1, o2, "case {case}");
        }
    }
    /// the packed merging makes the same atoms as Julia's linked slots, bit for bit
    #[test]
    fn packed_merging_is_the_linked() {
        let mut r = crate::rng::Rng::keyed(&["compact"]); let mut w = MergeWS::new(CAPB);
        for case in 0..20000 {
            let c = 2 + (r.f64() * (CAPB - 1) as f64) as usize; let coarse = case % 3 == 0;
            let mut d: Vec<f64> = (0..c).map(|_| if coarse { 2.54 + (r.f64() * 8.0).floor() * 1e-7 } else { 2.54 + r.f64() * 40.0 }).collect();
            d.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let n: Vec<f64> = (0..c).map(|_| r.f64() * 50.0 + 1e-3).collect();
            let natom = if case % 5 == 0 { c + 1 } else { NATOM };
            let (mut n1, mut d1, mut n2, mut d2) = (n.clone(), d.clone(), n.clone(), d.clone());
            let k1 = merge_packed(&mut n1, &mut d1, natom); let k2 = merge_linked(&mut n2, &mut d2, 0, c, natom, &mut w);
            assert_eq!(k1, k2, "case {case}");
            for i in 0..k1 { assert_eq!(n1[i].to_bits(), n2[i].to_bits()); assert_eq!(d1[i].to_bits(), d2[i].to_bits()); }
            // three buffers at once (the lanes), each unsorted as given: the same as one by one
            let mut n3 = vec![0.0; 3 * CAPB]; let mut d3 = vec![0.0; 3 * CAPB]; let mut cs = [0; 3];
            for v in 0..3 { let cv = c.saturating_sub(v * 7).max(1); cs[v] = cv; for i in 0..cv { let j = (i * 7 + v) % cv; n3[v * CAPB + i] = n[j]; d3[v * CAPB + i] = d[j]; } }
            let (mut n4, mut d4) = (n3.clone(), d3.clone());
            let k3 = compact3(&mut n3, &mut d3, cs, natom);
            for v in 0..3 {
                let k4 = compact(&mut n4, &mut d4, v * CAPB, cs[v], natom, &mut w); assert_eq!(k3[v], k4);
                for i in 0..k4 { assert_eq!(n3[v * CAPB + i].to_bits(), n4[v * CAPB + i].to_bits()); assert_eq!(d3[v * CAPB + i].to_bits(), d4[v * CAPB + i].to_bits()); }
            }
        }
    }
}
