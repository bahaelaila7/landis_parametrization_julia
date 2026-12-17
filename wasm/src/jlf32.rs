//! Julia's own Float32 `exp` and `^` (base/special/exp.jl `exp_impl(x::Float32, Val(:ℯ))`, base/special/pow.jl `^(x::Float32, y::Float32)`), bit for bit:
//! Biomass Succession computes in Float32 (`FloatType`), and Julia's Float32 exp is not the correctly rounded one of libm. Julia's `muladd` fuses
//! on the machine the golden cases come from (x86-64 with FMA), so `mul_add` here.

const LOG_B_INV: f32 = 1.442695;
const LOG_B_U: f32 = -0.693_145_75;
const LOG_B_L: f32 = -1.428_606_8e-6;
const MAX_EXP: f32 = 88.72284;
const MIN_EXP: f32 = -103.97208;
const SUBNORM_EXP: f32 = 87.33655;
const P: [f32; 8] = [1.0, 1.0, 0.5, 0.166_666_67, 0.041_666_217, 0.008_333_249, 0.001_394_858, 0.000_199_241_71];

/// Julia `exp(x::Float32)`
#[inline]
pub fn exp(x: f32) -> f32 {
    if x > MAX_EXP { return f32::INFINITY; }
    if x < MIN_EXP { return 0.0; }
    let nf = (x * LOG_B_INV).round_ties_even();
    let n = nf as i32;
    let r = nf.mul_add(LOG_B_U, x);
    let r = nf.mul_add(LOG_B_L, r);
    // evalpoly: p[8], then muladd(r, acc, p[i]) down to p[1]
    let mut s = P[7];
    for i in (0..7).rev() { s = r.mul_add(s, P[i]); }
    let mut power = n + 127;
    if x <= -SUBNORM_EXP { power += 24; s *= f32::from_bits(0x3380_0000); } // 0x1p-24
    if n == 128 { power -= 1; s *= 2.0; }
    s * f32::from_bits((power << 23) as u32)
}

/// Julia `^(x::Float32, y::Float32)` (a NaN where Julia throws its DomainError: a negative base to a fraction)
#[inline]
pub fn pow(x: f32, mut y: f32) -> f32 {
    if x == 1.0 { return 1.0; }
    let max_exp = 1_744_830_464.0f32; // 0x1.Ap30
    if !(y.abs() < max_exp) {
        if y.is_nan() { return y; }
        y = y.signum() * max_exp;
    }
    let yint = y as i32;
    let yisint = y == yint as f32;
    if yisint {
        if yint == 0 { return 1.0; }
        if (-4096..=24576).contains(&yint) { return pow_int(x, yint); }
    }
    let mut s = 1.0f32;
    if x < 0.0 {
        if !yisint { return f32::NAN; }
        if yint % 2 != 0 { s = -1.0; }
    }
    if !x.is_finite() { return (x.copysign(s)) * if y > 0.0 || x.is_nan() { 1.0 } else { 0.0 }; }
    (((x.abs() as f64).log2() * y as f64).exp2() as f32).copysign(s)
}

/// Julia `pow_body(x::Float32, n::Int32)`
#[inline]
fn pow_int(x: f32, n: i32) -> f32 {
    if n == -2 { let i = 1.0 / x; return i * i; }
    if n == 3 { return x * x * x; }
    if n < 0 { return by_squaring(1.0 / x as f64, -n) as f32; }
    by_squaring(x as f64, n) as f32
}

/// Julia `Base.power_by_squaring(x::Float64, p)` for p >= 1
fn by_squaring(x0: f64, p0: i32) -> f64 {
    if p0 == 1 { return x0; }
    if p0 == 2 { return x0 * x0; }
    let (mut x, mut p) = (x0, p0 as u32);
    let mut t = p.trailing_zeros() as i32 + 1;
    p >>= t;
    t -= 1;
    if t > 0 { x = x0 * x0; }
    loop { t -= 1; if t <= 0 { break; } x *= x; }
    let mut y = x;
    while p > 0 {
        t = p.trailing_zeros() as i32 + 1;
        p >>= t;
        loop { t -= 1; if t < 0 { break; } x *= x; }
        y *= x;
    }
    y
}

#[cfg(test)]
mod tests {
    /// against Julia's own values (JLF32_REF: lines "e <x bits> <exp bits>" and "p <x bits> <y bits> <x^y bits>")
    #[test]
    fn same_as_julia() {
        let Ok(path) = std::env::var("JLF32_REF") else { return };
        let t = std::fs::read_to_string(path).unwrap();
        let (mut n, mut bad) = (0, 0);
        for l in t.lines() {
            let f: Vec<&str> = l.split(' ').collect();
            let b = |i: usize| f32::from_bits(f[i].parse::<u32>().unwrap());
            let (got, want) = if f[0] == "e" { (super::exp(b(1)), b(2)) } else { (super::pow(b(1), b(2)), b(3)) };
            n += 1;
            if got.to_bits() != want.to_bits() && !(got.is_nan() && want.is_nan()) { bad += 1; if bad < 10 { eprintln!("{l}: got {got} want {want}"); } }
        }
        eprintln!("{n} values, {bad} differ");
        assert_eq!(bad, 0);
    }
}
