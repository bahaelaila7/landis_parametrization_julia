//! Draws by a key, the same here and in Julia (src/keyed_draws.jl): the key's words joined by "|" -> FNV-1a (64 bits) -> four words of splitmix64 ->
//! the state of xoshiro256++, Julia's own generator. Every further draw follows Julia's `rand` on a Xoshiro.

pub fn key64(parts: &[&str]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for (i, p) in parts.iter().enumerate() {
        if i > 0 { h = (h ^ b'|' as u64).wrapping_mul(0x100000001b3); }
        for b in p.bytes() { h = (h ^ b as u64).wrapping_mul(0x100000001b3); }
    }
    h
}

#[derive(Clone, Debug)]
pub struct Rng { s: [u64; 4] }

impl Rng {
    pub fn keyed(parts: &[&str]) -> Rng {
        let mut x = key64(parts);
        let mut next = || {
            x = x.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^ (z >> 31)
        };
        Rng { s: [next(), next(), next(), next()] }
    }
    pub fn u64(&mut self) -> u64 {
        let s = &mut self.s;
        let out = s[0].wrapping_add(s[3]).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = s[3].rotate_left(45);
        out
    }
    /// `rand(rng)`: Float64 in [0, 1)
    pub fn f64(&mut self) -> f64 { (self.u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64) }
    /// `rand(rng, Float32)`: in [0, 1)
    pub fn f32(&mut self) -> f32 { ((self.u64() >> 40) as u32) as f32 * (1.0 / (1u32 << 24) as f32) }
}
