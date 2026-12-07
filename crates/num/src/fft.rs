use std::ops::{Add, AddAssign, Div, Mul, Sub};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Complex {
    pub re: f64,
    pub im: f64,
}

impl Complex {
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    pub fn abs2(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
}

impl Add for Complex {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }
}
impl AddAssign for Complex {
    fn add_assign(&mut self, o: Self) {
        *self = *self + o;
    }
}
impl Sub for Complex {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }
}
impl Mul for Complex {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        Self::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
}
impl Div<f64> for Complex {
    type Output = Self;
    fn div(self, d: f64) -> Self {
        Self::new(self.re / d, self.im / d)
    }
}

/// In-place radix-2 Cooley–Tukey FFT. Length must be a power of two.
pub fn fft(data: &mut [Complex]) {
    let n = data.len();
    if n <= 1 {
        return;
    }
    assert!(n.is_power_of_two(), "FFT length must be a power of two");
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            data.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let ang = -2.0 * std::f64::consts::PI / len as f64;
        let wlen = Complex::new(ang.cos(), ang.sin());
        let mut i = 0;
        while i < n {
            let mut w = Complex::new(1.0, 0.0);
            for k in 0..len / 2 {
                let u = data[i + k];
                let v = data[i + k + len / 2] * w;
                data[i + k] = u + v;
                data[i + k + len / 2] = u - v;
                w = w * wlen;
            }
            i += len;
        }
        len <<= 1;
    }
}

/// In-place inverse FFT.
pub fn ifft(data: &mut [Complex]) {
    for c in data.iter_mut() {
        c.im = -c.im;
    }
    fft(data);
    let n = data.len() as f64;
    for c in data.iter_mut() {
        *c = *c / n;
        c.im = -c.im;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft_finds_bin() {
        let n = 64;
        let mut data: Vec<Complex> = (0..n)
            .map(|i| {
                let x = 5.0 * std::f64::consts::TAU * i as f64 / n as f64;
                Complex::new(x.cos(), 0.0)
            })
            .collect();
        fft(&mut data);
        let peak = data
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.abs2().partial_cmp(&b.abs2()).unwrap())
            .map(|(i, _)| i)
            .unwrap();
        assert!(peak == 5 || peak == n - 5, "peak bin {peak}");
    }

    #[test]
    fn roundtrip() {
        let original: Vec<Complex> = (0..16).map(|i| Complex::new(i as f64, 0.5)).collect();
        let mut data = original.clone();
        fft(&mut data);
        ifft(&mut data);
        for (a, b) in original.iter().zip(data.iter()) {
            assert!((a.re - b.re).abs() < 1e-10);
            assert!((a.im - b.im).abs() < 1e-10);
        }
    }
}
