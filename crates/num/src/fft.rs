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

/// Reasons an FFT cannot be computed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FftError {
    /// The input is empty; there is no spectrum to compute.
    Empty,
    /// The radix-2 transform requires a power-of-two length.
    NotPowerOfTwo { len: usize },
    /// The input contains NaN or infinity.
    NonFinite,
}

impl std::fmt::Display for FftError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => write!(f, "FFT input is empty"),
            Self::NotPowerOfTwo { len } => {
                write!(f, "FFT length must be a power of two (got {len})")
            }
            Self::NonFinite => write!(f, "FFT input contains NaN or infinity"),
        }
    }
}

impl std::error::Error for FftError {}

fn validate(data: &[Complex]) -> Result<(), FftError> {
    if data.is_empty() {
        return Err(FftError::Empty);
    }
    if !data.len().is_power_of_two() {
        return Err(FftError::NotPowerOfTwo { len: data.len() });
    }
    if !data.iter().all(|c| c.re.is_finite() && c.im.is_finite()) {
        return Err(FftError::NonFinite);
    }
    Ok(())
}

/// In-place radix-2 Cooley–Tukey FFT.
///
/// The length must be a non-empty power of two; invalid input is reported
/// instead of asserted or silently ignored.
pub fn fft(data: &mut [Complex]) -> Result<(), FftError> {
    validate(data)?;
    let n = data.len();
    if n == 1 {
        return Ok(());
    }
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
    Ok(())
}

/// In-place inverse FFT.
///
/// Validates its own input so it cannot divide by zero on an empty slice.
pub fn ifft(data: &mut [Complex]) -> Result<(), FftError> {
    validate(data)?;
    for c in data.iter_mut() {
        c.im = -c.im;
    }
    fft(data)?;
    let n = data.len() as f64;
    for c in data.iter_mut() {
        *c = *c / n;
        c.im = -c.im;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::{PI, TAU};

    fn close(a: f64, b: f64, tolerance: f64) -> bool {
        (a - b).abs() <= tolerance * (1.0 + a.abs().max(b.abs()))
    }

    #[test]
    fn fft_finds_bin() {
        let n = 64;
        let mut data: Vec<Complex> = (0..n)
            .map(|i| {
                let x = 5.0 * TAU * i as f64 / n as f64;
                Complex::new(x.cos(), 0.0)
            })
            .collect();
        fft(&mut data).unwrap();
        let peak = data
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.abs2().partial_cmp(&b.abs2()).unwrap())
            .map(|(i, _)| i)
            .unwrap();
        assert!(peak == 5 || peak == n - 5, "peak bin {peak}");
    }

    #[test]
    fn impulse_has_flat_spectrum() {
        let n = 32;
        let mut data = vec![Complex::default(); n];
        data[0] = Complex::new(1.0, 0.0);
        fft(&mut data).unwrap();
        for c in &data {
            assert!(close(c.re, 1.0, 1e-12));
            assert!(close(c.im, 0.0, 1e-12));
        }
    }

    #[test]
    fn dc_signal_lands_in_bin_zero() {
        let n = 32;
        let c0 = 2.5;
        let mut data = vec![Complex::new(c0, 0.0); n];
        fft(&mut data).unwrap();
        assert!(close(data[0].re, c0 * n as f64, 1e-12));
        assert!(close(data[0].im, 0.0, 1e-12));
        for c in &data[1..] {
            assert!(c.abs2() < 1e-20, "leakage {}", c.abs2());
        }
    }

    #[test]
    fn sine_and_cosine_bins_are_symmetric() {
        let n = 64;
        let k = 7;
        let mut cosine: Vec<Complex> = (0..n)
            .map(|i| Complex::new((TAU * k as f64 * i as f64 / n as f64).cos(), 0.0))
            .collect();
        let mut sine: Vec<Complex> = (0..n)
            .map(|i| Complex::new((TAU * k as f64 * i as f64 / n as f64).sin(), 0.0))
            .collect();
        fft(&mut cosine).unwrap();
        fft(&mut sine).unwrap();
        assert!(close(cosine[k].re, n as f64 / 2.0, 1e-10));
        assert!(close(cosine[n - k].re, n as f64 / 2.0, 1e-10));
        assert!(close(sine[k].im, -(n as f64 / 2.0), 1e-10));
        assert!(close(sine[n - k].im, n as f64 / 2.0, 1e-10));
    }

    #[test]
    fn nyquist_signal_lands_in_half_bin() {
        let n = 32;
        let mut data: Vec<Complex> = (0..n)
            .map(|i| Complex::new(if i % 2 == 0 { 1.0 } else { -1.0 }, 0.0))
            .collect();
        fft(&mut data).unwrap();
        assert!(close(data[n / 2].re, n as f64, 1e-10));
        for (i, c) in data.iter().enumerate() {
            if i != n / 2 {
                assert!(c.abs2() < 1e-18, "bin {i}: {}", c.abs2());
            }
        }
    }

    #[test]
    fn complex_roundtrip_preserves_values() {
        let original: Vec<Complex> = (0..64)
            .map(|i| Complex::new((i as f64 * 0.37).sin(), (i as f64 * 0.11).cos()))
            .collect();
        let mut data = original.clone();
        fft(&mut data).unwrap();
        ifft(&mut data).unwrap();
        for (a, b) in original.iter().zip(data.iter()) {
            assert!(close(a.re, b.re, 1e-12));
            assert!(close(a.im, b.im, 1e-12));
        }
    }

    #[test]
    fn parseval_identity_holds() {
        let n = 64;
        let original: Vec<Complex> = (0..n)
            .map(|i| Complex::new((i as f64 * 0.3).sin(), (i as f64 * 0.2).cos()))
            .collect();
        let mut data = original.clone();
        fft(&mut data).unwrap();
        let time_energy: f64 = original.iter().map(|c| c.abs2()).sum();
        let freq_energy: f64 = data.iter().map(|c| c.abs2()).sum::<f64>() / n as f64;
        assert!(close(time_energy, freq_energy, 1e-10));
    }

    #[test]
    fn single_sample_is_identity() {
        let mut data = vec![Complex::new(3.0, -2.0)];
        fft(&mut data).unwrap();
        ifft(&mut data).unwrap();
        assert!(close(data[0].re, 3.0, 1e-15));
        assert!(close(data[0].im, -2.0, 1e-15));
    }

    #[test]
    fn rejects_invalid_input() {
        assert_eq!(fft(&mut []), Err(FftError::Empty));
        assert_eq!(ifft(&mut []), Err(FftError::Empty));
        let mut bad = vec![Complex::default(); 3];
        assert_eq!(fft(&mut bad), Err(FftError::NotPowerOfTwo { len: 3 }));
        let mut nf = vec![Complex::new(f64::NAN, 0.0); 4];
        assert_eq!(fft(&mut nf), Err(FftError::NonFinite));
        let mut nf = vec![Complex::new(0.0, f64::INFINITY); 4];
        assert_eq!(ifft(&mut nf), Err(FftError::NonFinite));
    }

    #[test]
    fn roundtrip() {
        let original: Vec<Complex> = (0..16).map(|i| Complex::new(i as f64, 0.5)).collect();
        let mut data = original.clone();
        fft(&mut data).unwrap();
        ifft(&mut data).unwrap();
        for (a, b) in original.iter().zip(data.iter()) {
            assert!((a.re - b.re).abs() < 1e-10);
            assert!((a.im - b.im).abs() < 1e-10);
        }
    }

    #[test]
    fn cosine_peak_bin_is_correct() {
        // Guard against an off-by-one in the twiddle sign/direction.
        let n = 8;
        let mut data: Vec<Complex> = (0..n)
            .map(|i| Complex::new((PI * i as f64 / 2.0).cos(), 0.0))
            .collect();
        fft(&mut data).unwrap();
        let peak = data
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.abs2().partial_cmp(&b.abs2()).unwrap())
            .map(|(i, _)| i)
            .unwrap();
        assert!(peak == 2 || peak == 6, "peak bin {peak}");
    }
}
