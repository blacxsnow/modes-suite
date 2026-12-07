/// Bisection root finder on a bracketing interval.
pub fn bisection<F: Fn(f64) -> f64>(
    mut a: f64,
    mut b: f64,
    tolerance: f64,
    max_iter: usize,
    f: F,
) -> Option<f64> {
    let mut fa = f(a);
    let fb = f(b);
    if fa == 0.0 {
        return Some(a);
    }
    if fb == 0.0 {
        return Some(b);
    }
    if fa * fb > 0.0 {
        return None;
    }
    for _ in 0..max_iter {
        let m = 0.5 * (a + b);
        let fm = f(m);
        if fm.abs() < tolerance || (b - a).abs() * 0.5 < tolerance {
            return Some(m);
        }
        if fa * fm <= 0.0 {
            b = m;
        } else {
            a = m;
            fa = fm;
        }
    }
    Some(0.5 * (a + b))
}

/// Newton root finder with a numerical derivative.
pub fn newton<F: Fn(f64) -> f64>(
    mut x: f64,
    tolerance: f64,
    max_iter: usize,
    f: F,
) -> Option<f64> {
    let h = 1e-7;
    for _ in 0..max_iter {
        let fx = f(x);
        if fx.abs() < tolerance {
            return Some(x);
        }
        let d = (f(x + h) - f(x - h)) / (2.0 * h);
        if d.abs() < 1e-14 {
            return None;
        }
        x -= fx / d;
    }
    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_root() {
        let r = bisection(0.0, 2.0, 1e-10, 100, |x| x * x - 2.0).unwrap();
        assert!((r - 2.0_f64.sqrt()).abs() < 1e-8);
    }

    #[test]
    fn newton_root() {
        let r = newton(2.0, 1e-10, 100, |x| x * x - 2.0).unwrap();
        assert!((r - 2.0_f64.sqrt()).abs() < 1e-10);
    }
}
