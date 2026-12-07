//! Statistical distributions and hypothesis tests.
//! build's `stats.js`).

pub fn erf(x: f64) -> f64 {
    let s = if x < 0.0 { -1.0 } else { 1.0 };
    let a = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * a);
    let y = 1.0
        - ((((1.061_405_429 * t - 1.453_152_027) * t + 1.421_413_741) * t - 0.284_496_736) * t
            + 0.254_829_592)
            * t
            * (-a * a).exp();
    s * y
}

pub fn normal_pdf(x: f64, mu: f64, sd: f64) -> f64 {
    (-0.5 * ((x - mu) / sd).powi(2)).exp() / (sd * (2.0 * std::f64::consts::PI).sqrt())
}

pub fn normal_cdf(x: f64, mu: f64, sd: f64) -> f64 {
    0.5 * (1.0 + erf((x - mu) / (sd * std::f64::consts::SQRT_2)))
}

pub fn log_gamma(x: f64) -> f64 {
    const C: [f64; 6] = [
        76.180_091_729_471_46,
        -86.505_320_329_416_77,
        24.014_098_240_830_91,
        -1.231_739_572_450_155,
        0.120_865_097_386_617_9e-2,
        -0.539_523_938_495_3e-5,
    ];
    let mut y = x;
    let mut tmp = x + 5.5;
    tmp -= (x + 0.5) * tmp.ln();
    let mut ser = 1.000_000_000_190_015;
    for c in C {
        y += 1.0;
        ser += c / y;
    }
    -tmp + ((2.506_628_274_631_000_5 * ser) / x).ln()
}

fn betacf(a: f64, b: f64, x: f64) -> f64 {
    const MAXIT: usize = 200;
    const EPS: f64 = 3e-12;
    const FPMIN: f64 = 1e-300;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - (qab * x) / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=MAXIT {
        let m2 = 2 * m;
        let aa = (m as f64 * (b - m as f64) * x) / ((qam + m2 as f64) * (a + m2 as f64));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;
        let aa = (-(a + m as f64) * (qab + m as f64) * x) / ((a + m2 as f64) * (qap + m2 as f64));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < EPS {
            break;
        }
    }
    h
}

pub fn betai(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let bt = (log_gamma(a + b) - log_gamma(a) - log_gamma(b)
        + a * x.ln()
        + b * (1.0 - x).ln())
    .exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        bt * betacf(a, b, x) / a
    } else {
        1.0 - bt * betacf(b, a, 1.0 - x) / b
    }
}

pub fn t_cdf(t: f64, df: f64) -> f64 {
    let x = df / (df + t * t);
    let ib = betai(df / 2.0, 0.5, x);
    if t > 0.0 {
        1.0 - 0.5 * ib
    } else {
        0.5 * ib
    }
}

fn gser(a: f64, x: f64) -> f64 {
    const ITMAX: usize = 500;
    const EPS: f64 = 3e-12;
    let mut ap = a;
    let mut sum = 1.0 / a;
    let mut del = sum;
    for _ in 1..=ITMAX {
        ap += 1.0;
        del *= x / ap;
        sum += del;
        if del.abs() < sum.abs() * EPS {
            break;
        }
    }
    sum * (-x + a * x.ln() - log_gamma(a)).exp()
}

fn gcf(a: f64, x: f64) -> f64 {
    const ITMAX: usize = 500;
    const EPS: f64 = 3e-12;
    const FPMIN: f64 = 1e-300;
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / FPMIN;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..=ITMAX {
        let an = -(i as f64) * (i as f64 - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = b + an / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < EPS {
            break;
        }
    }
    h
}

pub fn gamma_p(a: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x < a + 1.0 {
        gser(a, x)
    } else {
        1.0 - (-x + a * x.ln() - log_gamma(a)).exp() * gcf(a, x)
    }
}

pub fn chi2_cdf(x: f64, df: f64) -> f64 {
    gamma_p(df / 2.0, x / 2.0)
}

pub fn f_cdf(x: f64, d1: f64, d2: f64) -> f64 {
    if x <= 0.0 {
        0.0
    } else {
        betai(d1 / 2.0, d2 / 2.0, (d1 * x) / (d1 * x + d2))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Tail {
    Left,
    Right,
    Two,
}

pub fn tail_p(stat: f64, cdf: impl Fn(f64) -> f64, tail: Tail) -> f64 {
    let p = cdf(stat);
    match tail {
        Tail::Left => p,
        Tail::Right => 1.0 - p,
        Tail::Two => 2.0 * p.min(1.0 - p),
    }
}

pub struct TestResult {
    pub stat: f64,
    pub p: f64,
    pub df: Option<f64>,
    pub se: f64,
}

pub fn z_test(mu0: f64, mean: f64, sigma: f64, n: f64, tail: Tail) -> TestResult {
    let se = sigma / n.sqrt();
    let z = (mean - mu0) / se;
    TestResult {
        stat: z,
        p: tail_p(z, |x| normal_cdf(x, 0.0, 1.0), tail),
        df: None,
        se,
    }
}

pub fn t_test(mu0: f64, mean: f64, sd: f64, n: f64, tail: Tail) -> TestResult {
    let se = sd / n.sqrt();
    let t = (mean - mu0) / se;
    let df = n - 1.0;
    TestResult {
        stat: t,
        p: tail_p(t, |x| t_cdf(x, df), tail),
        df: Some(df),
        se,
    }
}

pub fn z_prop_test(p0: f64, x: f64, n: f64, tail: Tail) -> TestResult {
    let phat = x / n;
    let se = ((p0 * (1.0 - p0)) / n).sqrt();
    let z = (phat - p0) / se;
    TestResult {
        stat: z,
        p: tail_p(z, |v| normal_cdf(v, 0.0, 1.0), tail),
        df: None,
        se,
    }
}

pub struct Chi2Result {
    pub stat: f64,
    pub df: f64,
    pub p: f64,
}

pub fn chi2_independence(matrix: &[Vec<f64>]) -> Chi2Result {
    let rows = matrix.len();
    let cols = matrix.first().map(|r| r.len()).unwrap_or(0);
    if rows < 2 || cols < 2 {
        return Chi2Result {
            stat: 0.0,
            df: 0.0,
            p: 1.0,
        };
    }
    let row_sum: Vec<f64> = matrix.iter().map(|r| r.iter().sum()).collect();
    let col_sum: Vec<f64> = (0..cols)
        .map(|j| matrix.iter().map(|r| r.get(j).copied().unwrap_or(0.0)).sum())
        .collect();
    let total: f64 = row_sum.iter().sum();
    if total <= 0.0 {
        return Chi2Result {
            stat: 0.0,
            df: 0.0,
            p: 1.0,
        };
    }
    let mut chi = 0.0;
    for i in 0..rows {
        for j in 0..cols {
            let e = row_sum[i] * col_sum[j] / total;
            if e > 0.0 {
                let o = matrix[i].get(j).copied().unwrap_or(0.0);
                chi += (o - e).powi(2) / e;
            }
        }
    }
    let df = ((rows - 1) * (cols - 1)) as f64;
    Chi2Result {
        stat: chi,
        df,
        p: 1.0 - chi2_cdf(chi, df),
    }
}

pub fn chi2_gof(observed: &[f64], expected: &[f64]) -> Chi2Result {
    let k = observed.len();
    if k < 2 {
        return Chi2Result {
            stat: 0.0,
            df: 0.0,
            p: 1.0,
        };
    }
    let total: f64 = observed.iter().sum();
    let exp: Vec<f64> = if expected.len() == k {
        expected.to_vec()
    } else {
        vec![total / k as f64; k]
    };
    let mut chi = 0.0;
    for i in 0..k {
        if exp[i] > 0.0 {
            chi += (observed[i] - exp[i]).powi(2) / exp[i];
        }
    }
    let df = (k - 1) as f64;
    Chi2Result {
        stat: chi,
        df,
        p: 1.0 - chi2_cdf(chi, df),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, eps: f64) {
        assert!((a - b).abs() < eps, "{a} vs {b}");
    }

    #[test]
    fn normal_cdf_matches_table() {
        close(normal_cdf(0.0, 0.0, 1.0), 0.5, 1e-6);
        close(normal_cdf(1.959_964, 0.0, 1.0), 0.975, 1e-4);
        close(normal_cdf(-1.0, 0.0, 2.0), 0.308_537, 1e-4);
    }

    #[test]
    fn t_and_chi2_quantiles() {
        close(t_cdf(2.228, 10.0), 0.975, 2e-3);
        close(chi2_cdf(3.841, 1.0), 0.95, 2e-3);
        close(chi2_cdf(5.991, 2.0), 0.95, 2e-3);
        close(f_cdf(4.10, 2.0, 10.0), 0.95, 5e-3);
    }

    #[test]
    fn z_and_t_tests() {
        let z = z_test(0.0, 1.0, 1.0, 30.0, Tail::Two);
        close(z.stat, 5.477_226, 1e-3);
        assert!(z.p < 1e-6);
        let t = t_test(0.0, 1.0, 1.0, 11.0, Tail::Two);
        close(t.df.unwrap(), 10.0, 1e-9);
        close(t.stat, 3.316_625, 1e-3);
        let p = z_prop_test(0.5, 18.0, 30.0, Tail::Two);
        close(p.stat, 1.095_445, 1e-3);
    }

    #[test]
    fn chi_square_tests() {
        let ind = chi2_independence(&[vec![10.0, 20.0], vec![30.0, 40.0]]);
        close(ind.df, 1.0, 1e-9);
        close(ind.stat, 0.793_65, 2e-3);
        let gof = chi2_gof(&[10.0, 20.0, 30.0], &[]);
        close(gof.df, 2.0, 1e-9);
        close(gof.stat, 10.0, 1e-6);
    }
}
