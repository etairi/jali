//! Closed-form lattice estimates that the parameter checks of the proof systems share.

/// The root Hermite factor $`\delta=2^{(\log_2B)^2/(4nd\log_2q)}`$ that lattice reduction needs to
/// find a vector of Euclidean norm `bound` ($`B`$) in a Module-SIS lattice of rank $`n`$ over a ring
/// of degree $`d`$, `nd` being $`nd`$, with modulus `q`. Reduction with factor $`\delta`$ reaches
/// about $`\delta^mq^{nd/m}`$ in a sublattice of dimension $`m`$, which is least,
/// $`2^{2\sqrt{nd\log_2q\log_2\delta}}`$, at $`m=\sqrt{nd\log_2q/\log_2\delta}`$: setting that to
/// $`B`$ gives $`\delta`$. LNP22's parameter check and LaBRADOR's policy compare it with their
/// thresholds. A `bound` below 1 gives a factor above 1, the square of a negative logarithm, so a
/// caller that needs a monotone estimate clamps the bound first.
#[doc(hidden)]
pub fn msis_delta(bound: f64, nd: f64, q: f64) -> f64 {
    let l = bound.log2();
    2f64.powf(l * l / (4.0 * nd * q.log2()))
}

#[cfg(test)]
mod tests {
    use super::msis_delta;

    /// The value of the formula at a bound of 2^40, nd = 2048 and q = 2^60, and a factor of 1 at a
    /// bound of 1.
    #[test]
    fn the_estimate_follows_the_formula() {
        let delta = msis_delta(2f64.powi(40), 2048.0, 2f64.powi(60));
        let expected = 2f64.powf(1600.0 / (4.0 * 2048.0 * 60.0));
        assert_eq!(delta.to_bits(), expected.to_bits());
        assert!((delta - 1.002_259).abs() < 1e-6, "{delta}");
        assert_eq!(msis_delta(1.0, 2048.0, 2f64.powi(60)), 1.0);
    }
}
