//! Unified fused CPU quadrature primitive for ``ml_full`` and ``ml_i``.
//!
//! One const-generic kernel `eval_marginal<OBS_POWER, CENTRIC>` computes
//!
//!     L = -log int_{t_lo}^{t_hi} p_prior(t; Fc, Sigma, CENTRIC) * N(obs; t**OBS_POWER, sigma) dt
//!
//! and its exact analytical gradients wrt `Fc` and `Sigma` in a single pass per reflection,
//! parallelised across rayon chunks with zero atomics and deterministic output.
//!
//! `OBS_POWER = 1` serves `ml_full`; `OBS_POWER = 2` serves `ml_i` and `ml_i_twin`.
//! Entry points take `(out_nll, out_dFc, out_dSigma, obs, sigma, Fc, Sigma, gl_x, gl_w,
//! n_sigma, n_threads)` where every buffer is a contiguous `f32` `(data_ptr, numel)` pair.

use crate::ffi::{Buf, expect_len, input, no_aliasing, output};
use crate::pool;
use crate::real::fast_exp;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

const LOG_2: f32 = std::f32::consts::LN_2;
const LOG_2PI: f32 = 1.837_877_1_f32;
const MODE_ITERS: usize = 24;
const EDGE_ITERS: usize = 6;
const CHUNK_SIZE: usize = 512;

/// Branchless `log(I0(x) * exp(-|x|))` (Abramowitz & Stegun 9.8.1 / 9.8.2).
#[inline(always)]
fn log_i0e_f(x: f32) -> f32 {
    let xc = x.abs();
    if xc <= 3.75_f32 {
        let t = xc * (1.0_f32 / 3.75_f32);
        let t2 = t * t;
        let p = 1.0_f32
            + t2 * (3.515_622_9_f32
                + t2 * (3.089_942_4_f32
                    + t2 * (1.206_749_2_f32
                        + t2 * (0.265_973_2_f32
                            + t2 * (0.036_076_8_f32 + t2 * 0.004_581_3_f32)))));
        p.ln() - xc
    } else {
        let u = 3.75_f32 / xc;
        let q = 0.398_942_28_f32
            + u * (0.013_285_92_f32
                + u * (0.002_253_19_f32
                    + u * (-0.001_575_65_f32
                        + u * (0.009_162_81_f32
                            + u * (-0.020_577_06_f32
                                + u * (0.026_355_37_f32
                                    + u * (-0.016_476_33_f32 + u * 0.003_923_77_f32)))))));
        q.ln() - 0.5_f32 * xc.ln()
    }
}

/// `(log_i0e(x), 1 - d/dx log(I0(x)))` for `x >= 0`, cancellation-free for large `x`.
#[inline(always)]
fn log_i0e_and_omr(x: f32) -> (f32, f32) {
    let xc = x.abs();
    if xc <= 3.75_f32 {
        let t = xc * (1.0_f32 / 3.75_f32);
        let t2 = t * t;
        let p = 1.0_f32
            + t2 * (3.515_622_9_f32
                + t2 * (3.089_942_4_f32
                    + t2 * (1.206_749_2_f32
                        + t2 * (0.265_973_2_f32
                            + t2 * (0.036_076_8_f32 + t2 * 0.004_581_3_f32)))));
        let dp = 3.515_622_9_f32
            + t2 * (6.179_884_8_f32
                + t2 * (3.620_247_6_f32
                    + t2 * (1.063_892_8_f32
                        + t2 * (0.180_384_0_f32 + t2 * 0.027_487_8_f32))));
        let r = (2.0_f32 * t * dp) / (3.75_f32 * p);
        (p.ln() - xc, 1.0_f32 - r)
    } else {
        let u = 3.75_f32 / xc;
        let q = 0.398_942_28_f32
            + u * (0.013_285_92_f32
                + u * (0.002_253_19_f32
                    + u * (-0.001_575_65_f32
                        + u * (0.009_162_81_f32
                            + u * (-0.020_577_06_f32
                                + u * (0.026_355_37_f32
                                    + u * (-0.016_476_33_f32 + u * 0.003_923_77_f32)))))));
        let dq = 0.013_285_92_f32
            + u * (0.004_506_38_f32
                + u * (-0.004_726_95_f32
                    + u * (0.036_651_24_f32
                        + u * (-0.102_885_30_f32
                            + u * (0.158_132_22_f32
                                + u * (-0.115_334_31_f32 + u * 0.031_390_16_f32))))));
        let omr = (0.5_f32 + (u * dq) / q) / xc;
        (q.ln() - 0.5_f32 * xc.ln(), omr)
    }
}

#[inline(always)]
fn log_prior_t<const CENTRIC: bool>(t: f32, fc: f32, inv_s: f32) -> f32 {
    let d = t - fc;
    if CENTRIC {
        -0.5_f32 * d * d * inv_s + fast_exp::<true>(-2.0_f32 * t * fc * inv_s).ln_1p()
    } else {
        -d * d * inv_s + log_i0e_f(2.0_f32 * t * fc * inv_s)
    }
}

#[inline(always)]
fn rho_j_t<const CENTRIC: bool>(
    t: f32,
    j: f32,
    obs: f32,
    inv_sig: f32,
    fc: f32,
    inv_s: f32,
) -> f32 {
    let z = (obs - j) * inv_sig;
    log_prior_t::<CENTRIC>(t, fc, inv_s) - 0.5_f32 * z * z
}

#[inline(always)]
fn drho_j_t<const CENTRIC: bool>(
    t: f32,
    j: f32,
    obs: f32,
    inv_sig2: f32,
    fc: f32,
    inv_s: f32,
) -> f32 {
    let fc_s = fc * inv_s;
    let meas = (obs - j) * inv_sig2;
    if CENTRIC {
        let y = t * fc_s;
        let ratio = if y < 1e-3_f32 {
            1.0_f32 - y * y * (1.0_f32 / 3.0_f32)
        } else {
            y.tanh() / y
        };
        -0.5_f32 * inv_s + 0.5_f32 * fc_s * fc_s * ratio + meas
    } else {
        let x = 2.0_f32 * t * fc_s;
        -inv_s + 2.0_f32 * fc_s * fc_s / (0.5_f32 + (x * x + 2.25_f32).sqrt()) + meas
    }
}

#[inline(always)]
fn curv_j_t<const CENTRIC: bool>(t: f32, j: f32, inv_sig2: f32, fc: f32, inv_s: f32) -> f32 {
    let fc_s = fc * inv_s;
    let a2 = fc_s * fc_s;
    let a4 = a2 * a2;
    if CENTRIC {
        let y = t * fc_s;
        let shape = if y < 0.05_f32 {
            (2.0_f32 / 3.0_f32) - (8.0_f32 / 15.0_f32) * y * y
        } else {
            let th = y.tanh();
            (th - y * (1.0_f32 - th * th)) / (y * y * y)
        };
        inv_sig2 + 0.25_f32 * a4 * shape
    } else {
        let q = (4.0_f32 * j * a2 + 2.25_f32).sqrt();
        let p = 0.5_f32 + q;
        inv_sig2 + 4.0_f32 * a4 / (q * p * p)
    }
}

#[inline(always)]
fn log_h_p1<const CENTRIC: bool>(t: f32, obs: f32, inv_2s2: f32, fc: f32, inv_s: f32) -> f32 {
    let tc = t.max(1e-30_f32);
    let df = obs - tc;
    let lp = log_prior_t::<CENTRIC>(tc, fc, inv_s) - df * df * inv_2s2;
    if CENTRIC { lp } else { lp + tc.ln() }
}

#[inline(always)]
fn eval_marginal<const OBS_POWER: u8, const CENTRIC: bool>(
    obs: f32,
    sigma: f32,
    fc: f32,
    big_s: f32,
    gl_x: &[f32],
    gl_w: &[f32],
    n_sigma: f32,
) -> (f32, f32, f32) {
    let inv_s = 1.0_f32 / big_s;
    let inv_sig = 1.0_f32 / sigma;
    let inv_sig2 = inv_sig * inv_sig;

    let (half_w, mid, shift) = if OBS_POWER == 1 {
        let inv_2s2 = 0.5_f32 * inv_sig2;
        let prior_a = if CENTRIC { 0.5_f32 * inv_s } else { inv_s };
        let prior_b = if CENTRIC { fc * inv_s } else { 2.0_f32 * fc * inv_s };
        let a = prior_a + inv_2s2;
        let t0 = (obs * inv_sig2 + prior_b) / (2.0_f32 * a);
        let s = 1.0_f32 / (2.0_f32 * a).sqrt();
        let lo = (t0 - n_sigma * s).max(0.0_f32);
        let hi = t0 + n_sigma * s;
        let sh = log_h_p1::<CENTRIC>(t0, obs, inv_2s2, fc, inv_s)
            .max(log_h_p1::<CENTRIC>(obs, obs, inv_2s2, fc, inv_s))
            .max(log_h_p1::<CENTRIC>(fc, obs, inv_2s2, fc, inv_s));
        (0.5_f32 * (hi - lo), 0.5_f32 * (hi + lo), sh)
    } else {
        let mut lo = 0.0_f32;
        let mut hi = (fc * fc).max(obs).max(0.0_f32).sqrt();
        for _ in 0..MODE_ITERS {
            let m = 0.5_f32 * (lo + hi);
            if drho_j_t::<CENTRIC>(m, m * m, obs, inv_sig2, fc, inv_s) > 0.0_f32 {
                lo = m;
            } else {
                hi = m;
            }
        }
        let t0 = 0.5_f32 * (lo + hi);
        let j0 = t0 * t0;
        let peak = rho_j_t::<CENTRIC>(t0, j0, obs, inv_sig, fc, inv_s);
        let level = peak - 0.5_f32 * n_sigma * n_sigma;
        let reach = n_sigma * sigma;
        let width = n_sigma / curv_j_t::<CENTRIC>(t0, j0, inv_sig2, fc, inv_s).sqrt();

        let mut j_hi = j0 + width;
        for _ in 0..EDGE_ITERS {
            let t_h = j_hi.sqrt();
            let gap = rho_j_t::<CENTRIC>(t_h, j_hi, obs, inv_sig, fc, inv_s) - level;
            let slope = drho_j_t::<CENTRIC>(t_h, j_hi, obs, inv_sig2, fc, inv_s).min(-1e-30_f32);
            j_hi = (j_hi - gap / slope).clamp(j0, j0 + reach);
        }

        let j_min = (j0 - reach).max(0.0_f32);
        let mut j_lo = (j0 - width).max(0.0_f32);
        for _ in 0..EDGE_ITERS {
            let t_l = j_lo.sqrt();
            let gap = rho_j_t::<CENTRIC>(t_l, j_lo, obs, inv_sig, fc, inv_s) - level;
            let slope = drho_j_t::<CENTRIC>(t_l, j_lo, obs, inv_sig2, fc, inv_s).max(1e-30_f32);
            j_lo = (j_lo - gap / slope).clamp(j_min, j0);
        }

        let t_lo = j_lo.sqrt();
        let t_hi = j_hi.sqrt();
        let sh = if CENTRIC {
            peak
        } else {
            peak + t_hi.max(1e-30_f32).ln()
        };
        (0.5_f32 * (t_hi - t_lo), 0.5_f32 * (t_hi + t_lo), sh)
    };

    let mut acc = 0.0_f32;
    let mut acc_dfc = 0.0_f32;
    let mut acc_ds = 0.0_f32;
    let two_inv_s = 2.0_f32 * inv_s;
    let inv_s2 = inv_s * inv_s;

    for (&xk, &wk) in gl_x.iter().zip(gl_w.iter()) {
        let t = (mid + half_w * xk).max(1e-30_f32);
        let d = t - fc;
        let pred = if OBS_POWER == 1 { t } else { t * t };
        let z = (obs - pred) * inv_sig;
        let log_meas = -0.5_f32 * z * z;

        if CENTRIC {
            let e2y = fast_exp::<true>(-2.0_f32 * t * fc * inv_s);
            let log_h = -0.5_f32 * d * d * inv_s + e2y.ln_1p() + log_meas;
            let wt = wk * fast_exp::<true>(log_h - shift);
            let p = e2y / (1.0_f32 + e2y);
            acc += wt;
            acc_dfc += wt * ((d - 2.0_f32 * t * p) * inv_s);
            acc_ds += wt * ((0.5_f32 * d * d + 2.0_f32 * t * fc * p) * inv_s2);
        } else {
            let (li0e, omr) = log_i0e_and_omr(t * fc * two_inv_s);
            let log_h = -d * d * inv_s + li0e + log_meas + t.ln();
            let wt = wk * fast_exp::<true>(log_h - shift);
            acc += wt;
            acc_dfc += wt * (two_inv_s * (d - t * omr));
            acc_ds += wt * ((d * d + 2.0_f32 * t * fc * omr) * inv_s2);
        }
    }

    let c = if CENTRIC {
        -0.5_f32 * (LOG_2PI + big_s.ln()) - 0.5_f32 * LOG_2PI - sigma.ln()
    } else {
        LOG_2 - big_s.ln() - 0.5_f32 * LOG_2PI - sigma.ln()
    };
    let nll = -(acc.ln() + half_w.ln() + shift + c);
    let inv_acc = 1.0_f32 / acc;
    let ds_const = if CENTRIC { 0.5_f32 * inv_s } else { inv_s };
    (nll, -acc_dfc * inv_acc, -acc_ds * inv_acc + ds_const)
}

#[allow(clippy::too_many_arguments)]
fn run_quadrature<const OBS_POWER: u8, const CENTRIC: bool>(
    py: Python<'_>,
    out_nll: Buf,
    out_dfc: Buf,
    out_ds: Buf,
    obs: Buf,
    sigma: Buf,
    fc: Buf,
    big_s: Buf,
    gl_x: Buf,
    gl_w: Buf,
    n_sigma: f32,
    n_threads: usize,
) -> PyResult<()> {
    let n = obs.1;
    expect_len(out_nll.1, n, "out_nll")?;
    expect_len(out_dfc.1, n, "out_dFc")?;
    expect_len(out_ds.1, n, "out_dSigma")?;
    expect_len(sigma.1, n, "sigma")?;
    expect_len(fc.1, n, "Fc")?;
    expect_len(big_s.1, n, "Sigma")?;
    expect_len(gl_w.1, gl_x.1, "gl_w")?;
    no_aliasing(
        &[(out_nll, "out_nll"), (out_dfc, "out_dFc"), (out_ds, "out_dSigma")],
        &[obs, sigma, fc, big_s, gl_x, gl_w],
        std::mem::size_of::<f32>(),
    )?;
    if n == 0 {
        return Ok(());
    }
    let obs_s = unsafe { input::<f32>(obs, "obs")? };
    let sig_s = unsafe { input::<f32>(sigma, "sigma")? };
    let fc_s = unsafe { input::<f32>(fc, "Fc")? };
    let s_s = unsafe { input::<f32>(big_s, "Sigma")? };
    let x_s = unsafe { input::<f32>(gl_x, "gl_x")? };
    let w_s = unsafe { input::<f32>(gl_w, "gl_w")? };
    let nll_o = unsafe { output::<f32>(out_nll, "out_nll")? };
    let dfc_o = unsafe { output::<f32>(out_dfc, "out_dFc")? };
    let ds_o = unsafe { output::<f32>(out_ds, "out_dSigma")? };

    py.detach(|| {
        pool::get(n_threads).install(|| {
            nll_o
                .par_chunks_mut(CHUNK_SIZE)
                .zip(dfc_o.par_chunks_mut(CHUNK_SIZE))
                .zip(ds_o.par_chunks_mut(CHUNK_SIZE))
                .enumerate()
                .for_each(|(chunk_idx, ((cn, cf), cs))| {
                    let base = chunk_idx * CHUNK_SIZE;
                    for j in 0..cn.len() {
                        let i = base + j;
                        let (nll, dfc, ds) = eval_marginal::<OBS_POWER, CENTRIC>(
                            obs_s[i], sig_s[i], fc_s[i], s_s[i], x_s, w_s, n_sigma,
                        );
                        cn[j] = nll;
                        cf[j] = dfc;
                        cs[j] = ds;
                    }
                });
        })
    });
    Ok(())
}

/// Unified entry point dispatching to the monomorphised `(obs_power, centric)` variant.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn marginal_xray_nll_f32(
    py: Python<'_>,
    out_nll: Buf,
    out_dfc: Buf,
    out_ds: Buf,
    obs: Buf,
    sigma: Buf,
    fc: Buf,
    big_s: Buf,
    gl_x: Buf,
    gl_w: Buf,
    obs_power: u8,
    centric: bool,
    n_sigma: f32,
    n_threads: usize,
) -> PyResult<()> {
    match (obs_power, centric) {
        (1, false) => run_quadrature::<1, false>(
            py, out_nll, out_dfc, out_ds, obs, sigma, fc, big_s, gl_x, gl_w, n_sigma, n_threads,
        ),
        (1, true) => run_quadrature::<1, true>(
            py, out_nll, out_dfc, out_ds, obs, sigma, fc, big_s, gl_x, gl_w, n_sigma, n_threads,
        ),
        (2, false) => run_quadrature::<2, false>(
            py, out_nll, out_dfc, out_ds, obs, sigma, fc, big_s, gl_x, gl_w, n_sigma, n_threads,
        ),
        (2, true) => run_quadrature::<2, true>(
            py, out_nll, out_dfc, out_ds, obs, sigma, fc, big_s, gl_x, gl_w, n_sigma, n_threads,
        ),
        _ => Err(PyValueError::new_err(format!(
            "obs_power must be 1 or 2, got {obs_power}"
        ))),
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(marginal_xray_nll_f32, m)?)?;
    Ok(())
}
