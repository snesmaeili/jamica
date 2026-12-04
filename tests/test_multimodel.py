"""Tests for multi-model AMICA (num_models > 1).

Stage 1 (this file, first block): the core math in ``jamica.multimodel``
reduces EXACTLY to the single-model accumulator at M=1, and its LL / gamma match
the existing (previously-unused) scaffolding. Later stages add solver-level
parity and the Hsu-style synthetic recovery experiment.
"""

from __future__ import annotations

import numpy as np
import pytest

from jamica import AmicaConfig
from jamica import multimodel as mm
from jamica._schedule import make_initial_schedule_state, make_schedule_config
from jamica.accumulators import compute_chunk_stats
from jamica.backend import jax, jnp
from jamica.likelihood import compute_multimodel_loglikelihood
from jamica.updates import update_model_weights

ATOL = 1e-11


def _rng(seed=0):
    return np.random.default_rng(seed)


def _make_params(rng, n, J):
    W = rng.standard_normal((n, n))
    alpha = rng.random((J, n)) + 0.2
    alpha = alpha / alpha.sum(axis=0, keepdims=True)
    mu = rng.standard_normal((J, n)) * 0.1
    beta = 1.0 + 0.2 * rng.random((J, n))
    rho = 1.5 + 0.4 * rng.random((J, n))
    return (
        jnp.asarray(W, dtype=jnp.float64),
        jnp.asarray(alpha, dtype=jnp.float64),
        jnp.asarray(mu, dtype=jnp.float64),
        jnp.asarray(beta, dtype=jnp.float64),
        jnp.asarray(rho, dtype=jnp.float64),
    )


def _make_mm_state(rng, n, J, M, gm=None):
    models = [_make_params(rng, n, J) for _ in range(M)]
    W, alpha, mu, beta, rho = (jnp.stack(xs) for xs in zip(*models, strict=True))
    A = jax.vmap(jnp.linalg.pinv)(W)
    c = jnp.asarray(rng.standard_normal((M, n)) * 0.05, dtype=jnp.float64)
    gm_arr = (
        jnp.full((M,), 1.0 / M, dtype=jnp.float64)
        if gm is None
        else jnp.asarray(gm, dtype=jnp.float64)
    )
    return W, A, c, alpha, mu, beta, rho, gm_arr


def _sched(**kw):
    cfg = AmicaConfig(**kw)
    return make_schedule_config(cfg), make_initial_schedule_state(cfg)


def test_mm_chunk_stats_M1_equals_single():
    """Every MMChunkStats field at M=1 matches the single-model ChunkStats."""
    rng = _rng(1)
    n, J, T = 5, 3, 400
    W, alpha, mu, beta, rho = _make_params(rng, n, J)
    data = jnp.asarray(rng.standard_normal((n, T)), dtype=jnp.float64)
    log_det_sphere = 0.37  # nonzero, to confirm it propagates identically

    single = compute_chunk_stats(data, W, alpha, mu, beta, rho, log_det_sphere)

    c0 = jnp.zeros((1, n), dtype=jnp.float64)
    multi = mm.compute_chunk_stats_mm(
        data,
        W[None],
        c0,
        alpha[None],
        mu[None],
        beta[None],
        rho[None],
        jnp.asarray([1.0], dtype=jnp.float64),
        log_det_sphere,
    )

    # per-component / per-mix accumulators
    assert np.allclose(multi.gy_partial[0], single.gy_partial, atol=ATOL)
    assert np.allclose(multi.sigma2_partial[0], single.sigma2_partial, atol=ATOL)
    assert np.allclose(multi.data_sum[0], single.data_sum, atol=ATOL)
    assert np.allclose(multi.resp_sum[0], single.resp_sum, atol=ATOL)
    assert np.allclose(multi.mu_numer[0], single.mu_numer, atol=ATOL)
    assert np.allclose(multi.mu_denom_le2[0], single.mu_denom_le2, atol=ATOL)
    assert np.allclose(multi.beta_denom_le2[0], single.beta_denom_le2, atol=ATOL)
    assert np.allclose(multi.rho_numer[0], single.rho_numer, atol=ATOL)
    assert np.allclose(multi.kappa_numer[0], single.kappa_numer, atol=ATOL)
    assert np.allclose(multi.lambda_numer[0], single.lambda_numer, atol=ATOL)
    # scalars + Nv
    assert np.allclose(float(multi.ll_sum), float(single.ll_sum), atol=ATOL)
    assert np.allclose(float(multi.Nv[0]), float(T), atol=ATOL)
    assert np.allclose(float(multi.n_chunk), float(single.n_chunk), atol=ATOL)


def test_mm_v_sums_to_one():
    """Model posteriors v sum to 1 across models at every sample."""
    rng = _rng(2)
    n, J, T, M = 4, 3, 300, 3
    W_all = jnp.stack([_make_params(rng, n, J)[0] for _ in range(M)])
    c_all = jnp.asarray(rng.standard_normal((M, n)) * 0.05, dtype=jnp.float64)
    alpha = jnp.stack([_make_params(rng, n, J)[1] for _ in range(M)])
    muu = jnp.stack([_make_params(rng, n, J)[2] for _ in range(M)])
    beta = jnp.stack([_make_params(rng, n, J)[3] for _ in range(M)])
    rho = jnp.stack([_make_params(rng, n, J)[4] for _ in range(M)])
    gm = jnp.asarray([0.5, 0.3, 0.2], dtype=jnp.float64)
    data = jnp.asarray(rng.standard_normal((n, T)), dtype=jnp.float64)

    v = mm.compute_model_posteriors(data, W_all, c_all, alpha, muu, beta, rho, gm, 0.0)
    assert v.shape == (M, T)
    assert np.allclose(np.asarray(v).sum(axis=0), 1.0, atol=ATOL)
    assert np.all(np.asarray(v) >= 0.0)


def test_mm_ll_matches_scaffold():
    """compute_chunk_stats_mm ll matches the existing compute_multimodel_loglikelihood."""
    rng = _rng(3)
    n, J, T, M = 4, 3, 250, 2
    W_all = jnp.stack([_make_params(rng, n, J)[0] for _ in range(M)])
    c_all = jnp.zeros((M, n), dtype=jnp.float64)
    alpha = jnp.stack([_make_params(rng, n, J)[1] for _ in range(M)])
    muu = jnp.stack([_make_params(rng, n, J)[2] for _ in range(M)])
    beta = jnp.stack([_make_params(rng, n, J)[3] for _ in range(M)])
    rho = jnp.stack([_make_params(rng, n, J)[4] for _ in range(M)])
    gm = jnp.asarray([0.6, 0.4], dtype=jnp.float64)
    data = jnp.asarray(rng.standard_normal((n, T)), dtype=jnp.float64)

    stats = mm.compute_chunk_stats_mm(data, W_all, c_all, alpha, muu, beta, rho, gm, 0.0)
    ll_from_stats = float(stats.ll_sum) / T / n

    y_all = jnp.stack([W_all[h] @ data for h in range(M)])
    ll_scaffold = float(
        compute_multimodel_loglikelihood(y_all, W_all, alpha, muu, beta, rho, gm, c_all, data, 0.0)
    )
    assert np.allclose(ll_from_stats, ll_scaffold, atol=ATOL)


def test_mm_gm_equals_update_model_weights():
    """The Nv/n_total gamma update equals update_model_weights on the per-model LL."""
    rng = _rng(4)
    n, J, T, M = 4, 3, 500, 3
    W_all = jnp.stack([_make_params(rng, n, J)[0] for _ in range(M)])
    c_all = jnp.zeros((M, n), dtype=jnp.float64)
    alpha = jnp.stack([_make_params(rng, n, J)[1] for _ in range(M)])
    muu = jnp.stack([_make_params(rng, n, J)[2] for _ in range(M)])
    beta = jnp.stack([_make_params(rng, n, J)[3] for _ in range(M)])
    rho = jnp.stack([_make_params(rng, n, J)[4] for _ in range(M)])
    gm = jnp.asarray([0.4, 0.35, 0.25], dtype=jnp.float64)
    data = jnp.asarray(rng.standard_normal((n, T)), dtype=jnp.float64)

    stats = mm.compute_chunk_stats_mm(data, W_all, c_all, alpha, muu, beta, rho, gm, 0.0)
    gm_from_Nv = np.asarray(stats.Nv) / T
    gm_from_Nv = gm_from_Nv / gm_from_Nv.sum()

    # reference: per-model per-sample LL fed to update_model_weights
    P, _LL, _v, _y = mm._model_posteriors_from_data(
        data, W_all, c_all, alpha, muu, beta, rho, gm, 0.0
    )
    model_ll = np.asarray(P) - np.log(np.asarray(gm))[:, None]  # strip the prior back out
    gm_ref = np.asarray(update_model_weights(jnp.asarray(model_ll), gm))
    assert np.allclose(gm_from_Nv, gm_ref, atol=1e-9)


# ---------------------------------------------------------------------------
# Stage 3 — M=1 parity: the multimodel step reduces EXACTLY to the fused step
# ---------------------------------------------------------------------------

from jamica.solver import _amica_step_fused, _amica_step_multimodel  # noqa: E402

_NAMES = ["W", "A", "c", "alpha", "mu", "beta", "rho", "gm", "ll", "is_good", "newton_used"]


@pytest.mark.parametrize("iteration,newt_start", [(10, 5), (2, 5)])  # newton on / off
def test_M1_step_matches_fused(iteration, newt_start):
    rng = _rng(7)
    n, J, T = 5, 3, 600
    W, alpha, mu, beta, rho = _make_params(rng, n, J)
    A = jnp.linalg.pinv(W)
    c = jnp.zeros(n, dtype=jnp.float64)
    gm = jnp.asarray([1.0], dtype=jnp.float64)
    data = jnp.asarray(rng.standard_normal((n, T)), dtype=jnp.float64)
    sched_cfg, sched_state = _sched(lrate=0.1, rholrate=0.05, newt_start=newt_start, do_newton=True)

    args_common = (
        data,
        0.0,  # data_white, log_det_sphere
        newt_start,
        iteration,
        1e-4,
        1e4,
        1.0,
        2.0,
        True,
        True,
        True,
        True,  # do_newton, do_mean, do_sphere, doscaling
        True,
        True,
        True,
        True,  # update_alpha/mu/beta/rho
    )
    # _amica_step_fused donates its state buffers (W,A,c,alpha,mu,beta,rho;
    # Stage 3F donate_argnums) for in-place reuse — safe in the fit loop, which
    # always accepts the returned state, but this comparison test reuses the same
    # params for the second (multimodel) call, so snapshot copies BEFORE the call.
    Wm, Am, cm = jnp.array(W), jnp.array(A), jnp.array(c)
    am, mm_, bm, rm = jnp.array(alpha), jnp.array(mu), jnp.array(beta), jnp.array(rho)
    out_s = _amica_step_fused(
        W,
        A,
        c,
        alpha,
        mu,
        beta,
        rho,
        gm,
        *args_common,
        sched_state=sched_state,
        sched_cfg=sched_cfg,
    )
    out_m = _amica_step_multimodel(
        Wm[None],
        Am[None],
        cm[None],
        am[None],
        mm_[None],
        bm[None],
        rm[None],
        gm,
        *args_common,
        sched_state=sched_state,
        sched_cfg=sched_cfg,
    )

    for name, s, m in zip(_NAMES, out_s, out_m, strict=False):
        s = np.asarray(s)
        m = np.asarray(m)
        if name == "gm":
            assert np.allclose(s, m, atol=1e-11), f"gm: {s} vs {m}"
        elif name in ("ll", "is_good", "newton_used"):
            assert np.allclose(s, m, atol=1e-11), f"{name}: {s} vs {m}"
        else:
            assert np.allclose(s, m[0], atol=1e-11), (
                f"{name} mismatch, max abs diff {np.abs(s - m[0]).max():.2e}"
            )
    for field, s_val, m_val in zip(out_s[11]._fields, out_s[11], out_m[11], strict=True):
        assert np.allclose(np.asarray(s_val), np.asarray(m_val), atol=1e-11), f"sched.{field}"
    assert bool(out_s[12]) == bool(out_m[12])


# ---------------------------------------------------------------------------
# Stage 4 — chunked multimodel == full-batch multimodel
# ---------------------------------------------------------------------------

from jamica.solver import _amica_step_multimodel_chunked  # noqa: E402


def test_mm_chunked_matches_fullbatch_step():
    """One chunked multimodel step equals the full-batch step (summation order)."""
    rng = _rng(11)
    n, J, T, M = 4, 3, 900, 2
    W, A, c, alpha, muu, beta, rho, gm = _make_mm_state(rng, n, J, M, gm=[0.55, 0.45])
    data = jnp.asarray(rng.standard_normal((n, T)), dtype=jnp.float64)
    sched_cfg, sched_state = _sched(lrate=0.1, rholrate=0.05, newt_start=5, do_newton=True)

    common = (
        data,
        0.0,
        5,
        10,
        1e-4,
        1e4,
        1.0,
        2.0,
        True,
        True,
        True,
        True,
        True,
        True,
        True,
        True,
    )
    out_full = _amica_step_multimodel(
        W, A, c, alpha, muu, beta, rho, gm, *common, sched_state=sched_state, sched_cfg=sched_cfg
    )
    out_chunk = _amica_step_multimodel_chunked(
        W,
        A,
        c,
        alpha,
        muu,
        beta,
        rho,
        gm,
        *common,
        chunk_size=250,
        sched_state=sched_state,
        sched_cfg=sched_cfg,
    )
    for name, f, ch in zip(_NAMES, out_full, out_chunk, strict=False):
        assert np.allclose(np.asarray(f), np.asarray(ch), atol=1e-6, rtol=1e-5), (
            f"{name}: chunked != full (max {np.abs(np.asarray(f) - np.asarray(ch)).max():.2e})"
        )
    for field, f_val, ch_val in zip(out_full[11]._fields, out_full[11], out_chunk[11], strict=True):
        assert np.allclose(np.asarray(f_val), np.asarray(ch_val), atol=1e-6, rtol=1e-5), (
            f"sched.{field}: chunked != full"
        )
    assert bool(out_full[12]) == bool(out_chunk[12])


def test_add_stats_mm_additivity():
    """add_stats_mm over two halves equals one full-chunk accumulation."""
    rng = _rng(12)
    n, J, T, M = 4, 3, 600, 2
    W = jnp.stack([_make_params(rng, n, J)[0] for _ in range(M)])
    c = jnp.zeros((M, n), dtype=jnp.float64)
    alpha = jnp.stack([_make_params(rng, n, J)[1] for _ in range(M)])
    muu = jnp.stack([_make_params(rng, n, J)[2] for _ in range(M)])
    beta = jnp.stack([_make_params(rng, n, J)[3] for _ in range(M)])
    rho = jnp.stack([_make_params(rng, n, J)[4] for _ in range(M)])
    gm = jnp.asarray([0.5, 0.5], dtype=jnp.float64)
    data = jnp.asarray(rng.standard_normal((n, T)), dtype=jnp.float64)

    full = mm.compute_chunk_stats_mm(data, W, c, alpha, muu, beta, rho, gm, 0.0)
    a = mm.compute_chunk_stats_mm(data[:, : T // 2], W, c, alpha, muu, beta, rho, gm, 0.0)
    b = mm.compute_chunk_stats_mm(data[:, T // 2 :], W, c, alpha, muu, beta, rho, gm, 0.0)
    summed = mm.add_stats_mm(a, b)
    for fname in mm.MMChunkStats._fields:
        assert np.allclose(
            np.asarray(getattr(full, fname)), np.asarray(getattr(summed, fname)), atol=1e-7
        ), f"add_stats_mm mismatch in {fname}"


# ---------------------------------------------------------------------------
# Stage 5 — Hsu-style recovery: M=2 recovers two concatenated ICA regimes
# ---------------------------------------------------------------------------


def _matched_mean_r(A, B):
    """Hungarian-matched mean |corr| between rows of A and B (n, T each)."""
    from scipy.optimize import linear_sum_assignment

    n = A.shape[0]
    C = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            v = np.corrcoef(A[i], B[j])[0, 1]
            C[i, j] = 1.0 - (abs(v) if np.isfinite(v) else 0.0)
    ri, ci = linear_sum_assignment(C)
    return float(np.mean(1.0 - C[ri, ci]))


def test_multimodel_recovers_two_regimes():
    """Concatenate two distinct ICA mixtures; M=2 recovers both, posteriors
    track the switch, gamma ~ segment fractions, and M=2 LL >= M=1 LL.

    This replicates the Hsu et al. (2018) simulation logic: unsupervised
    multi-model AMICA should match supervised per-segment ICA on non-stationary
    data, whereas a single model cannot.
    """
    from jamica import Amica, AmicaConfig

    rng = np.random.default_rng(20)
    n = 4
    Tseg = 4000  # > 25*H*N^2 = 25*2*16 = 800 per the data-length rule
    # two well-conditioned, distinct mixings
    A1 = rng.standard_normal((n, n))
    A2 = rng.standard_normal((n, n))
    S1 = rng.laplace(size=(n, Tseg))
    S2 = rng.laplace(size=(n, Tseg))
    X = np.concatenate([A1 @ S1, A2 @ S2], axis=1)  # (n, 2*Tseg)

    cfg1 = AmicaConfig(
        num_models=1, max_iter=400, num_mix_comps=3, do_newton=True, do_sphere=True, do_mean=True
    )
    r1 = Amica(cfg1, random_state=1).fit(X)

    ll1 = float(r1.log_likelihood[-1])

    segs = {0: (S1, slice(0, Tseg)), 1: (S2, slice(Tseg, 2 * Tseg))}

    cfg2 = AmicaConfig(
        num_models=2, max_iter=400, num_mix_comps=3, do_newton=True, do_sphere=True, do_mean=True
    )
    attempts = []
    accepted = None
    for seed in (0, 1, 2, 3):
        r2 = Amica(cfg2, random_state=seed).fit(X)
        ll2 = float(r2.log_likelihood[-1])

        # recovered sources per (model, segment)
        Wsens = np.asarray(r2.unmixing_matrix_sensor_)  # (M, n, n_channels)
        mean_ = np.asarray(r2.mean_)
        v = np.asarray(r2.model_posteriors_)  # (M, 2*Tseg)

        # best matched |r| of each segment's true sources to each model's sources
        match = np.zeros((2, 2))  # [model, segment]
        for h in range(2):
            srcs_h = Wsens[h] @ (X - mean_[:, None])
            for k, (Strue, sl) in segs.items():
                match[h, k] = _matched_mean_r(srcs_h[:, sl], Strue)

        # mean posterior per (model, segment)
        post = np.zeros((2, 2))
        for h in range(2):
            for k, (_S, sl) in segs.items():
                post[h, k] = v[h, sl].mean()

        best_for_seg = post.argmax(axis=0)  # which model dominates each segment
        gm = np.asarray(r2.gm_)
        ok = (
            ll2 >= ll1 - 1e-3
            and best_for_seg[0] != best_for_seg[1]
            and all(match[best_for_seg[k], k] > 0.85 for k in range(2))
            and np.allclose(np.sort(gm), [0.5, 0.5], atol=0.15)
        )
        attempts.append((seed, ll2, gm, match, post, best_for_seg, ok))
        if ok:
            accepted = attempts[-1]
            break

    for seed, ll2, gm, match, post, _best_for_seg, ok in attempts:
        print(f"\n[recovery seed={seed} ok={ok}] LL: M=2 {ll2:.4f} vs M=1 {ll1:.4f}")
        print("[recovery] gm =", np.round(gm, 3))
        print("[recovery] matched|r| [model x segment]=\n", np.round(match, 3))
        print("[recovery] mean posterior [model x segment]=\n", np.round(post, 3))

    assert accepted is not None, "no deterministic M=2 initialization recovered the two regimes"


def test_multimodel_rejection():
    """M>1 likelihood sample rejection: planted spikes are flagged in sample_mask_
    (one global mask across models, thresholding the mixture LL), and do_reject=False
    leaves the mask unset (the multimodel anchor)."""
    from jamica import Amica, AmicaConfig

    rng = np.random.RandomState(0)
    data = rng.laplace(size=(5, 1500))
    spikes = [100, 500, 900]
    data[:, spikes] *= 60.0

    common = {"num_models": 2, "max_iter": 40, "do_newton": False}
    res = Amica(
        AmicaConfig(**common, do_reject=True, rejstart=5, rejint=5, numrej=2, rejsig=3.0),
        random_state=0,
    ).fit(data)
    assert res.sample_mask_ is not None
    assert res.sample_mask_.shape == (1500,) and res.sample_mask_.dtype == bool
    assert res.n_rejected_ == int((~res.sample_mask_).sum()) > 0
    assert (~res.sample_mask_)[spikes].all()  # global mask rejects the spikes
    assert np.asarray(res.model_posteriors_).shape == (2, 1500)

    # do_reject=False leaves the mask unset (multimodel no-rejection anchor).
    res_no = Amica(AmicaConfig(**common), random_state=0).fit(data)
    assert res_no.sample_mask_ is None and res_no.n_rejected_ == 0


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-q", "-s"]))


def test_mm_posteriors_chunked_matches_full_batch():
    """Chunking the post-fit posterior pass changes memory, not results.

    The posteriors are (M, T), but the intermediate per-model sources are
    (M, n, T), so a full-batch pass dominated peak memory on long recordings
    even when the fit itself was chunked. Each sample's posterior depends only
    on that sample, so blocks must agree with the single pass.
    """
    rng = _rng(11)
    n, J, T, M = 4, 3, 257, 3  # T deliberately not a multiple of any chunk size
    W_all = jnp.stack([_make_params(rng, n, J)[0] for _ in range(M)])
    c_all = jnp.asarray(rng.standard_normal((M, n)) * 0.05, dtype=jnp.float64)
    alpha = jnp.stack([_make_params(rng, n, J)[1] for _ in range(M)])
    muu = jnp.stack([_make_params(rng, n, J)[2] for _ in range(M)])
    beta = jnp.stack([_make_params(rng, n, J)[3] for _ in range(M)])
    rho = jnp.stack([_make_params(rng, n, J)[4] for _ in range(M)])
    gm = jnp.asarray([0.5, 0.3, 0.2], dtype=jnp.float64)
    data = jnp.asarray(rng.standard_normal((n, T)), dtype=jnp.float64)

    full = np.asarray(
        mm.compute_model_posteriors(data, W_all, c_all, alpha, muu, beta, rho, gm, 0.0)
    )
    assert full.shape == (M, T)

    for chunk in (16, 64, 256, T, T + 10):
        chunked = np.asarray(
            mm.compute_model_posteriors(
                data, W_all, c_all, alpha, muu, beta, rho, gm, 0.0, chunk_size=chunk
            )
        )
        assert chunked.shape == full.shape, f"shape changed at chunk_size={chunk}"
        assert np.allclose(chunked, full, rtol=0, atol=ATOL), (
            f"chunk_size={chunk} disagrees with the full-batch pass"
        )


def test_mm_sample_loglik_chunked_matches_full_batch():
    """compute_model_sample_loglik is the rejection path's entry point and must
    agree with the full-batch pass at every chunk size, including its 1-D
    concatenate branch.

    Added after review noted the helper shipped with no direct test.
    """
    rng = _rng(13)
    n, J, T, M = 4, 3, 199, 2  # T prime, so no chunk size divides it
    W_all = jnp.stack([_make_params(rng, n, J)[0] for _ in range(M)])
    c_all = jnp.asarray(rng.standard_normal((M, n)) * 0.05, dtype=jnp.float64)
    alpha = jnp.stack([_make_params(rng, n, J)[1] for _ in range(M)])
    muu = jnp.stack([_make_params(rng, n, J)[2] for _ in range(M)])
    beta = jnp.stack([_make_params(rng, n, J)[3] for _ in range(M)])
    rho = jnp.stack([_make_params(rng, n, J)[4] for _ in range(M)])
    gm = jnp.asarray([0.6, 0.4], dtype=jnp.float64)
    data = jnp.asarray(rng.standard_normal((n, T)), dtype=jnp.float64)

    full = np.asarray(
        mm.compute_model_sample_loglik(data, W_all, c_all, alpha, muu, beta, rho, gm, 0.0)
    )
    assert full.shape == (T,)  # per-sample, 1-D

    for chunk in (7, 32, 128, T, T + 5):
        chunked = np.asarray(
            mm.compute_model_sample_loglik(
                data, W_all, c_all, alpha, muu, beta, rho, gm, 0.0, chunk_size=chunk
            )
        )
        assert chunked.shape == full.shape, f"shape changed at chunk_size={chunk}"
        assert np.allclose(chunked, full, rtol=0, atol=ATOL), (
            f"chunk_size={chunk} disagrees with the full-batch pass"
        )

    # it is the mixture LL: logsumexp over models of the per-model P
    assert np.all(np.isfinite(full))


def test_solver_forwards_chunk_size_to_rejection_loglik(monkeypatch):
    """The solver must forward its resolved chunk size to the rejection-path
    log-likelihood, not just to the E-step.

    Covers the wiring rather than the helper: review noted that equivalence was
    tested but the forwarding was not.
    """
    from jamica import Amica, AmicaConfig

    real_fn = mm.compute_model_sample_loglik  # capture before patching
    seen = {}

    def _spy(*args, **kwargs):
        seen["chunk_size"] = kwargs.get("chunk_size", "MISSING")
        return real_fn(*args, **kwargs)

    monkeypatch.setattr(mm, "compute_model_sample_loglik", _spy)

    rng = np.random.default_rng(5)
    data = rng.standard_normal((3, 400))
    cfg = AmicaConfig(
        num_models=2,
        num_mix_comps=2,
        max_iter=8,
        do_reject=True,
        rejstart=2,
        rejint=1,
        numrej=1,
        chunk_size=64,
        do_newton=False,
    )
    Amica(cfg, random_state=0).fit(data)

    assert "chunk_size" in seen, "rejection path never called compute_model_sample_loglik"
    assert seen["chunk_size"] == 64, (
        f"solver forwarded chunk_size={seen['chunk_size']!r}; expected 64"
    )


# ---------------------------------------------------------------------------
# Model-centre update semantics (do_mean vs update_c)
#
# ``do_mean`` controls whether preprocessing removes the GLOBAL data mean.
# Whether the EM step re-estimates each model's CENTRE is a separate question:
# for a mixture, the per-model centres are part of what distinguishes the
# models and are generally non-zero even on globally centred data.
# ---------------------------------------------------------------------------


def _two_cluster_data(rng, n=3, tseg=1500, offset=4.0):
    """Two Laplace clusters with opposite mean offsets; global mean ~ 0.

    Mimics the MNE path, which centres and whitens externally and therefore
    fits with ``do_mean=False`` / ``do_sphere=False``.
    """
    u = np.zeros(n)
    u[0] = offset
    A1 = rng.standard_normal((n, n))
    A2 = rng.standard_normal((n, n))
    X1 = A1 @ rng.laplace(size=(n, tseg)) + u[:, None]
    X2 = A2 @ rng.laplace(size=(n, tseg)) - u[:, None]
    X = np.concatenate([X1, X2], axis=1)
    X = X - X.mean(axis=1, keepdims=True)  # external centring, as MNE does
    return X


def test_multimodel_learns_distinct_centers_on_externally_centered_data():
    """M>1 must still learn per-model centres when the mean was removed outside.

    Regression test: the EM centre update used to be gated on ``do_mean``, so
    the MNE path (``do_mean=False``) froze every model centre at its zero init
    and the models could only differ by their unmixing matrix.
    """
    from jamica import Amica, AmicaConfig

    rng = _rng(0)
    X = _two_cluster_data(rng)

    cfg = AmicaConfig(
        num_models=2,
        max_iter=150,
        num_mix_comps=2,
        do_sphere=False,
        do_mean=False,
    )
    res = Amica(cfg, random_state=0).fit(X)

    c = np.asarray(res.c_)
    assert c.shape == (2, X.shape[0])
    assert np.any(np.abs(c) > 1e-6), f"all model centres frozen at init: {c}"
    sep = float(np.linalg.norm(c[0] - c[1]))
    assert sep > 1e-3, f"model centres not distinct (separation {sep:.3e})"


def test_single_model_center_frozen_when_do_mean_false():
    """M=1 with ``do_mean=False`` keeps c at its zero init.

    Guards the existing single-model contract, which the checkpoint-resume
    bit-exactness test relies on (c is not restored by ``init_params``).
    """
    from jamica import Amica, AmicaConfig

    rng = _rng(1)
    X = rng.laplace(size=(3, 1200)) + np.array([5.0, -2.0, 1.0])[:, None]

    cfg = AmicaConfig(num_models=1, max_iter=30, num_mix_comps=2, do_sphere=False, do_mean=False)
    res = Amica(cfg, random_state=0).fit(X)

    assert np.allclose(np.asarray(res.c_), 0.0), "single-model centre must stay frozen"


def test_single_model_center_tracks_data_mean_when_do_mean_true():
    """M=1 with ``do_mean=True`` leaves c ~ 0 because preprocessing centred the data."""
    from jamica import Amica, AmicaConfig

    rng = _rng(2)
    X = rng.laplace(size=(3, 1200)) + np.array([5.0, -2.0, 1.0])[:, None]

    cfg = AmicaConfig(num_models=1, max_iter=30, num_mix_comps=2, do_sphere=False, do_mean=True)
    res = Amica(cfg, random_state=0).fit(X)

    assert np.allclose(np.asarray(res.c_), 0.0, atol=1e-6)


def test_m_step_mm_guards_nan_rollback():
    """m_step_mm must return unchanged inputs and halve lrate on NaN/Inf."""
    rng = _rng(21)
    n, J, T, M = 4, 3, 300, 2
    W, A, c, alpha, muu, beta, rho, gm = _make_mm_state(rng, n, J, M, gm=[0.6, 0.4])
    data = jnp.asarray(rng.standard_normal((n, T)), dtype=jnp.float64)
    sched_cfg, sched_state = _sched(lrate=0.01, rholrate=0.05, newt_start=5, do_newton=True)

    totals = mm.compute_chunk_stats_mm(data, W, c, alpha, muu, beta, rho, gm, 0.0)
    bad_gy = np.array(totals.gy_partial)
    bad_gy[1, 0, 0] = np.nan
    bad_totals = totals._replace(gy_partial=jnp.asarray(bad_gy))

    out = mm.m_step_mm(
        totals=bad_totals,
        W_all=W,
        A_all=A,
        c_all=c,
        alpha_all=alpha,
        mu_all=muu,
        beta_all=beta,
        rho_all=rho,
        gm=gm,
        n_total=totals.n_chunk,
        iteration=10,
        newt_start_iter=5,
        invsigmin=1e-8,
        invsigmax=100.0,
        minrho=1.0,
        maxrho=2.0,
        do_newton=True,
        update_c=True,
        doscaling=True,
        sched_state=sched_state,
        sched_cfg=sched_cfg,
    )
    W_new, A_new, c_new, a_new, m_new, b_new, r_new, gm_new, _ll, is_good, _newt, new_sched, _ = out
    assert not bool(is_good)
    assert float(new_sched.lrate) == pytest.approx(0.005, rel=1e-12)
    for orig, new in [
        (W, W_new),
        (A, A_new),
        (c, c_new),
        (alpha, a_new),
        (muu, m_new),
        (beta, b_new),
        (rho, r_new),
        (gm, gm_new),
    ]:
        assert np.all(np.isfinite(np.asarray(new)))
        assert np.array_equal(np.asarray(orig), np.asarray(new))


def test_multimodel_honors_update_flags():
    """Multi-model Amica.fit must freeze density params when update_* flags are False."""
    from jamica import Amica, AmicaConfig

    rng = _rng(22)
    X = rng.laplace(size=(4, 400))
    cfg = AmicaConfig(
        num_models=2,
        num_mix_comps=3,
        max_iter=5,
        fix_init=True,
        do_newton=False,
        doscaling=False,
        update_alpha=False,
        update_mu=False,
        update_beta=False,
        update_rho=False,
        update_c=False,
        chunk_size=None,
    )
    res = Amica(cfg, random_state=0).fit(X)
    expected_mu = np.broadcast_to(
        np.array([-1.0, 0.0, 1.0])[None, :, None],
        (2, 3, 4),
    )
    assert np.allclose(res.alpha_, 1.0 / 3.0)
    assert np.array_equal(res.mu_, expected_mu)
    assert np.all(res.sbeta_ == 1.0)
    assert np.all(res.rho_ == cfg.rho0)
    assert np.all(res.c_ == 0.0)


def test_mm_chunk_stats_identical_models_halves_single():
    """Two identical models with gm=[0.5, 0.5] halve each single-model stat and keep ll_sum."""
    rng = _rng(30)
    n, J, T = 5, 3, 400
    W, alpha, mu, beta, rho = _make_params(rng, n, J)
    data = jnp.asarray(rng.standard_normal((n, T)), dtype=jnp.float64)
    log_det_sphere = 0.37

    single = compute_chunk_stats(data, W, alpha, mu, beta, rho, log_det_sphere)
    c0 = jnp.zeros((2, n), dtype=jnp.float64)
    multi = mm.compute_chunk_stats_mm(
        data,
        jnp.stack([W, W]),
        c0,
        jnp.stack([alpha, alpha]),
        jnp.stack([mu, mu]),
        jnp.stack([beta, beta]),
        jnp.stack([rho, rho]),
        jnp.asarray([0.5, 0.5], dtype=jnp.float64),
        log_det_sphere,
    )

    halved_fields = (
        "gy_partial",
        "resp_sum",
        "mu_numer",
        "mu_denom_le2",
        "beta_denom_le2",
        "rho_numer",
        "kappa_numer",
        "lambda_numer",
        "sigma2_partial",
        "data_sum",
    )
    for m in range(2):
        for field in halved_fields:
            np.testing.assert_allclose(
                np.asarray(getattr(multi, field)[m]),
                0.5 * np.asarray(getattr(single, field)),
                rtol=1e-12,
                err_msg=f"model {m} mismatch in {field}",
            )
    np.testing.assert_allclose(
        np.asarray(multi.ll_sum),
        np.asarray(single.ll_sum),
        rtol=1e-12,
        err_msg="mismatch in ll_sum",
    )


@pytest.mark.parametrize("block_size", [250, 333])
@pytest.mark.parametrize("use_weights", [False, True])
def test_accumulate_stats_mm_blocked_is_exact(block_size, use_weights):
    """In-graph blocked multi-model accumulation matches explicit block summation."""
    rng = _rng(31)
    n, J, T, M = 4, 3, 750, 2
    W, _A, c, alpha, muu, beta, rho, gm = _make_mm_state(rng, n, J, M, gm=[0.6, 0.4])
    data = jnp.asarray(rng.standard_normal((n, T)), dtype=jnp.float64)
    weights = (
        jnp.asarray((rng.random(T) > 0.1).astype(np.float64), dtype=jnp.float64)
        if use_weights
        else None
    )

    reference = None
    for start in range(0, T, block_size):
        stop = min(start + block_size, T)
        w_chunk = None if weights is None else weights[start:stop]
        chunk = mm.compute_chunk_stats_mm(
            data[:, start:stop], W, c, alpha, muu, beta, rho, gm, 0.1, w_chunk
        )
        reference = chunk if reference is None else mm.add_stats_mm(reference, chunk)

    blocked = mm.accumulate_stats_mm(
        data, W, c, alpha, muu, beta, rho, gm, 0.1, weights, block_size
    )
    for field in mm.MMChunkStats._fields:
        np.testing.assert_allclose(
            np.asarray(getattr(blocked, field)),
            np.asarray(getattr(reference, field)),
            rtol=1e-14,
            atol=1e-14,
            err_msg=f"blocked accumulate_stats_mm differs from block-wise reference in {field}",
        )
    assert float(np.asarray(blocked.n_chunk)) == pytest.approx(float(np.asarray(reference.n_chunk)))


def test_multimodel_in_graph_blocking_matches_classic_chunked():
    """Chunked multi-model fit matches the eager classic chunked path."""
    from jamica import Amica

    rng = _rng(32)
    X = rng.laplace(size=(4, 600))
    common = {
        "num_models": 2,
        "num_mix_comps": 3,
        "max_iter": 10,
        "chunk_size": 128,
        "do_newton": True,
        "newt_start": 5,
    }
    res_fused = Amica(AmicaConfig(**common, estep="fused"), random_state=0).fit(X)
    res_classic = Amica(AmicaConfig(**common, estep="classic"), random_state=0).fit(X)

    np.testing.assert_allclose(res_fused.log_likelihood, res_classic.log_likelihood, rtol=1e-12)
    np.testing.assert_allclose(
        res_fused.unmixing_matrix_white_,
        res_classic.unmixing_matrix_white_,
        rtol=1e-10,
        atol=1e-12,
    )
    np.testing.assert_allclose(res_fused.gm_, res_classic.gm_, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize(
    ("num_models", "rho0", "num_mix_comps"),
    [
        (1, 1.0, 1),
        (1, 1.0, 3),
        (1, 2.0, 3),
        (1, 1.5, 3),
        (2, 1.0, 3),
        (2, 2.0, 3),
    ],
)
def test_fixed_rho_fit_matches_classic_estep(num_models, rho0, num_mix_comps):
    """Fixed-rho fits with laplace/gaussian specialization match the general classic path."""
    from jamica import Amica

    rng = _rng(33)
    X = rng.laplace(size=(4, 500))
    common = {
        "num_models": num_models,
        "num_mix_comps": num_mix_comps,
        "rho0": rho0,
        "update_rho": False,
        "max_iter": 8,
        "do_newton": True,
        "newt_start": 4,
        "chunk_size": 128 if num_models > 1 else None,
    }
    res_fused = Amica(AmicaConfig(**common, estep="fused"), random_state=0).fit(X)
    res_classic = Amica(AmicaConfig(**common, estep="classic"), random_state=0).fit(X)

    assert np.all(res_fused.rho_ == rho0)
    np.testing.assert_allclose(
        res_fused.log_likelihood, res_classic.log_likelihood, rtol=1e-10, atol=1e-12
    )
    np.testing.assert_allclose(
        res_fused.unmixing_matrix_white_,
        res_classic.unmixing_matrix_white_,
        rtol=1e-8,
        atol=1e-10,
    )


def test_single_model_chunked_rejection_matches_full_batch():
    """Chunked single-model sample rejection matches full-batch rejection."""
    from jamica import Amica

    rng = _rng(35)
    X = rng.laplace(size=(4, 600))
    X[:, [50, 250, 450]] *= 50.0

    rej_common = {
        "num_models": 1,
        "num_mix_comps": 3,
        "max_iter": 10,
        "do_newton": False,
        "do_reject": True,
        "rejstart": 2,
        "rejint": 3,
        "numrej": 2,
        "rejsig": 3.0,
    }
    res_full = Amica(AmicaConfig(**rej_common, chunk_size=None), random_state=0).fit(X)
    res_chunk = Amica(AmicaConfig(**rej_common, chunk_size=128), random_state=0).fit(X)
    assert res_full.sample_mask_ is not None and res_chunk.sample_mask_ is not None
    assert res_full.n_rejected_ > 0
    assert np.array_equal(res_full.sample_mask_, res_chunk.sample_mask_)
    np.testing.assert_allclose(res_full.log_likelihood, res_chunk.log_likelihood, rtol=1e-12)


def test_no_newton_fused_matches_classic():
    """do_newton=False (which skips Newton stats) matches estep='classic'."""
    from jamica import Amica

    rng = _rng(36)
    X = rng.laplace(size=(4, 600))
    nn_common = {"num_models": 1, "num_mix_comps": 3, "max_iter": 8, "do_newton": False}
    res_fused = Amica(AmicaConfig(**nn_common, estep="fused", chunk_size=None), random_state=0).fit(
        X
    )
    res_classic = Amica(
        AmicaConfig(**nn_common, estep="classic", chunk_size=None), random_state=0
    ).fit(X)
    np.testing.assert_allclose(res_fused.log_likelihood, res_classic.log_likelihood, rtol=1e-12)
    np.testing.assert_allclose(
        res_fused.unmixing_matrix_white_,
        res_classic.unmixing_matrix_white_,
        rtol=1e-10,
        atol=1e-12,
    )


@pytest.mark.parametrize("block_size", [None, 100])
@pytest.mark.parametrize("use_weight", [False, True])
@pytest.mark.parametrize("data_is_f32", [True, False])
def test_accumulate_stats_mm_mixed_matches_float64(block_size, use_weight, data_is_f32):
    """Multi-model mixed precision evaluates chunks in float32 and accumulates in float64."""
    rng = _rng(37)
    M, n, J, T = 2, 4, 3, 350
    W_all, _A_all, c_all, alpha_all, mu_all, beta_all, rho_all, gm = _make_mm_state(
        rng, n, J, M, gm=[0.6, 0.4]
    )
    data_np = rng.standard_normal((n, T))
    sw_np = (rng.random(T) > 0.15).astype(np.float64) if use_weight else None
    log_det_sphere = 500.0

    ref64 = mm.accumulate_stats_mm(
        jnp.asarray(data_np, dtype=jnp.float64),
        W_all,
        c_all,
        alpha_all,
        mu_all,
        beta_all,
        rho_all,
        gm,
        log_det_sphere,
        None if sw_np is None else jnp.asarray(sw_np, dtype=jnp.float64),
        block_size,
    )
    data_in_dtype = jnp.float32 if data_is_f32 else jnp.float64
    sw_in = None if sw_np is None else jnp.asarray(sw_np, dtype=data_in_dtype)
    got = mm.accumulate_stats_mm(
        jnp.asarray(data_np, dtype=data_in_dtype),
        W_all,
        c_all,
        alpha_all,
        mu_all,
        beta_all,
        rho_all,
        gm,
        log_det_sphere,
        sw_in,
        block_size,
        estep_dtype=jnp.float32,
    )

    for field in mm.MMChunkStats._fields:
        arr = np.asarray(getattr(got, field))
        assert arr.dtype == np.float64, (
            f"mixed MMChunkStats.{field} must be float64, got {arr.dtype}"
        )
        assert np.all(np.isfinite(arr)), f"mixed MMChunkStats.{field} contains non-finite values"
        np.testing.assert_allclose(
            arr,
            np.asarray(getattr(ref64, field)),
            rtol=1e-4,
            atol=1e-4,
            err_msg=f"mixed accumulate_stats_mm diverged from float64 in {field}",
        )
    assert float(np.asarray(got.n_chunk)) == float(np.asarray(ref64.n_chunk))


def test_accumulate_stats_mm_mixed_ll_sum_accumulates_in_float64():
    """Mixed-mode accumulate_stats_mm sums per-sample log-likelihoods in float64.

    Regression guard for float32 within-chunk LL-summation quantization in the
    multi-model accumulator: before ``acc_dtype=float64`` was applied to
    ``LL_t`` summation, full-batch mixed ``ll_sum`` quantized to float32
    precision (~6.6e-3 error vs the float64 sum of the same per-sample float32
    ``LL_t`` and ~1.7e-2 discrepancy vs ``block_size=1024`` on this
    2 x 4 x 3,584 fixture).
    """
    from jamica._ggd import ggd_source_loglik
    from jamica.backend import HAS_JAX

    rng = np.random.default_rng(7)
    # 3,584 = 14 * 256 (exact multiple of the 256-sample GPU Pallas tile) and
    # 3 * 1024 + 512 (non-trivial remainder tail for block_size=1024).
    n_comp, n_mix, n_samples, n_models = 4, 3, 3584, 2
    X = 2.0 * (rng.standard_normal((n_comp, n_comp)) @ rng.laplace(size=(n_comp, n_samples)))
    data_f32 = jnp.asarray(X, dtype=jnp.float32)

    W0 = np.eye(n_comp) + 0.05 * rng.standard_normal((n_comp, n_comp))
    W1 = np.eye(n_comp) + 0.05 * rng.standard_normal((n_comp, n_comp))
    W_all = jnp.asarray(np.stack([W0, W1]), dtype=jnp.float64)
    c_all = jnp.zeros((n_models, n_comp), dtype=jnp.float64)
    alpha_all = jnp.full((n_models, n_mix, n_comp), 1.0 / n_mix, dtype=jnp.float64)
    mu_all = jnp.zeros((n_models, n_mix, n_comp), dtype=jnp.float64)
    beta_all = jnp.ones((n_models, n_mix, n_comp), dtype=jnp.float64)
    rho_all = jnp.full((n_models, n_mix, n_comp), 1.5, dtype=jnp.float64)
    gm = jnp.asarray([0.6, 0.4], dtype=jnp.float64)

    ll_full = float(
        mm.accumulate_stats_mm(
            data_f32,
            W_all,
            c_all,
            alpha_all,
            mu_all,
            beta_all,
            rho_all,
            gm,
            0.0,
            None,
            None,
            estep_dtype=jnp.float32,
        ).ll_sum
    )
    ll_blocked = float(
        mm.accumulate_stats_mm(
            data_f32,
            W_all,
            c_all,
            alpha_all,
            mu_all,
            beta_all,
            rho_all,
            gm,
            0.0,
            None,
            1024,
            estep_dtype=jnp.float32,
        ).ll_sum
    )

    dot_kwargs = {"precision": jax.lax.Precision.HIGHEST} if HAS_JAX else {}
    W_e = W_all.astype(jnp.float32)
    c_e = c_all.astype(jnp.float32)
    a_e = alpha_all.astype(jnp.float32)
    m_e = mu_all.astype(jnp.float32)
    b_e = beta_all.astype(jnp.float32)
    r_e = rho_all.astype(jnp.float32)
    gm_e = gm.astype(jnp.float32)

    y_all = jax.vmap(lambda W_, c_: jnp.dot(W_, data_f32 - c_[:, None], **dot_kwargs))(W_e, c_e)
    ldW_all = jax.vmap(mm.compute_log_det_W)(W_all).astype(jnp.float32)

    use_pallas = False
    try:
        from jamica._pallas_ggd import can_use_pallas_estep_mm, pallas_mm_source_loglik

        use_pallas = can_use_pallas_estep_mm(y_all, n_mix, estep="auto")
    except ImportError:
        pallas_mm_source_loglik = None

    if use_pallas and pallas_mm_source_loglik is not None:
        src_ll_all = pallas_mm_source_loglik(y_all, a_e, m_e, b_e, r_e)
    else:
        src_ll_all = jax.vmap(ggd_source_loglik)(y_all, a_e, m_e, b_e, r_e)

    _, LL_t, _ = mm._model_softmax(src_ll_all + ldW_all[:, None], gm_e)
    ref_ll_sum = float(np.sum(np.asarray(LL_t, dtype=np.float64)))

    # Tolerance rationale: smallest pre-fix error observed is 1.16e-3 (80316a6,
    # NumPy multi-model), while a 1-ULP float32 shift in per-sample LL between
    # the separately computed reference and accumulate_stats gave 8.1e-6 on
    # tamia CPU; 1e-4 leaves >10x margin from both.
    assert abs(ll_full - ref_ll_sum) < 1e-4, (
        f"mixed multimodel full-batch ll_sum={ll_full!r} differs from float64 sum of "
        f"per-sample float32 LL_t {ref_ll_sum!r} by {abs(ll_full - ref_ll_sum):.3e}"
    )
    assert abs(ll_full - ll_blocked) < 1e-4, (
        f"mixed multimodel full-batch ll_sum={ll_full!r} differs from block_size=1024 "
        f"ll_sum={ll_blocked!r} by {abs(ll_full - ll_blocked):.3e}"
    )


@pytest.mark.parametrize(
    ("num_models", "chunk_size", "do_reject"),
    [
        (1, None, False),
        (1, None, True),
        (1, 200, False),
        (1, 200, True),
        (2, None, False),
        (2, 200, False),
        (2, 200, True),
    ],
)
def test_fit_mixed_precision_parity_with_float64(num_models, chunk_size, do_reject):
    """dtype='mixed' returns float64 state and matches float64 fits across M=1/M>1."""
    from jamica import Amica

    rng = _rng(38)
    X = rng.laplace(size=(4, 700))
    if do_reject:
        X[:, :15] += rng.standard_normal((4, 15)) * 50.0

    common = {
        "num_models": num_models,
        "num_mix_comps": 3,
        "max_iter": 15,
        "do_newton": True,
        "newt_start": 5,
        "use_min_dll": False,
        "use_grad_norm": False,
        "chunk_size": chunk_size,
        "do_reject": do_reject,
        "rejstart": 2,
        "rejint": 3,
        "numrej": 2,
        "rejsig": 3.0,
    }
    res64 = Amica(AmicaConfig(**common, dtype="float64"), random_state=0).fit(X)
    res_mix = Amica(AmicaConfig(**common, dtype="mixed"), random_state=0).fit(X)

    for attr in (
        "unmixing_matrix_white_",
        "mixing_matrix_white_",
        "alpha_",
        "mu_",
        "rho_",
        "sbeta_",
        "c_",
        "gm_",
    ):
        arr = np.asarray(getattr(res_mix, attr))
        assert arr.dtype == np.float64, f"mixed result.{attr} should be float64, got {arr.dtype}"
        assert np.all(np.isfinite(arr))

    if num_models > 1:
        assert res_mix.model_posteriors_ is not None
        assert res_mix.model_posteriors_.dtype == np.float64

    ll64 = float(res64.log_likelihood[-1])
    ll_mix = float(res_mix.log_likelihood[-1])
    assert abs(ll_mix - ll64) < 1e-4, f"final LL diverged: f64={ll64:.6f} mixed={ll_mix:.6f}"

    W64 = np.asarray(res64.unmixing_matrix_white_)
    W_mix = np.asarray(res_mix.unmixing_matrix_white_)
    rel_err = float(np.max(np.abs(W_mix - W64)) / np.max(np.abs(W64)))
    assert rel_err < 1e-3, f"W diverged from float64: rel_err={rel_err:.2e}"

    if do_reject:
        assert res64.sample_mask_ is not None and res_mix.sample_mask_ is not None
        assert res64.n_rejected_ > 0 and res_mix.n_rejected_ > 0
        rej64 = ~res64.sample_mask_
        rej_mix = ~res_mix.sample_mask_
        union = int(np.sum(rej64 | rej_mix))
        assert union > 0
        jaccard = float(np.sum(rej64 & rej_mix) / union)
        assert jaccard >= 0.95, f"rejection mask Jaccard too low: {jaccard:.3f}"


def _amari_distance(W1: np.ndarray, W2: np.ndarray) -> float:
    """Normalized scale- and permutation-invariant Amari distance in [0, 1]."""
    P = np.abs(W1 @ np.linalg.inv(W2))
    n = P.shape[0]
    row = float(np.sum(P.sum(axis=1) / P.max(axis=1) - 1.0))
    col = float(np.sum(P.sum(axis=0) / P.max(axis=0) - 1.0))
    return (row + col) / (2.0 * n * (n - 1))


@pytest.mark.parametrize("chunk_size", [None, 1024])
def test_fit_mixed_default_stopping_matches_float64(chunk_size):
    """Mixed mode converges near float64 under default stopping (end-to-end parity only).

    Under default stopping, ``dtype="mixed"`` typically stops via ``minlrate``
    rather than ``min_dll`` because ``float32`` E-step LL noise (~6e-9) exceeds
    ``min_dll`` (1e-9), so iteration counts can differ by hundreds of steps
    across CPUs and GPUs while the recovered unmixing matrices and final LLs
    remain close. Measured maxima across 5 seeds x 2 chunk sizes on arm64 CPU,
    x86-64-v4 CPU (``tamia``), and H100 GPU (``tamia``) are ``1.28e-3`` Amari
    (on ``tamia`` CPU) and ``1.50e-4`` ``|dLL|`` (on ``tamia`` GPU); bounds of
    ``3e-3`` (~2.3x margin) and ``5e-4`` (~3.3x margin) verify end-to-end
    solution parity across platforms.

    This test does NOT guard the ``float32`` LL-summation quantization
    regression; see
    ``tests/test_accumulators.py::test_accumulate_stats_mixed_ll_sum_accumulates_in_float64``
    and
    ``tests/test_multimodel.py::test_accumulate_stats_mm_mixed_ll_sum_accumulates_in_float64``
    for the direct regression guards.
    """
    from jamica import Amica

    rng = np.random.default_rng(3)
    X = rng.standard_normal((6, 6)) @ rng.laplace(size=(6, 5000))

    cfg64 = AmicaConfig(dtype="float64", chunk_size=chunk_size)
    cfg_mix = AmicaConfig(dtype="mixed", chunk_size=chunk_size)
    res64 = Amica(cfg64, random_state=0).fit(X)
    res_mix = Amica(cfg_mix, random_state=0).fit(X)

    assert res64.converged and res_mix.converged
    assert res_mix.n_iter < cfg_mix.max_iter, (
        f"mixed fit reached max_iter ({res_mix.n_iter} == {cfg_mix.max_iter})"
    )

    # Max observed across platforms: 1.28e-3 Amari (tamia CPU), 1.50e-4 |dLL| (tamia GPU).
    amari = _amari_distance(
        np.asarray(res_mix.unmixing_matrix_white_, dtype=np.float64),
        np.asarray(res64.unmixing_matrix_white_, dtype=np.float64),
    )
    assert amari < 3e-3, f"unmixing matrices diverged: Amari(mixed, f64)={amari:.3e}"

    ll64 = float(res64.log_likelihood[-1])
    ll_mix = float(res_mix.log_likelihood[-1])
    assert abs(ll_mix - ll64) < 5e-4, (
        f"final LL diverged: f64={ll64:.8f}, mixed={ll_mix:.8f}, |dLL|={abs(ll_mix - ll64):.3e}"
    )
