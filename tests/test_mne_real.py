"""Real MNE-Python integration tests.

Requires MNE-Python installed; all tests skip automatically if absent.
Companion to test_mne_integration.py (mocked unit tests for internal helpers).
"""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture(scope="module")
def mne():
    """Skip entire module if MNE-Python is not installed."""
    try:
        import mne as _mne

        return _mne
    except ImportError:
        pytest.skip("MNE-Python not installed")


def _make_raw(mne, n_ch=4, n_samp=1000, seed=42):
    rng = np.random.RandomState(seed)
    info = mne.create_info(
        ch_names=[f"EEG{i:03d}" for i in range(n_ch)],
        sfreq=256,
        ch_types="eeg",
    )
    return mne.io.RawArray(rng.randn(n_ch, n_samp) * 1e-6, info)


def test_fit_ica_on_raw(mne):
    """fit_ica produces a working MNE ICA object; get_sources() works."""
    from jamica import fit_ica

    raw = _make_raw(mne, n_ch=8, n_samp=2000)
    ica = fit_ica(
        raw,
        n_components=4,
        max_iter=20,
        num_mix=2,
        random_state=42,
        fit_params={"do_newton": False},
    )

    assert ica.n_components_ == 4
    assert ica.method == "amica"
    assert ica.unmixing_matrix_ is not None
    assert ica.get_sources(raw).get_data().shape[0] == 4


def test_direct_vs_shim_sources_correlated(mne):
    """Two identical fit_ica calls produce highly correlated sources."""
    from jamica import fit_ica

    raw = _make_raw(mne, n_ch=6, n_samp=3000)
    params = {
        "n_components": 3,
        "max_iter": 30,
        "num_mix": 2,
        "random_state": 42,
        "fit_params": {"do_newton": False},
    }
    ica_a = fit_ica(raw.copy(), **params)
    ica_b = fit_ica(raw.copy(), **params)

    src_a = ica_a.get_sources(raw).get_data()
    src_b = ica_b.get_sources(raw).get_data()

    corr = np.abs(np.corrcoef(src_a, src_b)[:3, 3:])
    max_corrs = np.max(corr, axis=1)
    assert np.all(max_corrs > 0.9), f"Source correlation too low: {max_corrs}"


def test_multi_model_now_supported(mne):
    """fit_ica() with num_models > 1 is now supported (returns a multi-model fit);
    the detailed exposure is checked in test_fit_ica_multimodel_mne_exposure."""
    from jamica import fit_ica

    raw = _make_raw(mne, n_ch=6, n_samp=3000)
    ica = fit_ica(
        raw, n_components=4, max_iter=20, fit_params={"num_models": 2, "do_newton": False}
    )
    assert np.asarray(ica.amica_result_.unmixing_matrix_white_).shape[0] == 2


def test_amica_result_attached(mne):
    """fit_ica() attaches amica_result_ to the ICA object."""
    from jamica import fit_ica

    raw = _make_raw(mne)
    ica = fit_ica(raw, n_components=2, max_iter=10, fit_params={"do_newton": False})
    assert hasattr(ica, "amica_result_")
    assert ica.amica_result_ is not None


def test_fit_ica_sample_rejection(mne):
    """fit_ica(fit_params={do_reject:True}) runs AMICA likelihood-based sample
    rejection and exposes the mask on ica.amica_result_; planted spikes are flagged
    (the mask indexes the fit-input samples)."""
    from jamica import fit_ica

    raw = _make_raw(mne, n_ch=6, n_samp=3000)
    data = raw.get_data()
    rng = np.random.RandomState(11)
    spike_idx = rng.choice(raw.n_times, size=raw.n_times // 20, replace=False)
    data[:, spike_idx] *= 40.0
    raw_c = mne.io.RawArray(data, raw.info)

    ica = fit_ica(
        raw_c,
        n_components=4,
        max_iter=40,
        fit_params={
            "do_reject": True,
            "rejstart": 8,
            "rejint": 5,
            "numrej": 3,
            "rejsig": 3.0,
            "do_newton": False,
        },
    )
    mask = ica.amica_result_.sample_mask_
    assert mask is not None and mask.shape == (raw.n_times,) and mask.dtype == bool
    assert ica.amica_result_.n_rejected_ == int((~mask).sum()) > 0
    assert (~mask)[spike_idx].mean() > 0.5  # most planted spikes flagged


def test_fit_ica_multimodel_rejection(mne):
    """fit_ica(num_models>1, do_reject) runs M>1 likelihood rejection through MNE:
    one global mask is exposed on amica_result_ and the primary ICA still works."""
    from jamica import fit_ica

    raw = _make_raw(mne, n_ch=6, n_samp=3000)
    data = raw.get_data()
    rng = np.random.RandomState(13)
    spike_idx = rng.choice(raw.n_times, size=raw.n_times // 25, replace=False)
    data[:, spike_idx] *= 40.0
    raw_c = mne.io.RawArray(data, raw.info)

    ica = fit_ica(
        raw_c,
        n_components=4,
        max_iter=40,
        fit_params={
            "num_models": 2,
            "do_reject": True,
            "rejstart": 8,
            "rejint": 5,
            "numrej": 2,
            "rejsig": 3.0,
            "do_newton": False,
        },
    )
    mask = ica.amica_result_.sample_mask_
    assert mask is not None and mask.shape == (raw.n_times,)
    assert ica.amica_result_.n_rejected_ > 0
    assert (~mask)[spike_idx].mean() > 0.5  # spikes flagged via the mixture-LL threshold
    assert np.asarray(ica.amica_result_.unmixing_matrix_white_).shape == (2, 4, 4)
    assert ica.get_sources(raw_c).get_data().shape[0] == 4  # primary model ICA works


def test_apply_preserves_shape(mne):
    """ica.apply() preserves data shape; full-rank round-trip is machine-precise."""
    from jamica import fit_ica

    rng = np.random.RandomState(42)
    n_ch, n_samp = 4, 1000
    info = mne.create_info(
        ch_names=[f"EEG{i:03d}" for i in range(n_ch)],
        sfreq=256,
        ch_types="eeg",
    )
    data = rng.randn(n_ch, n_samp) * 1e-6
    raw = mne.io.RawArray(data, info)

    ica = fit_ica(raw, n_components=n_ch, max_iter=10, fit_params={"do_newton": False})
    assert ica.apply(raw.copy()).get_data().shape == data.shape

    recon = ica.apply(raw.copy(), exclude=[]).get_data()
    fro_norm_rel = np.linalg.norm(data - recon, "fro") / np.linalg.norm(data, "fro")
    assert fro_norm_rel < 1e-12, f"MNE apply() round-trip Frobenius residual: {fro_norm_rel:.2e}"


def test_apply_after_channel_reorder(mne):
    """apply() matches components to channels by name, so a reordered Raw still
    reconstructs to machine precision (channel-reordering conformance)."""
    from jamica import fit_ica

    raw = _make_raw(mne, n_ch=5, n_samp=1500)
    ica = fit_ica(raw, n_components=5, max_iter=10, fit_params={"do_newton": False})

    reordered = raw.copy().reorder_channels(list(reversed(raw.ch_names)))
    out = ica.apply(reordered, exclude=[]).copy().reorder_channels(raw.ch_names)
    fro_norm_rel = np.linalg.norm(raw.get_data() - out.get_data(), "fro") / np.linalg.norm(
        raw.get_data(), "fro"
    )
    assert fro_norm_rel < 1e-9, f"reordered apply round-trip residual: {fro_norm_rel:.2e}"


def test_fit_rank_deficient_input(mne):
    """A rank-deficient Raw (one duplicated channel) fits at the reduced rank
    without producing non-finite sources (rank-deficiency conformance)."""
    from jamica import fit_ica

    rng = np.random.RandomState(0)
    base = rng.randn(4, 2000) * 1e-6
    data = np.vstack([base, base[0:1]])  # 5 channels, true rank 4
    info = mne.create_info([f"EEG{i:03d}" for i in range(5)], sfreq=256, ch_types="eeg")
    raw = mne.io.RawArray(data, info)

    ica = fit_ica(raw, n_components=4, max_iter=15, fit_params={"do_newton": False})
    assert ica.n_components_ == 4
    src = ica.get_sources(raw).get_data()
    assert src.shape[0] == 4
    assert np.all(np.isfinite(src))


@pytest.mark.filterwarnings("ignore")
def test_iclabel_interop(mne):
    """The fitted ICA object is accepted by mne-icalabel and returns one label
    per component (ICLabel interoperability conformance; skips if not installed).

    mne-icalabel emits a RuntimeWarning that ICLabel was tuned for extended
    infomax rather than AMICA -- a documented caveat, not an interop failure --
    so warnings are ignored here; the test asserts only that it runs and returns
    one label per component."""
    try:
        from mne_icalabel import label_components
    except ImportError:
        pytest.skip("mne-icalabel not installed")
    from jamica import fit_ica

    names = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4"]
    rng = np.random.RandomState(7)
    info = mne.create_info(names, sfreq=256, ch_types="eeg")
    raw = mne.io.RawArray(rng.randn(len(names), 4000) * 1e-6, info)
    raw.set_montage("standard_1020", on_missing="ignore")
    raw.filter(1.0, 100.0, fir_design="firwin", verbose=False)
    raw.set_eeg_reference("average", verbose=False)

    ica = fit_ica(raw, n_components=7, max_iter=20, fit_params={"do_newton": False})
    result = label_components(raw, ica, method="iclabel")
    assert len(result["labels"]) == ica.n_components_


def test_fit_ica_on_epochs(mne):
    """fit_ica accepts an Epochs object and decomposes it (Epochs conformance)."""
    from jamica import fit_ica

    raw = _make_raw(mne, n_ch=6, n_samp=6000)
    events = mne.make_fixed_length_events(raw, duration=1.0)
    epochs = mne.Epochs(raw, events, tmin=0.0, tmax=0.99, baseline=None, preload=True)

    ica = fit_ica(epochs, n_components=4, max_iter=15, fit_params={"do_newton": False})
    assert ica.n_components_ == 4
    src = ica.get_sources(epochs).get_data()
    assert src.shape[1] == 4 and np.all(np.isfinite(src))


def test_fit_ica_multimodel_mne_exposure(mne):
    """fit_ica(num_models>1) returns the primary (highest-weight) model's ICA with
    the full multi-model AmicaResult attached, and get_model_ica materialises any
    model so standard MNE ops keep working (multi-model MNE conformance)."""
    from jamica import fit_ica, get_model_ica

    raw = _make_raw(mne, n_ch=8, n_samp=4000)
    ica = fit_ica(
        raw, n_components=6, max_iter=40, fit_params={"num_models": 2, "do_newton": False}
    )

    # Full multi-model result is attached.
    W = np.asarray(ica.amica_result_.unmixing_matrix_white_)
    assert W.shape == (2, 6, 6)
    assert np.asarray(ica.amica_result_.model_posteriors_).shape == (2, raw.n_times)

    # Primary ICA = highest-gm model; standard MNE ops work.
    assert ica.unmixing_matrix_.shape == (6, 6)
    assert ica._amica_model_index == int(np.argmax(np.asarray(ica.amica_result_.gm_)))
    assert ica.get_sources(raw).get_data().shape[0] == 6
    assert ica.apply(raw.copy(), exclude=[]).get_data().shape == (8, raw.n_times)

    # Any model is retrievable and distinct.
    other = get_model_ica(ica, 1 - ica._amica_model_index)
    assert other._amica_model_index != ica._amica_model_index
    assert not np.allclose(other.unmixing_matrix_, ica.unmixing_matrix_)
    assert np.all(np.isfinite(other.get_sources(raw).get_data()))


def _make_avg_ref_raw(mne, n_ch=12, n_samp=4000, seed=7):
    """Average-referenced EEG: rank is exactly n_ch - 1."""
    rng = np.random.RandomState(seed)
    sources = rng.laplace(size=(n_ch, n_samp))
    data = (rng.randn(n_ch, n_ch) @ sources) * 1e-6
    info = mne.create_info([f"EEG{i:03d}" for i in range(n_ch)], sfreq=250, ch_types="eeg")
    raw = mne.io.RawArray(data, info)
    raw.set_eeg_reference("average", projection=False, verbose="ERROR")
    return raw


def test_fit_ica_default_rank_deficient_reconstructs(mne):
    """fit_ica() with the *default* n_components on average-referenced EEG must
    return an ICA whose apply() reconstructs the data.

    Regression test. Previously the default kept all n_ch components on rank
    n_ch-1 data; the trailing PCA direction (std ~1e-16) inflated one column of
    W by ~1e16, np.linalg.pinv then discarded every legitimate singular value,
    and apply() returned near-zero data with no warning.
    """
    from jamica import fit_ica

    raw = _make_avg_ref_raw(mne)
    n_ch = len(raw.ch_names)

    with pytest.warns(RuntimeWarning, match="Estimated data rank"):
        ica = fit_ica(raw, max_iter=15, random_state=0, fit_params={"do_newton": False})

    # the degenerate direction is dropped, not fitted
    assert ica.n_components_ == n_ch - 1

    # pinv must retain every singular value of the unmixing matrix
    sv = np.linalg.svd(ica.unmixing_matrix_, compute_uv=False)
    cutoff = np.finfo(ica.unmixing_matrix_.dtype).eps * max(ica.unmixing_matrix_.shape) * sv.max()
    assert np.all(sv > cutoff), f"pinv would discard {(sv <= cutoff).sum()} of {sv.size} components"

    # apply() with nothing excluded is the identity, to numerical precision
    out = ica.apply(raw.copy(), exclude=[], verbose="ERROR")
    x_in, x_out = raw.get_data(), out.get_data()
    rel = np.linalg.norm(x_out - x_in) / np.linalg.norm(x_in)
    assert rel < 1e-9, f"reconstruction residual {rel:.3e} (data destroyed?)"


def test_fit_ica_apply_with_nonempty_exclude(mne):
    """apply() with a non-empty exclude removes one component's contribution and
    leaves the rest of the recording intact.

    Regression test: every other apply() call in this suite passes exclude=[],
    so the component-removal path — the operation practitioners actually use —
    was never exercised.
    """
    from jamica import fit_ica

    raw = _make_avg_ref_raw(mne)
    with pytest.warns(RuntimeWarning, match="Estimated data rank"):
        ica = fit_ica(raw, max_iter=15, random_state=0, fit_params={"do_newton": False})

    out = ica.apply(raw.copy(), exclude=[0], verbose="ERROR")
    x_in, x_out = raw.get_data(), out.get_data()

    assert np.all(np.isfinite(x_out))
    # something was removed ...
    assert not np.allclose(x_out, x_in)
    # ... but the recording survived: amplitude stays the same order of magnitude
    ratio = x_out.std() / x_in.std()
    assert 0.3 < ratio < 1.05, f"amplitude ratio {ratio:.3f} after removing 1 component"


def test_fit_ica_explicit_n_components_above_rank_raises(mne):
    """An explicit n_components larger than the data rank is an error, not something
    to silently reinterpret. Regression test for the review finding that the first
    version of the rank guard overrode explicit user requests."""
    from jamica import fit_ica

    raw = _make_avg_ref_raw(mne)
    n_ch = len(raw.ch_names)
    with pytest.raises(ValueError, match="exceeds the estimated rank"):
        fit_ica(raw, n_components=n_ch, max_iter=5, fit_params={"do_newton": False})

    # at or below the rank it proceeds without complaint
    ica = fit_ica(raw, n_components=n_ch - 1, max_iter=5, fit_params={"do_newton": False})
    assert ica.n_components_ == n_ch - 1


def test_rank_guard_keeps_genuine_low_variance_component(mne):
    """A real but very weak independent mode must survive the rank guard.

    Two orthogonal spatial modes whose standard deviations differ by 1e-9 — far below
    a sqrt(eps) threshold but far above the SVD rank tolerance. Both are genuine, so
    both must be fitted; only the average-reference null space may be dropped.
    """
    from jamica import fit_ica

    rng = np.random.RandomState(3)
    n_samp = 4000
    u1 = np.array([1.0, -1.0, 0.0]) / np.sqrt(2.0)
    u2 = np.array([1.0, 1.0, -2.0]) / np.sqrt(6.0)
    z1 = rng.laplace(size=n_samp)
    z1 -= z1.mean()
    z2 = rng.laplace(size=n_samp) * 1e-9
    z2 -= z2.mean()
    data = (np.outer(u1, z1) + np.outer(u2, z2)) * 1e-6  # rank 2 of 3, sums to zero

    info = mne.create_info(["EEG000", "EEG001", "EEG002"], sfreq=250, ch_types="eeg")
    raw = mne.io.RawArray(data, info)

    with pytest.warns(RuntimeWarning, match="Estimated data rank"):
        ica = fit_ica(raw, max_iter=5, random_state=0, fit_params={"do_newton": False})

    assert ica.n_components_ == 2, (
        f"kept {ica.n_components_} components; the 1e-9 mode is genuine and must not be dropped"
    )


@pytest.mark.parametrize("bad", [0, -1, 1])
def test_fit_ica_rejects_out_of_range_n_components(mne, bad):
    """n_components below 2 must fail with one clear message.

    Regression test: 0 reached the rank check and raised IndexError on an empty
    array, -1 was silently reinterpreted by negative-slice semantics into
    n_channels-1 components, and 1 was reported as "estimated data rank is 1"
    even on full-rank data, misattributing an explicit request to data quality.
    """
    from jamica import fit_ica

    rng = np.random.RandomState(0)
    data = (rng.randn(6, 6) @ rng.laplace(size=(6, 3000))) * 1e-6
    info = mne.create_info([f"EEG{i:03d}" for i in range(6)], sfreq=250, ch_types="eeg")
    raw = mne.io.RawArray(data, info)

    with pytest.raises(ValueError, match="at least 2 components"):
        fit_ica(raw, n_components=bad, max_iter=3, fit_params={"do_newton": False})


def test_result_to_mne_exact_sources_and_reconstruction(mne):
    """AmicaResult.to_mne matches Amica.transform, reconstructs Raw, and supports M>1."""
    from jamica import Amica, AmicaConfig

    rng = np.random.default_rng(19)
    n_ch, n_samp = 6, 1200
    A_mix = rng.standard_normal((n_ch, n_ch))
    shift = np.linspace(0.5, 2.0, n_ch)[:, None]
    data = (A_mix @ rng.laplace(size=(n_ch, n_samp)) + shift) * 500.0  # triggers data_scale < 1
    info = mne.create_info([f"EEG{i:03d}" for i in range(n_ch)], sfreq=250.0, ch_types="eeg")
    raw = mne.io.RawArray(data, info, verbose="ERROR")

    # Single-model with PCA reduction, nonzero c_, and non-unit data_scale
    m1 = Amica(
        AmicaConfig(
            pcakeep=4,
            max_iter=15,
            do_mean=False,
            update_c=True,
            do_newton=False,
            chunk_size=None,
        ),
        random_state=0,
    )
    res1 = m1.fit(data)
    assert res1.data_scale < 1.0
    assert np.linalg.norm(res1.c_) > 0.05

    ica1 = res1.to_mne(raw.info)
    src_mne = ica1.get_sources(raw).get_data()
    src_native = m1.transform(data)
    np.testing.assert_allclose(src_mne, src_native, rtol=1e-8, atol=1e-10)

    recon = ica1.apply(raw.copy(), exclude=[], verbose="ERROR").get_data()
    np.testing.assert_allclose(recon, data, rtol=1e-8, atol=1e-8)

    # Removing one component matches subtracting its sensor-space projection
    cleaned = ica1.apply(raw.copy(), exclude=[0], verbose="ERROR").get_data()
    expected_cleaned = data - np.outer(
        res1.mixing_matrix_sensor_[:, 0] / res1.data_scale, src_native[0]
    )
    np.testing.assert_allclose(cleaned, expected_cleaned, rtol=1e-7, atol=1e-7)

    # Extra channels in info are sliced cleanly; too few channels or bad model_idx raise
    extra_info = mne.create_info(
        [f"EEG{i:03d}" for i in range(n_ch + 1)], sfreq=250.0, ch_types="eeg"
    )
    assert len(res1.to_mne(extra_info).ch_names) == n_ch
    short_info = mne.create_info(["EEG000", "EEG001"], sfreq=250.0, ch_types="eeg")
    with pytest.raises(ValueError, match="fewer than"):
        res1.to_mne(short_info)
    with pytest.raises(IndexError):
        res1.to_mne(raw.info, model_idx=1)

    # Multi-model with PCA reduction and nonzero per-model centers
    m2 = Amica(
        AmicaConfig(num_models=2, pcakeep=4, max_iter=15, do_newton=False, chunk_size=None),
        random_state=1,
    )
    res2 = m2.fit(data)
    for h in range(2):
        ica_h = res2.to_mne(raw.info, model_idx=h)
        np.testing.assert_allclose(
            ica_h.get_sources(raw).get_data(),
            m2.transform(data, model_idx=h),
            rtol=1e-8,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            ica_h.apply(raw.copy(), exclude=[], verbose="ERROR").get_data(),
            data,
            rtol=1e-8,
            atol=1e-8,
        )
    with pytest.raises(IndexError):
        res2.to_mne(raw.info, model_idx=2)


def test_fit_ica_and_get_model_ica_fold_model_center(mne):
    """fit_ica and get_model_ica fold per-model c_h identically to AmicaICA."""
    from jamica import AmicaICA, fit_ica, get_model_ica

    rng = np.random.default_rng(5)
    n_ch, tseg = 6, 800
    u = np.zeros(n_ch)
    u[0] = 6.0
    x1 = rng.standard_normal((n_ch, n_ch)) @ rng.laplace(size=(n_ch, tseg)) + u[:, None]
    x2 = rng.standard_normal((n_ch, n_ch)) @ rng.laplace(size=(n_ch, tseg)) - u[:, None]
    data = np.concatenate([x1, x2], axis=1) * 1e-6
    info = mne.create_info([f"EEG{i:03d}" for i in range(n_ch)], sfreq=100.0, ch_types="eeg")
    raw = mne.io.RawArray(data, info, verbose="ERROR")

    amica = AmicaICA(n_models=2, n_components=4, max_iter=40, random_state=0).fit(raw)
    ica = fit_ica(
        raw,
        n_components=4,
        max_iter=40,
        random_state=0,
        fit_params={"num_models": 2},
    )
    assert np.max(np.abs(np.asarray(ica.amica_result_.c_))) > 1e-6

    primary_idx = int(np.argmax(np.asarray(ica.amica_result_.gm_)))
    np.testing.assert_allclose(
        ica.get_sources(raw).get_data(),
        amica.models_[primary_idx].get_sources(raw).get_data(),
        rtol=1e-8,
        atol=1e-10,
    )
    for h in range(2):
        ica_h = get_model_ica(ica, h)
        np.testing.assert_allclose(
            ica_h.get_sources(raw).get_data(),
            amica.models_[h].get_sources(raw).get_data(),
            rtol=1e-8,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            ica_h.apply(raw.copy(), exclude=[], verbose="ERROR").get_data(),
            data,
            rtol=1e-8,
            atol=1e-14,
        )


@pytest.mark.parametrize(
    "picks",
    [
        ["EEG000", "EEG001", "EEG002", "EEG003"],
        ["eeg"],
        np.array([True, True, True, True, False, False]),
    ],
    ids=["name-list", "type-list", "bool-mask"],
)
def test_fit_ica_picks_equivalent_forms(mne, picks):
    """Equivalent name-list, type-list, and boolean-mask picks select the same channels."""
    from jamica import fit_ica

    rng = np.random.default_rng(17)
    info = mne.create_info(
        ["EEG000", "EEG001", "EEG002", "EEG003", "MISC000", "MISC001"],
        sfreq=256.0,
        ch_types=["eeg", "eeg", "eeg", "eeg", "misc", "misc"],
    )
    raw = mne.io.RawArray(rng.standard_normal((6, 2000)) * 1e-6, info, verbose="ERROR")
    expected_names = ["EEG000", "EEG001", "EEG002", "EEG003"]

    ica = fit_ica(
        raw,
        n_components=3,
        picks=picks,
        max_iter=10,
        random_state=0,
        fit_params={"do_newton": False},
    )
    ref = fit_ica(
        raw,
        n_components=3,
        picks=[0, 1, 2, 3],
        max_iter=10,
        random_state=0,
        fit_params={"do_newton": False},
    )
    assert ica.ch_names == expected_names
    np.testing.assert_allclose(ica.unmixing_matrix_, ref.unmixing_matrix_, atol=1e-12)


def test_fit_ica_picks_validation(mne):
    """Invalid channel names, unknown channel types, or <2 channels raise ValueError."""
    from jamica import fit_ica

    raw = _make_raw(mne, n_ch=6, n_samp=1000, seed=17)
    with pytest.raises(ValueError, match="not found"):
        fit_ica(raw, picks=["EEG000", "NO_SUCH_CH"], max_iter=2)
    with pytest.raises(ValueError, match="Unknown channel"):
        fit_ica(raw, picks=["not_a_type"], max_iter=2)
    with pytest.raises(ValueError, match="at least 2 selected channels"):
        fit_ica(raw, picks="EEG000", max_iter=2)


def test_fit_ica_float_n_components(mne):
    """float n_components in (0, 1) matches MNE ICA's variance-selected component count."""
    from jamica import fit_ica

    rng = np.random.default_rng(31)
    scales = np.array([10.0, 5.0, 2.0, 0.5, 0.1, 0.05])[:, None]
    info = mne.create_info([f"EEG{i:03d}" for i in range(6)], sfreq=256.0, ch_types="eeg")
    raw_var = mne.io.RawArray(rng.standard_normal((6, 3000)) * scales * 1e-6, info, verbose="ERROR")

    mne_ica = mne.preprocessing.ICA(n_components=0.8, method="fastica", random_state=0)
    mne_ica.fit(raw_var, verbose="ERROR")
    ica_var = fit_ica(
        raw_var,
        n_components=0.8,
        max_iter=10,
        random_state=0,
        fit_params={"do_newton": False},
    )
    assert ica_var.n_components_ == mne_ica.n_components_

    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        fit_ica(raw_var, n_components=1.5, max_iter=2)
    with pytest.raises(TypeError, match="not bool"):
        fit_ica(raw_var, n_components=True, max_iter=2)

    raw_dom = mne.io.RawArray(
        rng.standard_normal((4, 1000)) * np.array([100.0, 1.0, 1.0, 1.0])[:, None] * 1e-6,
        mne.create_info([f"EEG{i:03d}" for i in range(4)], sfreq=256.0, ch_types="eeg"),
        verbose="ERROR",
    )
    with pytest.raises(ValueError, match="One PCA component"):
        fit_ica(raw_dom, n_components=0.5, max_iter=2)


@pytest.mark.parametrize("entry_point", ["fit_ica", "AmicaICA"])
def test_strided_decim(mne, entry_point):
    """Strided decim matches pre-strided Raw across fit_ica and AmicaICA."""
    from jamica import AmicaICA, fit_ica

    raw = _make_raw(mne, n_ch=6, n_samp=3000, seed=17)
    raw_strided = mne.io.RawArray(raw.get_data()[:, ::3], raw.info, verbose="ERROR")
    common = {
        "n_components": 4,
        "max_iter": 15,
        "random_state": 0,
        "fit_params": {"do_newton": False},
    }

    if entry_point == "fit_ica":
        obj = fit_ica(raw, decim=3, **common)
        ref = fit_ica(raw_strided, **common)
        n_samples = obj.n_samples_
        with pytest.raises(ValueError, match="positive integer"):
            fit_ica(raw, decim=0, max_iter=2)
    else:
        obj = AmicaICA(n_models=2, decim=3, **common).fit(raw)
        ref = AmicaICA(n_models=2, **common).fit(raw_strided)
        n_samples = obj.models_[0].n_samples_
        mask = obj.fit_sample_mask_
        assert mask.shape == (len(raw.times),)
        assert mask[::3].all() and not mask[1::3].any() and not mask[2::3].any()
        assert int(mask.sum()) == n_samples
        assert np.isfinite(obj.model_posteriors_).all()
        with pytest.raises(ValueError, match="positive integer"):
            AmicaICA(n_models=2, decim=0, max_iter=2).fit(raw)

    assert n_samples == raw_strided.n_times
    np.testing.assert_allclose(
        obj.amica_result_.unmixing_matrix_white_,
        ref.amica_result_.unmixing_matrix_white_,
        atol=1e-12,
    )


def test_fit_ica_reject_with_strided_decim(mne):
    """Raw amplitude rejection combined with decim strides each surviving 1-s epoch."""
    from jamica import fit_ica

    raw = _make_raw(mne, n_ch=6, n_samp=3000, seed=17)
    events = mne.make_fixed_length_events(raw, duration=1.0)
    expected_n_samples = len(events) * len(range(0, int(raw.info["sfreq"]), 2))
    ica = fit_ica(
        raw,
        n_components=4,
        reject={"eeg": 1e-2},
        decim=2,
        max_iter=15,
        random_state=0,
        fit_params={"do_newton": False},
        verbose="ERROR",
    )
    assert ica.n_samples_ == expected_n_samples

    with pytest.raises(ValueError, match="All epochs were dropped"):
        fit_ica(raw, n_components=4, reject={"eeg": 1e-12}, max_iter=2, verbose="ERROR")


def test_amica_ica_bad_annotations_with_strided_decim(mne):
    """BAD annotations + strided decim skips BAD and non-strided samples; NaNs only BAD."""
    from jamica import AmicaICA

    raw = _make_raw(mne, n_ch=6, n_samp=3000, seed=17)
    sfreq = int(raw.info["sfreq"])
    raw.set_annotations(mne.Annotations(onset=2.0, duration=1.0, description="BAD_seg"))
    amica = AmicaICA(
        n_models=2,
        n_components=4,
        decim=2,
        max_iter=15,
        random_state=0,
        fit_params={"do_newton": False},
    ).fit(raw)

    assert int(amica.fit_sample_mask_.sum()) == amica.models_[0].n_samples_
    assert not amica.fit_sample_mask_[2 * sfreq : 3 * sfreq].any()
    assert np.isnan(amica.model_posteriors_[:, 2 * sfreq : 3 * sfreq]).all()
    assert np.isfinite(amica.model_posteriors_[:, : 2 * sfreq]).all()


@pytest.mark.parametrize("entry_point", ["fit_ica", "AmicaICA"])
def test_bad_annotations_omitted(mne, entry_point):
    """BAD-annotated spans are omitted for True/'omit' and retained for False/None."""
    from jamica import AmicaICA, fit_ica

    base = _make_raw(mne, n_ch=6, n_samp=3000, seed=23)
    sfreq = int(base.info["sfreq"])
    data = base.get_data()
    data[:, 4 * sfreq : 6 * sfreq] *= 500.0
    raw = mne.io.RawArray(data, base.info, verbose="ERROR")
    raw.set_annotations(mne.Annotations(onset=4.0, duration=2.0, description="BAD_segment"))
    good = mne.io.RawArray(raw.get_data(reject_by_annotation="omit"), raw.info, verbose="ERROR")
    common = {
        "n_components": 3,
        "max_iter": 20,
        "num_mix": 2,
        "random_state": 42,
        "fit_params": {"do_newton": False},
    }

    def _run(inst, rba=True):
        if entry_point == "fit_ica":
            ica = fit_ica(inst, reject_by_annotation=rba, **common)
            return ica, ica.n_samples_
        amica = AmicaICA(n_models=2, reject_by_annotation=rba, **common).fit(inst)
        return amica, amica.models_[0].n_samples_

    res_true, n_true = _run(raw, True)
    res_omit, n_omit = _run(raw, "omit")
    res_good, _ = _run(good, True)
    res_false, n_false = _run(raw, False)
    res_none, n_none = _run(raw, None)

    assert n_true == n_omit == len(good.times) < len(raw.times)
    assert n_false == n_none == len(raw.times)
    np.testing.assert_allclose(
        res_true.amica_result_.unmixing_matrix_white_,
        res_good.amica_result_.unmixing_matrix_white_,
    )
    np.testing.assert_allclose(
        res_omit.amica_result_.unmixing_matrix_white_,
        res_true.amica_result_.unmixing_matrix_white_,
    )
    np.testing.assert_allclose(
        res_none.amica_result_.unmixing_matrix_white_,
        res_false.amica_result_.unmixing_matrix_white_,
    )

    if entry_point == "AmicaICA":
        mask = res_true.fit_sample_mask_
        assert not mask[4 * sfreq : 6 * sfreq].any()
        assert int(mask.sum()) == n_true
        assert np.isnan(res_true.model_posteriors_[:, 4 * sfreq : 6 * sfreq]).all()
        assert res_false.fit_sample_mask_.all()
        assert res_none.fit_sample_mask_.all()

    with pytest.raises(ValueError, match="reject_by_annotation"):
        _run(raw, "bad_opt")

    raw_all_bad = raw.copy()
    raw_all_bad.set_annotations(
        mne.Annotations(onset=0.0, duration=raw.n_times / raw.info["sfreq"], description="BAD_all")
    )
    with pytest.raises(ValueError, match="All samples were excluded"):
        _run(raw_all_bad, True)
