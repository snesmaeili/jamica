"""Multi-model AMICA as a parent object owning per-model MNE ICA views.

``mne.preprocessing.ICA`` holds one unmixing matrix, so it cannot represent a
mixture of ``M`` models natively. Rather than change what an ``ICA`` means,
:class:`AmicaICA` keeps the complete AMICA fit as the authoritative object and
exposes each constituent model as an ordinary ``ICA``.

The children need not teach MNE what a mixture is: each has exactly one
unmixing matrix, one PCA state, its own ``exclude`` and its own ``labels_``.
The mixture -- the model priors and the posterior time course -- stays one
level above them, on the parent.
"""

from __future__ import annotations

import numpy as np

from ._mne_common import build_mne_ica
from ._mne_common import fold_center_into_pca_mean as _fold_center_into_pca_mean
from .mne_integration import _prepare_mne_input

__all__ = ["AmicaICA", "read_amica_ica"]


class AmicaICA:
    """Multi-model AMICA fit exposing one ``mne.preprocessing.ICA`` per model.

    Parameters
    ----------
    n_models : int
        Number of AMICA models. ``1`` reduces to an ordinary single-model fit.
    n_components : int | None
        Number of PCA components. ``None`` uses the estimated numerical rank.
    max_iter : int
        Maximum AMICA iterations.
    num_mix : int
        Generalized-Gaussian mixture components per source.
    random_state : int | None
        Seed for the AMICA fit.
    picks : str | array-like | None
        Channels to use, following :func:`~jamica.fit_ica`.
    reject : dict | None
        MNE-style epoch amplitude rejection applied before fitting.
    flat : dict | None
        Flat-channel rejection applied before fitting.
    decim : int | None
        Decimation factor applied before fitting. See Notes on posteriors.
    fit_params : dict | None
        Extra keywords forwarded to :class:`~jamica.config.AmicaConfig`.
    reject_by_annotation : bool
        Whether to omit bad segments from the data before fitting. If ``True``
        (default), annotated segments whose description begins with ``'bad'`` are
        omitted. If ``False``, no rejection based on annotations is performed.

        Has no effect if ``inst`` is not a :class:`mne.io.Raw` object.
    verbose : bool | None
        Verbosity.

    Attributes
    ----------
    models_ : list of mne.preprocessing.ICA
        One child per AMICA model, in model order. Built once at fit time and
        cached, so ``exclude`` / ``labels_`` set on a child by interactive
        review survive repeated access.
    n_models_ : int
        Number of fitted models.
    model_weights_ : np.ndarray, shape (n_models,)
        Model priors (AMICA's ``gm``).
    model_posteriors_ : np.ndarray
        ``p(h | x_t)`` on the ORIGINAL input sampling grid: ``(n_models,
        n_times)`` for Raw and ``(n_models, n_epochs, n_times)`` for Epochs,
        regardless of any decimation used while fitting. Points excluded from
        the fit by epoch or annotation rejection are ``NaN``.
    fit_sample_mask_ : np.ndarray of bool
        Which points of that same grid entered the optimisation --
        ``(n_times,)`` for Raw, ``(n_epochs, n_times)`` for Epochs. See
        :meth:`_build_fit_sample_mask` for how decimation is treated.
    amica_result_ : jamica.AmicaResult
        The complete fit, including the density parameters per model.

    Notes
    -----
    ``model_weights_`` and ``model_posteriors_`` are different quantities: the
    former is a single global prior per model, the latter a per-sample
    responsibility that says which model is active when.

    ``model_posteriors_`` is always on the input grid. Because a genuine
    new-data evaluation exists, the fitted model is simply applied to every
    sample afterwards; nothing is interpolated or resampled from the fit-time
    array. Decimation therefore changes which samples drove the optimisation,
    not the shape of the reported posteriors.
    """

    def __init__(
        self,
        n_models: int = 1,
        n_components: int | float | None = None,
        max_iter: int = 2000,
        num_mix: int = 3,
        random_state=None,
        picks=None,
        reject=None,
        flat=None,
        decim=None,
        fit_params: dict | None = None,
        reject_by_annotation: bool | str | None = True,
        verbose=None,
    ):
        if int(n_models) < 1:
            raise ValueError(f"n_models must be >= 1, got {n_models}.")
        self.n_models = int(n_models)
        self.n_components = n_components
        self.max_iter = max_iter
        self.num_mix = num_mix
        self.random_state = random_state
        self.picks = picks
        self.reject = reject
        self.flat = flat
        self.decim = decim
        self.fit_params = fit_params
        self.reject_by_annotation = reject_by_annotation
        self.verbose = verbose
        self._models = None

    # ------------------------------------------------------------------
    # fitting
    # ------------------------------------------------------------------
    def fit(self, inst):
        """Fit AMICA on Raw or Epochs.

        Parameters
        ----------
        inst : mne.io.Raw | mne.Epochs
            Data to decompose.

        Returns
        -------
        AmicaICA
            The fitted instance.
        """
        import mne
        from mne.io import BaseRaw

        from .config import AmicaConfig
        from .solver import Amica

        prep = _prepare_mne_input(
            inst,
            n_components=self.n_components,
            picks=self.picks,
            reject=self.reject,
            flat=self.flat,
            decim=self.decim,
            reject_by_annotation=self.reject_by_annotation,
            verbose=self.verbose,
        )

        cfg_kwargs = {
            "max_iter": self.max_iter,
            "num_mix_comps": self.num_mix,
            "num_models": self.n_models,
            "do_sphere": False,
            "do_mean": False,
        }
        if self.fit_params:
            cfg_kwargs.update(self.fit_params)
        config = AmicaConfig(**cfg_kwargs)  # type: ignore[arg-type]

        result = Amica(config, random_state=self.random_state).fit(prep.data_for_amica)

        self._prep = prep
        self._inst_kind = "raw" if isinstance(inst, BaseRaw) else "epochs"
        self.amica_result_ = result
        self.n_components_ = prep.n_comp
        self.n_iter_ = result.n_iter
        self.ch_names = [inst.info["ch_names"][i] for i in prep.picks_idx]

        w_all = np.asarray(result.unmixing_matrix_white_)
        if w_all.ndim == 2:  # single model: give it a leading model axis
            w_all = w_all[None]
        self.n_models_ = w_all.shape[0]

        c_all = np.asarray(result.c_)
        if c_all.ndim == 1:
            c_all = c_all[None]
        self._W_all = w_all
        self._c_all = c_all

        gm = np.asarray(result.gm_).ravel()
        self.model_weights_ = gm if gm.size == self.n_models_ else np.ones(self.n_models_)

        # Build every child eagerly and cache: interactive MNE review mutates
        # ICA.exclude, so handing back a fresh object per access would silently
        # discard the user's work.
        picked_info = mne.pick_info(inst.info, prep.picks_idx)
        self._models = [self._build_child(picked_info, h, prep) for h in range(self.n_models_)]

        # Posteriors are reported on the ORIGINAL sampling grid, not the grid the
        # optimiser happened to see. They are re-evaluated from the fitted model
        # rather than stretched from the fit-time array, so no value is invented.
        # Computed after the children exist, since the evaluation path is shared
        # with get_model_probabilities().
        self.fit_sample_mask_ = self._build_fit_sample_mask(inst, prep)
        self.model_posteriors_ = self._posteriors_on_input_grid(inst)
        return self

    # ------------------------------------------------------------------
    # children
    # ------------------------------------------------------------------
    def _build_child(self, picked_info, model_index, prep):
        """Materialise model ``model_index`` as an ordinary ``ICA``."""
        n_comp = prep.n_comp
        w_h = self._W_all[model_index]
        c_h = self._c_all[model_index] if self._c_all.shape[0] > model_index else None
        pca_mean_folded = _fold_center_into_pca_mean(
            prep.pca_mean, prep.pca_components, prep.comp_stds, c_h, n_comp
        )
        return build_mne_ica(
            info=picked_info,
            ch_names=list(self.ch_names),
            pre_whitener=prep.pre_whitener,
            pca_components=prep.pca_components,
            pca_mean=pca_mean_folded,
            pca_explained_variance=prep.pca_explained_variance,
            unmixing_matrix=w_h / prep.comp_stds.squeeze()[np.newaxis, :],
            n_components=n_comp,
            max_iter=self.max_iter,
            n_iter=self.n_iter_,
            n_samples=prep.n_samples,
            current_fit=self._inst_kind,
            reject=self.reject,
            amica_result=self.amica_result_,
            model_index=model_index,
            comp_stds=prep.comp_stds,
            base_pca_mean=prep.pca_mean,
        )

    @property
    def models_(self):
        """List of per-model ``mne.preprocessing.ICA`` views (cached)."""
        if self._models is None:
            raise RuntimeError("AmicaICA is not fitted; call fit() first.")
        return self._models

    # ------------------------------------------------------------------
    # posteriors
    # ------------------------------------------------------------------
    def _build_fit_sample_mask(self, inst, prep):
        """Which points of the input timeline actually entered the optimisation.

        ``True`` where the sample contributed. Epoch rejection (``reject`` /
        ``flat``) sets ``False`` on the dropped epochs and on any trailing
        segment shorter than one epoch. ``reject_by_annotation`` sets ``False``
        on bad-annotated spans. Strided decimation (``decim > 1``) marks only
        the kept strided samples ``True`` so ``fit_sample_mask_.sum()`` equals
        the number of samples passed to AMICA.
        """
        mask = prep.fit_sample_mask
        expected_shape = (
            (len(inst.times),) if self._inst_kind == "raw" else (len(inst), len(inst.times))
        )
        if mask is not None and mask.shape == expected_shape:
            return np.asarray(mask, dtype=bool).copy()
        return np.ones(expected_shape, dtype=bool)

    def _posteriors_on_input_grid(self, inst):
        """``p(h|x_t)`` for every point of the input timeline.

        Samples excluded from the fit by epoch or annotation rejection are
        returned as ``NaN`` rather than as a value the fit never saw. Strided
        decimation does not introduce ``NaN`` because posteriors are evaluated
        across the full non-rejected grid.
        """
        post = self.get_model_probabilities(inst)
        valid_mask = getattr(self._prep, "valid_sample_mask", self.fit_sample_mask_)
        if valid_mask is not None and valid_mask.shape == post.shape[1:] and not valid_mask.all():
            post = np.array(post, dtype=float, copy=True)
            post[:, ~valid_mask] = np.nan
        return post

    def get_model_probabilities(self, inst, *, chunk_size: int | None = None):
        """Model posteriors ``p(h | x_t)`` evaluated on new data.

        Recomputed from the fitted parameters, not resampled from the fit-time
        posterior array. Channels are matched by name against ``self.ch_names``,
        and long recordings are evaluated in bounded time chunks.

        Parameters
        ----------
        inst : mne.io.Raw | mne.Epochs
            Data containing all channels in ``self.ch_names`` (in any order).
        chunk_size : int | None
            Optional number of samples per evaluation chunk. When ``None``
            (default), chosen automatically from available memory.

        Returns
        -------
        np.ndarray
            ``(n_models, n_times)`` for Raw, ``(n_models, n_epochs, n_times)``
            for Epochs.
        """
        from mne.io import BaseRaw

        from .mne_integration import _extract_data
        from .multimodel import compute_model_posteriors
        from .solver import _choose_chunk_size

        if self._models is None:
            raise RuntimeError("AmicaICA is not fitted; call fit() first.")

        inst_ch_names = list(inst.info["ch_names"])
        ch_to_idx = {name: i for i, name in enumerate(inst_ch_names)}
        missing = [name for name in self.ch_names if name not in ch_to_idx]
        if missing:
            raise ValueError(
                f"Input data is missing {len(missing)} channel(s) used during fit: {missing[:5]}"
            )
        picks_idx = np.array([ch_to_idx[name] for name in self.ch_names], dtype=int)

        prep = self._prep
        data_white = prep.project(_extract_data(inst, picks_idx))

        res = self.amica_result_
        # ``sbeta_`` stores verbatim the array the solver passes as ``beta`` to
        # compute_model_posteriors, so it is forwarded as-is -- the name is
        # Fortran lineage, not an inversion.
        alpha = np.asarray(res.alpha_)
        mu = np.asarray(res.mu_)
        beta = np.asarray(res.sbeta_)
        rho = np.asarray(res.rho_)
        # Density parameters lose the model axis for a single-model fit.
        if alpha.ndim == 2:
            alpha, mu, beta, rho = alpha[None], mu[None], beta[None], rho[None]

        n_samples = data_white.shape[1]
        if chunk_size is None:
            eff_chunk = _choose_chunk_size(
                n_samples,
                self.n_components_,
                alpha.shape[1] * max(1, self.n_models_),
                dtype=np.float64,
            )
        else:
            if isinstance(chunk_size, bool) or int(chunk_size) < 1:
                raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}.")
            eff_chunk = int(chunk_size)

        gm = np.asarray(self.model_weights_)
        # log_det_sphere is identical across models, so it cancels in the
        # softmax over h and can be left at zero here.
        if n_samples <= eff_chunk:
            post = np.asarray(
                compute_model_posteriors(
                    data_white,
                    self._W_all,
                    self._c_all,
                    alpha,
                    mu,
                    beta,
                    rho,
                    gm,
                    log_det_sphere=0.0,
                )
            )
        else:
            chunks = [
                np.asarray(
                    compute_model_posteriors(
                        data_white[:, start : start + eff_chunk],
                        self._W_all,
                        self._c_all,
                        alpha,
                        mu,
                        beta,
                        rho,
                        gm,
                        log_det_sphere=0.0,
                    )
                )
                for start in range(0, n_samples, eff_chunk)
            ]
            post = np.concatenate(chunks, axis=1)

        if not isinstance(inst, BaseRaw):
            n_epochs, n_times = len(inst), len(inst.times)
            if post.shape[1] == n_epochs * n_times:
                return post.reshape(post.shape[0], n_epochs, n_times)
        return post

    # ------------------------------------------------------------------
    # application
    # ------------------------------------------------------------------
    def apply(self, inst, model_idx=None, **kwargs):
        """Remove excluded components using one model's decomposition.

        Parameters
        ----------
        inst : mne.io.Raw | mne.Epochs
            Data to clean, modified in place by MNE.
        model_idx : int | None
            Which model to apply. Required when ``n_models_ > 1``.
        **kwargs
            Passed through to :meth:`mne.preprocessing.ICA.apply`.

        Returns
        -------
        inst
            The cleaned instance.

        Raises
        ------
        ValueError
            When ``n_models_ > 1`` and no model was named. A mixture has no
            single reconstruction until a combination rule is chosen, and
            silently taking the highest-weight model would hide that choice.
        """
        if self._models is None:
            raise RuntimeError("AmicaICA is not fitted; call fit() first.")

        if model_idx is None:
            if self.n_models_ == 1:
                return self._models[0].apply(inst, **kwargs)
            raise ValueError(
                f"This is a {self.n_models_}-model AMICA fit, and no strategy for "
                "reconstructing data from the whole mixture has been selected, so "
                "apply() is ambiguous. Name the model explicitly:\n"
                "    amica.apply(inst, model_idx=h)\n"
                "    amica.models_[h].apply(inst)\n"
                "Model priors are in .model_weights_ and the per-sample "
                "responsibilities in .model_posteriors_."
            )

        idx = int(model_idx)
        if not 0 <= idx < self.n_models_:
            raise IndexError(f"model_idx {idx} out of range [0, {self.n_models_}).")
        return self._models[idx].apply(inst, **kwargs)

    # ------------------------------------------------------------------
    # persistence
    # ------------------------------------------------------------------
    def save(self, fname, overwrite=False):
        """Write the whole fit -- every model plus the mixture -- to HDF5.

        A FIF file stores one unmixing matrix, so it cannot hold a mixture on
        its own. HDF5 is used here for the same reason
        :class:`~mne.preprocessing.EOGRegression` uses it, and through the same
        MNE helper. Pair this with :meth:`export_model_fifs` when the
        individual models should also be readable without jamica installed.
        If ``random_state`` is a NumPy :class:`~numpy.random.Generator` or
        :class:`~numpy.random.RandomState`, it is saved as ``None``.

        Parameters
        ----------
        fname : path-like
            Destination, conventionally ending in ``.h5``.
        overwrite : bool
            Overwrite an existing file.
        """
        from mne.utils import _check_fname, _import_h5io_funcs, _validate_type

        if self._models is None:
            raise RuntimeError("AmicaICA is not fitted; call fit() first.")
        _, write_hdf5 = _import_h5io_funcs()
        _validate_type(fname, "path-like", "fname")
        fname = _check_fname(fname, overwrite=overwrite, name="fname")
        write_hdf5(fname, self._as_state(), overwrite=overwrite, title="jamica")

    def _as_state(self):
        """Everything needed to rebuild this object, as plain containers."""
        import dataclasses

        prep = self._prep
        serializable_rs = (
            int(self.random_state)
            if isinstance(self.random_state, (int, np.integer))
            and not isinstance(self.random_state, bool)
            else None
        )
        valid_mask = getattr(prep, "valid_sample_mask", prep.fit_sample_mask)
        return {
            "jamica_format": 1,
            "params": {
                "n_models": self.n_models,
                "n_components": self.n_components,
                "max_iter": self.max_iter,
                "num_mix": self.num_mix,
                "random_state": serializable_rs,
                "reject": self.reject,
                "flat": self.flat,
                "decim": self.decim,
                "fit_params": self.fit_params,
                "reject_by_annotation": self.reject_by_annotation,
            },
            "fitted": {
                "n_models_": int(self.n_models_),
                "n_components_": int(self.n_components_),
                "n_iter_": int(self.n_iter_),
                "ch_names": list(self.ch_names),
                "inst_kind": self._inst_kind,
                "model_weights_": np.asarray(self.model_weights_),
                "model_posteriors_": np.asarray(self.model_posteriors_),
                "fit_sample_mask_": np.asarray(self.fit_sample_mask_),
                "W_all": np.asarray(self._W_all),
                "c_all": np.asarray(self._c_all),
            },
            # The picked Info, taken from a child so it matches exactly what
            # the children were built with.
            "info": self._models[0].info.copy(),
            "prep": {
                "pre_whitener": np.asarray(prep.pre_whitener),
                "pca_components": np.asarray(prep.pca_components),
                "pca_mean": np.asarray(prep.pca_mean),
                "pca_explained_variance": np.asarray(prep.pca_explained_variance),
                "comp_stds": np.asarray(prep.comp_stds),
                "n_comp": int(prep.n_comp),
                "picks_idx": np.asarray(prep.picks_idx),
                "n_samples": int(prep.n_samples),
                "fit_sample_mask": (
                    None if prep.fit_sample_mask is None else np.asarray(prep.fit_sample_mask)
                ),
                "valid_sample_mask": None if valid_mask is None else np.asarray(valid_mask),
                "decim": prep.decim,
            },
            "result": dataclasses.asdict(self.amica_result_),
            "exclude": [list(m.exclude) for m in self._models],
            "labels": [dict(m.labels_) for m in self._models],
        }

    def export_model_fifs(self, fname, overwrite=False):
        """Write each model as an ordinary ``-ica.fif``.

        These are plain MNE ICA files: they open with
        :func:`mne.preprocessing.read_ica` on a machine that has never
        installed jamica, so a decomposition never becomes readable only
        through this package. What they cannot carry is the mixture itself,
        the priors and the posterior time course, which is what :meth:`save`
        is for.

        Parameters
        ----------
        fname : path-like
            Template ending in ``-ica.fif``. The model index is inserted before
            the suffix, so ``sub-01-ica.fif`` yields ``sub-01-model-0-ica.fif``
            and so on.
        overwrite : bool
            Overwrite existing files.

        Returns
        -------
        list of pathlib.Path
            The files written, in model order.
        """
        import pathlib

        if self._models is None:
            raise RuntimeError("AmicaICA is not fitted; call fit() first.")
        fname = pathlib.Path(fname)
        name = fname.name
        for suffix in ("-ica.fif.gz", "-ica.fif"):
            if name.endswith(suffix):
                stem = name[: -len(suffix)]
                break
        else:
            raise ValueError(f"fname must end in '-ica.fif' for MNE to read it back, got {name!r}.")

        written = []
        for h, model in enumerate(self._models):
            out = fname.with_name(f"{stem}-model-{h}{suffix}")
            model.save(out, overwrite=overwrite)
            written.append(out)
        return written

    def __repr__(self):
        if self._models is None:
            return f"<AmicaICA (unfitted, n_models={self.n_models})>"
        return (
            f"<AmicaICA | {self.n_models_} models, {self.n_components_} components, "
            f"{self.n_iter_} iterations>"
        )


def read_amica_ica(fname):
    """Read an :class:`AmicaICA` written by :meth:`AmicaICA.save`.

    Parameters
    ----------
    fname : path-like
        The ``.h5`` file to read.

    Returns
    -------
    AmicaICA
        The restored fit, with its per-model :class:`~mne.preprocessing.ICA`
        views rebuilt and each child's ``exclude`` / ``labels_`` preserved.
    """
    import mne
    from mne.utils import _check_fname, _import_h5io_funcs, _validate_type

    from .mne_integration import _MnePrep
    from .solver import AmicaResult

    read_hdf5, _ = _import_h5io_funcs()
    _validate_type(fname, "path-like", "fname")
    fname = _check_fname(fname, overwrite="read", must_exist=True, name="fname")
    state = read_hdf5(fname, title="jamica")

    fmt = state.get("jamica_format")
    if fmt != 1:
        raise ValueError(f"unsupported jamica file format {fmt!r}; expected 1.")

    out = AmicaICA(**state["params"])
    fitted = state["fitted"]
    prep_d = state["prep"]

    # h5io hands an Info back as a plain dict, and MNE's own helpers reject
    # that, so put it back into a real Info before anything is built from it.
    info = state["info"]
    if not isinstance(info, mne.Info):
        info = mne.Info(**info)

    out._prep = _MnePrep(
        data_for_amica=None,  # fit data is not stored; not needed to rebuild views
        pre_whitener=prep_d["pre_whitener"],
        pca_components=prep_d["pca_components"],
        pca_mean=prep_d["pca_mean"],
        pca_explained_variance=prep_d["pca_explained_variance"],
        comp_stds=prep_d["comp_stds"],
        n_comp=int(prep_d["n_comp"]),
        picks_idx=prep_d["picks_idx"],
        n_samples=int(prep_d["n_samples"]),
        fit_sample_mask=prep_d["fit_sample_mask"],
        decim=prep_d["decim"],
        valid_sample_mask=prep_d.get("valid_sample_mask", prep_d["fit_sample_mask"]),
    )
    out.amica_result_ = AmicaResult(**state["result"])
    out._inst_kind = fitted["inst_kind"]
    out.n_models_ = int(fitted["n_models_"])
    out.n_components_ = int(fitted["n_components_"])
    out.n_iter_ = int(fitted["n_iter_"])
    out.ch_names = list(fitted["ch_names"])
    out.model_weights_ = fitted["model_weights_"]
    out.model_posteriors_ = fitted["model_posteriors_"]
    out.fit_sample_mask_ = fitted["fit_sample_mask_"]
    out._W_all = fitted["W_all"]
    out._c_all = fitted["c_all"]

    out._models = [out._build_child(info, h, out._prep) for h in range(out.n_models_)]
    for model, exclude, labels in zip(out._models, state["exclude"], state["labels"], strict=False):
        model.exclude = list(exclude)
        model.labels_ = dict(labels)
    return out
