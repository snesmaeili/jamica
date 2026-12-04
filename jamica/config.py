"""AMICA configuration dataclass."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Literal


@dataclass
class AmicaConfig:
    """Configuration for AMICA algorithm.

    Parameters
    ----------
    num_models : int
        Number of ICA models to learn simultaneously. Default is 1.
    num_mix_comps : int
        Number of Gaussian mixture components per source. Default is 3.
    dtype : str
        Data type to use for computation: ``"float32"``, ``"float64"``, or
        ``"mixed"``. ``"mixed"`` stores whitened data and evaluates per-chunk
        E-step GGD terms in ``float32`` while accumulating per-sample
        log-likelihoods, weighted data sums, cross-block sufficient statistics,
        M-step updates, Newton steps, and convergence checks in ``float64``.
        For ``num_models > 1``, each model's ``log |det(W)|`` is added per
        sample in ``float32`` (needed for per-sample model posteriors), while
        ``log |det(sphere)|`` (and ``log |det(W)|`` for ``num_models == 1``) is
        added once in ``float64``. Sample-rejection log-likelihood passes and
        post-fit multi-model posteriors run in ``float64`` on ``float32``-rounded
        data, with chunks sized by the ``float64`` XLA memory estimate under
        ``chunk_size="auto"``. Near convergence, iteration-to-iteration
        ``|dLL|`` in ``"mixed"`` mode carries ``float32`` noise of roughly
        ``1e-8`` (vs ``~5e-10`` in ``"float64"``), and per-sample ``float32``
        E-step LL quantization noise (~``6e-9`` on synthetic benchmarks)
        exceeds ``min_dll`` (``1e-9``). With default stopping, ``"mixed"`` fits
        therefore usually end at the learning-rate floor (``minlrate``) rather
        than through ``min_dll``: LL decreases halve the learning-rate ceiling
        every ``max_decs`` decreases until ``lrate <= minlrate``
        (``3 * 27 + 1 = 82`` decreases under defaults). On real 64-channel EEG
        (``ds004505`` sub-01, ``pcakeep=64``, ``max_iter=5000``, tamia H100,
        job ``874221``), ``"mixed"`` stopped at 2,654 and 2,890 iterations
        while ``"float64"`` was still running at 5,000, with unmixing agreement
        Amari ``1.3e-4`` to ``3.3e-4`` and ``|ΔLL|`` ``4.6e-5`` to ``8.3e-5``.
        If you want full ``"float64"``-level convergence after a fast
        ``"mixed"`` fit, continue in ``"float64"`` from the ``"mixed"`` result
        by passing ``init_weights`` and ``init_params`` including ``"A"``
        (``223`` to ``1,022`` extra iterations on the 6 x 5,000 Laplace
        benchmark). On GPU, default TF32 matrix multiplication triggered that
        ``minlrate`` stop much earlier and lowered the final LL; ``"mixed"``
        mode requests full IEEE ``float32`` precision
        (``jax.lax.Precision.HIGHEST``) on GPU E-step matrix multiplications
        to avoid TF32 truncation. By contrast, ``"float32"`` leaves JAX's
        default matrix multiplication precision unchanged, which uses
        10-bit-mantissa TF32 on NVIDIA Ampere/Hopper and newer GPUs. On real
        64-channel EEG (``ds004505``, 1,000-iteration cap), ``"float32"`` fits
        stopped early at 511-551 iterations on an H100 MIG 3g.40gb slice
        (final LL ``1.8e-3`` to ``2.1e-3`` below ``"float64"``) and 423
        iterations on a full H100 (final LL ``6.4e-3`` below ``"float64"``),
        whereas ``"mixed"`` and ``"float64"`` both ran all 1,000 iterations on
        both setups with final LL within ``3e-6`` of each other. Prefer
        ``"mixed"`` (or ``"float64"``) for GPU accuracy, and use ``"float32"``
        for speed when that accuracy loss is acceptable. Setting
        ``jax.config.update("jax_default_matmul_precision", "highest")`` or
        ``JAX_DEFAULT_MATMUL_PRECISION=highest`` removes the TF32 matmul error
        for ``"float32"`` on GPU, though pure ``"float32"`` still accumulates
        sufficient statistics, log-likelihoods, M-step updates, and Newton
        steps in ``float32`` and remains less accurate than ``"mixed"``.
        Default is ``"float64"``.
    pcakeep : int, optional
        Number of PCA components to keep. If None, uses data rank.
    max_iter : int
        Maximum number of iterations. Default is 2000.
    lrate : float
        Initial learning rate. Default is 0.01.
    minlrate : float
        Minimum learning rate before stopping. Default is 1e-8.
    lratefact : float
        Factor to decrease learning rate on likelihood decrease. Default is 0.5.
    rholrate : float
        Learning rate for shape parameter rho. Default is 0.05.
    rholratefact : float
        Factor to decrease rho learning rate on likelihood decrease. Default is 0.5.
    minrho : float
        Minimum value for shape parameter (1.0 = Laplacian). Default is 1.0.
    maxrho : float
        Maximum value for shape parameter (2.0 = Gaussian). Default is 2.0.
    do_newton : bool
        Whether to use Newton updates for faster convergence. Default is True.
    newt_start : int
        1-based iteration to start Newton updates. Default is 50.
    newt_ramp : int
        Number of iterations to ramp up Newton. Default is 10.
    newtrate : float
        Newton learning rate multiplier. Default is 1.0.
    do_mean : bool
        Whether to remove data mean. Default is True.
    do_sphere : bool
        Whether to whiten/sphere data. Default is True.
    sphere_type : str
        Type of sphering: "pca" or "zca". Default is "zca".
    mineig : float
        Relative minimum eigenvalue threshold (scaled by the largest channel
        variance / eigenvalue) for PCA rank detection. Default is 1e-12.
    do_reject : bool
        Whether to reject outlier samples. Default is False.
    rejsig : float
        Rejection threshold in standard deviations. Default is 3.0.
    rejstart : int
        1-based iteration to start rejection. Default is 2 (Klug et al. 2024).
    rejint : int
        Interval between rejection passes. Default is 3 (Klug et al. 2024).
    numrej : int
        Maximum total number of rejection passes. Default is 5.
    min_dll : float
        Minimum log-likelihood change for convergence. Default is 1e-9.
    max_decs : int
        Number of LL decreases before reducing max learning rates. Default is 3.
    max_incs : int
        Number of small LL increases before stopping. Default is 10.
    use_min_dll : bool
        Whether to use min_dll for convergence. Default is True.
    min_grad_norm : float
        Minimum root-mean-square mixing-matrix gradient norm for convergence.
        Default is 1e-7.
    use_grad_norm : bool
        Whether to stop when the mixing-matrix gradient norm falls below
        ``min_grad_norm``. Default is True.
    invsigmax : float
        Maximum inverse sigma for numerical stability. Default is 100.0.
    invsigmin : float
        Minimum inverse sigma for numerical stability. Default is 1e-8.
    doscaling : bool
        Whether to rescale A/mu/sbeta each iteration. Default is True.
    writestep : int
        Interval for writing intermediate results. Default is 100.
    outdir : Path, optional
        Output directory for results.
    fix_init : bool
        Use identity matrix initialization instead of random. Default is False.
    update_alpha : bool
        Whether to update mixture weights. Default is True.
    update_mu : bool
        Whether to update location parameters. Default is True.
    update_beta : bool
        Whether to update scale parameters. Default is True.
    update_rho : bool
        Whether to update shape parameters. Default is True.
    update_c : bool | None
        Whether the EM step re-estimates the model centres ``c``. ``None``
        (default) resolves to ``do_mean`` for a single model and to ``True``
        for a mixture; see :meth:`resolve_update_c`.

        This is deliberately separate from ``do_mean``. ``do_mean`` asks
        whether preprocessing removes the global data mean; ``update_c`` asks
        whether each model re-estimates its own centre during EM. For
        ``num_models > 1`` the centres are mixture parameters that distinguish
        the models and are generally non-zero even on globally centred data,
        so tying them to ``do_mean`` would freeze them at their zero init
        whenever the caller centred the data itself -- which is exactly what
        the MNE integration does.
    chunk_size : int, "auto", or None
        Time-axis block size in samples for the E-step accumulator. ``"auto"``
        (default) blocks CPU fits at a cache-friendly size and blocks GPU fits
        only under VRAM pressure; ``None`` forces full-batch evaluation. On GPU
        with ``estep="auto"``, single-model fits size against the
        register-resident kernel footprint, whereas ``num_models > 1`` keeps
        the XLA memory estimate because post-fit posteriors and rejection
        passes run XLA. Whenever sample-rejection log-likelihood passes or
        post-fit multi-model posteriors run on a different path or in a
        different dtype than the E-step (such as XLA passes on a kernel-sized
        GPU fit, or ``float64`` passes under ``dtype="mixed"``), ``"auto"``
        sizes those passes from the XLA memory estimate in state dtype
        (``float64`` for ``"float64"`` and ``"mixed"``, ``float32`` for
        ``"float32"``).
    estep : {"auto", "fused", "classic"}
        E-step implementation selector. Default is ``"auto"``.

        - ``"auto"``: uses the register-resident GPU E-step kernel for
          single-model and multi-model fits when the data reside on a GPU and
          the kernel is eligible (Triton support available,
          ``1 <= num_mix_comps <= 8``, and chunk length >= 256); otherwise uses
          the XLA fused E-step (including all CPU and NumPy fits).
        - ``"fused"``: always uses the XLA fused E-step and never dispatches
          to the GPU kernel (identical to ``"auto"`` on CPU and NumPy).
        - ``"classic"``: uses the reference eager/classic E-step path and
          never dispatches to the GPU kernel.

        Results are bit-identical on CPU to the previous single-step loop. On
        GPU, results from both ``estep="fused"`` (scan loop only) and
        ``estep="auto"`` (scan loop plus GPU kernel) differ at rounding level
        from the previous single-step loop, so the stopping iteration can
        change.
    """

    # Model structure
    num_models: int = 1
    num_mix_comps: int = 3
    pcakeep: int | None = None
    dtype: str = "float64"  # "float32", "float64", or "mixed"

    # Iteration control
    max_iter: int = 2000

    # Learning rates
    lrate: float = 0.01  # 0.1 crashes on 60+ component real EEG (both Fortran and Python)
    minlrate: float = 1e-8
    lratefact: float = 0.5
    rholrate: float = 0.05
    rholratefact: float = 0.5

    # Shape parameter bounds
    minrho: float = 1.0
    maxrho: float = 2.0
    rho0: float = 1.5

    # Newton method
    do_newton: bool = True
    newt_start: int = 50
    newt_ramp: int = 10
    newtrate: float = 1.0

    # Preprocessing
    do_mean: bool = True
    do_sphere: bool = True
    sphere_type: str = "zca"
    mineig: float = 1e-12

    # Likelihood-based sample rejection (Fortran 1.7 do_reject). Each round drops
    # samples whose per-sample total LL < mean - rejsig*std over the current good set
    # (monotone, never re-accepted; rejected samples are zero-weighted, not removed).
    # Works for M=1 and M>1 — for M>1 a single GLOBAL mask thresholds the mixture LL
    # logsumexp_h[log gm_h + log p(x|h)]. rejsig/rejstart/rejint match Fortran; numrej
    # follows Klug et al. 2024 (Fortran's maxrej default is 1).
    do_reject: bool = False
    rejsig: float = 3.0
    rejstart: int = 2
    rejint: int = 3
    numrej: int = 5

    # Convergence
    min_dll: float = 1e-9
    use_min_dll: bool = True
    min_grad_norm: float = 1e-7
    use_grad_norm: bool = True
    max_decs: int = 3  # Match Fortran amicadefs.param (was 5; see AMICA_AUDIT.md F1/F4)
    max_incs: int = 10

    # Numerical stability
    invsigmax: float = 100.0
    invsigmin: float = 1e-8  # Match Fortran amicadefs.param (was 0.0; see AMICA_AUDIT.md F2)

    # Rescaling
    doscaling: bool = True

    # Output
    writestep: int = 100
    outdir: Path | None = None

    # Initialization
    fix_init: bool = False

    # Update flags
    update_alpha: bool = True
    update_mu: bool = True
    update_beta: bool = True
    update_rho: bool = True
    update_c: bool | None = None

    # Time-axis blocking for the E-step accumulator.
    #   "auto"   — default. Single-model CPU fits block at a size measured to be
    #              both smaller and faster than full batch (see _CPU_TARGET_BLOCK
    #              in solver.py); everything else blocks only under memory
    #              pressure, sized against VRAM on GPU and system RAM on CPU.
    #   None     — force full batch. The pre-0.2 default; keep it to reproduce
    #              results generated before blocking existed, since regrouping the
    #              sums changes the last few digits (~5e-10 relative per step).
    #   int >= 1 — explicit block size in samples
    chunk_size: int | Literal["auto"] | None = "auto"

    # E-step implementation selector (advanced; most users should leave "auto"):
    #   "auto"    — register-resident GPU kernel for eligible single-model and
    #               multi-model GPU fits; XLA fused E-step otherwise (CPU, NumPy).
    #   "fused"   — always the XLA fused E-step, never the GPU kernel.
    #   "classic" — reference eager/classic path, never the GPU kernel.
    estep: Literal["auto", "fused", "classic"] = "auto"

    def resolve_update_c(self) -> bool:
        """Whether the EM step should re-estimate the model centres.

        ``update_c=None`` means "choose by model count":

        - ``num_models == 1`` -> follow ``do_mean``. A single model's centre is
          the data mean, so when preprocessing already removed it the centre
          stays at zero, and freezing it preserves the established
          single-model behaviour (including checkpoint bit-exactness, since
          ``c`` is not restored from ``init_params``).
        - ``num_models > 1`` -> always update. The per-model centres are
          mixture parameters, not the global mean.

        Returns
        -------
        bool
            Resolved flag passed to the M-step kernels.
        """
        if self.update_c is not None:
            return bool(self.update_c)
        return bool(self.do_mean) if self.num_models == 1 else True

    def __post_init__(self):
        """Validate configuration."""
        if self.dtype not in ("float32", "float64", "mixed"):
            raise ValueError("dtype must be 'float32', 'float64', or 'mixed'")
        if (
            isinstance(self.max_iter, bool)
            or not isinstance(self.max_iter, Integral)
            or self.max_iter < 1
        ):
            raise ValueError("max_iter must be an int >= 1")
        if self.pcakeep is not None and (
            isinstance(self.pcakeep, bool)
            or not isinstance(self.pcakeep, Integral)
            or self.pcakeep < 1
        ):
            raise ValueError("pcakeep must be an int >= 1 or None")
        if self.num_models < 1:
            raise ValueError("num_models must be >= 1")
        if self.num_mix_comps < 1:
            raise ValueError("num_mix_comps must be >= 1")
        if self.lrate <= 0:
            raise ValueError("lrate must be > 0")
        if self.minrho < 1.0:
            raise ValueError("minrho must be >= 1.0")
        if self.maxrho > 2.0:
            raise ValueError("maxrho must be <= 2.0")
        if self.minrho > self.maxrho:
            raise ValueError("minrho must be <= maxrho")
        if self.max_decs < 0:
            raise ValueError("max_decs must be >= 0")
        if self.max_incs < 0:
            raise ValueError("max_incs must be >= 0")
        if self.min_grad_norm < 0:
            raise ValueError("min_grad_norm must be >= 0")
        if (
            isinstance(self.rejint, bool)
            or not isinstance(self.rejint, Integral)
            or self.rejint < 1
        ):
            raise ValueError("rejint must be >= 1")
        if (
            self.chunk_size is not None
            and self.chunk_size != "auto"
            and (not isinstance(self.chunk_size, int) or self.chunk_size < 1)
        ):
            raise ValueError("chunk_size must be an int >= 1, 'auto', or None")
        if self.estep not in ("auto", "fused", "classic"):
            raise ValueError("estep must be 'auto', 'fused', or 'classic'")
        if self.dtype == "mixed" and self.estep == "classic":
            raise ValueError("dtype='mixed' requires the fused E-step (estep='auto' or 'fused')")
        if self.outdir is not None:
            self.outdir = Path(self.outdir)
