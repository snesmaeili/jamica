"""AMICA-specific visualization functions.

These plots visualize the mixture model parameters that are unique to AMICA
and cannot be obtained from MNE's standard ICA plotting routines.

All functions return matplotlib Figure objects for easy customization.
"""

from __future__ import annotations

import numpy as np

from .backend import jnp
from .multimodel import compute_model_posteriors
from .solver import _compute_sources


def _check_result(result):
    """Validate that result is an AmicaResult with required attributes."""
    required = ("alpha_", "mu_", "sbeta_", "rho_", "log_likelihood")
    for attr in required:
        if not hasattr(result, attr):
            raise TypeError(f"Expected an AmicaResult object, missing attribute '{attr}'")


def _select_model_density(result, model_idx: int = 0):
    """Return 2D ``(alpha, mu, beta, rho)`` of shape ``(n_mix, n_comp)``."""
    arrays = [
        np.asarray(result.alpha_),
        np.asarray(result.mu_),
        np.asarray(result.sbeta_),
        np.asarray(result.rho_),
    ]
    if arrays[0].ndim == 3:
        return tuple(a[model_idx] for a in arrays)
    if model_idx != 0:
        raise IndexError(f"model_idx={model_idx} out of range for single-model result")
    return tuple(arrays)


def _ggd_mixture_pdfs(
    x: np.ndarray,
    alpha_c: np.ndarray,
    mu_c: np.ndarray,
    beta_c: np.ndarray,
    rho_c: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate per-mixture weighted generalized-Gaussian PDFs and their sum."""
    from scipy.special import gammaln

    n_mix = alpha_c.shape[0]
    comps = np.empty((n_mix, x.size), dtype=np.float64)
    for j in range(n_mix):
        y_scaled = beta_c[j] * (x - mu_c[j])
        log_norm = (
            np.log(max(float(beta_c[j]), 1e-300)) - gammaln(1.0 + 1.0 / rho_c[j]) - np.log(2.0)
        )
        comps[j] = alpha_c[j] * np.exp(log_norm - np.abs(y_scaled) ** rho_c[j])
    return comps, np.sum(comps, axis=0)


def plot_convergence(result, ax=None, show=True):
    """Plot log-likelihood convergence curve.

    Shows LL vs iteration with Newton start annotated (if applicable).

    Parameters
    ----------
    result : AmicaResult
        Fitted AMICA result.
    ax : matplotlib.axes.Axes | None
        Axes to plot on. If None, creates a new figure.
    show : bool
        Whether to call plt.show().

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    """
    import matplotlib.pyplot as plt

    _check_result(result)
    ll = np.asarray(result.log_likelihood)

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4))
    else:
        fig = ax.figure

    ax.plot(ll, color="C0", linewidth=1.5)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Log-likelihood (per component per sample)")
    ax.set_title("AMICA Convergence")

    # Annotate elapsed time if available
    if hasattr(result, "elapsed_times") and len(result.elapsed_times) > 0:
        elapsed = result.elapsed_times[-1]
        ax.annotate(
            f"Total: {elapsed:.1f}s",
            xy=(0.98, 0.05),
            xycoords="axes fraction",
            ha="right",
            fontsize=9,
            color="gray",
        )

    fig.tight_layout()
    if show:
        plt.show()
    return fig


def plot_source_densities(
    result, picks=None, data=None, n_bins=100, n_cols=4, show=True, model_idx: int = 0
):
    """Plot fitted generalized Gaussian mixture densities for each IC.

    For each selected component, overlays the fitted mixture PDF on top of
    the empirical source histogram. This is the signature AMICA
    visualization -- no other ICA method has mixture source densities.

    Parameters
    ----------
    result : AmicaResult
        Fitted AMICA result.
    picks : array-like of int | None
        Component indices to plot. If None, plots first 16 components.
    data : np.ndarray, shape (n_channels, n_samples) | None
        Original data to compute sources for histograms. If None, only
        the fitted PDF curves are shown (no histograms).
    n_bins : int
        Number of histogram bins.
    n_cols : int
        Number of columns in the subplot grid.
    show : bool
        Whether to call plt.show().
    model_idx : int
        Model index for multi-model results. Default is 0.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    """
    import matplotlib.pyplot as plt

    _check_result(result)
    alpha, mu, beta, rho = _select_model_density(result, model_idx=model_idx)
    n_mix, n_comp = alpha.shape

    picks = list(range(min(n_comp, 16))) if picks is None else list(picks)
    sources = None if data is None else _compute_sources(result, data, model_idx=model_idx)

    n_plots = len(picks)
    n_rows = max(1, (n_plots + n_cols - 1) // n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.5 * n_cols, 3 * n_rows))
    axes = np.atleast_2d(axes)

    for idx, comp_i in enumerate(picks):
        row, col = divmod(idx, n_cols)
        ax = axes[row, col]

        if sources is not None:
            y_i = sources[comp_i]
            x_min, x_max = np.percentile(y_i, [0.5, 99.5])
        else:
            centers = mu[:, comp_i]
            scales = 1.0 / np.maximum(beta[:, comp_i], 1e-6)
            x_min = np.min(centers - 4 * scales)
            x_max = np.max(centers + 4 * scales)
            y_i = None

        x = np.linspace(x_min, x_max, 500)
        if y_i is not None:
            ax.hist(y_i, bins=n_bins, density=True, alpha=0.3, color="C0", edgecolor="none")

        comp_pdfs, total_pdf = _ggd_mixture_pdfs(
            x, alpha[:, comp_i], mu[:, comp_i], beta[:, comp_i], rho[:, comp_i]
        )
        if n_mix > 1:
            for j in range(n_mix):
                ax.plot(
                    x,
                    comp_pdfs[j],
                    "--",
                    alpha=0.5,
                    linewidth=0.8,
                    label=f"mix {j}" if idx == 0 else None,
                )

        ax.plot(x, total_pdf, color="C1", linewidth=1.5)
        dom_mix = int(np.argmax(alpha[:, comp_i]))
        ax.set_title(f"IC {comp_i} (rho={rho[dom_mix, comp_i]:.2f})", fontsize=9)
        ax.set_yticks([])

    for idx in range(n_plots, n_rows * n_cols):
        row, col = divmod(idx, n_cols)
        axes[row, col].set_visible(False)

    fig.suptitle("AMICA Source Density Models", fontsize=12)
    fig.tight_layout()
    if show:
        plt.show()
    return fig


def plot_model_responsibilities(result, data, ax=None, show=True):
    """Plot model responsibilities v_h(t) over time (multi-model only).

    For multi-model AMICA (num_models > 1), shows which ICA model "owns"
    each time point as a stacked area chart or heatmap.

    Parameters
    ----------
    result : AmicaResult
        Fitted AMICA result with multiple models.
    data : np.ndarray, shape (n_channels, n_samples)
        Original data to compute model responsibilities.
    ax : matplotlib.axes.Axes | None
        Axes to plot on. If None, creates a new figure.
    show : bool
        Whether to call plt.show().

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    """
    import matplotlib.pyplot as plt

    _check_result(result)
    gm = np.asarray(result.gm_, dtype=np.float64)
    n_models = gm.shape[0]

    if n_models < 2:
        raise ValueError(
            "plot_model_responsibilities requires num_models >= 2. This result has a single model."
        )

    data_scaled = np.asarray(data, dtype=np.float64) * float(getattr(result, "data_scale", 1.0))
    whitened = np.asarray(result.whitener_, dtype=np.float64) @ (
        data_scaled - np.asarray(result.mean_, dtype=np.float64)[:, None]
    )
    responsibilities = np.asarray(
        compute_model_posteriors(
            jnp.asarray(whitened, dtype=jnp.float64),
            jnp.asarray(result.unmixing_matrix_white_, dtype=jnp.float64),
            jnp.asarray(result.c_, dtype=jnp.float64),
            jnp.asarray(result.alpha_, dtype=jnp.float64),
            jnp.asarray(result.mu_, dtype=jnp.float64),
            jnp.asarray(result.sbeta_, dtype=jnp.float64),
            jnp.asarray(result.rho_, dtype=jnp.float64),
            jnp.asarray(gm, dtype=jnp.float64),
        )
    )

    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 3))
    else:
        fig = ax.figure

    times = np.arange(whitened.shape[1])
    ax.stackplot(times, responsibilities, labels=[f"Model {h}" for h in range(n_models)], alpha=0.8)
    ax.set_xlabel("Sample")
    ax.set_ylabel("Responsibility")
    ax.set_title("Model Responsibilities Over Time")
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    if show:
        plt.show()
    return fig


def plot_mixture_weights(result, ax=None, show=True, model_idx: int = 0):
    """Plot mixture weights (alpha) per component as a bar chart.

    Shows how the generalized Gaussian mixture is distributed across
    components. Uniform weights suggest single-mode sources; skewed
    weights indicate multimodal source distributions.

    Parameters
    ----------
    result : AmicaResult
        Fitted AMICA result.
    ax : matplotlib.axes.Axes | None
        Axes to plot on. If None, creates a new figure.
    show : bool
        Whether to call plt.show().
    model_idx : int
        Model index for multi-model results. Default is 0.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    """
    import matplotlib.pyplot as plt

    _check_result(result)
    alpha, _, _, _ = _select_model_density(result, model_idx=model_idx)
    n_mix, n_comp = alpha.shape

    if ax is None:
        fig, ax = plt.subplots(figsize=(max(6, n_comp * 0.4), 4))
    else:
        fig = ax.figure

    x = np.arange(n_comp)
    bottom = np.zeros(n_comp)
    colors = plt.cm.Set2(np.linspace(0, 1, n_mix))

    for j in range(n_mix):
        ax.bar(
            x,
            alpha[j],
            bottom=bottom,
            color=colors[j],
            label=f"Mix {j}",
            edgecolor="white",
            linewidth=0.5,
        )
        bottom += alpha[j]

    ax.set_xlabel("Component")
    ax.set_ylabel("Mixture weight (alpha)")
    ax.set_title("AMICA Mixture Weights")
    ax.set_xticks(x)
    ax.set_xticklabels([str(i) for i in x], fontsize=7)
    if n_mix > 1:
        ax.legend(fontsize=8)

    fig.tight_layout()
    if show:
        plt.show()
    return fig


def plot_shape_parameters(result, ax=None, show=True, model_idx: int = 0):
    """Plot shape parameters (rho) per component.

    Rho indicates the source distribution shape:
    - rho = 1.0: Laplacian (super-Gaussian, typical for neural sources)
    - rho = 2.0: Gaussian (typical for noise)

    Parameters
    ----------
    result : AmicaResult
        Fitted AMICA result.
    ax : matplotlib.axes.Axes | None
        Axes to plot on. If None, creates a new figure.
    show : bool
        Whether to call plt.show().
    model_idx : int
        Model index for multi-model results. Default is 0.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    """
    import matplotlib.pyplot as plt

    _check_result(result)
    _, _, _, rho = _select_model_density(result, model_idx=model_idx)
    n_mix, n_comp = rho.shape

    if ax is None:
        fig, ax = plt.subplots(figsize=(max(6, n_comp * 0.4), 4))
    else:
        fig = ax.figure

    x = np.arange(n_comp)

    colors = plt.cm.Set1(np.linspace(0, 0.5, n_mix))
    for j in range(n_mix):
        offset = (j - (n_mix - 1) / 2) * 0.15
        ax.scatter(
            x + offset,
            rho[j],
            color=colors[j],
            s=40,
            zorder=3,
            label=f"Mix {j}" if n_mix > 1 else None,
            edgecolors="black",
            linewidth=0.5,
        )

    ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.axhline(2.0, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.text(n_comp - 0.5, 1.02, "Laplacian", fontsize=8, color="gray", ha="right")
    ax.text(n_comp - 0.5, 2.02, "Gaussian", fontsize=8, color="gray", ha="right")

    ax.set_xlabel("Component")
    ax.set_ylabel("Shape parameter (rho)")
    ax.set_title("AMICA Source Distribution Shapes")
    ax.set_xticks(x)
    ax.set_xticklabels([str(i) for i in x], fontsize=7)
    ax.set_ylim(0.8, 2.2)
    if n_mix > 1:
        ax.legend(fontsize=8)

    fig.tight_layout()
    if show:
        plt.show()
    return fig


def plot_parameter_summary(result, data=None, show=True, model_idx: int = 0):
    """Dashboard combining convergence, shape parameters, and mixture weights.

    Creates a 2x2 figure with:
    - Top-left: Convergence curve
    - Top-right: Shape parameters (rho)
    - Bottom-left: Mixture weights (alpha)
    - Bottom-right: Source density for first 4 components (if data provided)

    Parameters
    ----------
    result : AmicaResult
        Fitted AMICA result.
    data : np.ndarray, shape (n_channels, n_samples) | None
        Original data for source density histograms.
    show : bool
        Whether to call plt.show().
    model_idx : int
        Model index for multi-model results. Default is 0.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    """
    import matplotlib.pyplot as plt

    _check_result(result)
    fig = plt.figure(figsize=(14, 10))

    ax1 = fig.add_subplot(2, 2, 1)
    plot_convergence(result, ax=ax1, show=False)

    ax2 = fig.add_subplot(2, 2, 2)
    plot_shape_parameters(result, ax=ax2, show=False, model_idx=model_idx)

    ax3 = fig.add_subplot(2, 2, 3)
    plot_mixture_weights(result, ax=ax3, show=False, model_idx=model_idx)

    alpha, mu, beta, rho = _select_model_density(result, model_idx=model_idx)
    _n_mix, n_comp = alpha.shape

    ax4 = fig.add_subplot(2, 2, 4)
    n_show = min(4, n_comp)
    sources = None if data is None else _compute_sources(result, data, model_idx=model_idx)

    colors_ic = plt.cm.tab10(np.linspace(0, 0.4, n_show))
    for comp_i in range(n_show):
        if sources is not None:
            x_min, x_max = np.percentile(sources[comp_i], [1, 99])
        else:
            centers = mu[:, comp_i]
            scales = 1.0 / np.maximum(beta[:, comp_i], 1e-6)
            x_min = np.min(centers - 4 * scales)
            x_max = np.max(centers + 4 * scales)

        x = np.linspace(x_min, x_max, 300)
        _, total_pdf = _ggd_mixture_pdfs(
            x, alpha[:, comp_i], mu[:, comp_i], beta[:, comp_i], rho[:, comp_i]
        )
        ax4.plot(x, total_pdf, color=colors_ic[comp_i], linewidth=1.2, label=f"IC {comp_i}")

    ax4.set_title("Source Density Models (first 4 ICs)")
    ax4.set_ylabel("Density")
    ax4.legend(fontsize=8)
    ax4.set_yticks([])

    fig.suptitle("AMICA Parameter Summary", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    if show:
        plt.show()
    return fig


def plot_component_metrics(result, data=None, picks=None, show=True, model_idx: int = 0):
    """Summary bar chart of AMICA-specific per-component metrics.

    Parameters
    ----------
    result : AmicaResult
        Fitted AMICA result.
    data : ndarray, shape (n_channels, n_samples) or None
        If provided, source kurtosis is included.
    picks : array-like or None
        Component indices to plot. If None, plots all.
    show : bool
        Whether to display the figure.
    model_idx : int
        Model index for multi-model results. Default is 0.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    from . import metrics as m

    n_comp = int(np.asarray(result.unmixing_matrix_white_).shape[-1])
    picks = np.arange(n_comp) if picks is None else np.asarray(picks)

    rho_m = m.rho_mean(result, model_idx=model_idx)[picks]
    ent = m.mixture_entropy(result, model_idx=model_idx)[picks]
    multimodal = m.multimodality_flag(result, model_idx=model_idx)[picks]

    n_rows = 3 if data is None else 4
    fig, axes = plt.subplots(
        n_rows, 1, figsize=(max(6, len(picks) * 0.4), 2.5 * n_rows), sharex=True
    )

    x = np.arange(len(picks))
    labels = [f"IC{i}" for i in picks]

    colors_rho = ["#d62728" if rho < 1.5 else "#1f77b4" for rho in rho_m]
    axes[0].bar(x, rho_m, color=colors_rho, edgecolor="k", linewidth=0.5)
    axes[0].axhline(1.0, color="grey", ls="--", lw=0.8, label="Laplacian")
    axes[0].axhline(2.0, color="grey", ls=":", lw=0.8, label="Gaussian")
    axes[0].set_ylabel("Mean rho")
    axes[0].set_title("Shape Parameter (rho)")
    axes[0].legend(fontsize=7)

    axes[1].bar(x, ent, color="#2ca02c", edgecolor="k", linewidth=0.5)
    axes[1].set_ylabel("Entropy (nats)")
    axes[1].set_title("Mixture Weight Entropy")

    axes[2].bar(x, multimodal.astype(float), color="#ff7f0e", edgecolor="k", linewidth=0.5)
    axes[2].set_ylabel("Multimodal")
    axes[2].set_yticks([0, 1])
    axes[2].set_yticklabels(["No", "Yes"])
    axes[2].set_title("Multimodality Flag")

    if data is not None:
        kurt = m.source_kurtosis(result, data, model_idx=model_idx)[picks]
        axes[3].bar(x, kurt, color="#9467bd", edgecolor="k", linewidth=0.5)
        axes[3].set_ylabel("Excess Kurtosis")
        axes[3].set_title("Source Kurtosis")

    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(labels, rotation=45 if len(picks) > 10 else 0, fontsize=8)
    axes[-1].set_xlabel("Component")

    fig.suptitle("AMICA Component Metrics", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    if show:
        plt.show()
    return fig
