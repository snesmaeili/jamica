# Frequently Asked Questions

## What happened to the `amica` package on PyPI?

This project was published as `amica` up to version 0.1.0. Since 0.2.0 it is published as [`jamica`](https://pypi.org/project/jamica/) and installs a top-level `jamica` module.

```bash
pip install jamica
```

The old name installed a top-level `amica` module, which collided with `amica-python` (see below), so the two could not be installed together. The rename removes that conflict. The exported names are unchanged — `from jamica import amica, Amica, AmicaConfig` works exactly as `from amica import ...` did.

______________________________________________________________________

## Is this the same project as `amica-python`?

No.

`amica-python` is an independent implementation of the AMICA algorithm by a different author. Before the rename both projects installed a top-level `amica` module, so only one could be present in an environment at a time. Since 0.2.0 they no longer share a module name and both can be installed together.

______________________________________________________________________

## Which Python versions are supported?

jamica supports **Python 3.10 and newer**.

______________________________________________________________________

## Does jamica require JAX?

No.

jamica runs out of the box using the NumPy backend. Installing the `jax` extra enables hardware acceleration on supported systems.

```bash
pip install "jamica[jax]"
```

______________________________________________________________________

## Does jamica require a GPU?

No.

The NumPy backend runs on any machine. If JAX with GPU support is installed, jamica will automatically use the GPU.

On an NVIDIA GPU, the default `AmicaConfig(estep="auto")` runs the E-step through a Pallas/Triton kernel whenever the fit allows it: 1 to 8 mixture components per source (`num_mix_comps`, default 3) and at least 256 samples per block. Other fits use the XLA E-step. XLA builds Triton kernels only for GPUs of compute capability 8.0 (Ampere) or newer, and jamica 0.4.0 does not check the compute capability before choosing the kernel. On older GPUs (for example a Quadro T2000, compute capability 7.5) a fit that selects the kernel, as a fit with the default settings does, therefore stops with a Triton or "No supported GPU devices found" error. Use the XLA E-step instead, which runs on any GPU JAX supports:

```python
from jamica import Amica, AmicaConfig

model = Amica(AmicaConfig(estep="fused"), random_state=0)
```

______________________________________________________________________

## Which `dtype` should I use on an NVIDIA GPU?

Use `dtype="mixed"` (or the default `dtype="float64"`) for accurate GPU fits. On NVIDIA Ampere, Hopper, and newer GPUs, `dtype="float32"` uses JAX's default 10-bit-mantissa TF32 matrix multiplication, which can trigger early stopping and lower the final log-likelihood (on 64-channel `ds004505` EEG with a 1,000-iteration cap, `"float32"` stopped at 511–551 iterations on an H100 MIG 3g.40gb slice and 423 iterations on a full H100, while `"mixed"` and `"float64"` reached 1,000 with final log-likelihoods within `3e-6`). Reserve `dtype="float32"` for speed-critical runs where that accuracy loss is acceptable; if you need pure `float32` without TF32 truncation, set `jax.config.update("jax_default_matmul_precision", "highest")` or `JAX_DEFAULT_MATMUL_PRECISION=highest`, noting that accumulation and updates still stay in `float32`. See [Numerical precision](explanation.md#numerical-precision-dtype) for details.

______________________________________________________________________

## Why does `dtype="mixed"` stop earlier than `dtype="float64"` under default stopping?

With default stopping (`use_min_dll=True`, `min_dll=1e-9`), `dtype="mixed"` fits usually end at the learning-rate floor (`minlrate`) rather than through `min_dll`. Because the E-step runs in `float32`, per-sample log-likelihood quantization noise (~`6e-9` on synthetic benchmarks) exceeds `min_dll` (`1e-9`) near convergence, triggering repeated log-likelihood decreases that decay the learning rate until `lrate <= minlrate` (`3 * 27 + 1 = 82` decreases under defaults).

On 64-channel real EEG (`ds004505` sub-01, `pcakeep=64`, `max_iter=5000`, tamia H100, job `874221`), `dtype="mixed"` stopped at 2,654 and 2,890 iterations while `dtype="float64"` was still running at 5,000, yet the recovered solutions stayed very close: unmixing-matrix agreement Amari `1.3e-4` to `3.3e-4` and `|ΔLL|` `4.6e-5` to `8.3e-5`.

If you need full `float64`-level convergence after a fast `mixed` fit, polish the result in `float64` by passing `init_weights` and `init_params` including `"A"` (this took 223 to 1,022 extra iterations on the 6 × 5,000 Laplace benchmark):

```python
from jamica import Amica, AmicaConfig

res_mix = Amica(AmicaConfig(dtype="mixed"), random_state=0).fit(X)
res_f64 = Amica(AmicaConfig(dtype="float64"), random_state=0).fit(
    X,
    init_weights=res_mix.unmixing_matrix_white_,
    init_params={
        "A": res_mix.mixing_matrix_white_,
        "alpha": res_mix.alpha_,
        "mu": res_mix.mu_,
        "beta": res_mix.sbeta_,
        "rho": res_mix.rho_,
    },
)
```

______________________________________________________________________

## Can I use jamica with MNE-Python?

Yes.

jamica provides a high-level `fit_ica` function that returns a standard `mne.preprocessing.ICA` object, allowing you to use the full MNE visualization and artifact-rejection workflow.

______________________________________________________________________

## What input format does jamica expect?

The core API expects a NumPy array with shape

```text
(n_channels, n_samples)
```

When using the MNE interface, simply pass an `mne.io.Raw` object.

______________________________________________________________________

## Can jamica fit multiple ICA models?

Yes.

AMICA supports fitting multiple ICA models (`num_models > 1`) to capture non-stationary data. On GPU, bit-identical results between runs require `XLA_FLAGS="--xla_gpu_deterministic_ops=true"` (on the four multi-model scan tests, enabling deterministic ops increased runtime from 29–35 s to 77–87 s), and `chunk_size="auto"` keeps the XLA memory estimate for `num_models > 1` because post-fit model posteriors and sample-rejection passes run XLA. See the examples and API documentation for details.

______________________________________________________________________

## How does jamica compare with the reference AMICA implementation?

jamica is designed to reproduce the original AMICA algorithm while providing a native Python implementation, optional JAX acceleration, and seamless integration with the scientific Python ecosystem.

Validation experiments comparing jamica with the Fortran AMICA 1.7 reference are available in the documentation. Agreement is established for single-model configurations against a locally patched build of the reference; multi-model parity is not covered.

______________________________________________________________________

## Where can I find examples?

See the **Examples** section of the documentation for:

- MNE-Python integration
- Pure NumPy/JAX workflows
- Validation examples
- HPC/Slurm execution

______________________________________________________________________

## I found a bug. Where should I report it?

Please open an issue on GitHub:

**https://github.com/snesmaeili/jamica/issues**

When possible, include:

- your operating system
- Python version
- jamica version
- backend (NumPy or JAX)
- a minimal reproducible example

______________________________________________________________________

## Can I contribute?

Absolutely!

Please read the [Contributing Guide](contributing.md) before opening a pull request.
