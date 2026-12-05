# Examples

jamica provides examples covering the most common workflows, from fitting ICA on EEG recordings to using the core Python API directly.

## Getting Started

If you are new to jamica, we recommend following the examples in this order:

1. **MNE-Python integration** – fit AMICA on an EEG recording and obtain a standard `mne.preprocessing.ICA` object.
1. **Native jamica API** – fit AMICA directly on a NumPy array using the core `Amica` class.

______________________________________________________________________

## Example Gallery

The examples below are generated automatically from the scripts in the
`examples/` directory.

```{toctree}
---
maxdepth: 2
---
auto_examples/index
```

______________________________________________________________________

## Running Examples Locally

Clone the repository and install the optional dependencies:

```bash
git clone https://github.com/snesmaeili/jamica.git
cd jamica

pip install -e ".[all]"
```

or with `uv`:

```bash
uv pip install -e ".[all]"
```

You can then execute any example directly, for example:

```bash
python examples/01_mne_integration.py
```

or

```bash
python examples/02_pure_jax_fitting.py
```
