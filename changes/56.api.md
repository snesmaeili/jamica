Moved the developer profiling tools (`profile_cpu.py`, `profile_memory.py`,
`profile_scaling.py`, `compare_precision.py`, and `_measure.py`) out of the
installed `jamica.benchmark` package into a top-level `benchmarks/` directory
in the repository. `jamica.benchmark` is no longer installed in distributions;
run the profiling scripts directly from a repository checkout (for example,
`python benchmarks/profile_cpu.py`).
