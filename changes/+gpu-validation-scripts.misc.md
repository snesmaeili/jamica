Added generic paired GPU validation drivers (`run_task1_tf32_gpu.py` and
`run_task2_autochunk_gpu.py`), configurable SLURM launcher templates
(`submit_fir_mig.sh` and `submit_tamia_node.sh`), reference pass criteria, and
CPU-only `--dry-run` tests under `scripts/gpu_validation/`.
