# Post-Paper Backlog Note: Host-Device Sharded JAX CPU Mode (`c_shard`)

- **Decision:** **NOT** added before the paper; `jamica` stays frozen as-is (`origin/main` `ac8bbc3`). Full-size recordings already keep ~3.5–3.6 of 4 cores busy on `main`, and the prototype carries operational and memory caveats that need dedicated post-paper work.
- **Prototype reference (parked, unpushed):** local branch `perf/cpu-block-parallel` (prototype commit `6271392`, fixup commit `35fe293` for per-shard buffer allocation).

## 1. Measured Speed (`fir` AMD EPYC 9655, `64 × 785,328` float64 `ds004505`)

All comparisons below are within-job against unchanged `6d17dc7` (`main`-equivalent JAX CPU path) on identical `64 × 785,328` data (`pcakeep=64`, `num_mix_comps=3`, `newt_start=50`, `use_min_dll=False`, `use_grad_norm=False`, `do_reject=False`). `c_shard_neutral` uses `P = T` JAX host CPU devices with per-device block `B_dev = max(128, 4096 // P)` (keeping aggregate in-flight samples `S = P * B_dev = 4096`, memory-neutral analytically).

- **600-iteration steady-state (`fir` job `8536256` Part B, `fc20649`, `60→600` slope):**
  - **`T=8` (`P=8, B_dev=512`):** `294.92 ms/it` vs `1022.00 ms/it` baseline = **`3.47×` equal-core speedup** (wall `200.6s` vs `666.5s`).
  - **`T=16` (`P=16, B_dev=256`):** `165.37 ms/it` (wall `102.2s`; `6.18×` vs `T=8` baseline using `2×` cores).
- **160-iteration scaling sweep (`fir` job `8506977`, `fc20139`, `60→160` slope, equal-core vs `6d17dc7` at the same `T`):**
  - `T=1`: `2250.38 ms/it` vs `2067.20 ms/it` (**`0.92×`**, `+8.86%` slower)
  - `T=4`: `577.09 ms/it` vs `963.23 ms/it` (**`1.67×`**; baseline already sustains `3.51` busy cores vs `3.82` sharded)
  - `T=8`: `285.34 ms/it` vs `921.60 ms/it` (**`3.23×`**; busy cores `5.56 → 6.73`)
  - `T=16`: `135.07 ms/it` vs `1227.99 ms/it` (**`9.09×`**; busy cores `7.71 → 13.32`)
  - **`T=32`:** **`84.58 ms/it`** (`~84.6 ms/it`) vs `1446.36 ms/it` (**`17.10×`** equal-core; busy cores `9.97 → 21.19`)

## 2. Memory Growth & Allocator Behavior

Despite analytically memory-neutral block sizing (`S = P * B_dev = 4096`), measured peak RSS grows substantially with `P`:

- **160 iterations (`fir` job `8506977`, `/usr/bin/time -v` Max RSS vs `6d17dc7` at same `T`):**
  - `T=4`: `1893.6` vs `1734.0 MiB` (`+9.20%`)
  - **`T=8`:** `2189.1` vs `1732.3 MiB` (**`+26.37%`**, `~+26%`)
  - **`T=16`:** `2795.8` vs `1736.2 MiB` (**`+61.03%`**, `~+61%`)
  - `T=32`: `3841.0` vs `1833.4 MiB` (`+109.50%`)
- **600-iteration RSS trajectory & `MALLOC_ARENA_MAX=2` diagnostic (`fir` job `8536256` Part B, `VmHWM` vs `base_T8` `1729.6 MiB`):**
  - RSS **plateaus** rather than leaking per iteration: it jumps in two one-time steps (at `iter 10` on the first 10-step scan and at `iter 50` on the Newton-phase compile), then remains flat through `iter 600` (`T=8`: `2289.9 MiB` / `+32.4%`; `T=16`: `2855.9 MiB` / `+65.1%`).
  - Suspected causes: per-thread glibc `malloc` arenas plus per-host-device PJRT/XLA runtime buffer retention scaling with `P`.
  - Setting `MALLOC_ARENA_MAX=2` trims only `~259–267 MiB` of peak RSS (`T=8`: `2289.9 → 2031.1 MiB` [`+17.4%`]; `T=16`: `2855.9 → 2589.1 MiB` [`+49.7%`]), confirming glibc arenas are only part of the overhead — **and severely slows runtime** due to allocator lock contention across `P` concurrent host devices (`T=8`: `294.92 → 481.10 ms/it` [`1.63×` slower]; `T=16`: `165.37 → 501.11 ms/it` [`3.03×` slower]).

## 3. Process-Startup Requirement (`XLA_FLAGS` Before Importing JAX)

JAX CPU host-device sharding requires configuring `XLA_FLAGS` (specifically `--xla_force_host_platform_device_count=P` and `--xla_cpu_multi_thread_eigen=false`) **before `jax` is imported / initialized** (or via `jax.config.update("jax_num_cpu_devices", P)` prior to first backend init). Once the CPU PJRT backend is initialized with 1 device, `P` cannot be changed in-process, so any public API must either validate `len(jax.devices("cpu")) >= P` and fail clearly or document a startup/CLI/env-var contract.

## 4. `T=1` Overhead (Needs a Bypass)

At `T=1` (`P=1`), routing through `shard_map` / sharded dispatch is **`8.86%` slower** than the unsharded default (`2250.38` vs `2067.20 ms/it` in job `8506977`). Any post-paper implementation **must bypass the sharded path completely when `P <= 1`** (falling straight through to the standard single-device E-step with zero extra dispatch or data sharding).

## 5. Checks Still Needed Before Any Post-Paper PR

1. **Full convergence validation (not fixed `max_iter=600`):** Run `c_shard` (`T=8, 16`) vs `main` (`T=8`) to the full default AMICA convergence criterion (`use_min_dll=True`, `use_grad_norm=True`, default `max_iter`) on real EEG (`64 × 785,328` and additional subjects) and verify `n_iter`, final `|ΔLL|`, `Amari(W)`, wall time, and peak RSS. (At fixed `max_iter=600` in job `8536256`, `|ΔLL| = 5.05–7.33e-7` and `Amari(W) = 5.05–5.55e-6` vs `base_T8`.)
2. **Full-size data memory scaling:** Measure peak RSS (`VmHWM`) on full-channel EEG (`120 × 785,328` float64 `ds004505`, plus `128 × 100,000` and `12 × 20,000`) for `main` vs `c_shard` (`T=8, 16`) to determine whether the extra `+560–1126 MiB` is fixed per-device overhead or scales with `(C, N)`.
3. **Edge cases & feature parity:** Verify `do_reject=True` (sample rejection mask updates across shards), `num_models > 1`, uneven tail padding (`N % P != 0`), checkpoint resume, `float32` / mixed-precision paths, and `P <= 1` bypass tests.
4. **Public API & opt-in contract:** Design a clean opt-in interface (with clear docs/error message for the pre-import `XLA_FLAGS` / `jax_num_cpu_devices` requirement) and verify non-EPYC hosts (Intel Xeon, Apple Silicon) before exposing as a supported feature.
