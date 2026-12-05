Deferred importing `jamica._pallas_ggd` (and therefore
`jax.experimental.pallas` / `jaxlib.triton`) until the GPU `estep="auto"` path
actually executes, moving the lightweight `array_is_on_gpu` helper into
`jamica.backend`. `import jamica` and CPU or NumPy fits no longer import Pallas,
saving ~7.4 MiB at import time while leaving GPU dispatch and behavior
unchanged.
