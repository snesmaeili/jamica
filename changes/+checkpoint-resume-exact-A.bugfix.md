Accept optional `"A"` (whitened mixing matrix) in `Amica.fit(..., init_params=...)`
when `init_weights` is provided so resumed fits preserve the exact mixing matrix
without `pinv(W)` round-trip error, fixing cross-platform drift in
`test_checkpoint_resume_bit_exact`.
