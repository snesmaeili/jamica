Preprocessing (`compute_mean`, `compute_covariance`, `apply_sphering`, and
`preprocess_data`) now streams over 32,768-sample chunks in NumPy without
allocating full centered data copies or transferring raw sensor data before PCA
reduction. Mixing-matrix inversion in the M-step now uses LU `inv` with a
residual-guarded SVD `pinv` fallback, batched across models for multi-model
fits. Blocked E-step loops now hoist per-iteration `log |det(W)|`, GGD
normalizing weights, and the unweighted whitened-data sum, skip Newton curvature
accumulators before `newt_start` or when `do_newton=False`, and chunk
single-model sample-rejection log-likelihood passes when chunking is active.
With the default `sphere_type="zca"`, fit results are identical to the previous
release up to rounding (differences can grow during Newton steps). With
`sphere_type="pca"`, chunked covariance summation order can flip the sign of an
eigenvector, flipping the sign of a whitened channel so the fit can return the
same components in a different order and with different signs.
