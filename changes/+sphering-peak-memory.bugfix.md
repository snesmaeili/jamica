`apply_sphering` writes each block into the output array, which lowers peak memory when `n_samples <= 32,768`; results are bit-identical.
