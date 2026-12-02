Fixed solver learning-rate scheduling, Newton fallback step sizing, sample
rejection timing, near-zero `mu` denominator sign handling, and multi-model
state guards. `newt_start` and `rejstart` now use 1-based iteration counts,
`numdecs` is cumulative across likelihood increases and resets at `newt_start`,
likelihood decreases decay `lrate` and `rholrate` on the same iteration, non-PD
Newton fallbacks cap `lrate` at `lrate0`, and pre-M-step convergence checks
(`min_dll`, `minlrate`, and `use_grad_norm` / `min_grad_norm`) ensure early
stops return parameters matching `log_likelihood[-1]`. Sample rejection now
evaluates per-sample log-likelihoods on pre-update parameters, `mu_denom_le2`
stays non-negative for small negative scaled sources, and multi-model fits guard
all state outputs against NaN/Inf while honoring `update_{alpha,mu,beta,rho}`.
