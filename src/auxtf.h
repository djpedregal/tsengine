#pragma once

/*************************************
 * auxtf.h — the scalar objective (+ residuals) that gets minimized over
 * the parameter vector, in both its conditional-ML (sum of squared
 * filtered residuals) and exact-ML (Gaussian log-likelihood via a
 * Cholesky/LDL innovations recursion) forms.
 *
 * A couple of implementation notes worth keeping in mind:
 *  - The exact-ML likelihood needs a symmetric Toeplitz covariance
 *    matrix built from a lag-`k` autocovariance sequence. Rather than
 *    building an integer index matrix and gathering values through it,
 *    this builds the Toeplitz matrix directly from the sequence (the
 *    two are numerically equivalent, since the underlying index pattern
 *    is simply |i-j| by symmetry -- this is just the simpler way to get
 *    there).
 *  - The LDL^T factorization used here is a plain non-pivoted one (see
 *    tfcommon), which is mathematically exact for the symmetric
 *    positive-definite covariance matrices this objective builds, and
 *    gives the same log-likelihood value as any other valid
 *    factorization would (the prediction-error decomposition identity
 *    holds regardless) -- but a pivoted factorization's intermediate L/D
 *    (though not the final likelihood value) could differ from this.
 ************************************/
#include "modelspec.h"

namespace tf {

struct AuxOut {
  double obj = 0.0;
  vec e;
};

// NaN gaps in `y` are filled at the current parameter guess by
// interpolateGaps() (declared in modeltf.h; auxtf.cpp includes it).

// back:  0 => conditional ML (sum of squared filtered residuals)
//       -1 => exact ML (needs `ini`, the exact-ML presample/likelihood
//              block size modelTF0 computed for this pass; 0 when back>=0)
// nans:  0-based, inclusive index ranges of the NaN gaps in `y` (each
//        entry the full contiguous list of indices in one gap)
// DIFFoper: the differencing operator factored out of the noise model
// inicondU: initial-condition rows prepended to each input in the
//        caller's context (empty in every current call site)
AuxOut auxTFfun(vec x, vec y, const mat &u, const ModelSpec &spec, int back,
                const std::vector<arma::uvec> &nans, int ini,
                const Poly &DIFFoper, const mat &inicondU);

// The conditional objective (auxTFfun with back = 0) and its exact gradient
// with respect to x, NaN gaps (`nans`, as auxTFfun's) included, for no
// input initial conditions (the caller checks). Costs about two evaluations
// of the objective, whatever the number of parameters (see the .cpp).
struct AuxGrad {
  double obj = 0.0;
  vec grad;
};
AuxGrad auxTFgradCML(const vec &x, const vec &y, const mat &u, const ModelSpec &spec,
                     const std::vector<arma::uvec> &nans, const Poly &DIFFoper);

// The same for the exact objective (auxTFfun with back < 0, `ini` as passed
// to it): gradient by Levinson solves, the Gohberg-Semencul diagonal sums of
// the inverse covariance and FFTs, about two evaluations of the objective
// whatever the number of parameters (see the .cpp). computeObj = false skips
// the objective value (the optimizer only needs the gradient).
AuxGrad auxTFgradEML(const vec &x, const vec &y, const mat &u, const ModelSpec &spec,
                     const std::vector<arma::uvec> &nans, int ini, const Poly &DIFFoper,
                     bool computeObj = true);

// Exact finite-sample forecasts of a zero-mean stationary ARMA,
// num(B)/ar(B) e_t: the best linear predictors of w_{M+1..M+nfor} given
// w_1..w_M (the M observed values), from the model's autocovariances by the
// Durbin-Levinson recursion. Unlike the conditional forecasts (residuals
// started at zero), they don't depend on initial conditions, which matters
// with an MA root on or near the unit circle. O((M+nfor)^2).
vec exactArmaForecast(const vec &w, const Poly &num, const Poly &ar, int nfor);

} // namespace tf
