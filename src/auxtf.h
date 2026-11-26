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

// With the exact objective (back < 0) e holds the prediction errors of the
// differenced series given its past and D their variances for a unit
// innovation variance (the prediction-error decomposition: S = sum e_t^2 /
// D_t, log det Gamma = sum log D_t); D is empty for the conditional one.
struct AuxOut {
  double obj = 0.0;
  vec e;
  vec D;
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

// The exact likelihood of a zero-mean stationary ARMA w ~ num(B)/ar(B) e_t
// (unit innovation variance) by a square-root factorization instead of
// Durbin-Levinson on its autocovariances, for covariances too ill-conditioned
// for the latter (an MA with several roots next to the unit circle at nearby
// frequencies, e.g. the trigonometric ES types with long cycles: condition
// numbers 1e15-1e21, where Durbin-Levinson's D_t go negative). Ansley's
// transformation z_t = w_t (t <= p), z_t = ar(B) w_t (t > p), unit Jacobian,
// writes z = L xi, xi ~ N(0, I): the rows t > p are num(B) e_t; the first p
// rows regress w_1..w_p on the overlapping innovations e_{p+1-q}..e_p (psi
// weights) plus an independent part whose covariance is a tail sum of psi
// products (no subtraction). L (M x M+q) is banded; its LQ factorization by
// Givens rotations, L Q = [R 0], gives Gamma_z = R R' with R lower banded,
// so log det Gamma = 2 sum log|R_ii| and S = |R^{-1} z|^2, at the condition
// number of L, the square root of Gamma's, and O(M (p+q)^2). With
// `forecast`, also the smoothed innovations E[e_s | w] = (Q [R^{-1} z; 0])
// and from them the exact multi-step predictors of w (the same as
// exactArmaForecast's). obj = M log(S/M) + log det Gamma + M; ok = false
// (obj NaN) when R is singular.
struct ArmaSqrtOut {
  double obj = arma::datum::nan;
  double S = arma::datum::nan; // w' inv(Gamma) w: S/M is the innovation variance
  vec x;                       // R^{-1} z, the standardized innovations
  vec D;                       // R_tt^2, the prediction-error variances (x_t R_tt the prediction errors)
  vec forecast;                // nfor exact predictors (empty without forecast)
  bool ok = false;
};
ArmaSqrtOut armaExactSqrt(const vec &w, const Poly &num, const Poly &ar, int nfor = 0);

// The same objective by Durbin-Levinson (auxTFfun's ARMA branch), to check
// it against armaExactSqrt() (ModelTFOptions::squareRootExact).
double armaExactLevinson(const vec &w, const Poly &num, const Poly &ar);

// Whether two values of the exact objective agree (|a - b| <= 1e-5
// max(1, |b|)): Durbin-Levinson's a is taken as reliable when it agrees
// with the square-root factorization's b, or when b failed.
bool exactObjectivesAgree(double levinson, double squareRoot);

// Whether the noise model (component 0) at x has a denominator factor with
// parameters with a root inside the unit circle: a non-stationary AR factor
// (numeric factors, the differences, are skipped). modelTF() restarts the
// exact stage from the conditional stage's start when the conditional
// estimates end there (ModelTFOptions::stationarityWeight). A non-invertible
// MA seed is not restarted: the exact likelihood is valid there (the same
// at the invertible mirror) and the invertibility penalty brings it back;
// restarting those lost good seeds (worse exact optima on M1/M3).
bool noiseARRootsInside(const ModelSpec &spec, const vec &x);

// The exact (diffuse) likelihood of the noise n_1..n_T (undifferenced, no
// missing values) of the model Delta(B) n_t = Theta(B) e_t in factored form
// (FactoredNoise in modelspec.h), without multiplying the polynomials out:
// the expanded Theta of a model whose MA roots sit next to its unit roots
// at clustered frequencies (the trigonometric ES types with long cycles)
// loses the near-cancellation that the likelihood is made of, and neither
// Durbin-Levinson nor the square-root factorization recovers it.
//  1. Theta's inverse roots rho_k, the eigenvalues of A (a linearization
//     of Theta, like the companion matrix behind arma::roots, but well
//     conditioned); roots outside the unit circle are reflected (1/conj),
//     which leaves the concentrated likelihood unchanged.
//  2. e = (Delta/Theta) n as a cascade of sections delta_k/theta_k, each
//     unit-root factor paired with the MA root(s) next to it (gain ~ 1).
//     Each section's first r outputs are free (beta), so e = v0 + V beta
//     is the set of shock vectors e_1..e_T consistent with w = Delta n,
//     and S = min |v0 + V beta|^2 (least squares).
//  3. log det Gamma = log det(I + X'X) (X the responses to the q presample
//     shocks) in modal form: log det(Phi^H Phi) - 2 log |det W|, Phi =
//     [rho_k^s] (s = 0..T-1), W the Vandermonde matrix of the rho_k, its
//     determinant prod_{k<l} (rho_l - rho_k) analytically: the matrices
//     themselves are singular to rounding with clustered roots.
//  4. A stationary AR part ar(B) (fn.ar: DT's 1 - damp B, ARMA errors):
//     its factors are further denominator factors of the cascade, merged
//     into its last section ar/theta_a (theta_a the MA factors paired with
//     them). That section's input u = (theta_a/ar) e is a small stationary
//     ARMA(p, p): its first p values are Psi0 e_0..e_{p-1} plus nu, the
//     presample shocks' part, independent of the sample's, nu ~ N(0, C_a)
//     (C_a from that ARMA's own psi weights). S gets the p rows L_a^-1 nu
//     (C_a = L_a L_a') in the same least squares, and log det Gamma the
//     matching modal Gram matrix G + F^H Kt^-1 F with root-distance
//     determinants only (see the code). Every quantity is local to that
//     section: no tail of the whole model's psi weights, no cancellation
//     (time-reversible to ~1e-14 on 9 clustered hourly cycles with AR
//     parts). Where it can't be used (p > q, nearly coincident AR roots,
//     an MA root on an AR root, a section mixing AR and difference
//     factors) the AR part goes by Ansley's conditional of w_1..w_p given
//     z = ar Delta n instead, which cancels ~1e4 down to ~1e-8 there.
// obj = M log(S/M) + log det Gamma + M (M = T - q), as auxTFfun's exact
// objective; with `prefix` > 0 the totals are those of the first `prefix`
// terms only (observations n_1..n_{prefix+q}), for criteria over a window.
// With nfor > 0, also the exact forecasts of n (E[n_{T+h} | n], the
// cascade run backwards from the smoothed shocks) and the psi weights of
// Theta/Delta (from the same sections). ok = false (fall back to the
// other methods) when deg Theta != deg Delta, the series is too short or
// two roots coincide to rounding.
struct FactoredExactOut {
  bool ok = false;
  double obj = arma::datum::nan;
  double S = arma::datum::nan;      // w' inv(Gamma) w
  double logdet = arma::datum::nan; // log det Gamma
  arma::uword M = 0;                // number of terms
  double maxRho = arma::datum::nan; // largest |inverse root| before reflection
  double logOutside2 = 0.0;         // sum of (log|rho|)^2 over the reflected roots
  vec forecast;                     // nfor exact forecasts of n
  vec psi;                          // nfor psi weights of Theta/Delta (psi_0 = 1)
};
FactoredExactOut factoredExact(const vec &n, const FactoredNoise &fn, int nfor = 0, arma::uword prefix = 0);

// The largest modulus of Theta's inverse roots (eigenvalues of fn.A): >= 1
// means not invertible.
double factoredMaxInverseRoot(const FactoredNoise &fn);

// The noise series n = y - sum_i (w_i/d_i)(B) u_i (undifferenced; y with its
// gaps already filled), as the exact likelihood sees it.
vec noiseSeries(const vec &y, const mat &u, const std::vector<std::pair<Poly, Poly>> &polys);

// The number of initial conditions of den(B) n_t = num(B) e_t:
// max(deg den, deg num) (ModelTFOptions::estimateInitial).
arma::uword initialConditionCount(const Poly &num, const Poly &den);

// The residuals e_t, t = 1..N, of den(B) n_t = num(B) e_t (den with the
// differences) with its r = initialConditionCount() values before the
// sample estimated by least squares instead of zero, concentrated out:
// e = e0 - H c, e0 from a zero start, H the impulse response of 1/num
// started at t = 1..r (ModelTFOptions::estimateInitial). Throws if N <= r.
vec residualsEstimatedInitial(const vec &n, const Poly &num, const Poly &den);

} // namespace tf
