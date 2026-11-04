#include "auxtf.h"

#include <cmath>
#include <complex>

#include "modeltf.h"

namespace tf {

namespace {

// The noise model's autocovariances (unit innovation variance) at lags
// 0..nLags-1, from its impulse response sigma = (num/ar)(B) impulse, the
// response run long enough to have died out: from max(nLags, minLength)
// terms, doubled while its last tenth still carries more than 1e-16 of its
// energy (a pure MA's response is exactly finite, so it stops at once; an
// AR part close to a unit root needs more than the series length). A
// non-stationary AR part (which the optimizer may visit, e.g. on an
// undifferenced series) has a response that never dies out and no exact
// likelihood to approximate, so it keeps max(nLags, minLength) terms
// instead of growing to the cap at every evaluation. Returns sigma too (the
// EML gradient needs it).
bool outsideUnitCircle(const Poly &c);
vec noiseAutocovariances(const Poly &num, const Poly &ar, arma::uword nLags, arma::uword minLength, vec &sigma) {
  arma::uword L = std::max<arma::uword>(std::max<arma::uword>(nLags, minLength), 1);
  const arma::uword cap = outsideUnitCircle(ar) ? L * 16 : L;
  for (;;) {
    vec impulse(L, arma::fill::zeros);
    impulse(0) = 1.0;
    sigma = filterSignal(num, ar, impulse);
    double total = arma::dot(sigma, sigma);
    arma::uword tail = std::max<arma::uword>(L / 10, 1);
    vec last = sigma.tail(tail);
    if (!(total > 0) || arma::dot(last, last) <= 1e-16 * total || L >= cap) break;
    L *= 2;
  }
  vec gamma = lagProducts(sigma);
  if (gamma.n_elem < nLags) gamma.resize(nLags);
  return gamma.head(nLags);
}

// True when every root of c(B) lies outside the unit circle (invertible, as
// an MA factor): the step-down (Schur-Cohn) recursion of 1 + a_1 B + ... +
// a_d B^d, a = c/c_0, keeps every reflection coefficient |k| < 1. O(d^2).
bool outsideUnitCircle(const Poly &c) {
  arma::uword d = c.n_elem;
  while (d > 1 && c(d - 1) == 0.0) --d;
  if (d <= 1) return true;
  vec a = c.head(d) / c(0);
  for (arma::uword n = d - 1; n >= 1; --n) {
    double k = a(n);
    if (!(std::fabs(k) < 1.0)) return false;
    vec b(n);
    b(0) = 1.0;
    for (arma::uword j = 1; j < n; ++j) b(j) = (a(j) - k * a(n - j)) / (1.0 - k * k);
    a = b;
  }
  return true;
}

// The exact likelihood of an MA part is the same at a non-invertible
// numerator and at its invertible reflection (each root r inside the unit
// circle replaced by 1/r), so exact ML has a mirror optimum outside the
// invertible region (e.g. NN on the Nile data: level 0.27 and its mirror
// -0.36 give the same objective, and the optimizer could end on either).
// This penalty, added to the exact objective, is exactly zero in the
// invertible region and kappa * sum (log|r|)^2 over the roots inside the unit
// circle of each noise-numerator factor that has parameters, so the
// invertible optimum is the one found (the convention stats::arima also
// returns). Roots are only computed for a factor that fails the O(d^2)
// test. `grad`, if given, gets the penalty's gradient added: d log|r| =
// Re(dr / r), dr = -(sum_j dc_j r^j) / c'(r).
double invertibilityPenalty(const ModelSpec &spec, const vec &x, double kappa, vec *grad) {
  double pen = 0.0;
  for (const Factor &fac : spec.components[0].numerator.factors) {
    if (fac.isNumeric()) continue;
    Poly c = fac.evaluate(x);
    if (outsideUnitCircle(c)) continue;
    arma::uword d = c.n_elem;
    while (d > 1 && c(d - 1) == 0.0) --d;
    if (d <= 1) continue;
    Poly cd = c.head(d);
    arma::cx_vec r = arma::roots(vec(arma::flipud(cd)));
    std::vector<arma::uword> inside;
    for (arma::uword i = 0; i < r.n_elem; ++i)
      if (std::abs(r(i)) < 1.0) {
        double lr = std::log(std::abs(r(i)));
        pen += kappa * lr * lr;
        inside.push_back(i);
      }
    if (!grad || inside.empty()) continue;
    for (int k = 0; k < (int)grad->n_elem; ++k) {
      Poly dc = fac.derivative(x, k);
      if (dc.is_zero()) continue;
      double g = 0.0;
      for (arma::uword i : inside) {
        std::complex<double> ri = r(i), num = 0.0, fp = 0.0, pw = 1.0;
        for (arma::uword j = 0; j < d; ++j) {
          num += (j < dc.n_elem ? dc(j) : 0.0) * pw;
          if (j + 1 < d) fp += (double)(j + 1) * cd(j + 1) * pw;
          pw *= ri;
        }
        std::complex<double> dr = -num / fp;
        double lr = std::log(std::abs(ri));
        g += kappa * 2.0 * lr * std::real(dr / ri);
      }
      (*grad)(k) += g;
    }
  }
  return pen;
}

// The penalty scale: a mirror root at 1/1.36 costs ~10 per observation, far
// above any likelihood difference.
double invertibilityKappa(arma::uword M) { return 100.0 * (double)M; }

} // namespace

AuxOut auxTFfun(vec x, vec y, const mat &u, const ModelSpec &spec, int back,
                const std::vector<arma::uvec> &nans, int ini,
                const Poly &DIFFoper, const mat &inicondU) {
  arma::uword N = y.n_elem;

  auto polys = evaluatePolys(spec, x);

  // --- Interpolate NaN gaps at the current parameter guess (no
  // re-estimation), with the polynomials just evaluated. This used to be
  // inlined here as its own copy of the same loop `interpolateGaps()` (in
  // modeltf.cpp) implements; now shares that one implementation instead of
  // maintaining two copies that could silently drift apart (one *had* --
  // both had an arma::uword underflow, `gapStart - 1`, for a gap with no
  // preceding observation at all; fixed once, here, by construction).
  y = interpolateGaps(y, u, polys, nans);

  arma::uword Npoly = polys.size();
  arma::uword nn = DIFFoper.n_elem;

  vec yhat(N - nn + 1, arma::fill::zeros);
  for (arma::uword i = 1; i < Npoly; ++i) {
    Poly numi = arma::conv(DIFFoper, polys[i].first);
    vec yhatt = filterSignal(numi, polys[i].second, u.col(i - 1));
    vec yhati = yhatt.subvec(nn - 1, yhatt.n_elem - 1);
    arma::uword iniOffset = inicondU.n_rows;
    yhat += yhati.subvec(iniOffset, yhati.n_elem - 1);
  }

  bool diffIsTrivial = (nn == 1 && std::fabs(DIFFoper(0) - 1.0) < 1e-14);
  vec dy = diffIsTrivial ? y : filterSignal(DIFFoper, Poly({1.0}), y);
  vec e = dy.subvec(nn - 1, dy.n_elem - 1) - yhat;

  double obj = 0.0;
  if (back > -1) {
    Poly ppoollyy = deconv(polys[0].second, DIFFoper);
    vec dfy = filterSignal(ppoollyy, Poly({1.0}), e);
    vec dfyTail = dfy.subvec(ppoollyy.n_elem, dfy.n_elem - 1);
    e = filterSignal(Poly({1.0}), polys[0].first, dfyTail);
    obj = arma::dot(e, e);
  } else {
    // Exact ML: e (length M = N-nn+1, the differenced series net of the
    // inputs) is a stationary ARMA(num, ar) series, covariance sigma^2 *
    // Gamma (Gamma the Toeplitz matrix of noiseAutocovariances()), so with
    // sigma^2 concentrated out
    //   obj = M*log(S/M) + log det Gamma + M,  S = e' inv(Gamma) e,
    // -2 log-likelihood up to a constant. (It used to take S = sum of the
    // squared prediction errors *not* divided by their variances D_t, which
    // is not the concentrated likelihood: estimates were off exact ML by
    // ~3e-3, e.g. the airline model's seasonal MA against stats::arima; now
    // they agree to ~1e-5.)
    bool arOnly = (polys[0].first.n_elem == 1 && std::fabs(polys[0].first(0) - 1.0) < 1e-14);
    Poly ar = deconv(polys[0].second, DIFFoper);
    const arma::uword M = e.n_elem;
    const double NN = (double)M;
    if (arOnly && ini == 0) {
      // No AR or MA left (e.g. "1/(1-B)" with free parameters elsewhere): e
      // is white noise.
      double S = arma::dot(e, e);
      obj = NN * std::log(S / NN) + NN;
    } else if (arOnly) {
      // Pure AR(p), p = ini: the first p values have covariance
      // sigma^2*Gamma_p, the rest are ar(B) e_t, white noise -- the exact
      // likelihood in O(M + p^2). (It used to take the presample block from
      // the series already filtered by ar(B), skip nn-1 values twice and
      // truncate the impulse response to p terms.)
      vec sigma;
      vec gamma = noiseAutocovariances(Poly({1.0}), ar, (arma::uword)ini, M, sigma);
      vec block = e.head(ini);
      vec D;
      durbinLevinsonWhiten(gamma, block, D);
      vec ef = filterSignal(ar, Poly({1.0}), e);
      vec rest = ef.tail(M - ini);
      double S = arma::dot(block / D, block) + arma::dot(rest, rest);
      obj = NN * std::log(S / NN) + arma::sum(arma::log(D)) + NN;
      e = arma::join_cols(block, rest);
    } else {
      // Whitening (the ldl-of-a-dense-M-x-M-Toeplitz-matrix step) is done
      // via Durbin-Levinson: the same (residual, variance) sequence from the
      // autocovariances alone, in O(M) memory / O(M^2) time. See tfcommon.h.
      vec sigma;
      vec gamma = noiseAutocovariances(polys[0].first, ar, M, M, sigma);
      vec ef = e;
      vec D;
      durbinLevinsonWhiten(gamma, ef, D);
      double S = arma::dot(ef / D, ef);
      obj = NN * std::log(S / NN) + arma::sum(arma::log(D)) + NN;
      e = ef;
    }
    obj += invertibilityPenalty(spec, x, invertibilityKappa(M), nullptr);
  }
  return {obj, e};
}

namespace {

// The part of the residuals both likelihoods share,
//   z_i = (c_i/d_i)(B) u_i,  c_i = DIFF*w_i     (input i, polys[i] = (w_i, d_i))
//   e0  = (DIFF y - sum_i z_i)[nn-1:],
// y with its NaN gaps filled (interpolateGaps), exactly as auxTFfun.
struct ResidualPass {
  std::vector<std::pair<Poly, Poly>> polys;
  std::vector<vec> z;
  vec e0;
  bool diffIsTrivial = true;
};

ResidualPass residualPass(const vec &x, const vec &yIn, const mat &u, const ModelSpec &spec,
                          const std::vector<arma::uvec> &nans, const Poly &DIFFoper) {
  ResidualPass f;
  const arma::uword N = yIn.n_elem, nn = DIFFoper.n_elem, M = N - nn + 1;
  f.polys = evaluatePolys(spec, x);
  const vec y = interpolateGaps(yIn, u, f.polys, nans);
  f.z.resize(f.polys.size());
  vec yhat(M, arma::fill::zeros);
  for (arma::uword i = 1; i < f.polys.size(); ++i) {
    f.z[i] = filterSignal(arma::conv(DIFFoper, f.polys[i].first), f.polys[i].second, u.col(i - 1));
    yhat += f.z[i].subvec(nn - 1, N - 1);
  }
  f.diffIsTrivial = (nn == 1 && std::fabs(DIFFoper(0) - 1.0) < 1e-14);
  vec dy = f.diffIsTrivial ? y : filterSignal(DIFFoper, Poly({1.0}), y);
  f.e0 = dy.subvec(nn - 1, dy.n_elem - 1) - yhat;
  return f;
}

// d obj / d (every polynomial coefficient), accumulated by each objective:
// the noise numerator and AR part (den_0/DIFF), each input's DIFF*w_i and
// d_i, and the coefficients' effect through the filled values.
struct CoefAdjoints {
  vec gNum0, gAr;
  std::vector<vec> gC, gD;
  GapAdjoint gaps;
  bool hasGaps = false;
};

// evaluatePolyDerivatives() for every parameter, computed once per gradient.
using PolyDerivatives = std::vector<std::vector<std::pair<Poly, Poly>>>;

PolyDerivatives allPolyDerivatives(const ModelSpec &spec, const vec &x) {
  PolyDerivatives dps(spec.nPar());
  for (int k = 0; k < spec.nPar(); ++k) dps[k] = evaluatePolyDerivatives(spec, x, k);
  return dps;
}

// The coefficient lags chainRule() actually reads: those where some
// parameter's derivative is nonzero. Only these adjoint entries are computed
// (laggedProductsAt); the others would be multiplied by zero. Multiplied-out
// seasonal factors leave most lags out ((1+aB)(1+bB24)(1+cB168): 8 of 194).
// Taken from the derivatives, not the coefficients, so a coefficient that is
// zero at x (a parameter at 0) still gets its adjoint.
struct NeededLags {
  arma::uvec num0, ar;
  std::vector<arma::uvec> c, d;
};

arma::uvec nonzeroLags(const std::vector<Poly> &ps, arma::uword n) {
  std::vector<char> mark(n, 0);
  for (const Poly &p : ps)
    for (arma::uword j = 0; j < p.n_elem && j < n; ++j)
      if (p(j) != 0.0) mark[j] = 1;
  std::vector<arma::uword> lags;
  for (arma::uword j = 0; j < n; ++j)
    if (mark[j]) lags.push_back(j);
  return arma::uvec(lags);
}

NeededLags neededLags(const PolyDerivatives &dps, const ResidualPass &f, const Poly &DIFFoper) {
  const arma::uword nn = DIFFoper.n_elem, nPoly = f.polys.size();
  NeededLags need;
  std::vector<Poly> num0, ar;
  for (const auto &dp : dps) {
    num0.push_back(dp[0].first);
    ar.push_back(deconv(dp[0].second, DIFFoper));
  }
  need.num0 = nonzeroLags(num0, f.polys[0].first.n_elem);
  need.ar = nonzeroLags(ar, f.polys[0].second.n_elem - nn + 1);
  need.c.resize(nPoly);
  need.d.resize(nPoly);
  for (arma::uword i = 1; i < nPoly; ++i) {
    std::vector<Poly> c, d;
    for (const auto &dp : dps) {
      c.push_back(arma::conv(DIFFoper, dp[i].first));
      d.push_back(dp[i].second);
    }
    need.c[i] = nonzeroLags(c, nn + f.polys[i].first.n_elem - 1);
    need.d[i] = nonzeroLags(d, f.polys[i].second.n_elem);
  }
  return need;
}

// Adds the inputs' and the filled values' part, from gE0 = d obj / d e0:
//   mu_i = adjoint of 1/d_i applied to -gE0 (padded with nn-1 zeros),
//   d obj/d c_ij = sum_t mu_t u_{t-j},  d obj/d d_ij = -sum_t mu_t z_{t-j};
// with NaN gaps, d obj/d y = adjoint of DIFF on (gE0, padded) weights
// interpolateGapsAdjoint().
void backFromE0(const vec &gE0, const ResidualPass &f, const vec &yIn, const mat &u,
                const std::vector<arma::uvec> &nans, const Poly &DIFFoper, const NeededLags &need,
                CoefAdjoints &adj) {
  const arma::uword N = yIn.n_elem, nn = DIFFoper.n_elem;
  const Poly one({1.0});
  adj.gC.resize(f.polys.size());
  adj.gD.resize(f.polys.size());
  for (arma::uword i = 1; i < f.polys.size(); ++i) {
    vec gz(N, arma::fill::zeros);
    gz.subvec(nn - 1, N - 1) = -gE0;
    vec mu = filterAdjoint(one, f.polys[i].second, gz);
    adj.gC[i] = laggedProductsAt(mu, u.col(i - 1), nn + f.polys[i].first.n_elem - 1, need.c[i]);
    adj.gD[i] = -laggedProductsAt(mu, f.z[i], f.polys[i].second.n_elem, need.d[i]);
  }
  if (!nans.empty()) {
    vec gdy(N, arma::fill::zeros);
    gdy.subvec(nn - 1, N - 1) = gE0;
    vec gy = f.diffIsTrivial ? gdy : filterAdjoint(DIFFoper, one, gdy);
    adj.gaps = interpolateGapsAdjoint(yIn, u, f.polys, nans, gy);
    adj.hasGaps = true;
  }
}

// The chain rule from the coefficient adjoints to the parameters, through
// evaluatePolyDerivatives() (ar's derivative is den_0's divided by DIFF, a
// constant polynomial; c_i's is DIFF times w_i's).
vec chainRule(const PolyDerivatives &dps, const Poly &DIFFoper, const CoefAdjoints &adj) {
  const int npar = (int)dps.size();
  vec grad(npar, arma::fill::zeros);
  for (int k = 0; k < npar; ++k) {
    const auto &dp = dps[k];
    double g = arma::dot(adj.gNum0, dp[0].first) + arma::dot(adj.gAr, deconv(dp[0].second, DIFFoper));
    for (arma::uword i = 1; i < dp.size(); ++i)
      g += arma::dot(adj.gC[i], arma::conv(DIFFoper, dp[i].first)) + arma::dot(adj.gD[i], dp[i].second);
    if (adj.hasGaps)
      for (arma::uword i = 0; i < dp.size(); ++i)
        g += arma::dot(adj.gaps.gNum[i], dp[i].first) + arma::dot(adj.gaps.gDen[i], dp[i].second);
    grad(k) = g;
  }
  return grad;
}

// Adds to gNum0/gAr the effect of the autocovariances, from Ggamma = d obj /
// d gamma_k (k < n): gamma = lagProducts(sigma), so d obj/d sigma_t = h_t =
// sum_k Ggamma_k (sigma_{t+k} + sigma_{t-k}); sigma = (num/ar)(B) impulse, so
// with mu = adjoint of 1/ar applied to h, d obj/d num_j = mu_j and
// d obj/d ar_j = -sum_t mu_t sigma_{t-j}.
void backFromAutocovariances(const vec &Ggamma, const vec &sigma, const Poly &num, const Poly &ar,
                             const NeededLags &need, CoefAdjoints &adj) {
  const arma::uword L = sigma.n_elem;
  vec h = twoSidedLagSums(Ggamma, sigma, L);
  vec mu = filterAdjoint(Poly({1.0}), ar, h);
  for (arma::uword j = 0; j < num.n_elem && j < L; ++j) adj.gNum0(j) += mu(j);
  adj.gAr -= laggedProductsAt(mu, sigma, ar.n_elem, need.ar);
}

// d obj / d gamma for obj = n*log(S/n) + log det Gamma, S = b' inv(Gamma) b
// (+ terms not involving Gamma), a = inv(Gamma) b:
//   d obj = (n/S)(-a' dGamma a) + tr(inv(Gamma) dGamma),
// with dGamma Toeplitz: a' T(c) a = sum_k c_k w_k rho_k (rho = lagProducts(a),
// w_0 = 1, w_k = 2) and tr(inv(Gamma) T(c)) = sum_k c_k w_k s_k (s the
// diagonal sums of inv(Gamma), from u = its first column, which
// toeplitzSolve() returns from the same Levinson pass as a).
vec autocovarianceAdjoint(const vec &u, const vec &a, double nOverS) {
  vec rho = lagProducts(a);
  vec s = toeplitzInverseDiagonalSumsFromFirstColumn(u);
  vec G = s - nOverS * rho;
  G.tail(G.n_elem - 1) *= 2.0;
  return G;
}

} // namespace

// The conditional residuals continue the shared part (residualPass) with
//   f   = ar(B) e0,  ar = den_0/DIFF,  r = f[L:] (L = length of ar)
//   e   = r / th(B),  th = num_0,       obj = e'e,
// each zero-initialized, exactly as auxTFfun computes them. Reverse mode:
// the adjoint of a filter b/a is the same filter run on the time-reversed
// sequence, reversed back, so from g = d obj/d e = 2e
//   lam = adjoint of 1/th applied to g        (d obj/d r)
//   d obj/d th_j = -sum_t lam_t e_{t-j}       (th(B) e = r)
//   d obj/d ar_j =  sum_t lamf_t e0_{t-j}     (lamf = lam padded with L zeros)
//   d obj/d e0   = adjoint of ar applied to lamf
// then backFromE0() (inputs, filled values) and chainRule(). A handful of
// filtering passes in all, against two per parameter for central finite
// differences.
AuxGrad auxTFgradCML(const vec &x, const vec &yIn, const mat &u, const ModelSpec &spec,
                     const std::vector<arma::uvec> &nans, const Poly &DIFFoper) {
  const Poly one({1.0});
  ResidualPass f = residualPass(x, yIn, u, spec, nans, DIFFoper);
  const vec &e0 = f.e0;
  const arma::uword M = e0.n_elem;
  Poly ar = deconv(f.polys[0].second, DIFFoper);
  const arma::uword L = ar.n_elem;
  vec r = filterSignal(ar, one, e0).subvec(L, M - 1);
  const Poly &th = f.polys[0].first;
  vec e = filterSignal(one, th, r);

  AuxGrad out;
  out.obj = arma::dot(e, e);

  const PolyDerivatives dps = allPolyDerivatives(spec, x);
  const NeededLags need = neededLags(dps, f, DIFFoper);
  CoefAdjoints adj;
  vec lam = filterAdjoint(one, th, vec(2.0 * e));
  adj.gNum0 = -laggedProductsAt(lam, e, th.n_elem, need.num0);
  vec lamf(M, arma::fill::zeros);
  lamf.subvec(L, M - 1) = lam;
  adj.gAr = laggedProductsAt(lamf, e0, L, need.ar);
  backFromE0(filterAdjoint(ar, one, lamf), f, yIn, u, nans, DIFFoper, need, adj);
  out.grad = chainRule(dps, DIFFoper, adj);
  return out;
}

// The exact objective of auxTFfun (back < 0), branch by branch, and its
// gradient: with c = M/S,
//   MA (or ARMA): S = e0' inv(Gamma) e0, a = inv(Gamma) e0 (Levinson);
//     d obj/d e0 = 2c*a, d obj/d gamma from autocovarianceAdjoint().
//   pure AR(p): S = b' inv(Gamma_p) b + rest'rest (b = e0[0:p], rest =
//     (ar(B) e0)[p:]); d obj/d e0 = 2c*(a_p padded) + 2c*(adjoint of ar on
//     rest padded), d obj/d ar_j += 2c*sum_{t>=p} rest_t e0_{t-j}, and
//     d obj/d gamma_p as above.
//   white noise: d obj/d e0 = 2c*e0.
// The autocovariances then pass to num_0/ar through the impulse response
// (backFromAutocovariances). One Levinson solve (O(M^2); it also gives the
// first column of inv(Gamma) the trace term needs) and a few lag sums (by
// FFT only for long series, over the nonzeros for a pure MA's sparse
// impulse response; see tfcommon.h): one to two evaluations of the
// objective, against two per parameter.
AuxGrad auxTFgradEML(const vec &x, const vec &yIn, const mat &u, const ModelSpec &spec,
                     const std::vector<arma::uvec> &nans, int ini, const Poly &DIFFoper,
                     bool computeObj) {
  const Poly one({1.0});
  ResidualPass f = residualPass(x, yIn, u, spec, nans, DIFFoper);
  const vec &e0 = f.e0;
  const arma::uword M = e0.n_elem;
  const double NN = (double)M;
  const Poly &num = f.polys[0].first;
  Poly ar = deconv(f.polys[0].second, DIFFoper);
  bool arOnly = (num.n_elem == 1 && std::fabs(num(0) - 1.0) < 1e-14);

  AuxGrad out;
  const PolyDerivatives dps = allPolyDerivatives(spec, x);
  const NeededLags need = neededLags(dps, f, DIFFoper);
  CoefAdjoints adj;
  adj.gNum0.zeros(num.n_elem);
  adj.gAr.zeros(ar.n_elem);
  vec gE0;
  if (arOnly && ini == 0) {
    double S = arma::dot(e0, e0);
    if (computeObj) out.obj = NN * std::log(S / NN) + NN;
    gE0 = (2.0 * NN / S) * e0;
  } else if (arOnly) {
    const arma::uword p = (arma::uword)ini;
    vec sigma;
    vec gamma = noiseAutocovariances(one, ar, p, M, sigma);
    vec b = e0.head(p);
    vec u;
    vec a = toeplitzSolve(gamma, b, &u);
    vec ef = filterSignal(ar, one, e0);
    vec restPad(M, arma::fill::zeros);
    restPad.tail(M - p) = ef.tail(M - p);
    double S = arma::dot(b, a) + arma::dot(restPad, restPad);
    double c = NN / S;
    if (computeObj) {
      vec bw = b, D;
      durbinLevinsonWhiten(gamma, bw, D);
      out.obj = NN * std::log(S / NN) + arma::sum(arma::log(D)) + NN;
    }
    gE0 = (2.0 * c) * filterAdjoint(ar, one, restPad);
    gE0.head(p) += (2.0 * c) * a;
    adj.gAr += (2.0 * c) * laggedProductsAt(restPad, e0, ar.n_elem, need.ar);
    backFromAutocovariances(autocovarianceAdjoint(u, a, c), sigma, one, ar, need, adj);
  } else {
    vec sigma;
    vec gamma = noiseAutocovariances(num, ar, M, M, sigma);
    vec u;
    vec a = toeplitzSolve(gamma, e0, &u);
    double S = arma::dot(e0, a);
    double c = NN / S;
    if (computeObj) {
      vec ef = e0, D;
      durbinLevinsonWhiten(gamma, ef, D);
      out.obj = NN * std::log(arma::dot(ef / D, ef) / NN) + arma::sum(arma::log(D)) + NN;
    }
    gE0 = (2.0 * c) * a;
    backFromAutocovariances(autocovarianceAdjoint(u, a, c), sigma, num, ar, need, adj);
  }
  backFromE0(gE0, f, yIn, u, nans, DIFFoper, need, adj);
  out.grad = chainRule(dps, DIFFoper, adj);
  double pen = invertibilityPenalty(spec, x, invertibilityKappa(M), &out.grad);
  if (computeObj) out.obj += pen;
  return out;
}

vec exactArmaForecast(const vec &w, const Poly &num, const Poly &ar, int nfor) {
  arma::uword M = w.n_elem, N = M + (arma::uword)std::max(nfor, 0);
  vec out(std::max(nfor, 0), arma::fill::zeros);
  if (nfor <= 0 || M == 0) return out;
  vec sigma;
  vec gamma = noiseAutocovariances(num, ar, N, N, sigma);
  if (!(gamma(0) > 0)) return out;
  // Durbin-Levinson: phi holds the coefficients of the predictor of x_{n+1}
  // from x_n, ..., x_1 (phi(0) multiplies x_n); the predictions are fed back
  // in, which gives the multi-step predictors.
  vec x(N, arma::fill::zeros);
  x.head(M) = w;
  vec phi(N, arma::fill::zeros), prev(N);
  double v = gamma(0);
  for (arma::uword n = 1; n < N; ++n) {
    double acc = gamma(n);
    for (arma::uword j = 0; j + 1 < n; ++j) acc -= phi(j) * gamma(n - 1 - j);
    double k = acc / v;
    prev.head(n - 1) = phi.head(n - 1);
    for (arma::uword j = 0; j + 1 < n; ++j) phi(j) = prev(j) - k * prev(n - 2 - j);
    phi(n - 1) = k;
    v *= (1.0 - k * k);
    if (!(v > 0)) v = 1e-300;
    if (n >= M) {
      double pred = 0.0;
      for (arma::uword j = 0; j < n; ++j) pred += phi(j) * x(n - 1 - j);
      x(n) = pred;
    }
  }
  return x.subvec(M, N - 1);
}

} // namespace tf
