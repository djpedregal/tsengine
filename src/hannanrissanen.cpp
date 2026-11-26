#include "hannanrissanen.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace tf {

namespace {

// Sample autocovariances c(0..N) of x (biased estimator, divides by n),
// per the formula on PDF p. 182.
vec sampleAutocov(const vec &x, arma::uword N) {
  arma::uword n = x.n_elem;
  vec c(N + 1, arma::fill::zeros);
  for (arma::uword i = 0; i <= N; ++i) {
    double s = 0.0;
    for (arma::uword t = 0; t + i < n; ++t) s += x(t) * x(t + i);
    c(i) = s / (double)n;
  }
  return c;
}

// Innovations proxy ahat_t = w_t - sum_{j=1}^N phi(j-1)*w_{t-j}, for every
// t (0-indexed), with w_{t-j} implicitly 0 for t-j<0 -- matches the PDF's
// own "w_t=0 for t<=0" convention via filterSignal()'s existing
// zero-padding (it only accumulates terms where the index is in range).
vec longArInnovations(const vec &w, arma::uword N) {
  vec c = sampleAutocov(w, N);
  vec phi = levinsonDurbinAR(c, N);
  Poly b(N + 1);
  b(0) = 1.0;
  for (arma::uword j = 1; j <= N; ++j) b(j) = -phi(j - 1);
  return filterSignal(b, Poly({1.0}), w);
}

} // namespace

int hrDefaultLongArOrder(int n, int p, int q, const std::vector<int> &P, const std::vector<int> &Q) {
  int maxPQ = std::max(p, q);
  for (int v : P) maxPQ = std::max(maxPQ, v);
  for (int v : Q) maxPQ = std::max(maxPQ, v);
  double logn = std::log((double)std::max(n, 2));
  int fromLog = (int)std::floor(logn * logn);
  int N = std::max(fromLog, 2 * maxPQ);
  N = std::max(N, 1);
  N = std::min(N, std::max(n - 1, 1));
  return N;
}

HRResult hannanRissanen(const vec &w, const mat &u, const std::vector<HRInput> &inputs,
                         int p, int q, const std::vector<int> &P, const std::vector<int> &Q,
                         const std::vector<int> &seasonalPeriods, bool includeMean,
                         int longArOrder, bool biasCorrect) {
  if (!w.is_finite())
    throw std::invalid_argument("hannanRissanen: w must be finite (no NaN/Inf; gap-fill first)");
  arma::uword n = w.n_elem;
  if (n < 3) throw std::invalid_argument("hannanRissanen: w needs at least 3 observations");
  if (P.size() != seasonalPeriods.size() || Q.size() != seasonalPeriods.size())
    throw std::invalid_argument("hannanRissanen: P/Q must have one entry per seasonalPeriods factor");
  for (auto &in : inputs) {
    if (in.column >= u.n_cols) throw std::invalid_argument("hannanRissanen: HRInput::column out of range");
    if (u.n_rows != n) throw std::invalid_argument("hannanRissanen: u must have the same row count as w");
    if (!u.col(in.column).is_finite())
      throw std::invalid_argument("hannanRissanen: u must be finite (gap-fill first)");
  }

  HRResult res;

  // --- Step 1: long-AR innovations proxy (only if there's an MA part).
  bool needAhat = (q > 0);
  for (int v : Q)
    if (v > 0) needAhat = true;

  vec ahat;
  int N = 0;
  if (needAhat) {
    N = longArOrder > 0 ? longArOrder : hrDefaultLongArOrder((int)n, p, q, P, Q);
    ahat = longArInnovations(w, (arma::uword)N);
  }
  res.longArOrder = needAhat ? N : 0;

  // --- Step 2: linear regression for AR/MA/seasonal/input coefficients.
  // Design matrix column layout: [AR 1..p] [seasonal AR per factor]
  // [MA-proxy 1..q] [seasonal MA-proxy per factor] [input lags per
  // HRInput] [mean].
  int nSeason = (int)seasonalPeriods.size();
  std::vector<int> effLag(inputs.size());
  for (size_t k = 0; k < inputs.size(); ++k) {
    const auto &in = inputs[k];
    if (in.denOrder > 0) {
      int lagCount = in.approxLags > 0 ? in.approxLags : (in.numOrder + 4 * in.denOrder + 4);
      effLag[k] = lagCount - 1;
    } else {
      effLag[k] = in.numOrder;
    }
  }

  int m = std::max(p, q); // 0-indexed: need rows t>=m so every lagged term below is in range
  for (int i = 0; i < nSeason; ++i) {
    int s = seasonalPeriods[i];
    m = std::max(m, s * P[i]);
    m = std::max(m, s * Q[i]);
  }
  for (size_t k = 0; k < inputs.size(); ++k) m = std::max(m, effLag[k]);
  if ((arma::uword)m >= n) throw std::invalid_argument("hannanRissanen: series too short for the requested orders");

  int nCols = p + q;
  for (int i = 0; i < nSeason; ++i) nCols += P[i] + Q[i];
  for (size_t k = 0; k < inputs.size(); ++k) nCols += effLag[k] + 1;
  if (includeMean) nCols += 1;

  arma::uword nobs = n - (arma::uword)m;

  if (nCols == 0) {
    // Nothing to regress: sigma^2 is just the sample variance of the
    // usable tail of w (white noise under this (p,q)=(0,0) candidate).
    vec tail = w.subvec((arma::uword)m, n - 1);
    res.ok = true;
    res.sigma2 = arma::dot(tail, tail) / (double)nobs;
    res.nParams = 0;
    res.nobsUsed = (int)nobs;
    res.bic = std::log(res.sigma2);
    return res;
  }

  mat X(nobs, (arma::uword)nCols, arma::fill::zeros);
  vec y(nobs);
  for (arma::uword r = 0; r < nobs; ++r) {
    arma::uword t = r + (arma::uword)m; // 0-indexed row into w/u/ahat
    y(r) = w(t);
    int col = 0;
    for (int j = 1; j <= p; ++j) X(r, col++) = w(t - (arma::uword)j);
    for (int i = 0; i < nSeason; ++i) {
      int s = seasonalPeriods[i];
      for (int j = 1; j <= P[i]; ++j) X(r, col++) = w(t - (arma::uword)(s * j));
    }
    for (int j = 1; j <= q; ++j) X(r, col++) = ahat(t - (arma::uword)j);
    for (int i = 0; i < nSeason; ++i) {
      int s = seasonalPeriods[i];
      for (int j = 1; j <= Q[i]; ++j) X(r, col++) = ahat(t - (arma::uword)(s * j));
    }
    for (size_t k = 0; k < inputs.size(); ++k) {
      const auto &in = inputs[k];
      for (int lag = 0; lag <= effLag[k]; ++lag) X(r, col++) = u(t - (arma::uword)lag, in.column);
    }
    if (includeMean) X(r, col++) = 1.0;
  }

  vec beta;
  if (!arma::solve(beta, X, y)) {
    res.ok = false;
    return res;
  }

  vec resid = y - X * beta;
  double sigma2 = arma::dot(resid, resid) / (double)nobs;

  int col = 0;
  vec arCoef(p);
  for (int j = 0; j < p; ++j) arCoef(j) = beta(col++);
  std::vector<vec> sarCoef(nSeason);
  for (int i = 0; i < nSeason; ++i) {
    sarCoef[i] = vec(P[i]);
    for (int j = 0; j < P[i]; ++j) sarCoef[i](j) = beta(col++);
  }
  vec maCoef(q);
  for (int j = 0; j < q; ++j) maCoef(j) = beta(col++);
  std::vector<vec> smaCoef(nSeason);
  for (int i = 0; i < nSeason; ++i) {
    smaCoef[i] = vec(Q[i]);
    for (int j = 0; j < Q[i]; ++j) smaCoef[i](j) = beta(col++);
  }
  std::vector<vec> inputCoef(inputs.size());
  for (size_t k = 0; k < inputs.size(); ++k) {
    inputCoef[k] = vec(effLag[k] + 1);
    for (int lag = 0; lag <= effLag[k]; ++lag) inputCoef[k](lag) = beta(col++);
  }
  double meanVal = includeMean ? beta(col++) : 0.0;

  // The intercept is c = mu * (1 - sum AR) - sum MA * abar, not the mean mu
  // that the model's constant (a mean, or a drift's gain after differencing)
  // stands for: passing c as the constant evaluated every AR candidate with a
  // constant around the wrong level, by mu * sum(AR), so on series far from
  // zero those candidates lost to white noise around the mean. mu is taken
  // as the sample mean of w rather than solved from c: c / (1 - sum AR) uses
  // the additive lag set's AR sum, which is near 0 with regular and seasonal
  // AR together although the multiplicative model's (1 - sum AR)(1 - sum SAR)
  // is not, and the sample mean's own error only enters the residuals times
  // the model's AR(1), small exactly when that error is large.
  const double impliedMean = includeMean ? arma::mean(w) : 0.0;

  // --- Step 3 (optional): Zhao-Guo (1985) bias correction for the
  // *regular* AR/MA coefficients only (PDF p. 183). sigma2/BIC above
  // intentionally stay computed from the pre-correction regression
  // residuals (the base HR method's own sigma^2 -- bias in the point
  // estimates doesn't bias that residual sum of squares' validity for
  // comparing candidate orders, which is this function's primary use).
  if (biasCorrect && (p > 0 || q > 0)) {
    Poly arPolyDen(p + 1); // "(1 - arCoef_1*B - ...)", this codebase's AR-denominator convention
    arPolyDen(0) = 1.0;
    for (int j = 1; j <= p; ++j) arPolyDen(j) = -arCoef(j - 1);
    Poly maPolyNum(q + 1); // "(1 + maCoef_1*B + ...)"
    maPolyNum(0) = 1.0;
    for (int j = 1; j <= q; ++j) maPolyNum(j) = maCoef(j - 1);

    // On w minus its implied mean: the correction's regressions have no
    // intercept, and on the raw w of a series far from zero they pushed the
    // AR coefficients to (or past) the unit root, so hrUnitRootReject()
    // discarded every ARMA candidate with a constant.
    const vec wc = includeMean ? vec(w - impliedMean) : w;
    vec v = filterSignal(arPolyDen, Poly({1.0}), wc);         // v_t = wc_t - sum arCoef_j*wc_{t-j}
    vec atilde = filterSignal(Poly({1.0}), maPolyNum, v);     // atilde_t + sum maCoef_j*atilde_{t-j} = v_t
    vec eta = filterSignal(Poly({1.0}), arPolyDen, atilde);   // eta_t - sum arCoef_j*eta_{t-j} = atilde_t
    vec xi = filterSignal(Poly({1.0}), maPolyNum, atilde);    // xi_t + sum maCoef_j*xi_{t-j} = atilde_t

    int mReg = std::max(p, q);
    int nCols2 = p + q;
    if (nCols2 > 0 && (arma::uword)mReg < n) {
      arma::uword nobs2 = n - (arma::uword)mReg;
      mat X2(nobs2, (arma::uword)nCols2, arma::fill::zeros);
      vec y2(nobs2);
      for (arma::uword r = 0; r < nobs2; ++r) {
        arma::uword t = r + (arma::uword)mReg;
        y2(r) = atilde(t);
        int c2 = 0;
        for (int j = 1; j <= p; ++j) X2(r, c2++) = eta(t - (arma::uword)j);
        for (int j = 1; j <= q; ++j) X2(r, c2++) = xi(t - (arma::uword)j);
      }
      vec beta2;
      if (arma::solve(beta2, X2, y2)) {
        for (int j = 0; j < p; ++j) arCoef(j) += beta2(j);
        for (int j = 0; j < q; ++j) maCoef(j) += beta2(p + j);
      }
    }
  }

  res.ok = true;
  res.arCoef = arCoef;
  res.maCoef = maCoef;
  res.sarCoef = sarCoef;
  res.smaCoef = smaCoef;
  res.inputCoef = inputCoef;
  res.mean = meanVal;
  res.impliedMean = impliedMean;
  res.sigma2 = sigma2;
  res.nParams = nCols;
  res.nobsUsed = (int)nobs;
  res.bic = std::log(sigma2) + (double)nCols * std::log((double)nobs) / (double)nobs;
  return res;
}

HRGridResult hannanRissanenGrid(const vec &w, int maxP, int maxQ, int longArOrder) {
  if (!w.is_finite())
    throw std::invalid_argument("hannanRissanenGrid: w must be finite (no NaN/Inf; gap-fill first)");
  if (maxP < 0 || maxQ < 0) throw std::invalid_argument("hannanRissanenGrid: maxP and maxQ must be >= 0");
  const arma::uword n = w.n_elem;
  const int m = std::max(maxP, maxQ);
  if ((arma::uword)m + 3 > n) throw std::invalid_argument("hannanRissanenGrid: series too short for the orders");

  HRGridResult res;
  res.sigma2.set_size(maxP + 1, maxQ + 1);
  res.sigma2.fill(arma::datum::nan);
  res.ar.assign(maxP + 1, std::vector<vec>(maxQ + 1));
  res.ma.assign(maxP + 1, std::vector<vec>(maxQ + 1));

  vec ahat;
  if (maxQ > 0) {
    res.longArOrder = longArOrder > 0 ? longArOrder : hrDefaultLongArOrder((int)n, maxP, maxQ, {}, {});
    ahat = longArInnovations(w, (arma::uword)res.longArOrder);
  }

  // [w lags 1..maxP, ahat lags 1..maxQ] on rows t = m..n-1
  const arma::uword nobs = n - (arma::uword)m;
  mat X(nobs, (arma::uword)(maxP + maxQ));
  vec y = w.subvec((arma::uword)m, n - 1);
  for (int j = 1; j <= maxP; ++j) X.col(j - 1) = w.subvec((arma::uword)(m - j), n - 1 - (arma::uword)j);
  for (int j = 1; j <= maxQ; ++j) X.col(maxP + j - 1) = ahat.subvec((arma::uword)(m - j), n - 1 - (arma::uword)j);
  const mat G = X.t() * X;
  const vec g = X.t() * y;
  const double yy = arma::dot(y, y);
  res.nobsUsed = (int)nobs;

  // Each candidate's residual sum of squares from the cross products,
  // RSS = y'y - g_s'beta (beta solving G_s beta = g_s, symmetric positive
  // definite), O(k^3) instead of O(nobs*k) for the residuals themselves:
  // with 23 x 23 orders on 2300 observations the residuals were most of the
  // grid's time (57-80 ms -> a few ms). The subtraction loses relative
  // precision when the fit explains nearly all of y'y, so the residuals are
  // computed exactly when RSS < 1e-6 * y'y.
  for (int p = 0; p <= maxP; ++p) {
    for (int q = 0; q <= maxQ; ++q) {
      arma::uvec idx(p + q);
      for (int j = 0; j < p; ++j) idx(j) = (arma::uword)j;
      for (int j = 0; j < q; ++j) idx(p + j) = (arma::uword)(maxP + j);
      vec beta;
      double rss = yy;
      if (p + q > 0) {
        const vec gs = g.elem(idx);
        if (!arma::solve(beta, G.submat(idx, idx), gs, arma::solve_opts::likely_sympd + arma::solve_opts::no_approx))
          continue;
        if (!beta.is_finite()) continue;
        rss = yy - arma::dot(gs, beta);
        if (!(rss > 1e-6 * yy)) {
          vec resid = y - X.cols(idx) * beta;
          rss = arma::dot(resid, resid);
        }
      }
      res.sigma2(p, q) = rss / (double)nobs;
      res.ar[p][q] = p > 0 ? vec(beta.head(p)) : vec();
      res.ma[p][q] = q > 0 ? vec(beta.tail(q)) : vec();
    }
  }
  res.ok = true;
  return res;
}

} // namespace tf
