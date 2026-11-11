#include "tfcommon.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <utility>
#include <vector>

namespace tf {

namespace {

// s + e = a + b exactly
inline void twoSum(double a, double b, double &s, double &e) {
  s = a + b;
  const double z = s - a;
  e = (a - (s - z)) + (b - z);
}
// the same when |a| >= |b|
inline void quickTwoSum(double a, double b, double &s, double &e) {
  s = a + b;
  e = b - (s - a);
}
// a = hi + lo, each with at most 26 significant bits
inline void splitDouble(double a, double &hi, double &lo) {
  const double c = 134217729.0 * a; // 2^27 + 1
  hi = c - (c - a);
  lo = a - hi;
}
// p + e = a * b exactly
inline void twoProd(double a, double b, double &p, double &e) {
  p = a * b;
  double ah, al, bh, bl;
  splitDouble(a, ah, al);
  splitDouble(b, bh, bl);
  e = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
}

} // namespace

DoubleDouble operator+(const DoubleDouble &a, const DoubleDouble &b) {
  double s, e, t, f;
  twoSum(a.hi, b.hi, s, e);
  twoSum(a.lo, b.lo, t, f);
  e += t;
  quickTwoSum(s, e, s, e);
  e += f;
  DoubleDouble r;
  quickTwoSum(s, e, r.hi, r.lo);
  return r;
}

DoubleDouble operator-(const DoubleDouble &a) {
  DoubleDouble r;
  r.hi = -a.hi;
  r.lo = -a.lo;
  return r;
}

DoubleDouble operator*(const DoubleDouble &a, const DoubleDouble &b) {
  double p, e;
  twoProd(a.hi, b.hi, p, e);
  e += a.hi * b.lo + a.lo * b.hi;
  DoubleDouble r;
  quickTwoSum(p, e, r.hi, r.lo);
  return r;
}

Poly convProductAccurate(const std::vector<Poly> &factors) {
  std::vector<DoubleDouble> acc{DoubleDouble(1.0)};
  for (const Poly &f : factors) {
    if (f.n_elem == 0) continue;
    std::vector<DoubleDouble> r(acc.size() + f.n_elem - 1);
    for (size_t i = 0; i < acc.size(); ++i) {
      if (acc[i].hi == 0.0 && acc[i].lo == 0.0) continue;
      for (arma::uword j = 0; j < f.n_elem; ++j)
        if (f(j) != 0.0) r[i + j] = r[i + j] + acc[i] * DoubleDouble(f(j));
    }
    acc.swap(r);
  }
  Poly out(acc.size());
  for (size_t k = 0; k < acc.size(); ++k) out(k) = acc[k].value();
  return out;
}

Poly deconv(const Poly &a, const Poly &b) {
  arma::uword na = a.n_elem, nb = b.n_elem;
  if (nb > na) return Poly({0.0});
  arma::uword nq = na - nb + 1;
  vec q(nq, arma::fill::zeros);
  vec r = a;
  for (arma::uword i = 0; i < nq; ++i) {
    double c = r(i) / b(0);
    q(i) = c;
    for (arma::uword j = 0; j < nb; ++j) r(i + j) -= c * b(j);
  }
  return q;
}

bool anyRootModulusAbove(const Poly &p, double threshold, double lagScale) {
  const arma::uword n = p.n_elem;
  if (n < 2) return false;
  arma::uword g = 0;
  for (arma::uword j = 1; j < n; ++j)
    if (p(j) != 0.0) g = std::gcd(g, j);
  if (g == 0) return false; // p(0) z^n: every root is 0
  const double e = std::max((double)g, lagScale);
  if (g == 1 || p(0) == 0.0) {
    arma::cx_vec r = arma::roots(p);
    for (auto &c : r)
      if (std::pow(std::abs(c), e) > threshold) return true;
    return false;
  }
  Poly q((n - 1) / g + 1);
  for (arma::uword k = 0; k < q.n_elem; ++k) q(k) = p(k * g);
  arma::cx_vec w = arma::roots(q); // |w| = |z|^g
  for (auto &c : w)
    if (std::pow(std::abs(c), e / (double)g) > threshold) return true;
  return false;
}

namespace {

// Every coefficient, zeros included: the reference recursion, kept for
// inputs/outputs with NaN or Inf (see filterSignal).
vec filterSignalDense(const Poly &b, const Poly &a, const vec &x) {
  arma::uword nb = b.n_elem, na = a.n_elem, n = x.n_elem;
  double a0 = a(0);
  vec y(n, arma::fill::zeros);
  for (arma::uword i = 0; i < n; ++i) {
    double acc = 0.0;
    for (arma::uword j = 0; j < nb; ++j) {
      if (i >= j) acc += b(j) * x(i - j);
    }
    for (arma::uword j = 1; j < na; ++j) {
      if (i >= j) acc -= a(j) * y(i - j);
    }
    y(i) = acc / a0;
  }
  return y;
}

} // namespace

vec filterSignal(const Poly &b, const Poly &a, const vec &x) {
  // Only the nonzero coefficients enter the recursion: multiplied-out
  // seasonal factors are mostly zeros ((1-B)(1-B24)(1-B168) has 8 nonzero
  // coefficients out of 194), so this costs O(n * nonzeros) instead of
  // O(n * degree). The sums are the dense ones minus exact-zero terms, so
  // the result is the same -- except that 0*NaN and 0*Inf terms are NaN;
  // to propagate NaN/Inf exactly as before, x or a result that isn't finite
  // goes through the dense recursion.
  if (!x.is_finite()) return filterSignalDense(b, a, x);
  std::vector<arma::uword> lagB, lagA;
  std::vector<double> cB, cA;
  for (arma::uword j = 0; j < b.n_elem; ++j)
    if (b(j) != 0.0) { lagB.push_back(j); cB.push_back(b(j)); }
  for (arma::uword j = 1; j < a.n_elem; ++j)
    if (a(j) != 0.0) { lagA.push_back(j); cA.push_back(a(j)); }
  const size_t nb = lagB.size(), na = lagA.size();
  const arma::uword n = x.n_elem;
  const double a0 = a(0);
  arma::uword maxLag = 0;
  if (nb > 0) maxLag = lagB.back();
  if (na > 0) maxLag = std::max(maxLag, lagA.back());
  const arma::uword head = std::min(maxLag, n);
  vec y(n, arma::fill::zeros);
  const double *xp = x.memptr();
  double *yp = y.memptr();
  for (arma::uword i = 0; i < head; ++i) {
    double acc = 0.0;
    for (size_t k = 0; k < nb; ++k)
      if (i >= lagB[k]) acc += cB[k] * xp[i - lagB[k]];
    for (size_t k = 0; k < na; ++k)
      if (i >= lagA[k]) acc -= cA[k] * yp[i - lagA[k]];
    yp[i] = acc / a0;
  }
  for (arma::uword i = head; i < n; ++i) {
    double acc = 0.0;
    for (size_t k = 0; k < nb; ++k) acc += cB[k] * xp[i - lagB[k]];
    for (size_t k = 0; k < na; ++k) acc -= cA[k] * yp[i - lagA[k]];
    yp[i] = acc / a0;
  }
  if (!y.is_finite()) return filterSignalDense(b, a, x);
  return y;
}

double nanmean(const vec &x) {
  arma::uvec idx = arma::find_finite(x);
  if (idx.is_empty()) return arma::datum::nan;
  return arma::mean(x.elem(idx));
}

double nanmedian(const vec &x) {
  arma::uvec idx = arma::find_finite(x);
  if (idx.is_empty()) return arma::datum::nan;
  return arma::median(x.elem(idx));
}

double nanmax(const vec &x, arma::uword &idx) {
  arma::uvec finite = arma::find_finite(x);
  if (finite.is_empty()) {
    idx = arma::uword(-1);
    return arma::datum::nan;
  }
  vec vals = x.elem(finite);
  arma::uword localIdx = vals.index_max();
  idx = finite(localIdx);
  return vals(localIdx);
}

double nanmax(const vec &x) {
  arma::uword idx;
  return nanmax(x, idx);
}

double nansum(const vec &x) {
  arma::uvec idx = arma::find_finite(x);
  if (idx.is_empty()) return 0.0;
  return arma::sum(x.elem(idx));
}

void ldl(const mat &A, mat &L, vec &D) {
  arma::uword n = A.n_rows;
  L.eye(n, n);
  D.zeros(n);
  for (arma::uword j = 0; j < n; ++j) {
    double s = A(j, j);
    for (arma::uword k = 0; k < j; ++k) s -= L(j, k) * L(j, k) * D(k);
    D(j) = s;
    for (arma::uword i = j + 1; i < n; ++i) {
      double s2 = A(i, j);
      for (arma::uword k = 0; k < j; ++k) s2 -= L(i, k) * L(j, k) * D(k);
      L(i, j) = s2 / D(j);
    }
  }
}

void durbinLevinsonWhiten(const vec &lagCov, vec &e, vec &D) {
  arma::uword n = e.n_elem;
  D.set_size(n);
  D(0) = lagCov(0);
  if (n <= 1) return;
  // Durbin-Levinson predicts X_{k+1} from the *raw* X_1..X_k, not from
  // the residuals computed so far -- so predictions must read from an
  // untouched copy, not from `e` as it's progressively overwritten.
  vec raw = e;
  // phi[j-1] == phi_{k,j} for the current k, updated in place: the new
  // phi[i] = phi[i] - phikk * phi[k-2-i] reads phi reversed, so the pairs
  // (i, k-2-i) are updated together from their old values.
  vec phiStore(n, arma::fill::zeros);
  double *phi = phiStore.memptr(), *ep = e.memptr(), *Dp = D.memptr();
  const double *rp = raw.memptr(), *gp = lagCov.memptr();
  for (arma::uword k = 1; k < n; ++k) {
    double num = gp[k];
    for (arma::uword j = 1; j <= k - 1; ++j) num -= phi[j - 1] * gp[k - j];
    double phikk = num / Dp[k - 1];
    if (k >= 2) {
      for (arma::uword i = 0, j = k - 2; i < j; ++i, --j) {
        double pi = phi[i], pj = phi[j];
        phi[i] = pi - phikk * pj;
        phi[j] = pj - phikk * pi;
      }
      if (k % 2 == 0) phi[(k - 2) / 2] = phi[(k - 2) / 2] - phikk * phi[(k - 2) / 2];
    }
    phi[k - 1] = phikk;
    double pred = 0.0;
    for (arma::uword j = 1; j <= k; ++j) pred += phi[j - 1] * rp[k - j];
    ep[k] = rp[k] - pred;
    Dp[k] = Dp[k - 1] * (1.0 - phikk * phikk);
  }
}

vec levinsonDurbinAR(const vec &lagCov, arma::uword order) {
  if (order == 0) return vec();
  vec D(order + 1);
  D(0) = lagCov(0);
  vec phi;
  for (arma::uword k = 1; k <= order; ++k) {
    double num = lagCov(k);
    for (arma::uword j = 1; j <= k - 1; ++j) num -= phi(j - 1) * lagCov(k - j);
    double phikk = num / D(k - 1);
    vec newPhi(k);
    for (arma::uword j = 1; j <= k - 1; ++j) newPhi(j - 1) = phi(j - 1) - phikk * phi(k - 1 - j);
    newPhi(k - 1) = phikk;
    D(k) = D(k - 1) * (1.0 - phikk * phikk);
    phi = std::move(newPhi);
  }
  return phi;
}

double nancov(const vec &x) {
  arma::uvec idx = arma::find_finite(x);
  if (idx.n_elem < 2) return arma::datum::nan;
  return arma::var(x.elem(idx), 0); // 0 => normalize by N-1 (sample variance)
}

// Regularized incomplete beta function via continued fraction
// (Numerical Recipes in C, 3rd ed., sec. 6.4).
static double betacf(double a, double b, double x) {
  const int MAXIT = 200;
  const double EPS = 3.0e-16, FPMIN = 1.0e-300;
  double qab = a + b, qap = a + 1.0, qam = a - 1.0;
  double c = 1.0, d = 1.0 - qab * x / qap;
  if (std::fabs(d) < FPMIN) d = FPMIN;
  d = 1.0 / d;
  double h = d;
  for (int m = 1; m <= MAXIT; ++m) {
    double m2 = 2.0 * m;
    double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
    d = 1.0 + aa * d;
    if (std::fabs(d) < FPMIN) d = FPMIN;
    c = 1.0 + aa / c;
    if (std::fabs(c) < FPMIN) c = FPMIN;
    d = 1.0 / d;
    h *= d * c;
    aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
    d = 1.0 + aa * d;
    if (std::fabs(d) < FPMIN) d = FPMIN;
    c = 1.0 + aa / c;
    if (std::fabs(c) < FPMIN) c = FPMIN;
    d = 1.0 / d;
    double del = d * c;
    h *= del;
    if (std::fabs(del - 1.0) < EPS) break;
  }
  return h;
}

static double incompleteBeta(double a, double b, double x) {
  if (x <= 0.0) return 0.0;
  if (x >= 1.0) return 1.0;
  double lbeta = std::lgamma(a) + std::lgamma(b) - std::lgamma(a + b);
  double front = std::exp(std::log(x) * a + std::log(1.0 - x) * b - lbeta);
  if (x < (a + 1.0) / (a + b + 2.0)) {
    return front * betacf(a, b, x) / a;
  } else {
    return 1.0 - front * betacf(b, a, 1.0 - x) / b;
  }
}

double tcdf(double t, double df) {
  if (std::isnan(t)) return arma::datum::nan;
  double x = df / (df + t * t);
  double ib = incompleteBeta(df / 2.0, 0.5, x);
  return t > 0 ? 1.0 - 0.5 * ib : 0.5 * ib;
}

vec filterAdjoint(const Poly &b, const Poly &a, const vec &w) {
  return vec(arma::flipud(filterSignal(b, a, vec(arma::flipud(w)))));
}

vec laggedProducts(const vec &w, const vec &s, arma::uword n) {
  vec out(n, arma::fill::zeros);
  for (arma::uword j = 0; j < n; ++j) {
    double acc = 0.0;
    for (arma::uword t = j; t < w.n_elem && t - j < s.n_elem; ++t) acc += w(t) * s(t - j);
    out(j) = acc;
  }
  return out;
}

vec laggedProductsAt(const vec &w, const vec &s, arma::uword n, const arma::uvec &lags) {
  vec out(n, arma::fill::zeros);
  const double *wp = w.memptr(), *sp = s.memptr();
  const arma::uword nw = w.n_elem, ns = s.n_elem;
  for (arma::uword j : lags) {
    if (j >= n) continue;
    double acc = 0.0;
    for (arma::uword t = j; t < nw && t - j < ns; ++t) acc += wp[t] * sp[t - j];
    out(j) = acc;
  }
  return out;
}

namespace {

// Up to this many multiply-adds the lag sums below are computed directly:
// Armadillo's own FFT (three transforms per product) only wins beyond
// about n = 1000 for two length-n sequences (measured: n = 131 direct 0.009
// ms against 0.151 ms by FFT, n = 1024 even, n = 4096 4x slower).
constexpr double kDirectWork = 1e6;

// The smallest m >= n with no prime factor above 5: Armadillo's FFT is as
// fast per point there as at a power of two (4608 points 0.47 ms, 8192
// 0.73 ms), and the next power of two can be almost twice as long.
arma::uword fftLength(arma::uword n) {
  for (arma::uword m = std::max<arma::uword>(n, 1);; ++m) {
    arma::uword r = m;
    for (arma::uword f : {2, 3, 5})
      while (r % f == 0) r /= f;
    if (r == 1) return m;
  }
}

std::vector<arma::uword> nonzeroIndices(const vec &s) {
  std::vector<arma::uword> idx;
  for (arma::uword i = 0; i < s.n_elem; ++i)
    if (s(i) != 0.0) idx.push_back(i);
  return idx;
}

// r(k) = sum_t p(t) s(t+k), k < min(nOut, length of s), directly.
void crossLagProductsDirect(const vec &p, const vec &s, vec &r) {
  const double *pp = p.memptr(), *sp = s.memptr();
  const arma::uword np = p.n_elem, ns = s.n_elem;
  for (arma::uword k = 0; k < r.n_elem && k < ns; ++k) {
    double acc = 0.0;
    const arma::uword tEnd = std::min(np, ns - k);
    for (arma::uword t = 0; t < tEnd; ++t) acc += pp[t] * sp[t + k];
    r(k) = acc;
  }
}

} // namespace

vec lagProducts(const vec &s) {
  const arma::uword n = s.n_elem;
  vec r(n, arma::fill::zeros);
  if (n == 0) return r;
  // A sparse s (the impulse response of a pure, multiplied-out seasonal MA:
  // 8 nonzeros out of 194 for (1+aB)(1+bB24)(1+cB168)) takes O(nnz^2).
  std::vector<arma::uword> idx = nonzeroIndices(s);
  const double nnz = (double)idx.size();
  if (idx.size() < n && nnz * nnz <= 2.0 * kDirectWork) {
    for (size_t i = 0; i < idx.size(); ++i)
      for (size_t j = i; j < idx.size(); ++j) r(idx[j] - idx[i]) += s(idx[i]) * s(idx[j]);
    return r;
  }
  if ((double)n * (double)n <= 2.0 * kDirectWork) {
    crossLagProductsDirect(s, s, r);
    return r;
  }
  // One transform: the lag products are the inverse of |fft(s)|^2.
  arma::cx_vec f = arma::fft(s, fftLength(2 * n)); // no wrap-around
  for (arma::uword i = 0; i < f.n_elem; ++i) f(i) = std::norm(f(i));
  vec re = arma::real(arma::ifft(f));
  r = re.head(n);
  return r;
}

vec crossLagProducts(const vec &p, const vec &s, arma::uword nOut) {
  vec r(nOut, arma::fill::zeros);
  if (p.is_empty() || s.is_empty() || nOut == 0) return r;
  if ((double)p.n_elem * (double)std::min<arma::uword>(nOut, s.n_elem) <= kDirectWork) {
    crossLagProductsDirect(p, s, r);
    return r;
  }
  arma::uword m = fftLength(p.n_elem + s.n_elem); // no wrap-around
  arma::cx_vec full = arma::ifft(arma::conj(arma::fft(p, m)) % arma::fft(s, m));
  vec re = arma::real(full);
  arma::uword k = std::min<arma::uword>(nOut, s.n_elem);
  r.head(k) = re.head(k);
  return r;
}

vec convolveHead(const vec &a, const vec &b, arma::uword nOut) {
  vec r(nOut, arma::fill::zeros);
  if (a.is_empty() || b.is_empty() || nOut == 0) return r;
  const arma::uword na = a.n_elem, nb = b.n_elem, k = std::min<arma::uword>(nOut, na + nb - 1);
  if ((double)k * (double)std::min(na, nb) <= kDirectWork) {
    const double *ap = a.memptr(), *bp = b.memptr();
    for (arma::uword t = 0; t < k; ++t) {
      double acc = 0.0;
      const arma::uword jEnd = std::min(t, na - 1);
      for (arma::uword j = t >= nb ? t - nb + 1 : 0; j <= jEnd; ++j) acc += ap[j] * bp[t - j];
      r(t) = acc;
    }
    return r;
  }
  arma::uword m = fftLength(na + nb);
  vec re = arma::real(arma::ifft(arma::fft(a, m) % arma::fft(b, m)));
  r.head(k) = re.head(k);
  return r;
}

vec twoSidedLagSums(const vec &g, const vec &s, arma::uword nOut) {
  vec r(nOut, arma::fill::zeros);
  if (g.is_empty() || s.is_empty() || nOut == 0) return r;
  const arma::uword ng = g.n_elem, ns = s.n_elem;
  std::vector<arma::uword> idx = nonzeroIndices(s);
  if ((double)nOut * (double)idx.size() <= kDirectWork) {
    // Directly over the nonzero s(j): s(t+k) contributes at k = j-t, s(t-k)
    // at k = t-j (both at j = t, as in the definition).
    const double *gp = g.memptr();
    for (arma::uword t = 0; t < nOut; ++t) {
      double acc = 0.0;
      for (arma::uword j : idx) {
        if (j >= t && j - t < ng) acc += gp[j - t] * s(j);
        if (j <= t && t - j < ng) acc += gp[t - j] * s(j);
      }
      r(t) = acc;
    }
    return r;
  }
  // The correlation and the convolution share the transforms:
  // conj(G) S + G S = 2 Re(G) S, one product and one inverse. The
  // correlation's negative lags wrap to indices >= m - ng + 1 > nOut - 1.
  const arma::uword m = fftLength(ng + std::max(ns, nOut));
  arma::cx_vec G = arma::fft(g, m), S = arma::fft(s, m);
  for (arma::uword i = 0; i < m; ++i) S(i) *= 2.0 * G(i).real();
  vec re = arma::real(arma::ifft(S));
  arma::uword k = std::min<arma::uword>(nOut, ng + ns - 1);
  r.head(k) = re.head(k);
  return r;
}

vec toeplitzSolve(const vec &gamma, const vec &b, vec *firstCol) {
  const arma::uword n = gamma.n_elem;
  const double g0 = gamma(0);
  if (n == 1) {
    if (firstCol) *firstCol = vec({1.0 / g0});
    return b / g0;
  }
  vec r = gamma.tail(n - 1) / g0; // T/g0 has first row (1, r(0), ..., r(n-2))
  vec x(n, arma::fill::zeros), y(n, arma::fill::zeros);
  double *xp = x.memptr(), *yp = y.memptr();
  const double *rp = r.memptr();
  const double *bp = b.memptr();
  yp[0] = -rp[0];
  xp[0] = bp[0];
  double beta = 1.0, alpha = -rp[0];
  for (arma::uword k = 1; k < n; ++k) {
    beta *= (1.0 - alpha * alpha);
    double acc = 0.0;
    for (arma::uword i = 0; i < k; ++i) acc += rp[i] * xp[k - 1 - i];
    double mu = (bp[k] - acc) / beta;
    // x and y don't alias: x updates in place.
    for (arma::uword i = 0; i < k; ++i) xp[i] += mu * yp[k - 1 - i];
    xp[k] = mu;
    if (k < n - 1) {
      acc = 0.0;
      for (arma::uword i = 0; i < k; ++i) acc += rp[i] * yp[k - 1 - i];
      alpha = -(rp[k] + acc) / beta;
      // y(i) += alpha * y(k-1-i) reads y reversed: update the pairs
      // (i, k-1-i) together, from their old values.
      for (arma::uword i = 0, j = k - 1; i < j; ++i, --j) {
        double yi = yp[i], yj = yp[j];
        yp[i] = yi + alpha * yj;
        yp[j] = yj + alpha * yi;
      }
      if (k % 2 == 1) yp[k / 2] = yp[k / 2] + alpha * yp[k / 2];
      yp[k] = alpha;
    }
  }
  if (firstCol) {
    // y holds the order-(n-1) Durbin vector and beta = 1 + r'y (the last
    // update was at k = n-2; beta was updated at the top of k = n-1).
    vec u(n);
    u(0) = 1.0;
    for (arma::uword i = 1; i < n; ++i) u(i) = yp[i - 1];
    *firstCol = u / (beta * g0);
  }
  return x / g0;
}

vec toeplitzInverseDiagonalSums(const vec &gamma) {
  const arma::uword n = gamma.n_elem;
  vec e1(n, arma::fill::zeros);
  e1(0) = 1.0;
  vec u;
  toeplitzSolve(gamma, e1, &u);
  return toeplitzInverseDiagonalSumsFromFirstColumn(u);
}

vec toeplitzInverseDiagonalSumsFromFirstColumn(const vec &u) {
  const arma::uword n = u.n_elem;
  vec v(n, arma::fill::zeros);
  for (arma::uword k = 1; k < n; ++k) v(k) = u(n - k);
  // sum_{m=0}^{n-1-k} (n-k-m) c(m) c(m+k) = cross(c, d)(k), d(j) = (n-j) c(j)
  // (j = m+k): one cross product per term, and by FFT both share a single
  // inverse transform (5 transforms; it took 12).
  const vec w = arma::regspace<vec>((double)n, -1.0, 1.0);
  const vec du = w % u, dv = w % v;
  if ((double)n * (double)n > kDirectWork) {
    const arma::uword m = fftLength(2 * n);
    arma::cx_vec P = arma::conj(arma::fft(u, m)) % arma::fft(du, m) - arma::conj(arma::fft(v, m)) % arma::fft(dv, m);
    vec re = arma::real(arma::ifft(P));
    return re.head(n) / u(0);
  }
  return (crossLagProducts(u, du, n) - crossLagProducts(v, dv, n)) / u(0);
}

std::string fmtFixed(double v, int decimals) {
  if (std::isnan(v)) return "NaN";
  if (std::isinf(v)) return v > 0 ? "Inf" : "-Inf";
  std::ostringstream ss;
  ss << std::fixed << std::setprecision(decimals) << v;
  return ss.str();
}

std::string alignedTable(const std::vector<std::vector<std::string>> &rows, const std::vector<size_t> &minWidths) {
  std::vector<size_t> width(minWidths);
  for (const auto &row : rows)
    for (size_t j = 0; j < row.size(); ++j) {
      if (j >= width.size()) width.resize(j + 1, 0);
      width[j] = std::max(width[j], row[j].size() + (j == 0 ? 1 : 2));
    }
  std::ostringstream out;
  for (const auto &row : rows) {
    for (size_t j = 0; j < row.size(); ++j) {
      if (j == 0) out << std::left;
      else out << std::right;
      out << std::setw((int)width[j]) << row[j];
    }
    out << "\n";
  }
  return out.str();
}

std::string paramTable(const std::vector<std::vector<std::string>> &rows, const std::vector<size_t> &minWidths) {
  std::string t = alignedTable(rows, minWidths);
  size_t eol = t.find('\n');
  if (eol != std::string::npos) t.insert(eol + 1, "--------------------------------------------\n");
  return t;
}

} // namespace tf
