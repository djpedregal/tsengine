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
double rootsInsidePenalty(const std::vector<Factor> &factors, const vec &x, double kappa, vec *grad) {
  double pen = 0.0;
  for (const Factor &fac : factors) {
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

double invertibilityPenalty(const ModelSpec &spec, const vec &x, double kappa, vec *grad) {
  return rootsInsidePenalty(spec.components[0].numerator.factors, x, kappa, grad);
}

// The same penalty on the noise denominator's factors that have parameters
// (the AR side; the differencing factors are numeric and skipped), zero in
// the stationary region. Outside it the exact objective is not a
// likelihood: a non-stationary AR part has no stationary autocovariances,
// noiseAutocovariances() keeps a truncated impulse response, and the
// objective computed from it has spurious minima where the residual
// variance collapses (ARIMA(1,1,1) + drift on M4 Y16171: -2 log L 337.22 at
// AR -14525, a residual variance of 1e-152, against 337.05 at the
// stationary optimum, AR -0.36), which the optimizer reached from a
// non-stationary seed and never left, with forecast intervals growing as
// AR^h. ModelSpec::stationarityWeight multiplies it (0: off).
double stationarityPenalty(const ModelSpec &spec, const vec &x, double kappa, vec *grad) {
  return rootsInsidePenalty(spec.components[0].denominator.factors, x, kappa, grad);
}

// The penalty scale: a mirror root at 1/1.36 costs ~10 per observation, far
// above any likelihood difference.
double invertibilityKappa(arma::uword M) { return 100.0 * (double)M; }

// Every factor with parameters of `factors` has its roots outside the unit
// circle (the O(d^2) Schur-Cohn test, outsideUnitCircle()).
bool factorsOutside(const std::vector<Factor> &factors, const vec &x) {
  for (const Factor &fac : factors) {
    if (fac.isNumeric()) continue;
    if (!outsideUnitCircle(fac.evaluate(x))) return false;
  }
  return true;
}

using cx = std::complex<double>;

// factoredExact(): prefixes of up to this many terms directly (see there)
const arma::uword kFactoredDirectPrefix = 8;

// e^z - 1 for complex z, accurate next to 0 (z = a + ib):
// expm1(a) cos b - 2 sin^2(b/2) + i e^a sin b
cx cexpm1(cx z) {
  const double a = z.real(), b = z.imag();
  const double s = std::sin(0.5 * b);
  return cx(std::expm1(a) * std::cos(b) - 2.0 * s * s, std::exp(a) * std::sin(b));
}

// A factor of the cascade: its polynomial (constant term 1) and the inverse
// root it is paired by (a quadratic's member with positive imaginary part).
struct CascadeFactor {
  Poly poly;
  cx root;
  bool ar = false; // a stationary AR factor (denominator side)
};

// One section delta(B)/theta(B) of the cascade (same degree r, delta_0 =
// theta_0 = 1); kind: 0 delta without AR factors, 1 only AR factors, 2 both.
struct Section {
  Poly del, the;
  int kind = 0;
};

// Inverse roots of c(B) = 1 + c_1 B + ... + c_k B^k (trailing zeros
// dropped): the roots of z^k + c_1 z^(k-1) + ... + c_k.
arma::cx_vec inverseRoots(const Poly &c) {
  arma::uword k = c.n_elem;
  while (k > 1 && c(k - 1) == 0.0) --k;
  if (k <= 1) return arma::cx_vec();
  return arma::roots(vec(c.head(k)));
}

// Real inverse roots -> factors 1 - r B, conjugate pairs -> 1 - 2 Re(r) B +
// |r|^2 B^2 (by the member with positive imaginary part; an imaginary part
// below 1e-12 |r| is rounding of a real root).
std::vector<CascadeFactor> groupFactors(const arma::cx_vec &r) {
  std::vector<CascadeFactor> f;
  for (arma::uword k = 0; k < r.n_elem; ++k) {
    const cx z = r(k);
    const double tol = 1e-12 * std::max(1.0, std::abs(z));
    if (std::fabs(z.imag()) <= tol) f.push_back({Poly({1.0, -z.real()}), cx(z.real(), 0.0)});
    else if (z.imag() > 0.0) f.push_back({Poly({1.0, -2.0 * z.real(), std::norm(z)}), z});
  }
  return f;
}

arma::uword factorsDegree(const std::vector<CascadeFactor> &f) {
  arma::uword d = 0;
  for (const CascadeFactor &x : f) d += x.poly.n_elem - 1;
  return d;
}

// The cascade's sections: each denominator factor paired with the MA factor
// (the same degree) whose root is closest, closest pairs first; what can't
// be paired goes into one last section, the products of the leftovers on
// each side (no near-cancellation to keep there). Empty when the leftovers'
// degrees differ.
std::vector<Section> pairSections(const std::vector<CascadeFactor> &dF, const std::vector<CascadeFactor> &tF) {
  const size_t nd = dF.size(), nt = tF.size();
  std::vector<bool> usedD(nd, false), usedT(nt, false);
  std::vector<Section> sec;
  // AR factors first, so that none is left over with difference factors
  // (the local AR prior needs sections of AR factors only): each with the
  // nearest MA factor of its degree, a quadratic without one with the two
  // nearest real MA factors
  for (size_t i = 0; i < nd; ++i) {
    if (!dF[i].ar) continue;
    double best = arma::datum::inf;
    size_t bj = 0;
    for (size_t j = 0; j < nt; ++j) {
      if (usedT[j] || dF[i].poly.n_elem != tF[j].poly.n_elem) continue;
      double dist = std::abs(dF[i].root - tF[j].root);
      if (dist < best) {
        best = dist;
        bj = j;
      }
    }
    if (std::isfinite(best)) {
      usedD[i] = usedT[bj] = true;
      sec.push_back({dF[i].poly, tF[bj].poly, 1});
      continue;
    }
    if (dF[i].poly.n_elem != 3) continue;
    size_t j1 = nt, j2 = nt;
    for (size_t j = 0; j < nt; ++j) {
      if (usedT[j] || tF[j].poly.n_elem != 2) continue;
      double dist = std::abs(dF[i].root - tF[j].root);
      if (j1 == nt || dist < std::abs(dF[i].root - tF[j1].root)) {
        j2 = j1;
        j1 = j;
      } else if (j2 == nt || dist < std::abs(dF[i].root - tF[j2].root)) {
        j2 = j;
      }
    }
    if (j2 == nt) continue;
    usedD[i] = usedT[j1] = usedT[j2] = true;
    sec.push_back({dF[i].poly, Poly(arma::conv(tF[j1].poly, tF[j2].poly)), 1});
  }
  for (;;) {
    double best = arma::datum::inf;
    size_t bi = 0, bj = 0;
    for (size_t i = 0; i < nd; ++i) {
      if (usedD[i]) continue;
      for (size_t j = 0; j < nt; ++j) {
        if (usedT[j] || dF[i].poly.n_elem != tF[j].poly.n_elem) continue;
        double dist = std::abs(dF[i].root - tF[j].root);
        if (dist < best) {
          best = dist;
          bi = i;
          bj = j;
        }
      }
    }
    if (!std::isfinite(best)) break;
    usedD[bi] = usedT[bj] = true;
    sec.push_back({dF[bi].poly, tF[bj].poly, dF[bi].ar ? 1 : 0});
  }
  Poly restD({1.0}), restT({1.0});
  int nAr = 0, nOther = 0;
  for (size_t i = 0; i < nd; ++i)
    if (!usedD[i]) {
      restD = arma::conv(restD, dF[i].poly);
      ++(dF[i].ar ? nAr : nOther);
    }
  for (size_t j = 0; j < nt; ++j)
    if (!usedT[j]) restT = arma::conv(restT, tF[j].poly);
  if (restD.n_elem > 1 || restT.n_elem > 1) {
    if (restD.n_elem != restT.n_elem) return {};
    sec.push_back({restD, restT, nAr == 0 ? 0 : (nOther == 0 ? 1 : 2)});
  }
  return sec;
}

// |prod_k (1 - rho_k z)|^2 / |ar(z)|^2 at the L-th roots of unity: the
// spectral density (unit innovation variance) of w ~ (Theta ma / ar) e.
vec armaSpectrum(const arma::cx_vec &rho, const Poly &ar, arma::uword L) {
  vec s(L);
  for (arma::uword m = 0; m < L; ++m) {
    const cx z = std::polar(1.0, 2.0 * arma::datum::pi * (double)m / (double)L);
    cx th = 1.0, a = 0.0, zk = 1.0;
    for (arma::uword k = 0; k < rho.n_elem; ++k) th *= 1.0 - rho(k) * z;
    for (arma::uword k = 0; k < ar.n_elem; ++k, zk *= z) a += ar(k) * zk;
    s(m) = std::norm(th) / std::norm(a);
  }
  return s;
}

} // namespace

vec noiseSeries(const vec &y, const mat &u, const std::vector<std::pair<Poly, Poly>> &polys) {
  vec n = y;
  for (arma::uword i = 1; i < polys.size() && i <= u.n_cols; ++i) n -= filterSignal(polys[i].first, polys[i].second, u.col(i - 1));
  return n;
}

arma::uword initialConditionCount(const Poly &num, const Poly &den) {
  const arma::uword len = std::max(num.n_elem, den.n_elem);
  return len > 0 ? len - 1 : 0;
}

vec residualsEstimatedInitial(const vec &n, const Poly &num, const Poly &den) {
  // den(B) n_t = num(B) e_t, t = 1..N: from a zero start e0 = (den/num)(B) n;
  // any start adds to the right-hand side an arbitrary vector at t = 1..r
  // (r = max(deg den, deg num), the terms that reach before the sample), so
  // to e0 a combination of the impulse response h of 1/num started at
  // t = 1..r. H is lower triangular with h_0 = 1 on its diagonal: full
  // column rank.
  const arma::uword N = n.n_elem;
  const arma::uword r = initialConditionCount(num, den);
  vec e0 = filterSignal(den, num, n);
  if (r == 0) return e0;
  if (N <= r)
    throw std::invalid_argument("modelTF: estimating the initial conditions needs more observations (" +
                                std::to_string(N) + ") than initial conditions (" + std::to_string(r) + ")");
  vec impulse(N, arma::fill::zeros);
  impulse(0) = 1.0;
  const vec h = filterSignal(Poly({1.0}), num, impulse);
  mat H(N, r, arma::fill::zeros);
  for (arma::uword k = 0; k < r; ++k) H.col(k).subvec(k, N - 1) = h.head(N - k);
  vec c;
  if (!arma::solve(c, H, e0) || !c.is_finite()) c = arma::pinv(H) * e0;
  return e0 - H * c;
}

double factoredMaxInverseRoot(const FactoredNoise &fn) {
  double mx = 0.0;
  if (fn.A.n_rows > 0) {
    arma::cx_vec rho;
    if (!arma::eig_gen(rho, fn.A)) return arma::datum::nan;
    mx = arma::max(arma::abs(rho));
  }
  arma::cx_vec rm = inverseRoots(fn.ma);
  if (rm.n_elem > 0) mx = std::max(mx, arma::max(arma::abs(rm)));
  return mx;
}

FactoredExactOut factoredExact(const vec &nIn, const FactoredNoise &fn, int nfor, arma::uword prefix) {
  FactoredExactOut out;
  const arma::uword qA = fn.A.n_rows;
  if (fn.A.n_cols != qA || fn.diffRoots.size() != fn.diffFactors.size()) return out;
  arma::uword d = 0; // unit roots
  for (const Poly &f : fn.diffFactors) d += f.n_elem - 1;

  // MA inverse roots (A's eigenvalues and ma's), reflected into the unit
  // disc; AR inverse roots (stationary)
  arma::cx_vec rhoA;
  if (qA > 0 && !arma::eig_gen(rhoA, fn.A)) return out;
  arma::cx_vec rho = arma::join_cols(rhoA, inverseRoots(fn.ma));
  out.maxRho = rho.n_elem > 0 ? arma::max(arma::abs(rho)) : 0.0;
  for (arma::uword k = 0; k < rho.n_elem; ++k) {
    double m = std::abs(rho(k));
    if (m > 1.0) {
      double lm = std::log(m);
      out.logOutside2 += lm * lm;
      rho(k) = 1.0 / std::conj(rho(k));
    }
  }
  Poly ar = fn.ar;
  {
    arma::uword k = ar.n_elem;
    while (k > 1 && ar(k - 1) == 0.0) --k;
    ar = ar.head(k);
  }
  arma::cx_vec phi = inverseRoots(ar);
  const double phiMax = phi.n_elem > 0 ? arma::max(arma::abs(phi)) : 0.0;
  if (!(phiMax < 1.0)) return out;
  // Common AR/MA roots cancel (the same stationary process): DT with its
  // slope at 0 has (1 - damp B) in Theta, and the local AR prior below needs
  // them apart
  {
    std::vector<bool> keepR(rho.n_elem, true), keepP(phi.n_elem, true);
    bool any = false;
    for (arma::uword m = 0; m < phi.n_elem; ++m)
      for (arma::uword k = 0; k < rho.n_elem; ++k)
        if (keepR[k] && std::abs(rho(k) - phi(m)) <= 1e-12) {
          keepR[k] = keepP[m] = false;
          any = true;
          break;
        }
    if (any) {
      std::vector<cx> r2, p2;
      for (arma::uword k = 0; k < rho.n_elem; ++k)
        if (keepR[k]) r2.push_back(rho(k));
      for (arma::uword m = 0; m < phi.n_elem; ++m)
        if (keepP[m]) p2.push_back(phi(m));
      rho = arma::cx_vec(r2);
      phi = arma::cx_vec(p2);
      ar = Poly({1.0});
      for (const CascadeFactor &f : groupFactors(phi)) ar = arma::conv(ar, f.poly);
      if (factorsDegree(groupFactors(phi)) != phi.n_elem) return out;
    }
  }
  const arma::uword q = rho.n_elem;
  const arma::uword p = phi.n_elem;
  const arma::uword dd = d + p; // degree of Delta*ar
  if (q == 0 || dd == 0) return out;

  const arma::uword T = prefix > 0 ? prefix + d : nIn.n_elem;
  if (T > nIn.n_elem || T < d + 1) return out;
  const vec nRaw = nIn.head(T);
  if (!nRaw.is_finite()) return out;
  const arma::uword M = T - d; // terms: w = Delta n

  // Delta's null space at times t0..t0+len-1: 1[, t] for the unit roots at
  // 1 (AT: two), (-1)^t at 1+B, cos/sin(l t) for each cycle (t centred and
  // scaled by T). Its least-squares fit is subtracted from n: Delta
  // annihilates it, so w and the likelihood are unchanged, but the cascade's
  // v0 no longer carries the series' level and seasonal pattern, whose
  // size (log demand ~ 10) made the smoothed shocks lose ~1e-12 -- too much
  // where z almost determines w_1 (AR part with clustered cycles: Qw ~
  // 1e-14; the criterion was irreversible in time by up to 1e-4). The
  // forecasts get the fit's extrapolation back.
  auto nullBasis = [&](arma::uword t0, arma::uword len) {
    mat B(len, d, arma::fill::zeros);
    arma::uword col = 0, ones = 0;
    for (size_t k = 0; k < fn.diffFactors.size(); ++k) {
      const Poly &f = fn.diffFactors[k];
      for (arma::uword i = 0; i < len; ++i) {
        const double t = (double)(t0 + i), s = (t - 0.5 * (double)T) / (double)T;
        if (f.n_elem == 2 && f(1) < 0) B(i, col) = std::pow(s, (double)ones);
        else if (f.n_elem == 2) B(i, col) = (t0 + i) % 2 == 0 ? 1.0 : -1.0;
        else {
          const double l = std::arg(fn.diffRoots[k]);
          B(i, col) = std::cos(l * t);
          B(i, col + 1) = std::sin(l * t);
        }
      }
      if (f.n_elem == 2 && f(1) < 0) ++ones;
      col += f.n_elem - 1;
    }
    return B;
  };
  // (any element of the null space may be subtracted: where the basis is
  // ill-conditioned -- a short series or prefix, clustered frequencies --
  // none is)
  vec nullCoef(d, arma::fill::zeros);
  {
    const mat B0 = nullBasis(0, T);
    mat Qb, Rb;
    if (T > d && arma::qr_econ(Qb, Rb, B0)) {
      const vec dg = arma::abs(Rb.diag());
      if (dg.min() > 1e-8 * dg.max()) {
        vec c;
        if (arma::solve(c, arma::trimatu(Rb), Qb.t() * nRaw, arma::solve_opts::no_approx) && c.is_finite()) nullCoef = c;
      }
    }
  }
  const vec n = nRaw - nullBasis(0, T) * nullCoef;

  // w = Delta n, by the factors one at a time
  auto wSeries = [&]() {
    vec w = n;
    for (const Poly &f : fn.diffFactors) w = filterSignal(f, Poly({1.0}), w);
    return vec(w.tail(M));
  };

  // The first k terms directly: w's autocovariances from its spectrum
  // (Theta ma in product form; enough points that the aliased tail of an
  // AR part is below rounding), Durbin-Levinson. Exact for few terms (the
  // modes need no resolving); with checkReverse also on the reversed block
  // (a stationary series' likelihood is time-reversible), failing when the
  // two differ: longer blocks with clustered modes are lost to rounding.
  auto direct = [&](arma::uword k, bool checkReverse) -> FactoredExactOut {
    FactoredExactOut o;
    o.maxRho = out.maxRho;
    o.logOutside2 = out.logOutside2;
    double need = 2.0 * (double)(q + k) + 2.0;
    if (p > 0) need = std::max(need, (double)(q + k) + 40.0 / -std::log(phiMax));
    arma::uword Lf = 1;
    while ((double)Lf < need && Lf < (1u << 22)) Lf *= 2;
    if ((double)Lf < need) return o;
    const vec gAll = arma::real(arma::ifft(arma::cx_vec(armaSpectrum(rho, ar, Lf), vec(Lf, arma::fill::zeros))));
    const vec gamma = gAll.head(k);
    const vec w = wSeries();
    auto dl = [&](vec block, double &S, double &ld) {
      vec D;
      durbinLevinsonWhiten(gamma, block, D);
      if (!D.is_finite() || arma::any(D <= 0)) return false;
      S = arma::dot(block / D, block);
      ld = arma::sum(arma::log(D));
      return std::isfinite(S) && std::isfinite(ld);
    };
    double S, ld;
    if (!dl(w.head(k), S, ld)) return o;
    const double K = (double)k;
    const double obj = K * std::log(S / K) + ld + K;
    if (checkReverse) {
      double Sr, ldr;
      if (!dl(arma::flipud(vec(w.head(k))), Sr, ldr)) return o;
      if (!(std::fabs(K * std::log(Sr / K) + ldr + K - obj) <= 1e-7 * std::max(1.0, std::fabs(obj)))) return o;
    }
    o.S = S;
    o.logdet = ld;
    o.M = k;
    o.obj = obj;
    o.ok = std::isfinite(obj);
    return o;
  };
  if (prefix > 0 && (prefix <= kFactoredDirectPrefix || prefix <= p)) return direct(prefix, false);
  if (M <= p) return out;

  // log |det W| (Vandermonde of the MA roots); coincident roots: no
  // factored form
  double ldW = 0.0;
  for (arma::uword k = 0; k < q; ++k)
    for (arma::uword l = k + 1; l < q; ++l) {
      double dist = std::abs(rho(l) - rho(k));
      if (!(dist > 1e-11)) return out;
      ldW += std::log(dist);
    }

  // The cascade e = (Delta ar / Theta ma) n: z = ar Delta n (M - p values)
  // is the MA(q) Theta ma (B) e, the shocks from z's first value back q.
  // Degrees made equal with factors of root 0: q > dd: dd factors 1 + 0B
  // and as many values prepended to n (they never enter z); dd > q: MA
  // factors 1 + 0B (their shocks never enter z: free, zero at the optimum).
  std::vector<CascadeFactor> den, num = groupFactors(rho);
  for (size_t k = 0; k < fn.diffFactors.size(); ++k) den.push_back({fn.diffFactors[k], fn.diffRoots[k]});
  for (CascadeFactor f : groupFactors(phi)) {
    f.ar = true;
    den.push_back(f);
  }
  if (factorsDegree(den) != dd || factorsDegree(num) != q) return out;
  // A real AR factor needs a real MA factor for its section (a complex AR
  // pair a complex one, or two real ones): one factor of root 0 more on
  // each side for every one missing (Theta all complex with DT)
  arma::uword extra = 0;
  if (p > 0) {
    long rA = 0, cA = 0, rM = 0, cM = 0;
    for (const CascadeFactor &f : den)
      if (f.ar) ++(f.poly.n_elem == 2 ? rA : cA);
    for (const CascadeFactor &f : num) ++(f.poly.n_elem == 2 ? rM : cM);
    if (dd > q) rM += (long)(dd - q);
    const long need = rA + 2 * std::max(0L, cA - cM) - rM;
    if (need > 0) extra = (arma::uword)need;
  }
  const arma::uword kd = (q > dd ? q - dd : 0) + extra, km = (dd > q ? dd - q : 0) + extra;
  for (arma::uword k = 0; k < kd; ++k) den.push_back({Poly({1.0, 0.0}), cx(0.0, 0.0)});
  for (arma::uword k = 0; k < km; ++k) num.push_back({Poly({1.0, 0.0}), cx(0.0, 0.0)});
  const arma::uword Qf = std::max(q, dd) + extra; // free initial outputs
  std::vector<Section> sec = pairSections(den, num);
  if (sec.empty()) return out;

  // The AR part's stationary prior, local to the cascade (see below): the
  // sections of the AR factors merged into one (ar over the MA factors
  // paired with them), last. Needs q >= p, distinct AR roots, no MA root on
  // an AR root, and no section mixing AR and difference factors; otherwise
  // the AR part goes by Ansley's conditional (further below).
  bool local = false;
  if (p > 0 && q >= p) {
    double sepAr = arma::datum::inf, sepMa = arma::datum::inf;
    for (arma::uword m = 0; m < p; ++m) {
      for (arma::uword l = m + 1; l < p; ++l) sepAr = std::min(sepAr, std::abs(phi(m) - phi(l)));
      for (arma::uword k = 0; k < q; ++k) sepMa = std::min(sepMa, std::abs(rho(k) - phi(m)));
    }
    local = sepAr > 1e-8 && sepMa > 1e-12;
    Section arSec{Poly({1.0}), Poly({1.0}), 1};
    std::vector<Section> rest;
    for (const Section &s : sec) {
      if (s.kind == 2) local = false;
      if (s.kind == 1) {
        arSec.del = arma::conv(arSec.del, s.del);
        arSec.the = arma::conv(arSec.the, s.the);
      } else {
        rest.push_back(s);
      }
    }
    if (local && arSec.del.n_elem == p + 1) {
      rest.push_back(arSec);
      sec = rest;
    } else {
      local = false;
    }
  }
  const arma::uword Tp = T + kd;
  arma::uword L = 0; // longest section (rows kept for the forecasts)
  for (const Section &s : sec) L = std::max<arma::uword>(L, s.del.n_elem - 1);
  if (Tp <= L + Qf) return out;
  mat U(Tp, Qf + 1, arma::fill::zeros);
  U.col(0).tail(T) = n;
  arma::uword cols = 1;
  std::vector<mat> tails; // each stage's last L rows (active columns), for the forecasts
  if (nfor > 0) tails.push_back(U.rows(Tp - L, Tp - 1).cols(0, 0));
  vec in(Tp);
  for (const Section &s : sec) {
    const arma::uword r = s.del.n_elem - 1;
    for (arma::uword c = 0; c < cols + r; ++c) {
      double *col = U.colptr(c);
      if (c < cols) {
        std::copy(col, col + Tp, in.memptr());
      } else {
        in.zeros();
        std::fill(col, col + Tp, 0.0);
        col[c - cols] = 1.0; // the new free initial output
      }
      for (arma::uword t = r; t < Tp; ++t) {
        double v = 0.0;
        for (arma::uword i = 0; i <= r; ++i) v += s.del(i) * in(t - i);
        for (arma::uword i = 1; i <= r; ++i) v -= s.the(i) * col[t - i];
        col[t] = v;
      }
    }
    cols += r;
    if (nfor > 0) tails.push_back(U.rows(Tp - L, Tp - 1).cols(0, cols - 1));
  }
  if (cols != Qf + 1) return out;

  // Local AR prior. The last section's input u is (theta_a/ar) e, a small
  // stationary ARMA(p, p) of the shocks: its first p values are Psi0 e_0..
  // e_{p-1} (Psi0 lower triangular Toeplitz of its psi weights) plus nu,
  // the part of the shocks before the sample, independent of them, ~ N(0,
  // C_a), C_a(i, k) = sum_{s >= 1} psi_{i+s} psi_{k+s}. So the shocks and
  // L_a^-1 nu (C_a = L_a L_a') are i.i.d. and S = min over beta of |e|^2 +
  // |L_a^-1 nu|^2: p more rows in the same least squares. Every quantity is
  // local (no tail of the whole model's psi, no conditioning on z: Ansley's
  // form below cancelled ~1e4 down to ~1e-8 with clustered cycles). The
  // section copies u's first p values into e's (existing columns) and adds
  // its p free outputs (new columns, unit impulses): nu = (I - Psi0) u_0..
  // u_{p-1} - Psi0 beta_new.
  mat Ua = U; // U, plus the nu rows when local
  if (local) {
    const Section &s = sec.back();
    const arma::uword J = 2 * p + 2 + (arma::uword)std::ceil(40.0 / -std::log(std::max(phiMax, 1e-300)));
    vec psa(J, arma::fill::zeros);
    for (arma::uword j = 0; j < J; ++j) {
      double v = j <= p ? s.the(j) : 0.0;
      for (arma::uword i = 1; i <= p && i <= j; ++i) v -= s.del(i) * psa(j - i);
      psa(j) = v;
    }
    mat Ca(p, p), Psi0(p, p, arma::fill::zeros);
    for (arma::uword i = 0; i < p; ++i)
      for (arma::uword k = i; k < p; ++k) {
        double c = 0.0;
        for (arma::uword a = i + 1, b = k + 1; b < J; ++a, ++b) c += psa(a) * psa(b);
        Ca(i, k) = Ca(k, i) = c;
        Psi0(k, i) = psa(k - i);
      }
    mat La;
    const arma::uword cb = Qf + 1 - p; // columns before the AR section
    if (arma::chol(La, Ca, "lower")) {
      mat nu(p, Qf + 1);
      const mat top = U.rows(0, p - 1);
      nu.cols(0, cb - 1) = (arma::eye(p, p) - Psi0) * top.cols(0, cb - 1);
      nu.cols(cb, Qf) = -Psi0 * top.cols(cb, Qf);
      mat nuT;
      // (first: an MA root next to an AR root makes C_a tiny and these
      // rows heavy, which Householder QR takes accurately only on top)
      if (arma::solve(nuT, arma::trimatl(La), nu, arma::solve_opts::no_approx) && nuT.is_finite())
        Ua = arma::join_cols(nuT, U);
      else
        local = false;
    } else {
      local = false;
    }
  }
  const mat V = Ua.cols(1, Qf);
  mat Qm, R;
  if (!arma::qr_econ(Qm, R, V)) return out;
  vec beta;
  if (!arma::solve(beta, arma::trimatu(R), -(Qm.t() * Ua.col(0)), arma::solve_opts::no_approx)) return out;
  const vec ehat = Ua.col(0) + V * beta;
  double S = arma::dot(ehat, ehat);

  // log det of z's covariance = log det(Phi^H Phi) - 2 log|det W|, the Gram
  // matrix of the modes over z's shocks, sum_{s<Ts} (conj(rho_k) rho_l)^s =
  // expm1(Ts w)/expm1(w), w = log of the product (accurate where the
  // product is next to 1)
  const double Ts = (double)(M - p + q);
  arma::cx_mat G(q, q);
  for (arma::uword k = 0; k < q; ++k)
    for (arma::uword l = k; l < q; ++l) {
      cx g;
      if (std::abs(rho(k)) == 0.0 || std::abs(rho(l)) == 0.0) {
        g = 1.0;
      } else {
        cx w(std::log(std::abs(rho(k))) + std::log(std::abs(rho(l))), std::arg(rho(l)) - std::arg(rho(k)));
        g = std::abs(w) == 0.0 ? cx(Ts, 0.0) : cexpm1(Ts * w) / cexpm1(w);
      }
      G(k, l) = g;
      G(l, k) = std::conj(g);
    }
  arma::cx_mat RG;
  bool gramOk = arma::chol(RG, G);
  double ldG = 0.0, rmin = arma::datum::inf, rmax = 0.0;
  for (arma::uword k = 0; gramOk && k < q; ++k) {
    const double rk = std::real(RG(k, k));
    ldG += 2.0 * std::log(rk);
    rmin = std::min(rmin, rk);
    rmax = std::max(rmax, rk);
  }
  // modes the sample doesn't resolve (a short series or prefix, roots
  // closer than ~1/T): the Gram matrix is singular to rounding and the
  // determinant lost (the diagonal of R bounds its condition from below);
  // a prefix then directly, if that is accurate
  if (!gramOk || !(rmax / rmin < 1e6)) return prefix > 0 ? direct(prefix, true) : out;
  double logdet = ldG - 2.0 * ldW;

  // Local AR prior: log det Gamma_w with the same modes. The null space of
  // (shocks, L_a^-1 nu) -> w is spanned by mode k: shocks rho_k^s, nu_i =
  // sum_m r_m phi_m^(i+1) / (rho_k - phi_m) (r_m the residues of theta_a/ar
  // at the AR roots phi_m). With det Gamma = det(N^H N) / |det N_F|^2 (N_F
  // the rows of L_a^-1 nu and of the first q - p shocks; the rest map
  // unit-triangularly), theta_a drops out:
  //   N^H N = G + F^H Kt^-1 F,  F(m, k) = 1 / (rho_k - phi_m),
  //   Kt(m, l) = 1 / (1 - phi_m conj(phi_l)) = sum_s phi_m^s conj(phi_l)^s,
  //   |det N_F|^2 = |Vand(phi)|^2 |Vand(rho)|^2 / (prod_{k,m} |rho_k -
  //   phi_m|^2 det Kt).
  // (ARMA(1,1), one value: log(1 + (phi - rho)^2 / (1 - phi^2)).) Every
  // term a Gram matrix or a product of root distances: no cancellation.
  if (local) {
    arma::cx_mat Kt(p, p), F(p, q);
    double ldV = 0.0, ldRP = 0.0;
    for (arma::uword m = 0; m < p; ++m) {
      for (arma::uword l = 0; l < p; ++l) Kt(m, l) = 1.0 / (1.0 - phi(m) * std::conj(phi(l)));
      for (arma::uword l = m + 1; l < p; ++l) ldV += std::log(std::abs(phi(m) - phi(l)));
      for (arma::uword k = 0; k < q; ++k) {
        F(m, k) = 1.0 / (rho(k) - phi(m));
        ldRP += std::log(std::abs(rho(k) - phi(m)));
      }
    }
    arma::cx_mat LK, Y, RN;
    bool ok = arma::chol(LK, Kt, "lower") && arma::solve(Y, arma::trimatl(LK), F, arma::solve_opts::no_approx) &&
              arma::chol(RN, arma::cx_mat(G + Y.t() * Y));
    if (!ok) return prefix > 0 ? direct(prefix, true) : out;
    double ldN = 0.0, ldK = 0.0;
    for (arma::uword k = 0; k < q; ++k) ldN += 2.0 * std::log(std::real(RN(k, k)));
    for (arma::uword m = 0; m < p; ++m) ldK += 2.0 * std::log(std::real(LK(m, m)));
    logdet = ldN - 2.0 * ldW - 2.0 * ldV + 2.0 * ldRP + ldK;
  }

  // The AR part (Ansley): z leaves out w_1..w_p, which given z are
  // Gaussian. w_t = sum_j psi_j e_{t-j} (psi of Theta ma / ar): the shocks
  // z shares (its first q, rows i0.. of the cascade) with weights H, plus
  // an independent part whose covariance C is a tail sum of psi products.
  // Given z the shared shocks have mean ehat_s and covariance K K' (the
  // null space's projector, K = V_s R^-1), so w_1..w_p ~ N(H ehat_s, Qw),
  // Qw = H K K' H' + C: their quadratic form and log determinant are added
  // (and beta moved to the conditional mean given them, for the forecasts).
  // psi in double-double: Theta ma's real factors multiplied out and the
  // recursion psi_j = theta_j - sum ar_i psi_{j-i} both in double-double.
  // With clustered cycles z almost determines w_1 (Qw ~ 1e-15, C ~ 1e-20:
  // the tail of psi is a residue of ~1e-10 left by terms of ~1e4), and psi
  // from the expanded coefficients in double (FFT: absolute error ~1e-10)
  // or from an impulse through the cascade (huge residues of the clustered
  // unit roots, cancelled by Delta) left C wrong by percents. Only where
  // the local prior above can't be used.
  if (p > 0 && !local) {
    const arma::uword J = q + p + 2 + (arma::uword)std::ceil(40.0 / -std::log(std::max(phiMax, 1e-300)));
    std::vector<DoubleDouble> th(1, DoubleDouble(1.0));
    for (const CascadeFactor &f : groupFactors(rho)) {
      std::vector<DoubleDouble> nx(th.size() + f.poly.n_elem - 1);
      for (size_t a = 0; a < th.size(); ++a)
        for (arma::uword b = 0; b < f.poly.n_elem; ++b) nx[a + b] = nx[a + b] + th[a] * DoubleDouble(f.poly(b));
      th = nx;
    }
    std::vector<DoubleDouble> psd(J);
    for (arma::uword j = 0; j < J; ++j) {
      DoubleDouble v = j < th.size() ? th[j] : DoubleDouble(0.0);
      for (arma::uword i = 1; i <= p && i <= j; ++i) v = v + (-(DoubleDouble(ar(i)) * psd[j - i]));
      psd[j] = v;
    }
    vec psi(J);
    for (arma::uword j = 0; j < J; ++j) psi(j) = psd[j].hi + psd[j].lo;
    mat H(p, q, arma::fill::zeros), C(p, p, arma::fill::zeros);
    for (arma::uword t = 1; t <= p; ++t)
      for (arma::uword j = 0; j < q; ++j) {
        long lag = (long)t - (long)p - 1 + (long)q - (long)j;
        if (lag >= 0 && (arma::uword)lag < J) H(t - 1, j) = psi((arma::uword)lag);
      }
    for (arma::uword t = 1; t <= p; ++t)
      for (arma::uword t2 = t; t2 <= p; ++t2) {
        double c = 0.0; // sum over lags j >= q - p + t of psi_j psi_{j + t2 - t} (psi_j = 0 for j < 0)
        const long a0 = std::max(0L, (long)q - (long)p + (long)t);
        for (arma::uword a = (arma::uword)a0, b = a + (t2 - t); b < J; ++a, ++b) c += psi(a) * psi(b);
        C(t - 1, t2 - 1) = C(t2 - 1, t - 1) = c;
      }
    const arma::uword i0 = kd + dd - q; // z's shocks: the last M - p + q rows
    const mat Vs = V.rows(i0, i0 + q - 1);
    mat K;
    if (!arma::solve(K, arma::trimatl(R.t()), Vs.t(), arma::solve_opts::no_approx)) return out; // K' = R^-T Vs'
    K = K.t();
    const mat HK = H * K;
    const mat Qw = HK * HK.t() + C;
    const vec r = wSeries().head(p) - H * ehat.subvec(i0, i0 + q - 1);
    mat RQ;
    if (!arma::chol(RQ, Qw)) return out;
    vec u;
    if (!arma::solve(u, arma::trimatl(RQ.t()), r, arma::solve_opts::no_approx)) return out;
    S += arma::dot(u, u);
    logdet += 2.0 * arma::sum(arma::log(RQ.diag()));
    if (nfor > 0) {
      const vec qr = arma::solve(arma::trimatu(RQ), u); // Qw^-1 r
      beta += arma::solve(arma::trimatu(R), K.t() * (H.t() * qr));
    }
  }

  out.S = S;
  out.logdet = logdet;
  out.M = M;
  const double Md = (double)M;
  out.obj = Md * std::log(S / Md) + logdet + Md;
  out.ok = std::isfinite(out.obj);

  // forecasts: the cascade backwards, (theta/delta) per section, from the
  // smoothed shocks (zero in the future); each stage's past is its signal
  // at the estimated beta. psi weights: the same from a unit impulse.
  if (nfor > 0 && out.ok) {
    const arma::uword K = sec.size();
    std::vector<vec> sig(K + 1); // each stage's last L values then nfor future ones
    for (arma::uword st = 0; st <= K; ++st) {
      const mat &tl = tails[st];
      vec coef(tl.n_cols);
      coef(0) = 1.0;
      if (tl.n_cols > 1) coef.tail(tl.n_cols - 1) = beta.head(tl.n_cols - 1);
      sig[st] = arma::join_cols(tl * coef, vec(nfor, arma::fill::zeros));
    }
    std::vector<vec> imp(K + 1, vec(L + nfor, arma::fill::zeros));
    imp[K](L) = 1.0;
    for (arma::uword st = K; st >= 1; --st) {
      const Section &s = sec[st - 1];
      const arma::uword r = s.del.n_elem - 1;
      for (int h = 0; h < nfor; ++h) {
        const arma::uword t = L + h;
        double v = 0.0, vi = 0.0;
        for (arma::uword i = 0; i <= r; ++i) {
          v += s.the(i) * sig[st](t - i);
          vi += s.the(i) * imp[st](t - i);
        }
        for (arma::uword i = 1; i <= r; ++i) {
          v -= s.del(i) * sig[st - 1](t - i);
          vi -= s.del(i) * imp[st - 1](t - i);
        }
        sig[st - 1](t) = v;
        imp[st - 1](t) = vi;
      }
    }
    out.forecast = sig[0].tail(nfor) + nullBasis(T, (arma::uword)nfor) * nullCoef;
    out.psi = imp[0].tail(nfor);
  }
  return out;
}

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
  vec Dout;
  if (back > -1 && spec.estimateInitial && inicondU.n_rows == 0) {
    // ModelTFOptions::estimateInitial: the residuals of the whole
    // undifferenced noise, its start estimated (residualsEstimatedInitial()).
    e = residualsEstimatedInitial(noiseSeries(y, u, polys), polys[0].first, polys[0].second);
    obj = arma::dot(e, e);
  } else if (back > -1) {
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
    // The factored form, where the model has one (ModelTFOptions::
    // factoredNoise): on the undifferenced noise, its own invertibility
    // penalty from the same accurate roots (the expanded numerator's roots
    // are not reliable there); the methods below if it fails.
    if (spec.factoredNoise && inicondU.n_rows == 0) {
      FactoredNoise fn;
      if (spec.factoredNoise(x, fn)) {
        FactoredExactOut fo = factoredExact(noiseSeries(y, u, polys), fn);
        if (fo.ok && fo.M == M)
          return {fo.obj + spec.invertibilityWeight * invertibilityKappa(M) * fo.logOutside2, e, vec()};
      }
    }
    if (spec.squareRootExact) {
      // The same likelihood by the square-root factorization (see
      // armaExactSqrt()), for covariances too ill-conditioned for
      // Durbin-Levinson (ModelTFOptions::squareRootExact).
      ArmaSqrtOut sq = armaExactSqrt(e, polys[0].first, ar);
      obj = sq.obj;
      if (sq.ok) {
        e = sq.x % arma::sqrt(sq.D);
        Dout = sq.D;
      }
    } else if (arOnly && ini == 0) {
      // No AR or MA left (e.g. "1/(1-B)" with free parameters elsewhere): e
      // is white noise.
      double S = arma::dot(e, e);
      obj = NN * std::log(S / NN) + NN;
      Dout = vec(M, arma::fill::ones);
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
      Dout = arma::join_cols(D, vec(M - ini, arma::fill::ones));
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
      Dout = D;
    }
    obj += invertibilityPenalty(spec, x, spec.invertibilityWeight * invertibilityKappa(M), nullptr);
    if (spec.stationarityWeight > 0)
      obj += stationarityPenalty(spec, x, spec.stationarityWeight * invertibilityKappa(M), nullptr);
  }
  return {obj, e, Dout};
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
  double pen = invertibilityPenalty(spec, x, spec.invertibilityWeight * invertibilityKappa(M), &out.grad);
  if (spec.stationarityWeight > 0)
    pen += stationarityPenalty(spec, x, spec.stationarityWeight * invertibilityKappa(M), &out.grad);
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

double armaExactLevinson(const vec &w, const Poly &num, const Poly &ar) {
  const arma::uword M = w.n_elem;
  if (M == 0) return arma::datum::nan;
  vec sigma;
  vec gamma = noiseAutocovariances(num, ar, M, M, sigma);
  vec ef = w, D;
  durbinLevinsonWhiten(gamma, ef, D);
  const double NN = (double)M;
  return NN * std::log(arma::dot(ef / D, ef) / NN) + arma::sum(arma::log(D)) + NN;
}

bool exactObjectivesAgree(double levinson, double squareRoot) {
  if (!std::isfinite(squareRoot)) return true;
  return std::isfinite(levinson) && std::fabs(levinson - squareRoot) <= 1e-5 * std::max(1.0, std::fabs(squareRoot));
}

bool noiseARRootsInside(const ModelSpec &spec, const vec &x) {
  if (spec.components.empty()) return false;
  return !factorsOutside(spec.components[0].denominator.factors, x);
}

ArmaSqrtOut armaExactSqrt(const vec &w, const Poly &numIn, const Poly &arIn, int nfor) {
  ArmaSqrtOut out;
  // trailing zero coefficients don't count in the orders
  arma::uword nq = numIn.n_elem, np = arIn.n_elem;
  while (nq > 1 && numIn(nq - 1) == 0.0) --nq;
  while (np > 1 && arIn(np - 1) == 0.0) --np;
  if (nq == 0 || np == 0 || arIn(0) == 0.0) return out;
  const vec num = numIn.head(nq) / arIn(0), ar = arIn.head(np) / arIn(0);
  const arma::uword q = nq - 1, p = np - 1, M = w.n_elem;
  if (M <= p) return out;

  // psi weights of num/ar, long enough for the tail sums (exactly num for a
  // pure MA): doubled while the last tenth still carries > 1e-17 of the energy
  vec psi;
  if (p == 0) {
    psi = num;
  } else {
    arma::uword L = std::max<arma::uword>(4 * (p + q) + 64, 256);
    const arma::uword cap = std::max<arma::uword>(16 * M, 1u << 16);
    for (;;) {
      vec impulse(L, arma::fill::zeros);
      impulse(0) = 1.0;
      psi = filterSignal(num, ar, impulse);
      double total = arma::dot(psi, psi);
      arma::uword tail = std::max<arma::uword>(L / 10, 1);
      vec last = psi.tail(tail);
      if (!(total > 0) || arma::dot(last, last) <= 1e-17 * total || L >= cap) break;
      L *= 2;
    }
  }
  auto psiAt = [&](long long k) { return (k >= 0 && (arma::uword)k < psi.n_elem) ? psi((arma::uword)k) : 0.0; };

  // z (Ansley): w itself for t <= p, ar(B) w after (1-based t)
  vec z(M);
  for (arma::uword t = 0; t < M; ++t) {
    if (t < p) {
      z(t) = w(t);
    } else {
      double acc = 0.0;
      for (arma::uword k = 0; k <= p; ++k) acc += ar(k) * w(t - k);
      z(t) = acc;
    }
  }

  // L in band storage, row i holding columns [i - b, i + b], b = p + q
  // (wide enough for the first p rows and for the LQ fill, which stays
  // within the lower bandwidth q of R plus the first block). Columns of xi:
  // 0..p-1 the independent part of w_1..w_p, then e_s (s = p+1-q, ..., M) at
  // column s + q - 1 (1-based s).
  const arma::uword b = p + q, W = 2 * b + 1, n = M + q;
  mat Lb(M, W, arma::fill::zeros);
  auto at = [&](arma::uword i, arma::uword j) -> double & { return Lb(i, j + b - i); };
  auto inBand = [&](arma::uword i, arma::uword j) { return j + b >= i && j <= i + b && j < n; };
  if (p > 0) {
    // covariance of the part of w_t (t = 1..p) driven by e_s, s <= p - q:
    // sum over k >= t - p + q of psi_k psi_{k + t' - t}
    mat Cu(p, p, arma::fill::zeros);
    for (arma::uword t = 1; t <= p; ++t)
      for (arma::uword t2 = t; t2 <= p; ++t2) {
        long long k0 = std::max<long long>((long long)t - (long long)p + (long long)q, 0);
        double acc = 0.0;
        for (long long k = k0; k + (long long)(t2 - t) < (long long)psi.n_elem; ++k) acc += psi((arma::uword)k) * psi((arma::uword)(k + (long long)(t2 - t)));
        Cu(t - 1, t2 - 1) = Cu(t2 - 1, t - 1) = acc;
      }
    mat C;
    if (!arma::chol(C, Cu, "lower")) {
      vec lam;
      mat V;
      arma::eig_sym(lam, V, Cu);
      lam.transform([](double v) { return v > 0 ? std::sqrt(v) : 0.0; });
      C = V * arma::diagmat(lam);
    }
    for (arma::uword t = 1; t <= p; ++t) {
      for (arma::uword j = 0; j < p; ++j) at(t - 1, j) = C(t - 1, j);
      // the overlapping innovations e_s, s = p+1-q..p, with weight psi_{t-s}
      for (long long s = (long long)p + 1 - (long long)q; s <= (long long)p; ++s)
        at(t - 1, (arma::uword)(s + (long long)q - 1)) = psiAt((long long)t - s);
    }
  }
  for (arma::uword t = p + 1; t <= M; ++t)
    for (arma::uword j = 0; j <= q; ++j) at(t - 1, t - j + q - 1) = num(j);

  // LQ by Givens rotations: zero row i's entries right of the diagonal into
  // column i; a rotation of columns (i, k) only touches rows i..i+b.
  struct Rot {
    arma::uword i, k;
    double c, s;
  };
  std::vector<Rot> rots;
  if (nfor > 0) rots.reserve(M * b);
  for (arma::uword i = 0; i < M; ++i) {
    const arma::uword kmax = std::min<arma::uword>(i + b, n - 1);
    const arma::uword rmax = std::min<arma::uword>(i + b, M - 1);
    for (arma::uword k = i + 1; k <= kmax; ++k) {
      double bik = at(i, k);
      if (bik == 0.0) continue;
      double aii = at(i, i), r = std::hypot(aii, bik);
      double c = aii / r, s = bik / r;
      for (arma::uword rr = i; rr <= rmax; ++rr) {
        double li = inBand(rr, i) ? at(rr, i) : 0.0, lk = inBand(rr, k) ? at(rr, k) : 0.0;
        if (li == 0.0 && lk == 0.0) continue;
        if (inBand(rr, i)) at(rr, i) = c * li + s * lk;
        if (inBand(rr, k)) at(rr, k) = -s * li + c * lk;
      }
      at(i, k) = 0.0;
      if (nfor > 0) rots.push_back({i, k, c, s});
    }
  }

  // R x = z (R lower banded, bandwidth b), S = |x|^2
  vec x(M), D(M);
  double logdet = 0.0;
  for (arma::uword r = 0; r < M; ++r) {
    double d = at(r, r);
    if (!(std::fabs(d) > 0) || !std::isfinite(d)) return out;
    double acc = z(r);
    for (arma::uword j = (r > b ? r - b : 0); j < r; ++j) acc -= at(r, j) * x(j);
    x(r) = acc / d;
    D(r) = d * d;
    logdet += 2.0 * std::log(std::fabs(d));
  }
  out.S = arma::dot(x, x);
  out.obj = (double)M * std::log(out.S / (double)M) + logdet + (double)M;
  out.ok = std::isfinite(out.obj);
  out.x = x;
  out.D = D;

  if (nfor > 0) {
    // E[xi | w] = Q [x; 0], Q = G_1 G_2 ... (the rotations in order), so the
    // last rotation is applied first; G acts as (v_i, v_k) <- (c v_i - s v_k,
    // s v_i + c v_k)
    vec xi(n, arma::fill::zeros);
    xi.head(M) = x;
    for (auto it = rots.rbegin(); it != rots.rend(); ++it) {
      double vi = xi(it->i), vk = xi(it->k);
      xi(it->i) = it->c * vi - it->s * vk;
      xi(it->k) = it->s * vi + it->c * vk;
    }
    // E[e_s | w] at column s + q - 1; future innovations are zero
    auto eHat = [&](long long s) {
      if (s > (long long)M) return 0.0;
      long long col = s + (long long)q - 1;
      return (col >= (long long)p && col < (long long)n) ? xi((arma::uword)col) : 0.0;
    };
    vec wf(M + (arma::uword)nfor);
    wf.head(M) = w;
    for (arma::uword h = 1; h <= (arma::uword)nfor; ++h) {
      long long t = (long long)M + (long long)h; // 1-based
      double zf = 0.0;
      for (arma::uword j = h; j <= q; ++j) zf += num(j) * eHat(t - (long long)j);
      double acc = zf;
      for (arma::uword k = 1; k <= p; ++k) acc -= ar(k) * wf((arma::uword)(t - 1 - (long long)k));
      wf(M + h - 1) = acc;
    }
    out.forecast = wf.tail((arma::uword)nfor);
  }
  return out;
}

} // namespace tf
