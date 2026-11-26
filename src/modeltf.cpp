#include "modeltf.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#include "auxtf.h"
#include "qnpp.h"

namespace tf {

std::vector<std::string> ordersToModelStrings(const NumericModelOrders &orders) {
  std::vector<std::string> result;
  if (orders.empty()) return result;

  // --- Component 0: the noise SARIMA order vector.
  const auto &noise = orders[0];
  if (noise.size() < 3 || (noise.size() - 3) % 4 != 0)
    throw std::invalid_argument("modelTF: noise order vector must have length 3 + 4*numSeasonalFactors "
                                "([p d q P1 D1 Q1 ... s1 ...])");
  int p = noise[0], d = noise[1], q = noise[2];
  int nSeason = (int)(noise.size() - 3) / 4;
  std::vector<int> P(nSeason), D(nSeason), Q(nSeason), s(nSeason);
  for (int k = 0; k < nSeason; ++k) {
    P[k] = noise[3 + 3 * k + 0];
    D[k] = noise[3 + 3 * k + 1];
    Q[k] = noise[3 + 3 * k + 2];
  }
  int sBase = 3 + 3 * nSeason;
  for (int k = 0; k < nSeason; ++k) s[k] = noise[sBase + k];

  std::ostringstream num, den;
  if (q > 0) {
    num << "(1";
    for (int j = 1; j <= q; ++j) num << "+ma" << j << "*B" << j;
    num << ")";
  }
  for (int k = 0; k < nSeason; ++k) {
    if (Q[k] > 0) {
      num << "(1";
      for (int j = 1; j <= Q[k]; ++j) num << "+sma" << (k + 1) << "_" << j << "*B" << (j * s[k]);
      num << ")";
    }
  }
  if (num.str().empty()) num << "1";

  if (p > 0) {
    den << "(1";
    for (int j = 1; j <= p; ++j) den << "-ar" << j << "*B" << j;
    den << ")";
  }
  for (int j = 0; j < d; ++j) den << "(1-B)";
  for (int k = 0; k < nSeason; ++k) {
    if (P[k] > 0) {
      den << "(1";
      for (int j = 1; j <= P[k]; ++j) den << "-sar" << (k + 1) << "_" << j << "*B" << (j * s[k]);
      den << ")";
    }
    for (int j = 0; j < D[k]; ++j) den << "(1-B" << s[k] << ")";
  }
  if (den.str().empty()) den << "1";

  result.push_back(num.str() + "/" + den.str());

  // --- Components 1..: transfer-function inputs, [orderNumerator orderDenominator].
  for (size_t ci = 1; ci < orders.size(); ++ci) {
    const auto &ord = orders[ci];
    if (ord.size() != 2)
      throw std::invalid_argument("modelTF: TF input order vector must be [orderNumerator orderDenominator]");
    int nb = ord[0], na = ord[1];
    if (nb < 0 || na < 0) throw std::invalid_argument("modelTF: TF input orders must be >= 0");
    std::ostringstream unum;
    unum << "(";
    for (int j = 0; j <= nb; ++j) {
      if (j > 0) unum << "+";
      unum << "u" << ci << "_b" << j;
      if (j > 0) unum << "*B" << j;
    }
    unum << ")";
    std::string comp = unum.str();
    if (na > 0) {
      std::ostringstream uden;
      uden << "(1";
      for (int j = 1; j <= na; ++j) uden << "-u" << ci << "_d" << j << "*B" << j;
      uden << ")";
      comp += "/" + uden.str();
    }
    result.push_back(comp);
  }
  return result;
}

std::vector<std::string> resolveModelInput(const ModelInput &model) {
  if (std::holds_alternative<std::vector<std::string>>(model)) return std::get<std::vector<std::string>>(model);
  return ordersToModelStrings(std::get<NumericModelOrders>(model));
}

vec arma2tsi(const Poly &ar, const Poly &ma, int n) {
  if (n <= 0) return vec();
  // The impulse response of ma/ar is ma (zero-padded to n) filtered by
  // 1/ar: the same arithmetic as filtering the impulse by ma/ar, without
  // the O(n * length(ma)) cost when `ma` is itself a long response (the
  // outlier statistics pass PI, of length n).
  vec maPadded(n, arma::fill::zeros);
  const arma::uword k = std::min<arma::uword>(ma.n_elem, (arma::uword)n);
  if (k > 0) maPadded.head(k) = ma.head(k);
  return filterSignal(Poly({1.0}), ar, maPadded);
}

// Each missing value is replaced by its one-step-ahead prediction from
// everything before it, the error there set to 0 -- the forecast the model
// makes across the gap. One pass of the noise model's recursion in
// innovations form over the whole series,
//   num(B) e_t = den(B) n_t,  n = y - sum_i (num_i/den_i)(B) u_i,
// den with the differencing; the residuals before the first deg(den)+1
// are presample (zero), as in conditional ML. This used to be computed by
// refitting the model (estimate=false) on the data before each gap and
// forecasting across it, one modelTF0 call per gap and per likelihood
// evaluation: the same values (to rounding) except for a gap within a few
// observations after the presample, where that forecast was not quite the
// model's own one-step prediction (it left a residual of 0.011 at the
// filled point in a test), and far slower with many gaps (49 gaps in an
// hourly series took 85 s, now milliseconds).
//
// A gap the recursion can't predict (fewer than deg(den) values before it)
// gets a boundary treatment instead: carried back from the first value after
// it if it starts the series, linear interpolation between its neighbours
// otherwise (the last value held if nothing follows it).
namespace {

// The one-pass interpolation, keeping what its adjoint needs.
struct GapPass {
  vec y;                    // filled
  vec n, e;                 // noise and the recursion's residuals
  std::vector<vec> zin;     // each input's contribution (index i, as polys)
  std::vector<char> predicted; // filled by the recursion (not by the boundary treatment)
};

GapPass runGapPass(const vec &yIn, const mat &u, const std::vector<std::pair<Poly, Poly>> &polys,
                   const std::vector<arma::uvec> &nans) {
  GapPass g;
  g.y = yIn;
  arma::uword N = g.y.n_elem;
  const Poly &num = polys[0].first, &den = polys[0].second;
  arma::uword p = den.n_elem - 1, q = num.n_elem - 1;

  for (auto &gap : nans) {
    arma::uword s = gap(0), last = gap(gap.n_elem - 1);
    if (s >= p && s > 0) continue;
    if (s == 0) {
      if (last + 1 < N) g.y.subvec(0, last).fill(g.y(last + 1));
      continue; // else: missing up to the end, nothing to fill from
    }
    double left = g.y(s - 1);
    double right = (last + 1 < N) ? g.y(last + 1) : left;
    double span = (double)(last - s + 2);
    for (arma::uword k = s; k <= last; ++k) g.y(k) = left + (right - left) * (double)(k - s + 1) / span;
  }

  vec inputs(N, arma::fill::zeros);
  g.zin.resize(polys.size());
  for (arma::uword i = 1; i < polys.size() && i - 1 < u.n_cols; ++i) {
    g.zin[i] = filterSignal(polys[i].first, polys[i].second, vec(u.col(i - 1).head(N)));
    inputs += g.zin[i];
  }
  g.n = g.y - inputs;
  g.e.zeros(N);
  g.predicted.assign(N, 0);
  for (arma::uword t = p; t < N; ++t) {
    double ar = 0.0, ma = 0.0;
    for (arma::uword j = 1; j <= p; ++j) ar += den(j) * g.n(t - j);
    for (arma::uword j = 1; j <= q && j <= t; ++j) ma += num(j) * g.e(t - j);
    if (!std::isfinite(g.n(t))) {
      g.n(t) = (ma - ar) / den(0);
      g.y(t) = g.n(t) + inputs(t);
      g.predicted[t] = 1;
    } else if (t > p) {
      g.e(t) = (den(0) * g.n(t) + ar - ma) / num(0);
    }
  }
  return g;
}

} // namespace

vec interpolateGaps(const vec &yIn, const mat &u, const std::vector<std::pair<Poly, Poly>> &polys,
                    const std::vector<arma::uvec> &nans) {
  if (nans.empty()) return yIn;
  return runGapPass(yIn, u, polys, nans).y;
}

// Reverse mode through runGapPass's recursion: seeded with w at the
// predicted points (y_t = n_t + inputs_t there), each predicted step
//   n_t = (sum_{j>=1} num_j e_{t-j} - sum_{j>=1} den_j n_{t-j}) / den_0
// and each residual step (observed t > p)
//   e_t = (sum_{j>=0} den_j n_{t-j} - sum_{j>=1} num_j e_{t-j}) / num_0
// is undone from the last time point back, accumulating the adjoints of
// n, e and the coefficients; an observed (or boundary-filled) n_t =
// y_t - inputs_t passes its adjoint to the inputs, whose filters are then
// undone like auxTFgradCML's.
GapAdjoint interpolateGapsAdjoint(const vec &yIn, const mat &u, const std::vector<std::pair<Poly, Poly>> &polys,
                                  const std::vector<arma::uvec> &nans, const vec &w) {
  GapAdjoint out;
  out.gNum.resize(polys.size());
  out.gDen.resize(polys.size());
  for (size_t i = 0; i < polys.size(); ++i) {
    out.gNum[i].zeros(polys[i].first.n_elem);
    out.gDen[i].zeros(polys[i].second.n_elem);
  }
  if (nans.empty()) return out;
  GapPass g = runGapPass(yIn, u, polys, nans);
  const Poly &num = polys[0].first, &den = polys[0].second;
  arma::uword N = yIn.n_elem, p = den.n_elem - 1, q = num.n_elem - 1;
  vec nb(N, arma::fill::zeros), eb(N, arma::fill::zeros), inb(N, arma::fill::zeros);
  for (arma::uword t = 0; t < N; ++t)
    if (g.predicted[t]) {
      nb(t) += w(t);
      inb(t) += w(t);
    }
  vec &gN = out.gNum[0], &gD = out.gDen[0];
  for (arma::uword t = N; t-- > p;) {
    if (g.predicted[t]) {
      double a = nb(t) / den(0);
      nb(t) = 0.0;
      if (a == 0.0) continue;
      for (arma::uword j = 1; j <= q && j <= t; ++j) {
        eb(t - j) += a * num(j);
        gN(j) += a * g.e(t - j);
      }
      for (arma::uword j = 1; j <= p; ++j) {
        nb(t - j) -= a * den(j);
        gD(j) -= a * g.n(t - j);
      }
      gD(0) -= a * g.n(t);
    } else if (t > p) {
      double b = eb(t) / num(0);
      if (b == 0.0) continue;
      for (arma::uword j = 0; j <= p; ++j) {
        nb(t - j) += b * den(j);
        gD(j) += b * g.n(t - j);
      }
      for (arma::uword j = 1; j <= q && j <= t; ++j) {
        eb(t - j) -= b * num(j);
        gN(j) -= b * g.e(t - j);
      }
      gN(0) -= b * g.e(t);
    }
  }
  for (arma::uword t = 0; t < N; ++t)
    if (!g.predicted[t]) inb(t) -= nb(t);
  for (arma::uword i = 1; i < polys.size() && i - 1 < u.n_cols; ++i) {
    vec mu = filterAdjoint(Poly({1.0}), polys[i].second, inb);
    out.gNum[i] = laggedProducts(mu, u.col(i - 1), polys[i].first.n_elem);
    out.gDen[i] = -laggedProducts(mu, g.zin[i], polys[i].second.n_elem);
  }
  return out;
}

std::vector<arma::uvec> gapRuns(const vec &y) {
  std::vector<arma::uvec> nans;
  arma::uvec miss = arma::find_nonfinite(y);
  arma::uword start = 0;
  for (arma::uword i = 1; i <= miss.n_elem; ++i) {
    if (i == miss.n_elem || miss(i) != miss(i - 1) + 1) {
      nans.push_back(miss.subvec(start, i - 1));
      start = i;
    }
  }
  return nans;
}

vec parma(const vec &xIn, const Poly &bIn, const Poly &aIn, int nofs, const vec &eIn) {
  Poly a = aIn;
  if (!a.is_empty() && std::fabs(a(0) - 1.0) < 1e-14) a = a.n_elem > 1 ? Poly(a.subvec(1, a.n_elem - 1)) : Poly();
  Poly b = bIn;
  if (!b.is_empty() && std::fabs(b(0) - 1.0) < 1e-14) b = b.n_elem > 1 ? Poly(b.subvec(1, b.n_elem - 1)) : Poly();
  if (a.is_empty()) a = Poly({0.0});
  if (b.is_empty()) b = Poly({0.0});
  int n = (int)xIn.n_elem, p = (int)a.n_elem, q = (int)b.n_elem;
  if (nofs <= 0) return vec();
  // Fewer residuals than MA lags (a short series whose conditional fit
  // loses most of it, e.g. 12 residuals of 37 monthly observations with an
  // MA of order 12 from a seasonal difference): the ones before the sample
  // are zero, as the conditional likelihood takes them (it threw before,
  // 2026-11-18).
  vec eAll = eIn;
  if ((int)eAll.n_elem < q) eAll = arma::join_cols(vec(q - (int)eAll.n_elem, arma::fill::zeros), eAll);
  vec x(n + nofs, arma::fill::zeros);
  x.subvec(0, n - 1) = xIn;
  for (int i = 1; i <= nofs; ++i) {
    vec seg = x.subvec(n + i - p - 1, n + i - 2);
    double val = -arma::dot(a, arma::flipud(seg));
    if (i <= q) {
      Poly bsub = b.subvec(i - 1, q - 1);
      vec eseg = eAll.subvec(eAll.n_elem + i - q - 1, eAll.n_elem - 1);
      val += arma::dot(bsub, arma::flipud(eseg));
    }
    x(n + i - 1) = val;
  }
  return x.subvec(n, n + nofs - 1);
}

vec parmax(const mat &xIn, const mat &b, const Poly &aIn, const Poly &cIn, const mat &nofs, const vec &eIn) {
  Poly a = aIn;
  if (!a.is_empty() && std::fabs(a(0) - 1.0) < 1e-14) a = a.n_elem > 1 ? Poly(a.subvec(1, a.n_elem - 1)) : Poly();
  Poly c = cIn;
  if (!c.is_empty() && std::fabs(c(0) - 1.0) < 1e-14) c = c.n_elem > 1 ? Poly(c.subvec(1, c.n_elem - 1)) : Poly();
  if (a.is_empty()) a = Poly({0.0});
  if (c.is_empty()) c = Poly({0.0});
  int n = (int)xIn.n_rows;
  int Nu = (int)xIn.n_cols - 1;
  int nfor = (int)nofs.n_rows;
  int p = (int)a.n_elem, q = (int)c.n_elem;
  int border = Nu > 0 ? (int)b.n_cols : 0;
  if (nfor <= 0) return vec();
  // fewer residuals than MA lags: zeros before the sample, as in parma()
  vec eAll = eIn;
  if ((int)eAll.n_elem < q) eAll = arma::join_cols(vec(q - (int)eAll.n_elem, arma::fill::zeros), eAll);
  mat x(n + nfor, Nu + 1, arma::fill::zeros);
  x.rows(0, n - 1) = xIn;
  if (Nu > 0) x.submat(n, 1, n + nfor - 1, Nu) = nofs;
  for (int i = 1; i <= nfor; ++i) {
    vec seg = x.col(0).subvec(n + i - p - 1, n + i - 2);
    double val = -arma::dot(a, arma::flipud(seg));
    for (int k = 1; k <= Nu; ++k) {
      vec xseg = x.col(k).subvec(n + i - border, n + i - 1);
      Poly brow = b.row(k - 1).t();
      val += arma::dot(brow, arma::flipud(xseg));
    }
    if (i <= q) {
      Poly csub = c.subvec(i - 1, q - 1);
      vec eseg = eAll.subvec(eAll.n_elem + i - q - 1, eAll.n_elem - 1);
      val += arma::dot(csub, arma::flipud(eseg));
    }
    x(n + i - 1, 0) = val;
  }
  return x.col(0).subvec(n, n + nfor - 1);
}

namespace {

vec fullOutlier(const vec &outlierIn) {
  static const vec ooutlier = {0, 1, 1, 1, 1, 0.7, 3};
  vec out = ooutlier;
  arma::uword n = std::min<arma::uword>(outlierIn.n_elem, 7);
  if (n > 0) out.subvec(0, n - 1) = outlierIn.subvec(0, n - 1);
  return out;
}

std::string fmtNum(double v, int prec = 6) {
  std::ostringstream ss;
  ss << std::setprecision(prec) << v;
  return ss.str();
}

struct ObjContext {
  const ModelSpec *spec;
  const vec *y;
  const mat *u;
  int back;
  const std::vector<arma::uvec> *nans;
  int ini;
  const Poly *diffOp;
  const mat *inicondU;
  bool analytic; // TFCallArgs::analyticGradient
  const arma::uvec *constCode = nullptr; // qnpp's constPar codes (1: fixed), if any
};

double objFunImpl(vec &x, void *inputs) {
  auto *c = (ObjContext *)inputs;
  return auxTFfun(x, *c->y, *c->u, *c->spec, c->back, *c->nans, c->ini, *c->diffOp, *c->inicondU).obj;
}

vec gradFunImpl(vec &x, void *inputs, double /*obj0*/, int &nFuns) {
  auto *c = (ObjContext *)inputs;
  if (c->analytic && c->inicondU->is_empty()) {
    // (with estimated initial conditions the conditional objective has no
    // analytic gradient: central differences below)
    if (c->back == 0 && !c->spec->estimateInitial) {
      nFuns += 2; // about the cost of two evaluations
      return auxTFgradCML(x, *c->y, *c->u, *c->spec, *c->nans, *c->diffOp).grad;
    }
    // (the square-root and factored exact likelihoods have no analytic
    // gradient: central differences below)
    if (c->back < 0 && !c->spec->squareRootExact && !c->spec->factoredNoise) {
      nFuns += 2;
      return auxTFgradEML(x, *c->y, *c->u, *c->spec, *c->nans, c->ini, *c->diffOp, false).grad;
    }
  }
  // The square-root path's differences count as one analytic gradient
  // (2): trustRegion adds the cumulative count after every gradient (see
  // the known issue in qnpp), so 2*n per gradient stopped those fits at
  // "max function evaluations" after ~40 gradients for 13 parameters.
  const bool sqrtPath = c->back < 0 && (c->spec->squareRootExact || c->spec->factoredNoise);
  arma::uword n = x.n_elem;
  vec g(n, arma::fill::zeros);
  // (the factored likelihood with an AR part needed 1e-4 while it took the
  // AR part by Ansley's conditional; its local prior is smooth at 1e-6)
  const double rel = 1e-6;
  for (arma::uword i = 0; i < n; ++i) {
    // a fixed parameter's gradient is zeroed by the optimizer anyway
    if (c->constCode && i < c->constCode->n_elem && (*c->constCode)(i) == 1) continue;
    double h = std::max(rel, rel * std::fabs(x(i)));
    double xi = x(i);
    x(i) = xi + h;
    double fp = objFunImpl(x, inputs);
    x(i) = xi - h;
    double fm = objFunImpl(x, inputs);
    x(i) = xi;
    if (!sqrtPath) nFuns += 2;
    g(i) = (fp - fm) / (2 * h);
  }
  if (sqrtPath) nFuns += 2;
  return g;
}

const char *optimizerName(OptimizerMethod m) {
  switch (m) {
    case OptimizerMethod::TrustRegion: return "trustRegion";
    case OptimizerMethod::Armijo: return "quasiNewton (backtracking-Armijo line search)";
    case OptimizerMethod::Fletcher: return "quasiNewton (Fletcher line search)";
  }
  return "unknown";
}

// Runs whichever qnpp local solver `method` selects and hands back the
// parameter-covariance building block as an *inverse* Hessian either way
// -- quasiNewton already tracks iHess directly (its BFGS update works on
// the inverse), while trustRegion tracks the direct Hessian, so that one
// needs a pinv() here to match. Also hands back qnpp::stopCriteria's flag
// and the objective's gradient at the returned `par`, both from whichever
// solver actually ran (see stopCriteria's doc comment in qnpp.h for the
// flag codes).
// `constCode`/`constBounds` are qnpp's constPar/parConstraints (empty =
// unconstrained); a fresh copy of constCode goes to each call, since qnpp
// may rewrite it in place.
// TrustRegion only: `hess0` is the starting Hessian (empty = qnpp's
// identity start) and `hessOut`, if given, gets the final direct Hessian.
double runOptimizer(OptimizerMethod method, ObjContext &ctx, vec &par, mat &iH, int &flag, vec &gradOut,
                    const arma::uvec &constCode, const mat &constBounds, const mat &hess0 = mat(),
                    mat *hessOut = nullptr) {
  double objNew;
  vec gradNew;
  arma::uvec code = constCode;
  arma::uvec *codePtr = code.is_empty() ? nullptr : &code;
  if (method == OptimizerMethod::TrustRegion) {
    mat hess;
    flag = qnpp::trustRegion(objFunImpl, gradFunImpl, par, &ctx, objNew, gradNew, hess, false,
                             qnpp::TrustRegionSubproblem::Subspace, codePtr, constBounds, hess0);
    iH = arma::pinv(hess);
    if (hessOut) *hessOut = hess;
  } else {
    mat iHess;
    auto lineSearch = (method == OptimizerMethod::Armijo) ? qnpp::LineSearchMethod::Backtracking
                                                           : qnpp::LineSearchMethod::Fletcher;
    flag = qnpp::quasiNewton(objFunImpl, gradFunImpl, par, &ctx, objNew, gradNew, iHess, false, lineSearch,
                             codePtr, constBounds);
    iH = iHess;
  }
  gradOut = gradNew;
  return objNew;
}

// The inverse Hessian of the objective at `par` for covpar: central
// differences of the gradient (gradFunImpl, so analytic unless
// TFCallArgs::analyticGradient is off), over the parameters the optimizer
// was free to move (constCode != 1; a held parameter's row and column are
// zero here and NaN in covpar). The optimizer's own BFGS approximation only
// knows the directions its steps explored: a short run (a good start, or
// the exact stage seeded by the conditional one) left some standard errors
// 2-5 times off (an airline model with four outliers: 0.163 for ma1
// against 0.100), which is why refits used to avoid warm starts. Costs two
// gradients per free parameter. Falls back to `bfgsIH` when the result is
// not finite or not positive definite (e.g. the optimizer stopped short of
// a minimum).
mat observedInverseHessian(ObjContext &ctx, const vec &par, const arma::uvec &constCode, const mat &bfgsIH) {
  const arma::uword n = par.n_elem;
  std::vector<arma::uword> freeIdx;
  for (arma::uword i = 0; i < n; ++i)
    if (constCode.is_empty() || constCode(i) != 1) freeIdx.push_back(i);
  const arma::uvec fr(freeIdx);
  if (fr.is_empty()) return bfgsIH;
  mat H(fr.n_elem, fr.n_elem);
  int nFuns = 0;
  for (arma::uword k = 0; k < fr.n_elem; ++k) {
    const arma::uword i = fr(k);
    const double h = (ctx.analytic ? 1e-5 : 1e-4) * std::max(1.0, std::fabs(par(i)));
    vec xp = par, xm = par;
    xp(i) += h;
    xm(i) -= h;
    vec gp = gradFunImpl(xp, &ctx, 0.0, nFuns), gm = gradFunImpl(xm, &ctx, 0.0, nFuns);
    H.col(k) = (gp.elem(fr) - gm.elem(fr)) / (2.0 * h);
  }
  H = 0.5 * (H + H.t());
  mat R;
  if (!H.is_finite() || !arma::chol(R, H)) return bfgsIH;
  mat iH(n, n, arma::fill::zeros);
  iH(fr, fr) = arma::inv_sympd(H);
  return iH;
}

// Text label for qnpp::stopCriteria's flag codes (see qnpp.h), for the
// report table's "Convergence:" line. trustRegion's flag 6 means the
// trust region collapsed rather than "objective failed to decrease" (see
// trustRegion's own doc comment in qnpp.h), but both are the same kind of
// stall, so both map to "non-convergence" here.
const char *convergenceLabel(int flag) {
  switch (flag) {
    case 1: return "gradient";
    case 2: return "function";
    case 3: return "parameters";
    case 4: return "max iterations";
    case 5: return "max function evaluations";
    case 6: return "non-convergence";
    case 7: return "non-convergence (objective is NaN)";
  }
  return "n/a";
}

// Starting values for constant inputs, used when no par0 is given: an input
// whose model is a single free gain (numerator one parameter at B^0, no
// lags, numeric denominator 1) and whose column differences, under the
// noise's differencing operator, to a nonzero constant k -- a mean (a
// column of ones, no differences) or a drift (the time index, one
// difference). Its gain starts at mean(DIFF y)/k, the noise having zero
// mean after differencing; the other inputs are ignored. The generic -0.1
// is on the wrong scale for a constant: CML from there could stall far from
// the optimum (e.g. an AR(1) with mean ~900), and EML then took 10-20 times
// longer to recover.
void seedConstantInputs(const ModelSpec &spec, const vec &y, const mat &u, vec &par0) {
  const Poly &diffOp = spec.diffOperator;
  arma::uword nn = diffOp.n_elem;
  arma::uword ly = std::min<arma::uword>(y.n_elem, u.n_rows);
  if (ly <= nn) return;
  vec dy = filterSignal(diffOp, Poly({1.0}), y.head(ly)).tail(ly - nn + 1);
  vec dyFinite = dy.elem(arma::find_finite(dy));
  if (dyFinite.is_empty()) return;
  double meanDy = arma::mean(dyFinite);
  for (size_t i = 1; i < spec.components.size() && i - 1 < u.n_cols; ++i) {
    const ComponentSpec &comp = spec.components[i];
    if (comp.numerator.factors.size() != 1 || comp.numerator.factors[0].terms.size() != 1) continue;
    const Term &t = comp.numerator.factors[0].terms[0];
    if (!t.isParam || t.exprFn || t.power != 0 || t.paramIndex < 0) continue;
    Poly den = comp.denominator.evaluate(par0);
    if (den.n_elem != 1 || den(0) == 0.0) continue;
    vec du = filterSignal(diffOp, Poly({1.0}), u.col(i - 1).head(ly)).tail(ly - nn + 1);
    if (!du.is_finite()) continue;
    double k = arma::mean(du);
    if (std::fabs(k) < 1e-12 || arma::max(arma::abs(du - k)) > 1e-8 * std::max(1.0, std::fabs(k))) continue;
    par0(t.paramIndex) = meanDy / k * den(0) / t.coef;
  }
}

} // namespace

TFResult modelTF0(const TFCallArgs &argsIn) {
  TFCallArgs args = argsIn;
  vec y = args.y;
  mat u = args.u;
  arma::uword ly = y.n_elem;
  int Nu = (int)u.n_cols;
  int NuIni = Nu;
  std::vector<std::string> model = args.model;

  vec outlierVec = fullOutlier(args.outlier);

  ModelSpec spec = parseModel(model);
  spec.invertibilityWeight = args.invertibilityWeight;
  spec.stationarityWeight = args.stationarityWeight;
  spec.squareRootExact = args.squareRootExact;
  spec.factoredNoise = args.factoredNoise;
  spec.estimateInitial = args.estimateInitial;
  // (outlier detection maps the conditional residuals to observations by
  // the differenced sample's alignment, which estimated initial conditions
  // don't keep)
  if (args.estimateInitial && outlierVec(0) > 0)
    throw std::invalid_argument("modelTF: estimated initial conditions (estimateInitial) are not available with outlier detection");
  int npar = spec.nPar();

  bool par0WasEmpty = args.par0.is_empty();
  vec par0 = args.par0;
  if (par0WasEmpty) {
    par0 = vec(npar, arma::fill::value(-0.1));
    seedConstantInputs(spec, y, u, par0);
  } else if ((int)par0.n_elem != npar) {
    vec p2(npar);
    arma::uword have = std::min<arma::uword>(par0.n_elem, (arma::uword)npar);
    if (have > 0) p2.subvec(0, have - 1) = par0.subvec(0, have - 1);
    for (arma::uword k = have; k < (arma::uword)npar; ++k) p2(k) = par0(par0.n_elem - 1);
    par0 = p2;
  }

  // Per-parameter constraints (TFCallArgs::lower/upper/fixedPar) as qnpp's
  // constPar codes: 0 free, 1 fixed at par0, 2 box-constrained. A fixed
  // parameter's own box is (-inf, inf), so qnpp's concentrated-out
  // reassignment (which triggers at a code-1 parameter's lower bound)
  // never fires.
  arma::uvec constCode;
  mat constBounds;
  if (npar > 0 && (!args.lower.is_empty() || !args.upper.is_empty() || !args.fixedPar.is_empty())) {
    const double inf = arma::datum::inf;
    constCode.zeros(npar);
    constBounds.set_size(npar, 2);
    constBounds.col(0).fill(-inf);
    constBounds.col(1).fill(inf);
    for (int i = 0; i < npar; ++i) {
      double lo = (arma::uword)i < args.lower.n_elem ? args.lower(i) : -inf;
      double hi = (arma::uword)i < args.upper.n_elem ? args.upper(i) : inf;
      if (lo > hi) throw std::invalid_argument("modelTF: lower bound above upper bound for parameter " + spec.paramNames[i]);
      if (lo > -inf || hi < inf) {
        constCode(i) = 2;
        constBounds(i, 0) = lo;
        constBounds(i, 1) = hi;
        par0(i) = std::min(std::max(par0(i), lo), hi);
      }
    }
    for (arma::uword k = 0; k < args.fixedPar.n_elem; ++k) {
      arma::uword idx = args.fixedPar(k);
      if (idx >= (arma::uword)npar) continue;
      constCode(idx) = 1;
      constBounds(idx, 0) = -inf;
      constBounds(idx, 1) = inf;
      if (k < args.fixedValues.n_elem) par0(idx) = args.fixedValues(k);
    }
  }
  // Fixed parameters (held on a bound by modelTF()'s active-set loop, or
  // fixed by the caller) are reported without a standard error.
  auto isFixed = [&](int i) { return arma::any(args.fixedPar == (arma::uword)i); };
  auto onBound = [&](int i) {
    double tol = 1e-7;
    return ((arma::uword)i < args.lower.n_elem && std::fabs(par0(i) - args.lower(i)) <= tol * std::max(1.0, std::fabs(args.lower(i)))) ||
           ((arma::uword)i < args.upper.n_elem && std::fabs(par0(i) - args.upper(i)) <= tol * std::max(1.0, std::fabs(args.upper(i))));
  };

  int back = args.back;
  if (back == -1 && (par0WasEmpty || args.conditionalFirst)) back = -2;
  if (back == -2 && !par0WasEmpty && !args.conditionalFirst) back = -1;
  // With outlier detection and the exact method, the detection loop (the
  // first fit and each refit with the new outlier terms) runs on
  // conditional fits, and the exact likelihood is fitted once, to the final
  // model, after the loop: the statistics use conditional residuals anyway,
  // and every exact refit used to cost as much as the whole conditional
  // loop.
  const bool exactAtEnd = outlierVec(0) > 0 && back < 0 && args.estimate && npar > 0;
  if (exactAtEnd) back = 0;

  // Contiguous NaN gaps, 0-based.
  std::vector<arma::uvec> nans = gapRuns(y);
  int NM = 0;
  for (auto &b : nans) NM += (int)b.n_elem;

  vec par = par0;
  mat covpar, iH;
  mat lastHess; // the last optimizer stage's direct Hessian (TFResult::hessian)
  double obj = 0.0;
  vec e;
  vec grad;
  int convFlag = 0;
  std::string method = "none";
  mat emptyIcond;

  bool runEstimation = args.estimate && npar > 0;
  if (!runEstimation) npar = 0;

  if (runEstimation) {
    // The conditional stage's Hessian, rescaled to the exact objective's
    // scale, starts the exact stage (back = -2): near the common optimum
    // the exact objective M*log(S/M) + log det Gamma has about M/S times
    // the curvature of the conditional S. From the identity the exact stage
    // spent several rejected trial steps and two to four times as many
    // iterations (the hourly airline model 24/168: 613 -> 210 ms; same
    // optimum). Not when the conditional estimates are (nearly)
    // non-invertible (checkUnitRoots): the conditional likelihood has no
    // invertibility penalty, the exact one's curvature there is the
    // penalty's, and from that seed the exact stage stayed trapped near the
    // non-invertible point (an overparameterized (2,1,1)(1,1,1) with
    // outliers: -2 log L -572 against -766 from the identity start).
    mat emlHess0;
    if (back != -1) {
      method = (back == 0) ? "conditional" : "exact";
      ObjContext ctx{&spec, &y, &u, 0, &nans, 0, &spec.diffOperator, &emptyIcond, args.analyticGradient, &constCode};
      mat cmlHess;
      const vec parStart = par;
      obj = runOptimizer(args.optimizer, ctx, par, iH, convFlag, grad, constCode, constBounds, mat(), &cmlHess);
      const double M = (double)ly - (double)spec.diffOperator.n_elem + 1.0;
      // Conditional estimates with an AR root inside the unit circle (the
      // conditional likelihood doesn't constrain it) are no seed for the
      // exact stage: outside the stationary region its objective has spurious
      // minima (stationarityPenalty() in auxtf.cpp), and from such a seed it
      // stayed there (M4 Y16171: AR -1.59 and MA 1.87 here, then AR -14525
      // and intervals of 1e28). It starts from the conditional stage's own
      // start instead, as when there is no conditional stage (only for the
      // AR: see noiseARRootsInside()).
      // (ModelTFOptions::stationarityWeight; 0 = always from the estimates.)
      bool restartExact = back < 0 && spec.stationarityWeight > 0 && noiseARRootsInside(spec, par);
      if (restartExact) par = parStart;
      if (back < 0 && !restartExact && !cmlHess.is_empty() && std::isfinite(obj) && obj > 0 &&
          !checkUnitRoots(spec.components[0], par).first)
        emlHess0 = (M / obj) * cmlHess;
      lastHess = cmlHess;
      // (With exactAtEnd the final exact refit replaces this fit's covpar.)
      if (back >= 0 && args.out3 && !exactAtEnd) iH = observedInverseHessian(ctx, par, constCode, iH);
    }
    if (back < 0) {
      method = "exact";
      par0 = par;
      auto polysAt = evaluatePolys(spec, par0);
      int ini;
      if (polysAt[0].first.n_elem == 1) ini = (int)polysAt[0].second.n_elem - (int)spec.diffOperator.n_elem;
      else ini = (int)ly - (int)spec.diffOperator.n_elem + 1;
      ObjContext ctx{&spec, &y, &u, -1, &nans, ini, &spec.diffOperator, &emptyIcond, args.analyticGradient, &constCode};
      par = par0;
      // ModelTFOptions::squareRootExact: Durbin-Levinson (analytic gradient)
      // while it agrees with the square-root factorization, checked where
      // the stage starts and where it ends; from a point where it doesn't,
      // the square-root objective, from there on.
      auto levinsonOk = [&](const vec &xx) {
        spec.squareRootExact = false;
        double a = auxTFfun(xx, y, u, spec, -1, nans, ini, spec.diffOperator, emptyIcond).obj;
        spec.squareRootExact = true;
        double b = auxTFfun(xx, y, u, spec, -1, nans, ini, spec.diffOperator, emptyIcond).obj;
        spec.squareRootExact = false;
        return exactObjectivesAgree(a, b);
      };
      // (not with the factored form, which takes precedence over both)
      const bool switchable = args.squareRootExact && !spec.factoredNoise;
      if (switchable) spec.squareRootExact = !levinsonOk(par);
      obj = runOptimizer(args.optimizer, ctx, par, iH, convFlag, grad, constCode, constBounds,
                         emlHess0.is_empty() ? args.exactHess0 : emlHess0, &lastHess);
      if (switchable && !spec.squareRootExact && !levinsonOk(par)) {
        spec.squareRootExact = true;
        mat h0 = lastHess;
        obj = runOptimizer(args.optimizer, ctx, par, iH, convFlag, grad, constCode, constBounds, h0, &lastHess);
      }
      if (args.out3) iH = observedInverseHessian(ctx, par, constCode, iH);
    }
    if (!args.out3) iH = mat(npar, npar, arma::fill::value(arma::datum::nan));
    auto finalRes = auxTFfun(par, y, u, spec, 0, nans, 0, spec.diffOperator, emptyIcond);
    obj = finalRes.obj;
    e = finalRes.e;
  } else {
    // No estimation (estimate=false, or a model with no free parameters).
    // Residuals/objective are always the conditional form here, exactly like
    // the final recompute in the estimation branch above: with back < 0 the
    // exact-likelihood path needs the block size `ini` computed there, and
    // passing 0 instead made a zero-parameter model (e.g. ARIMA(0,1,0))
    // throw an out-of-bounds error under the default exact-ML method.
    auto res = auxTFfun(par, y, u, spec, 0, nans, 0, spec.diffOperator, emptyIcond);
    obj = res.obj;
    e = res.e;
  }
  vec y0 = interpolateGaps(y, u, evaluatePolys(spec, par), nans);

  // The criteria's terms: the conditional residuals e, or with the exact
  // method (or TFCallArgs::exactCriteria) the exact likelihood's prediction
  // errors and their variances D (see ModelTFOptions::exactCriteria), the
  // terms at missing observations left out.
  vec critE = e, critD;
  // With the factored form (ModelTFOptions::factoredNoise) the window's
  // totals come from prefix totals instead: the prediction-error
  // decomposition is sequential, so the terms of a window are the whole's
  // minus the head's, and a run of missing observations' terms is the
  // difference of two more prefixes.
  bool factoredCrit = false;
  double fcS = 0.0, fcLd = 0.0, fcN = 0.0;
  if ((method == "exact" || args.exactCriteria) && spec.factoredNoise) {
    FactoredNoise fn;
    if (spec.factoredNoise(par, fn)) {
      const vec nser = noiseSeries(y0, u, evaluatePolys(spec, par));
      const arma::uword q = spec.diffOperator.n_elem - 1;
      FactoredExactOut full = factoredExact(nser, fn);
      if (full.ok && full.M + q == ly) {
        const arma::uword M = full.M;
        std::vector<bool> gapTerm(M, false);
        for (auto &gap : nans)
          for (arma::uword i : gap)
            if (i >= q && i - q < M) gapTerm[i - q] = true;
        arma::uword nFinite = 0;
        for (bool g : gapTerm) nFinite += g ? 0 : 1;
        arma::uword start = 0; // the window: the last infoCriterionRefN finite terms
        if (args.infoCriterionRefN > 0 && (arma::uword)args.infoCriterionRefN < nFinite) {
          arma::uword cnt = 0;
          start = M;
          while (start > 0 && cnt < (arma::uword)args.infoCriterionRefN) {
            --start;
            if (!gapTerm[start]) ++cnt;
          }
        }
        bool ok = true;
        auto prefixTotals = [&](arma::uword k, double &S, double &ld) {
          if (k == 0) {
            S = ld = 0.0;
          } else if (k == M) {
            S = full.S;
            ld = full.logdet;
          } else {
            FactoredExactOut p = factoredExact(nser, fn, 0, k);
            ok = ok && p.ok;
            S = p.S;
            ld = p.logdet;
          }
        };
        double S1, L1, S0, L0;
        prefixTotals(M, S1, L1);
        prefixTotals(start, S0, L0);
        fcS = S1 - S0;
        fcLd = L1 - L0;
        fcN = 0.0;
        for (arma::uword t = start; t < M; ++t) fcN += gapTerm[t] ? 0.0 : 1.0;
        for (arma::uword t = start; t < M && ok;) {
          if (!gapTerm[t]) {
            ++t;
            continue;
          }
          arma::uword b = t;
          while (b + 1 < M && gapTerm[b + 1]) ++b;
          double Sb, Lb, Sa, La;
          prefixTotals(b + 1, Sb, Lb);
          prefixTotals(t, Sa, La);
          fcS -= Sb - Sa;
          fcLd -= Lb - La;
          t = b + 1;
        }
        factoredCrit = ok && fcN > 0 && std::isfinite(fcS) && std::isfinite(fcLd) && fcS > 0;
      }
    }
  }
  // A model with nothing to estimate (e.g. ARIMA(0,1,0), only differences)
  // skips the estimation, so `method` stays "none": with the exact method
  // requested (back < 0) its criteria are exact too. They used to be the
  // conditional ones, over one observation fewer than the exact likelihood
  // of every other candidate (n - d - 1 instead of n - d), which made the
  // auto-ARIMA search re-score all of them on that shorter window and, on
  // short series, drop a drift the exact likelihood favours (M1 yearly,
  // 2026-11-17).
  const bool exactCrit = method == "exact" || args.exactCriteria || (method == "none" && back < 0);
  // The exact likelihood's prediction errors and their variances, for the
  // criteria (exact method or exactCriteria, unless the factored form gave
  // them) and for TFResult::innovations, which every reported fit (args.out)
  // gets, whatever its method: then one exact evaluation at par more for a
  // conditional or unestimated fit.
  vec exE, exD;
  double exS = arma::datum::nan, exLd = arma::datum::nan;
  if ((exactCrit && !factoredCrit) || args.out) {
    const Poly &diffOp = spec.diffOperator;
    auto polysAt = evaluatePolys(spec, par);
    int ini = polysAt[0].first.n_elem == 1 ? (int)polysAt[0].second.n_elem - (int)diffOp.n_elem
                                           : (int)ly - (int)diffOp.n_elem + 1;
    // Durbin-Levinson unless it disagrees with the square-root factorization
    // (as for the estimation, ModelTFOptions::squareRootExact)
    AuxOut ex;
    try {
      spec.squareRootExact = false;
      ex = auxTFfun(par, y, u, spec, -1, nans, ini, diffOp, emptyIcond);
      if (args.squareRootExact) {
        spec.squareRootExact = true;
        AuxOut sq = auxTFfun(par, y, u, spec, -1, nans, ini, diffOp, emptyIcond);
        if (!sq.D.is_empty() && !exactObjectivesAgree(ex.obj, sq.obj)) ex = sq;
      }
    } catch (...) {
      spec.squareRootExact = args.squareRootExact;
      if (exactCrit && !factoredCrit) throw; // as before: the criteria need it
      ex = AuxOut(); // only the innovations: NaN below
    }
    spec.squareRootExact = args.squareRootExact;
    if (!ex.D.is_empty() && ex.D.n_elem == ex.e.n_elem) {
      exE = ex.e;
      exD = ex.D;
      // the whole series' totals (gap terms included), for the check below
      const arma::uvec pos = arma::find(exD > 0);
      exS = arma::accu(arma::square(exE.elem(pos)) / exD.elem(pos));
      exLd = arma::accu(arma::log(exD.elem(pos)));
      const arma::uword off = diffOp.n_elem - 1;
      for (auto &gap : nans)
        for (arma::uword i : gap)
          if (i >= off && i - off < exE.n_elem) exE(i - off) = arma::datum::nan;
      exE.elem(arma::find(exD <= 0)).fill(arma::datum::nan);
    }
  }
  if (exactCrit && !factoredCrit && !exD.is_empty()) {
    critE = exE;
    critD = exD;
  }
  // The exact likelihood's innovation variance over the whole sample (gaps
  // left out), for the forecast standard deviations of an exact fit (see
  // TFResult::sigma2Exact).
  double sigma2Exact = arma::datum::nan;
  double sigma2ExactN = 0;
  if (!exD.is_empty()) {
    const arma::uvec fin = arma::find_finite(exE);
    if (fin.n_elem > 0) {
      sigma2Exact = arma::mean(arma::square(exE.elem(fin)) / exD.elem(fin));
      sigma2ExactN = (double)fin.n_elem;
    }
  }
  // TFResult::innovations: e_t / sqrt(D_t). With the factored form (which
  // takes precedence over both for the likelihood) only where Durbin-
  // Levinson or the square root reproduce its likelihood (S and log det
  // within 1e-5): with clustered cycles they don't, and the innovations are
  // then NaN rather than wrong.
  vec innovations;
  if (!exD.is_empty()) {
    bool trusted = true;
    if (spec.factoredNoise) {
      trusted = false;
      FactoredNoise fn;
      if (spec.factoredNoise(par, fn)) {
        FactoredExactOut full = factoredExact(noiseSeries(y0, u, evaluatePolys(spec, par)), fn);
        if (full.ok && full.M == exD.n_elem) {
          const double M = (double)full.M;
          const double oFac = M * std::log(full.S / M) + full.logdet;
          const double oEx = M * std::log(exS / M) + exLd;
          trusted = exactObjectivesAgree(oEx, oFac);
        }
      }
    }
    innovations = exE / arma::sqrt(exD);
    if (!trusted) innovations.fill(arma::datum::nan);
  } else if (args.out && ly + 1 > spec.diffOperator.n_elem) {
    innovations = vec(ly + 1 - spec.diffOperator.n_elem, arma::fill::value(arma::datum::nan));
  }
  arma::uvec finiteE = arma::find_finite(critE);
  // Optionally trim to a caller-supplied common sample size so that
  // AIC/AICc/SBC/HQC are comparable across separately-fitted models with
  // different differencing orders (see TFCallArgs::infoCriterionRefN) --
  // drop the *earliest* excess residuals, keeping the trailing window
  // every candidate model's residual series has in common.
  if (args.infoCriterionRefN > 0 && (arma::uword)args.infoCriterionRefN < finiteE.n_elem)
    finiteE = finiteE.tail((arma::uword)args.infoCriterionRefN);
  double Nnan = factoredCrit ? fcN : (double)finiteE.n_elem;
  double SIGMA, ldsigma;
  if (factoredCrit) {
    SIGMA = fcS / Nnan;
    ldsigma = std::log(SIGMA) + fcLd / Nnan;
  } else if (critD.is_empty()) {
    SIGMA = Nnan > 0 ? arma::dot(critE.elem(finiteE), critE.elem(finiteE)) / Nnan : arma::datum::nan;
    ldsigma = std::log(SIGMA);
  } else {
    // sigma2 concentrated over the window; ldsigma = -2 log L / N - log(2 pi) - 1
    vec ew = critE.elem(finiteE), Dw = critD.elem(finiteE);
    SIGMA = Nnan > 0 ? arma::sum(ew % ew / Dw) / Nnan : arma::datum::nan;
    ldsigma = std::log(SIGMA) + (Nnan > 0 ? arma::mean(arma::log(Dw)) : 0.0);
  }
  // parameters counted by the criteria (TFCallArgs::criterionExtraParams:
  // only in a fit that estimates, npar being 0 otherwise -- also when the
  // model has no free parameter, e.g. ARIMA(0,1,0), so that sigma^2 counted
  // this way weighs on it as on every other candidate of the auto-ARIMA
  // search; it used to count only with npar > 0)
  // With conditional criteria from residuals with estimated initial
  // conditions (ModelTFOptions::estimateInitial), those r count as
  // parameters too, by the same rule (TFResult::initialParams).
  int initialParams = 0;
  if (spec.estimateInitial && critD.is_empty() && !factoredCrit) {
    auto polysAt = evaluatePolys(spec, par);
    initialParams = (int)initialConditionCount(polysAt[0].first, polysAt[0].second);
  }
  const double kc = npar + (args.estimate ? args.criterionExtraParams + initialParams : 0);
  double AIC = ldsigma + 2.0 * kc / Nnan;
  // AICc (Hurvich & Tsai 1989): the standard finite-sample correction is
  // AICc_full = AIC_full + 2k(k+1)/(N-k-1) for the usual (non-per-
  // observation) AIC_full = -2logL+2k. This codebase's `AIC` above is
  // per-observation (AIC_full/N, with the -2logL/N constant term dropped
  // -- same convention as SBC/HQC below), so the matching per-observation
  // AICc is that same correction divided through by N as well.
  double AICc = AIC + 2.0 * kc * (kc + 1) / (Nnan * (Nnan - kc - 1));
  double SBC = ldsigma + kc * std::log(Nnan) / Nnan;
  double HQC = ldsigma + 2.0 * kc * std::log(std::log(Nnan)) / Nnan;
  double yvar = nancov(y);
  double R2 = 1.0 - SIGMA / yvar;
  double R2c = 1.0 - (Nnan - 1.0) / (Nnan - npar) * (1.0 - R2);
  // Gaussian log-likelihood -- the same ldsigma that AIC/SBC/HQC above are
  // built from: the conditional residuals' variance, or the exact
  // likelihood's terms (the reported residuals e are always the
  // conditional-ML form, whichever method estimated `par`).
  double logLik = -0.5 * Nnan * (std::log(2.0 * arma::datum::pi) + 1.0 + ldsigma);

  if (back < 0) {
    covpar = 2.0 * iH;
  } else {
    // the conditional fit's sigma2, also when the criteria are exact
    double s2 = SIGMA;
    if (!critD.is_empty() || factoredCrit) {
      arma::uvec fe = arma::find_finite(e);
      if (args.infoCriterionRefN > 0 && (arma::uword)args.infoCriterionRefN < fe.n_elem)
        fe = fe.tail((arma::uword)args.infoCriterionRefN);
      s2 = fe.n_elem > 0 ? arma::dot(e.elem(fe), e.elem(fe)) / (double)fe.n_elem : arma::datum::nan;
    }
    covpar = 2.0 * s2 * iH;
  }
  if ((int)covpar.n_rows == npar)
    for (int i = 0; i < npar; ++i)
      if (isFixed(i)) {
        covpar.row(i).fill(arma::datum::nan);
        covpar.col(i).fill(arma::datum::nan);
      }
  vec sterr;
  if (npar > 0) {
    sterr = vec(npar);
    for (int i = 0; i < npar; ++i) {
      double d = covpar(i, i);
      sterr(i) = d >= 0 ? std::sqrt(d) : std::sqrt(std::fabs(d));
    }
  }

  // Unit-root / cancellation warnings. The cancellation check is a
  // different question from the unit-root one (numerator roots close to
  // denominator roots of the *same* component, not either set's own
  // closeness to the unit circle -- see checkCancellation()'s own doc
  // comment in modelspec.h) and catches a case checkUnitRoots() can't: a
  // mixed ARMA component whose AR and MA nearly share a factor is
  // identified (hence stationary/invertible, no unit-root warning either
  // way) but numerically close to non-identifiable -- qnpp's own
  // near-singular-Hessian fallbacks (trustRegion's Cauchy/1D steps,
  // modelTF0's final pinv() for covpar) keep the fit from crashing, but
  // give no indication *why* a parameter's standard error came out huge.
  std::string unitWarn;
  if (args.out && args.unit) {
    for (size_t i = 0; i < spec.components.size(); ++i) {
      auto [numFlag, denFlag] = checkUnitRoots(spec.components[i], par);
      if (i == 0) {
        if (numFlag) unitWarn += "WARNING: non-invertible model!!!\n";
        if (denFlag) unitWarn += "WARNING: non-stationary model!!!\n";
      } else if (denFlag) {
        unitWarn += "WARNING: input #" + std::to_string(i) + " non-stationary model!!!\n";
      }
      if (checkCancellation(spec.components[i], par)) {
        unitWarn += i == 0 ? "WARNING: possible AR/MA root cancellation (noise model)!!!\n"
                            : "WARNING: possible root cancellation, input #" + std::to_string(i) + "!!!\n";
      }
    }
  }

  // Main estimation table text. When outlier detection below re-estimates
  // the model with the outlier terms, that re-estimation's own table (and
  // criteria) replace these, so the table always describes the final model,
  // outliers included as parameters.
  std::ostringstream tbl;
  std::string modelStr;
  // Trailing "0" components (a TF input given no dynamics at all) are pure
  // clutter in the header -- drop them, but always keep at least the noise
  // component (index 0).
  size_t modelDisplayEnd = model.size();
  while (modelDisplayEnd > 1 && model[modelDisplayEnd - 1] == "0") --modelDisplayEnd;
  for (size_t i = 0; i < modelDisplayEnd; ++i) modelStr += (i ? ", " : "") + model[i];
  tbl << "--------------------------------------------\n";
  tbl << "Transfer Function Estimation Results\n";
  tbl << "--------------------------------------------\n";
  tbl << "Model: " << modelStr << "\n";
  tbl << "Estimation method: " << method << "\n";
  if (NM > 0) tbl << "Missing values: " << NM << "\n";
  tbl << "Optimiser: " << optimizerName(args.optimizer) << "\n";
  if (npar > 0 && args.out) tbl << "Convergence: " << convergenceLabel(convFlag) << "\n";
  if (!unitWarn.empty()) tbl << unitWarn;
  tbl << "--------------------------------------------\n";
  if (npar > 0 && args.out) {
    std::vector<std::vector<std::string>> rows = {{"PARAM", "ESTIMATE", "STERR", "T-TEST", "|GRADIENT|"}};
    for (int i = 0; i < npar; ++i) {
      double t = std::fabs(par(i) / sterr(i));
      double gradAbs = (i < (int)grad.n_elem) ? std::fabs(grad(i)) : arma::datum::nan;
      if (isFixed(i))
        rows.push_back({spec.paramNames[i], fmtFixed(par(i)), onBound(i) ? "at bound" : "fixed", "-", fmtFixed(gradAbs)});
      else
        rows.push_back({spec.paramNames[i], fmtFixed(par(i)), fmtFixed(sterr(i)), fmtFixed(t), fmtFixed(gradAbs)});
    }
    tbl << paramTable(rows, {10, 14, 14, 14, 14});
    tbl << "--------------------------------------------\n";
    // Labels left-padded to a common width and values aligned on their
    // decimal point: each value is split into its integer part (right-
    // aligned to a common width) and its fractional part (from the '.' or,
    // for an integer or "1e-05"-style value, from the exponent/end; left-
    // aligned), so every number's decimal point falls in the same column.
    // From AIC down every value has the same number of decimals (fixed
    // notation), switching to scientific notation with that same number of
    // decimals when the value is too small to show 3 significant digits.
    const int statDecimals = 6;
    auto fmtStat = [&](double v) {
      std::ostringstream ss;
      if (v != 0 && std::isfinite(v) && std::fabs(v) < 1e-3) ss << std::scientific;
      else ss << std::fixed;
      ss << std::setprecision(statDecimals) << v;
      return ss.str();
    };
    struct StatLine { std::string label, value, suffix; };
    std::vector<StatLine> stats = {
        {"Log-likelihood:", fmtNum(logLik), ""},
        {"AIC:", fmtStat(AIC), ""},
        {"AICc:", fmtStat(AICc), ""},
        {"SBC:", fmtStat(SBC), ""},
        {"HQC:", fmtStat(HQC), ""},
        {"Corrected R2:", fmtStat(R2c), ""},
        {"Residual Variance:", fmtStat(SIGMA), ""},
    };
    auto splitAt = [](const std::string &v) {
      size_t p = v.find('.');
      if (p == std::string::npos) p = v.find_first_of("eE");
      return p == std::string::npos ? v.size() : p;
    };
    size_t labelWidth = 0, intWidth = 0, fracWidth = 0;
    for (auto &s : stats) {
      size_t p = splitAt(s.value);
      labelWidth = std::max(labelWidth, s.label.size());
      intWidth = std::max(intWidth, p);
      fracWidth = std::max(fracWidth, s.value.size() - p);
    }
    for (auto &s : stats) {
      size_t p = splitAt(s.value);
      std::string frac = s.value.substr(p);
      // pad the fractional part only when something follows it on the line
      if (!s.suffix.empty()) frac.resize(fracWidth, ' ');
      tbl << std::left << std::setw((int)labelWidth) << s.label << " " << std::right << std::setw((int)intWidth)
          << s.value.substr(0, p) << frac << s.suffix << "\n";
    }
    tbl << "--------------------------------------------\n";
  } else if (args.out && !args.estimate && spec.nPar() > 0) {
    // method = "NONE": parameters held at par0, nothing estimated.
    tbl << "No estimation: parameters fixed at par0\n";
    std::vector<std::vector<std::string>> rows = {{"PARAM", "VALUE"}};
    for (int i = 0; i < spec.nPar(); ++i) rows.push_back({spec.paramNames[i], fmtFixed(par(i))});
    tbl << paramTable(rows, {10, 14});
    tbl << "--------------------------------------------\n";
  } else if (args.out) {
    tbl << "No parameters to estimate\n--------------------------------------------\n";
  }

  // --- Outlier automatic detection (AO/IO/LS/TC).
  // BUG FIX: the documented meaning of outlier(6) is the TC AR(1)
  // coefficient and outlier(7) the outer loop's max-iteration count, but
  // an earlier version of this code never read elements 6/7 at all -- it
  // reused outlier(2) for both the max-iteration count and the AO on/off
  // flag, and outlier(3) for both the IO on/off flag and the TC
  // coefficient (`bB= arma2tsi([1 -outlier(3)], PI, T)`). With the
  // default vector this made TC's test statistic numerically identical
  // to LS's (both coefficient 1), so ties were always broken in LS's
  // favor. Fixed to use outlier(6)/outlier(7) (0-based outlierVec(5)/
  // outlierVec(6)) as documented, so TC gets its own decay coefficient
  // (default 0.7) and the detection loop gets its own iteration budget
  // (default 3) independent of the AO/IO flags.
  double C = outlierVec(0);
  if (C > 0 && C < 2) C = 2;
  int noutliers = 0;
  mat uoutliers;
  bool reEstimated = false; // the model was re-estimated with outlier terms
  TFResult recFinal;
  if (C > 0) {
    auto polys = evaluatePolys(spec, par);
    struct OutRow {
      int sample1based;
      double estimate;
      double lambda;
      int iter;
      int type; // 1 AO, 2 IO, 3 LS, 4 TC
    };
    std::vector<OutRow> tableout;
    double tcCoef = outlierVec(5);
    arma::uword T = e.n_elem;
    int iter = 1;
    int numout = 1;
    // The Hessian of the latest conditional fit of `model` and its objective
    // S (conditional sum of squares), to seed exactAtEnd's exact refit as
    // the exact stage after a conditional one is (times M/S). Unseeded,
    // that refit took ~100 of the 150 ms of a robust result's refit with
    // detection (an AR root at 0.997, log airpas + LS).
    mat seedHess = lastHess;
    double seedS = obj;
    // Re-estimates `model` (no detection of its own) on yRec with inputs
    // uRec from p0 by method code bk, and takes its fit as this one's;
    // hess0 is the exact stage's starting Hessian (TFCallArgs::exactHess0).
    auto refit = [&](const vec &yRec, const mat &uRec, const vec &p0, int bk, const mat &hess0) {
      TFCallArgs rec;
      rec.exactHess0 = hess0;
      rec.y = yRec;
      rec.u = uRec;
      rec.model = model;
      rec.nofs.empty = true;
      rec.back = bk;
      rec.outlier = vec({-1.0});
      rec.par0 = p0;
      rec.out = args.out;
      rec.out2 = args.out2;
      // The conditional detection refits under exactAtEnd don't need covpar
      // (the final exact refit's replaces it): no observed Hessian there.
      rec.out3 = args.out3 && !(exactAtEnd && bk >= 0);
      rec.estimate = args.estimate;
      rec.unit = args.unit;
      rec.optimizer = args.optimizer;
      rec.infoCriterionRefN = args.infoCriterionRefN;
      rec.lower = args.lower; // the appended outlier terms come last, so stay free
      rec.upper = args.upper;
      rec.fixedPar = args.fixedPar;
      rec.fixedValues = args.fixedValues;
      rec.analyticGradient = args.analyticGradient;
      rec.invertibilityWeight = args.invertibilityWeight;
      rec.stationarityWeight = args.stationarityWeight;
      rec.squareRootExact = args.squareRootExact;
      rec.estimateInitial = args.estimateInitial;
      rec.factoredNoise = args.factoredNoise;
      rec.exactCriteria = args.exactCriteria;
      rec.criterionExtraParams = args.criterionExtraParams;
      rec.forecastVarianceDf = args.forecastVarianceDf;
      TFResult recRes = modelTF0(rec);
      e = recRes.e;
      par = recRes.par;
      covpar = recRes.covpar;
      grad = recRes.grad;
      convFlag = recRes.convergenceFlag;
      recFinal = recRes;
      reEstimated = true;
      if (bk >= 0) {
        seedHess = recRes.hessian;
        seedS = recRes.obj;
      }
    };
    // The fit before detection, restored if the outliers are discarded.
    const std::vector<std::string> modelBefore = model;
    const vec eBefore = e, parBefore = par, gradBefore = grad;
    const mat covparBefore = covpar, seedHessBefore = seedHess;
    const double seedSBefore = seedS;
    const int convFlagBefore = convFlag;
    while (iter <= (int)outlierVec(6) && numout > 0) {
      double maxlambda = C + 2;
      numout = 0;
      // The responses PI = den/num (AO), PI/(1-B) (LS), PI/(1-tc*B) (TC) of
      // the noise model, and the rational filters (b, a) they come from.
      const Poly &numP = polys[0].first, &denP = polys[0].second;
      const Poly aL = arma::conv(numP, Poly({1, -1})), aT = arma::conv(numP, Poly({1, -tcCoef}));
      vec PI = arma2tsi(numP, denP, (int)T);
      vec lB = arma2tsi(Poly({1, -1}), PI, (int)T);
      vec bB = arma2tsi(Poly({1, -tcCoef}), PI, (int)T);
      while (maxlambda > C && numout < (int)(ly / 4) && tableout.size() <= 50) {
        vec absE(T);
        for (arma::uword k = 0; k < T; ++k) absE(k) = std::isfinite(e(k)) ? std::fabs(e(k)) : arma::datum::nan;
        double sigma = nanmedian(absE) / 0.675;

        // w(i) = e(i) + sum_{k>=1} psi(k) e(i+k) (non-finite e(i+k) left
        // out), psi the response of b/a: the anticausal filtering psi(F) e,
        // i.e. b/a run on the time-reversed e (filterAdjoint), O(T *
        // nonzero coefficients) -- it was a double loop, O(T^2), about 100
        // ms per statistic on an hourly series of 2280 values. The term k = 0
        // has coefficient 1, psi(0) = b(0)/a(0) in the filter.
        auto weightedStat = [&](const vec &psi, const Poly &b, const Poly &a, arma::uword &idx,
                                double &wOut) -> double {
          vec cs = arma::cumsum(psi % psi);
          vec rho2 = 1.0 / arma::flipud(cs);
          vec eFinite = e;
          eFinite.elem(arma::find_nonfinite(e)).zeros();
          vec w = filterAdjoint(b, a, eFinite);
          if (psi(0) != 1.0) w += (1.0 - psi(0)) * eFinite;
          for (arma::uword i = 0; i < T; ++i)
            if (!std::isfinite(e(i))) w(i) = e(i);
          w = rho2 % w;
          vec stat = arma::abs(w) / (arma::sqrt(rho2) * sigma);
          double mx = nanmax(stat, idx);
          wOut = w(idx);
          return mx;
        };

        double maxlambdaA = 0, maxlambdaI = 0, maxlambdaL = 0, maxlambdaT = 0;
        double wA = 0, wI = 0, wL = 0, wT = 0;
        arma::uword iA = 0, iI = 0, iL = 0, iT = 0;
        if (outlierVec(1) != 0) maxlambdaA = weightedStat(PI, denP, numP, iA, wA);
        if (outlierVec(2) != 0) { double mx = nanmax(absE / sigma, iI); maxlambdaI = mx; wI = e(iI); }
        if (outlierVec(3) != 0) maxlambdaL = weightedStat(lB, denP, aL, iL, wL);
        if (outlierVec(4) != 0) maxlambdaT = weightedStat(bB, denP, aT, iT, wT);

        double stats[4] = {maxlambdaA, maxlambdaI, maxlambdaL, maxlambdaT};
        int outtype = 1;
        double best = stats[0];
        for (int k = 1; k < 4; ++k)
          if (stats[k] > best) { best = stats[k]; outtype = k + 1; }
        maxlambda = best;
        if (maxlambda > C) {
          numout++;
          arma::uword sampleIdx = 0;
          double estVal = 0;
          if (outtype == 1) { sampleIdx = iA; estVal = wA; for (arma::uword k = iA; k < T; ++k) e(k) -= wA * PI(k - iA); }
          else if (outtype == 2) { sampleIdx = iI; estVal = wI; e(iI) = 0; }
          else if (outtype == 3) { sampleIdx = iL; estVal = wL; for (arma::uword k = iL; k < T; ++k) e(k) -= wL * lB(k - iL); }
          else { sampleIdx = iT; estVal = wT; for (arma::uword k = iT; k < T; ++k) e(k) -= wT * bB(k - iT); }
          int sample1 = (int)(sampleIdx + ly - T) + 1;
          tableout.push_back({sample1, estVal, maxlambda, iter, outtype});
        }
      }
      iter++;
      noutliers = (int)tableout.size();
      uoutliers.zeros(ly, noutliers);
      for (int ii = 0; ii < noutliers; ++ii) uoutliers(tableout[ii].sample1based - 1, ii) = 1.0;
      for (int ii = noutliers - numout; ii < noutliers; ++ii) {
        auto &row = tableout[ii];
        static const char *names[] = {"", "AO", "IO", "LS", "TC"};
        std::string namecoef = std::string(names[row.type]) + std::to_string(row.sample1based);
        if (row.type == 1) {
          model.push_back(namecoef);
        } else if (row.type == 2) {
          // "(IOn)" times the noise model's own numerator/denominator. A
          // numerator not already in parentheses (e.g. "1/(1-B)" from a pure
          // AR noise model) is wrapped in its own, so the string stays
          // balanced; it used to come out as "(IOn)(1/(1-B)", whose unclosed
          // factor the parser dropped, turning the IO into a plain AO.
          std::string model1 = model[0];
          model1.erase(std::remove(model1.begin(), model1.end(), ' '), model1.end());
          if (!model1.empty() && model1[0] == '(') {
            model.push_back("(" + namecoef + ")" + model1);
          } else {
            size_t slash = std::string::npos;
            int depth = 0;
            for (size_t k = 0; k < model1.size() && slash == std::string::npos; ++k) {
              if (model1[k] == '(') depth++;
              else if (model1[k] == ')') depth--;
              else if (model1[k] == '/' && depth == 0) slash = k;
            }
            std::string num1 = model1.substr(0, slash);
            std::string rest1 = (slash == std::string::npos) ? "" : model1.substr(slash);
            model.push_back("(" + namecoef + ")(" + (num1.empty() ? "1" : num1) + ")" + rest1);
          }
        } else if (row.type == 3) {
          model.push_back("(" + namecoef + ")/(1-B)");
        } else {
          model.push_back("(" + namecoef + ")/(1-" + fmtNum(tcCoef) + "*B)");
        }
      }
      // More than 50 outliers: all discarded, back to the fit before
      // detection (it used to keep model[0] only -- dropping the inputs --
      // and the residuals/parameters of the outlier-augmented fits). The
      // detection loop above stops as soon as there are 51.
      if (noutliers > 50) {
        noutliers = 0; uoutliers.reset(); tableout.clear(); numout = 0;
        model = modelBefore; e = eBefore; par = parBefore; grad = gradBefore; covpar = covparBefore;
        convFlag = convFlagBefore;
        seedHess = seedHessBefore; seedS = seedSBefore;
        reEstimated = false;
      }
      if (numout > 0) {
        vec newGuesses(numout);
        for (int k = 0; k < numout; ++k) newGuesses(k) = tableout[noutliers - numout + k].estimate;
        refit(y0, arma::join_rows(u, uoutliers), arma::join_cols(par, newGuesses), back, mat());
      }
    }
    // The exact fit of the final model (see exactAtEnd), from the
    // conditional estimates, on the original series with its gaps (the
    // detection refits run on y0, filled by the first fit's parameters).
    if (exactAtEnd) {
      const double M = (double)ly - (double)spec.diffOperator.n_elem + 1.0;
      mat hess0;
      // (Unseeded from non-invertible conditional estimates: see emlHess0.)
      if (!seedHess.is_empty() && std::isfinite(seedS) && seedS > 0 && !checkUnitRoots(spec.components[0], par).first)
        hess0 = (M / seedS) * seedHess;
      refit(y, uoutliers.n_cols > 0 ? mat(arma::join_rows(u, uoutliers)) : u, par, -1, hess0);
      method = "exact"; // forecasts below are the exact ones, as without detection
    }
    u = arma::join_rows(u, uoutliers);
    Nu = (int)u.n_cols;
  }

  TFResult result;
  result.par = par;
  result.grad = grad;
  result.convergenceFlag = convFlag;
  result.convergence = convergenceLabel(convFlag);
  result.hessian = reEstimated ? recFinal.hessian : lastHess;
  result.covpar = covpar;
  result.e = e;
  result.y0 = y0;
  result.u = u;
  result.model = model;
  result.AIC = AIC;
  result.AICc = AICc;
  result.SBC = SBC;
  result.HQC = HQC;
  result.obj = obj;
  result.infoN = Nnan;
  result.innovations = innovations;
  result.sigma2Exact = sigma2Exact;
  result.sigma2ExactN = sigma2ExactN;
  result.initialParams = initialParams;
  result.table = tbl.str();
  if (reEstimated) {
    result.sigma2Exact = recFinal.sigma2Exact;
    result.sigma2ExactN = recFinal.sigma2ExactN;
    // The final refit's, NaN at this series' missing observations (a
    // conditional refit runs on the gap-filled series)
    result.innovations = recFinal.innovations;
    {
      const arma::uword off = spec.diffOperator.n_elem - 1;
      const arma::uword M = result.innovations.n_elem;
      if (M + off == ly)
        for (auto &gap : nans)
          for (arma::uword i : gap)
            if (i >= off && i - off < M) result.innovations(i - off) = arma::datum::nan;
    }
    // The final model is the one with the outlier terms: its table (outliers
    // as parameters) and criteria. It was fitted to the gap-filled series, so
    // the missing-values count is put back into its header.
    result.AIC = recFinal.AIC;
    result.AICc = recFinal.AICc;
    result.SBC = recFinal.SBC;
    result.HQC = recFinal.HQC;
    result.obj = recFinal.obj;
    result.infoN = recFinal.infoN;
    result.table = recFinal.table;
    if (NM > 0 && result.table.find("Missing values:") == std::string::npos) {
      size_t p = result.table.find("Estimation method:");
      if (p != std::string::npos) p = result.table.find('\n', p);
      if (p != std::string::npos) result.table.insert(p + 1, "Missing values: " + std::to_string(NM) + "\n");
    }
  }

  ModelSpec finalSpec = parseModel(model);
  vec finalPar = par;
  if (finalPar.n_elem < (arma::uword)finalSpec.nPar()) {
    vec p2(finalSpec.nPar(), arma::fill::zeros);
    p2.subvec(0, finalPar.n_elem - 1) = finalPar;
    finalPar = p2;
  }
  auto finalPolys = evaluatePolys(finalSpec, finalPar);
  result.polysnum = finalPolys;

  // --- Forecasting (deterministic-inputs / plain-ARIMA-count paths only;
  // stochastic-input forecasting is out of scope).
  int nfor = 0;
  if (!args.nofs.empty) {
    if (args.nofs.isCount) nfor = (NuIni < 1) ? (int)std::round(args.nofs.count) : 1;
    else nfor = (int)args.nofs.futureInputs.n_rows;
  }
  // A count of 0 steps (the identification's internal refits ask for it)
  // means no forecasts, as an empty horizon: the conditional forecast
  // (parma) can't take 0 steps (it threw on the CML refits of a short
  // series, 2026-11-18).
  if (nfor > 0) {

    // Nu > NuIni exactly when outlier detection appended dummy-regressor
    // columns (noutliers>0 -- Nu stays == NuIni otherwise, whether outlier
    // detection was off or simply found nothing), so branching on that
    // directly covers every case in one place -- unlike an earlier version
    // of this, which branched on `noutliers > 0` instead and left
    // `nofsMat` empty (a 0x0 matrix) whenever nofs was a plain count with
    // Nu>0 and no outliers were found, crashing the `nofsMat.col(i)`
    // access below.
    mat nofsMat;
    if (args.nofs.isCount) {
      if (NuIni < 1) {
        nofsMat = mat(nfor, Nu, arma::fill::zeros);
      } else {
        nofsMat = mat(1, Nu, arma::fill::zeros);
        nofsMat(0, 0) = args.nofs.count;
      }
    } else {
      nofsMat = args.nofs.futureInputs;
      if (Nu > NuIni) nofsMat = arma::join_rows(nofsMat, mat(nfor, Nu - NuIni, arma::fill::zeros));
    }

    // Exact estimation forecasts the noise with the exact finite-sample
    // predictor (exactArmaForecast()); the conditional forecasts below start
    // the residuals at zero and, with an MA root on or near the unit circle
    // (e.g. a local level whose MA cancels the difference once level shifts
    // are in the model), never forget those initial conditions.
    bool exactForecast = (method == "exact");
    double sqrtSigma2 = arma::datum::nan; // the exact innovation variance (squareRootExact)
    // ModelTFOptions::forecastVarianceDf: k = the estimated parameters
    // (outlier terms included; those held at a bound count too, as in the
    // criteria) plus, for a conditional fit with estimateInitial, the r
    // estimated initial conditions (counted here: TFResult::initialParams
    // is 0 when the criteria are exact); dfScale(n, k) = n / (n - k), 1 if
    // off or n <= k.
    double kdf = 0;
    if (runEstimation) {
      kdf = (double)finalSpec.nPar();
      if (args.estimateInitial && !exactForecast)
        kdf += (double)initialConditionCount(finalPolys[0].first, finalPolys[0].second);
    }
    auto dfScale = [&](double n, double k) {
      return (args.forecastVarianceDf && n - k > 0) ? n / (n - k) : 1.0;
    };
    // With the factored form (ModelTFOptions::factoredNoise): the noise
    // forecasts and psi weights from its sections, on the undifferenced
    // noise (integrating the forecasts through the expanded 1/Delta would
    // bring the lost precision back), plus the inputs' own forecasts.
    bool factoredDone = false;
    if (exactForecast && args.factoredNoise) {
      FactoredNoise fn;
      if (args.factoredNoise(finalPar, fn)) {
        FactoredExactOut fo = factoredExact(noiseSeries(y0, u, finalPolys), fn, nfor);
        if (fo.ok && fo.forecast.n_elem == (arma::uword)nfor && fo.forecast.is_finite()) {
          vec pyF = fo.forecast;
          for (int i = 0; i < Nu; ++i) {
            vec uExt = arma::join_cols(u.col(i), nofsMat.col(i));
            vec z = filterSignal(finalPolys[i + 1].first, finalPolys[i + 1].second, uExt);
            pyF += z.subvec(ly, ly + nfor - 1);
          }
          result.py = pyF;
          result.stdpy = arma::sqrt(fo.S / (double)fo.M * dfScale((double)fo.M, kdf) *
                                    arma::cumsum(fo.psi % fo.psi));
          factoredDone = true;
        }
      }
    }
    if (factoredDone) {
      // done above
    } else if (args.nofs.isCount && Nu == 0 && !exactForecast) {
      auto armax = poly2armax(finalPolys);
      result.py = parma(y0, armax.C, armax.A, (int)std::round(args.nofs.count), e);
    } else {
      Poly diffOp = finalSpec.diffOperator;
      vec dyhat(ly + nfor, arma::fill::zeros);
      for (int i = 0; i < Nu; ++i) {
        Poly numi = arma::conv(diffOp, finalPolys[i + 1].first);
        vec uExt = arma::join_cols(u.col(i), nofsMat.col(i));
        dyhat += filterSignal(numi, finalPolys[i + 1].second, uExt);
      }
      // Uses y0 (already gap-interpolated), not the possibly-NaN-containing
      // raw `y`: using raw `y` here lets a real missing value leak into
      // `ee`/`pee`/the forecast (NaN propagates through filter()/parma()
      // with no special-casing on either side).
      vec dyFull = filterSignal(diffOp, Poly({1.0}), y0);
      vec ee = dyFull - dyhat.subvec(0, ly - 1);
      vec pee;
      if (exactForecast) {
        // the stationary noise: the first deg(diffOp) values of ee aren't
        // differences (presample taken as zero), so they are left out
        arma::uword dl = diffOp.n_elem - 1;
        vec w = ee.tail(ly > dl ? ly - dl : 0);
        Poly ar = deconv(finalPolys[0].second, diffOp);
        if (args.squareRootExact) {
          // Durbin-Levinson's predictors where its likelihood agrees with
          // the square-root factorization's (as for the estimation), the
          // square-root ones otherwise; the innovation variance S/M either way
          ArmaSqrtOut sq = armaExactSqrt(w, finalPolys[0].first, ar, nfor);
          bool levinson = exactObjectivesAgree(armaExactLevinson(w, finalPolys[0].first, ar), sq.obj);
          pee = (levinson || !sq.ok) ? exactArmaForecast(w, finalPolys[0].first, ar, nfor) : sq.forecast;
          if (sq.ok) sqrtSigma2 = sq.S / (double)w.n_elem * dfScale((double)w.n_elem, kdf);
        } else {
          pee = exactArmaForecast(w, finalPolys[0].first, ar, nfor);
        }
      } else {
        Poly maNumConv = arma::conv(diffOp, finalPolys[0].first);
        pee = parma(ee, maNumConv, finalPolys[0].second, nfor, e);
      }
      vec pdy = arma::join_cols(ee, pee) + dyhat;
      vec pyall = filterSignal(Poly({1.0}), diffOp, pdy);
      result.py = pyall.subvec(ly, ly + nfor - 1);
    }
    if (!factoredDone) {
      vec piResp = arma2tsi(finalPolys[0].second, finalPolys[0].first, nfor);
      // The innovation variance: the exact likelihood's for an exact fit (the
      // square root's, else Durbin-Levinson's), the conditional residuals'
      // otherwise. Those start from a zero presample and, with an MA root
      // near the unit circle, keep that start for the whole sample: an
      // exact damped-trend fit on logs with level = slope = 0.011
      // (MA roots of modulus 0.982, 78 monthly observations) had residuals
      // from 3.8 up to 14, still 5 at the end, a variance of 76.5 against
      // the exact 0.30, and forecast standard deviations 16 times too wide.
      // Each with its degrees-of-freedom correction (forecastVarianceDf; the
      // square root's above): over the M innovations of the exact
      // decomposition, or the conditional residuals' centred variance, whose
      // n - 1 already counts one parameter (the mean).
      double s2 = nancov(e);
      if (std::isfinite(sqrtSigma2)) s2 = sqrtSigma2;
      else if (exactForecast && std::isfinite(result.sigma2Exact))
        s2 = result.sigma2Exact * dfScale(result.sigma2ExactN, kdf);
      else if (args.forecastVarianceDf && std::isfinite(s2)) {
        const double ne = (double)arma::uvec(arma::find_finite(e)).n_elem;
        const double k = std::max(kdf, 1.0);
        if (ne - k > 0) s2 *= (ne - 1.0) / (ne - k);
      }
      result.stdpy = arma::sqrt(s2 * arma::cumsum(piResp % piResp));
    }
  }

  if (args.out2) {
    if (Nu > 0) {
      // Historical (in-sample) component contributions only -- this
      // doesn't extend `tfout` with nfor future rows.
      result.tfout.zeros(ly, Nu);
      for (int i = 0; i < Nu; ++i) {
        int inicond = (int)std::max(finalPolys[i + 1].first.n_elem, finalPolys[i + 1].second.n_elem) - 1;
        vec uCol = u.col(i);
        vec uext = arma::join_cols(vec(inicond, arma::fill::value(uCol.is_empty() ? 0.0 : uCol(0))), uCol);
        vec tfouti = filterSignal(finalPolys[i + 1].first, finalPolys[i + 1].second, uext);
        result.tfout.col(i) = tfouti.subvec(inicond, tfouti.n_elem - 1);
      }
      int Nout = Nu - NuIni;
      if (Nout == 1) result.y0 = result.y0 - result.tfout.submat(0, NuIni, ly - 1, NuIni);
      else if (Nout > 1) result.y0 = result.y0 - arma::sum(result.tfout.submat(0, NuIni, ly - 1, Nu - 1), 1);
    }
  }

  return result;
}

void penalizeCriteria(double &AIC, double &AICc, double &SBC, double &HQC, double n, int k) {
  if (!(n > 0) || k <= 0) return;
  double base = AIC; // log residual variance, as computed with no parameters
  AIC = base + 2.0 * k / n;
  AICc = AIC + 2.0 * k * (k + 1) / (n * (n - k - 1));
  SBC = base + k * std::log(n) / n;
  HQC = base + 2.0 * k * std::log(std::log(n)) / n;
}

TFResult modelTF(const vec &y, const ModelTFOptions &opts) {
  TFCallArgs args;
  args.y = y;
  args.u = opts.u;
  args.model = resolveModelInput(opts.model);
  args.nofs = opts.nofs;
  args.par0 = opts.par0;
  args.outlier = opts.outlier;
  args.optimizer = opts.optimizer;
  args.infoCriterionRefN = opts.infoCriterionRefN;
  args.lower = opts.lower;
  args.upper = opts.upper;
  if (!opts.fixedPar.is_empty() && opts.par0.is_empty())
    throw std::invalid_argument("modelTF: fixedPar needs par0 (the values to hold)");
  args.fixedPar = opts.fixedPar;
  args.out = args.unit = opts.report;
  args.out3 = opts.covariance;
  args.conditionalFirst = opts.conditionalFirst;
  args.analyticGradient = opts.analyticGradient;
  args.invertibilityWeight = opts.invertibilityWeight;
  args.stationarityWeight = opts.stationarityWeight;
  args.squareRootExact = opts.squareRootExact;
  args.estimateInitial = opts.estimateInitial;
  args.factoredNoise = opts.factoredNoise;
  args.exactCriteria = opts.exactCriteria;
  args.criterionExtraParams = std::max(0, opts.criterionExtraParams);
  args.forecastVarianceDf = opts.forecastVarianceDf;
  std::string m = opts.method;
  std::transform(m.begin(), m.end(), m.begin(), ::tolower);
  if (m == "eml") args.back = -1;
  else if (m == "cml") args.back = 0;
  else if (m == "none") {
    // No estimation: residuals/forecasts at par0 (the conditional form,
    // as in modelTF0's no-estimation branch). This used to fall through to
    // back = 0 with estimation still on, i.e. "NONE" silently meant CML.
    args.back = 0;
    args.estimate = false;
  } else {
    throw std::invalid_argument("modelTF: method must be \"EML\", \"CML\" or \"NONE\", got \"" + opts.method + "\"");
  }

  TFResult res = modelTF0(args);
  if (!args.estimate || (opts.lower.is_empty() && opts.upper.is_empty())) return res;

  // Active-set loop (see ModelTFOptions): hold every parameter that ended
  // on a bound fixed there and refit, from the previous pass's estimates
  // (the held ones exactly on their bounds) and with the exact likelihood
  // directly, not via the conditional one. Each pass used to restart from
  // the original starting values, because a short run left the BFGS
  // Hessian (then behind covpar) too crude; covpar now comes from the
  // observed Hessian.
  std::vector<std::string> names = parseModel(args.model).paramNames;
  arma::uword npar = names.size();
  // (the caller's fixedPar stay fixed, at their par0 values)
  std::vector<arma::uword> fixedIdx, callerFixed;
  std::vector<double> fixedVal;
  for (arma::uword i : opts.fixedPar)
    if (i < npar && i < res.par.n_elem) {
      fixedIdx.push_back(i);
      fixedVal.push_back(res.par(i));
      callerFixed.push_back(i);
    }
  for (arma::uword pass = 0; pass < npar; ++pass) {
    bool added = false;
    for (arma::uword i = 0; i < npar && i < res.par.n_elem; ++i) {
      if (std::find(fixedIdx.begin(), fixedIdx.end(), i) != fixedIdx.end()) continue;
      double lo = i < opts.lower.n_elem ? opts.lower(i) : -arma::datum::inf;
      double hi = i < opts.upper.n_elem ? opts.upper(i) : arma::datum::inf;
      double v = res.par(i), bound = 0;
      bool hit = false;
      if (std::isfinite(lo) && v <= lo + 1e-7 * std::max(1.0, std::fabs(lo))) { hit = true; bound = lo; }
      else if (std::isfinite(hi) && v >= hi - 1e-7 * std::max(1.0, std::fabs(hi))) { hit = true; bound = hi; }
      if (hit) {
        fixedIdx.push_back(i);
        fixedVal.push_back(bound);
        added = true;
      }
    }
    if (!added) break;
    args.fixedPar = arma::uvec(fixedIdx);
    args.fixedValues = vec(fixedVal);
    args.par0 = res.par.head(npar); // outlier terms (appended last) are re-detected
    args.conditionalFirst = false;
    args.exactHess0 = res.hessian; // ignored unless its size matches (no outlier terms)
    res = modelTF0(args);
  }
  for (arma::uword i : fixedIdx)
    if (std::find(callerFixed.begin(), callerFixed.end(), i) == callerFixed.end()) res.atBound.push_back(names[i]);
  return res;
}

} // namespace tf
