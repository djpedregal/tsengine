#include "autoarima.h"

#include "hannanrissanen.h"
#include "stl.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>

namespace tf {

namespace {

vec diffSeries(const vec &x, int lag) {
  return x.subvec(lag, x.n_elem - 1) - x.subvec(0, x.n_elem - 1 - lag);
}

// Robust to loRaw > hiRaw (returns loRaw in that degenerate case) unlike
// std::clamp, whose behavior is undefined when lo > hi.
int clampInt(int v, int loRaw, int hiRaw) {
  int lo = std::min(loRaw, hiRaw), hi = std::max(loRaw, hiRaw);
  return std::max(lo, std::min(hi, v));
}

// AutoArimaOptions::minSeasonalP/maxSeasonalP/etc. are empty-means-"every
// factor uses this default" per-factor vectors (see autoarima.h) -- this
// resolves one such field to a definite length-nSeason vector, or throws
// if the caller gave a length that doesn't match seasonalPeriods.
std::vector<int> resolvePerFactorBound(const std::vector<int> &v, int nSeason, int defaultVal,
                                       const char *name) {
  if (v.empty()) return std::vector<int>(nSeason, defaultVal);
  if ((int)v.size() != nSeason) {
    throw std::invalid_argument(std::string("modelTFauto: ") + name +
                                " must have length 0 (every factor uses the default) or "
                                "seasonalPeriods.size() (" + std::to_string(nSeason) + "), got " +
                                std::to_string(v.size()));
  }
  return v;
}

// One resolved bound vector per seasonal AR/MA/differencing order, each
// length nSeason -- computed once per modelTFauto() call and threaded
// through clampCandidate()/the stepwise neighbor search/the D[] loop
// instead of every call site re-checking AutoArimaOptions' raw
// (possibly-empty) vectors itself.
struct SeasonalBounds {
  std::vector<int> minP, maxP, minQ, maxQ, minD, maxD;
};

SeasonalBounds resolveSeasonalBounds(const AutoArimaOptions &opts, int nSeason) {
  SeasonalBounds b;
  b.minP = resolvePerFactorBound(opts.minSeasonalP, nSeason, 0, "minSeasonalP");
  b.maxP = resolvePerFactorBound(opts.maxSeasonalP, nSeason, 2, "maxSeasonalP");
  b.minQ = resolvePerFactorBound(opts.minSeasonalQ, nSeason, 0, "minSeasonalQ");
  b.maxQ = resolvePerFactorBound(opts.maxSeasonalQ, nSeason, 2, "maxSeasonalQ");
  b.minD = resolvePerFactorBound(opts.minSeasonalD, nSeason, 0, "minSeasonalD");
  b.maxD = resolvePerFactorBound(opts.maxSeasonalD, nSeason, 1, "maxSeasonalD");
  return b;
}

// Golden-section search for the minimizer of a unimodal-ish f on [a,b].
double goldenSectionMin(const std::function<double(double)> &f, double a, double b, double tol = 1e-5) {
  const double gr = (std::sqrt(5.0) - 1.0) / 2.0;
  double c = b - gr * (b - a), d = a + gr * (b - a);
  double fc = f(c), fd = f(d);
  while (std::fabs(b - a) > tol) {
    if (fc < fd) {
      b = d; d = c; fd = fc;
      c = b - gr * (b - a); fc = f(c);
    } else {
      a = c; c = d; fc = fd;
      d = a + gr * (b - a); fd = f(d);
    }
  }
  return (a + b) / 2.0;
}

// Reads off whichever of TFResult's four information criteria
// AutoArimaOptions::infoCriterion selects -- all four are always computed
// on every fit regardless, this just picks which one the search compares
// candidates on.
double criterionValue(const TFResult &res, InformationCriterion crit) {
  switch (crit) {
    case InformationCriterion::AIC: return res.AIC;
    case InformationCriterion::AICc: return res.AICc;
    case InformationCriterion::SBC: return res.SBC;
    case InformationCriterion::HQC: return res.HQC;
  }
  return res.AICc;
}

// Fills internal NaN gaps by linear interpolation, for the differencing-
// order heuristics only (ndiffs/nsdiffs need a plain finite series to
// regress on); the actual ARIMA fit handles real missing values properly
// itself via modelTF0's own interpolation, so this never touches `y` as
// passed to modelTF().
vec fillGapsForHeuristics(const vec &y) {
  vec w = y;
  arma::uvec finite = arma::find_finite(w);
  if (finite.n_elem < 2) return w;
  for (arma::uword k = 0; k + 1 < finite.n_elem; ++k) {
    arma::uword i0 = finite(k), i1 = finite(k + 1);
    if (i1 - i0 > 1) {
      double v0 = w(i0), v1 = w(i1);
      for (arma::uword t = i0 + 1; t < i1; ++t) {
        double frac = (double)(t - i0) / (double)(i1 - i0);
        w(t) = v0 + frac * (v1 - v0);
      }
    }
  }
  // Leading/trailing NaN runs (no bracketing finite value): hold at the
  // nearest finite endpoint.
  for (arma::uword t = 0; t < finite(0); ++t) w(t) = w(finite(0));
  for (arma::uword t = finite(finite.n_elem - 1) + 1; t < w.n_elem; ++t) w(t) = w(finite(finite.n_elem - 1));
  return w;
}

// Improved gap fill used only for modelTFauto's single up-front
// differencing-decision fill (`yClean`): everything downstream (nsdiffs
// on yClean, ndiffs on yClean's own seasonal differences) is a pure
// arithmetic transform of this one series with no NaN left to introduce,
// so this is the only place worth doing better than plain linear
// interpolation for that decision. Starts from the plain linear/hold-at-
// endpoint fill above, then, for each contiguous run of originally-
// missing points, looks for the nearest whole-cycle-shifted occurrence of
// that exact run (checking `period` and multiples of it, both directions,
// nearest first; if both directions have a complete match at the same
// distance, averages them) that is entirely observed in `y`, and adds
// that occurrence's own deviation from its mean on top of the linear
// baseline -- reconstructing the local seasonal shape plain linear
// interpolation flattens out (a flattened gap can understate the KPSS
// statistic enough to flip a d/D decision). Falls
// back to the plain linear/hold-at-endpoint value (no correction) for a
// run if no fully-observed shifted occurrence exists at any multiple of
// `period` within the series. `period < 2` (no seasonality configured)
// disables the correction entirely, returning the plain fill unchanged.
vec fillGapsSeasonal(const vec &y, int period) {
  vec w = fillGapsForHeuristics(y);
  if (period < 2) return w;
  arma::uword n = y.n_elem;

  arma::uvec missing = arma::find_nonfinite(y);
  arma::uword start = 0;
  for (arma::uword i = 1; i <= missing.n_elem; ++i) {
    if (i < missing.n_elem && missing(i) == missing(i - 1) + 1) continue;
    arma::uvec run = missing.subvec(start, i - 1);
    arma::uword len = run.n_elem;
    start = i;

    auto segmentFinite = [&](long long shift) {
      for (arma::uword j = 0; j < len; ++j) {
        long long idx = (long long)run(j) + shift;
        if (idx < 0 || idx >= (long long)n || !std::isfinite(y((arma::uword)idx))) return false;
      }
      return true;
    };
    auto segmentDeviation = [&](long long shift) {
      vec seg(len);
      for (arma::uword j = 0; j < len; ++j) seg(j) = y((arma::uword)((long long)run(j) + shift));
      return vec(seg - arma::mean(seg));
    };

    for (int k = 1; (long long)run(0) - (long long)k * period >= 0 ||
                    (long long)run(len - 1) + (long long)k * period < (long long)n;
         ++k) {
      long long shift = (long long)k * period;
      bool backFound = segmentFinite(-shift);
      bool fwdFound = segmentFinite(shift);
      if (!backFound && !fwdFound) continue;

      vec correction(len, arma::fill::zeros);
      int nSources = 0;
      if (backFound) { correction += segmentDeviation(-shift); ++nSources; }
      if (fwdFound) { correction += segmentDeviation(shift); ++nSources; }
      correction /= nSources;
      for (arma::uword j = 0; j < len; ++j) w(run(j)) += correction(j);
      break;
    }
  }
  return w;
}

} // namespace

double kpssStatistic(const vec &xIn) {
  // Public function -- callable directly, not just via ndiffs()'s own
  // already-filled input -- so it needs to be safe against NaN itself.
  if (arma::uvec(arma::find_finite(xIn)).n_elem < 2)
    throw std::invalid_argument("kpssStatistic: needs at least 2 finite observations");
  vec x = fillGapsForHeuristics(xIn);
  int T = (int)x.n_elem;
  double xbar = arma::mean(x);
  vec e = x - xbar;
  vec S = arma::cumsum(e);
  // Bandwidth (lag truncation) for the long-run variance correction:
  // trunc(3*sqrt(T)/13) (urca::ur.kpss's use.lag = trunc(3*sqrt(T)/13)),
  // not the KPSS (1992) paper's general-purpose "short" bandwidth
  // recommendation (floor(4*(T/100)^0.25)): on log(AirPassengers) after one
  // seasonal difference (T=132), the paper's bandwidth gives L=4 and a
  // statistic of 0.368 (below the 5% critical value 0.463, so no further
  // differencing), while this one gives L=2 and a statistic of 0.537
  // (above it) -- exactly the difference between not finding vs. finding
  // the classic ARIMA(0,1,1)(0,1,1)_12 "airline model" for that series.
  int L = (int)std::trunc(3.0 * std::sqrt((double)T) / 13.0);
  if (L < 0) L = 0;
  if (L > T - 1) L = T - 1;
  double sigma2 = arma::dot(e, e) / T;
  for (int l = 1; l <= L; ++l) {
    double gammaL = arma::dot(e.subvec(l, T - 1), e.subvec(0, T - 1 - l)) / T;
    double w = 1.0 - (double)l / (L + 1);
    sigma2 += 2.0 * w * gammaL;
  }
  if (sigma2 <= 0) return 0.0;
  return arma::dot(S, S) / ((double)T * (double)T * sigma2);
}

int ndiffs(const vec &yIn, int minD, int maxD, double criticalValue05) {
  if (arma::uvec(arma::find_finite(yIn)).n_elem < 2)
    throw std::invalid_argument("ndiffs: needs at least 2 finite observations");
  vec w = fillGapsForHeuristics(yIn);
  int d = 0;
  while (d < minD && (int)w.n_elem >= 2) { w = diffSeries(w, 1); ++d; }
  while (d < maxD && (int)w.n_elem >= 8 && kpssStatistic(w) > criticalValue05) {
    w = diffSeries(w, 1);
    ++d;
  }
  return d;
}

int nsdiffs(const vec &yIn, int s, int minD, int maxD, double threshold) {
  if (arma::uvec(arma::find_finite(yIn)).n_elem < 2)
    throw std::invalid_argument("nsdiffs: needs at least 2 finite observations");
  vec w = fillGapsForHeuristics(yIn);
  int D = 0;
  while (D < minD && (int)w.n_elem > s) { w = diffSeries(w, s); ++D; }
  while (D < maxD && (int)w.n_elem >= 3 * s) {
    arma::uword n = w.n_elem - s;
    mat X(n, 2, arma::fill::ones);
    X.col(1) = w.subvec(0, n - 1);
    vec Y = w.subvec(s, w.n_elem - 1);
    vec coef;
    bool solved = arma::solve(coef, X, Y);
    double phi = solved ? coef(1) : 0.0;
    if (std::fabs(phi) < threshold) break;
    w = diffSeries(w, s);
    ++D;
  }
  return D;
}

double boxcox(double y, double lambda) {
  if (std::fabs(lambda) < 1e-8) return std::log(y);
  return (std::pow(y, lambda) - 1.0) / lambda;
}

double boxcoxInv(double w, double lambda) {
  if (std::fabs(lambda) < 1e-8) return std::exp(w);
  double v = lambda * w + 1.0;
  if (v <= 0) return arma::datum::nan;
  return std::pow(v, 1.0 / lambda);
}

vec boxcoxTransform(const vec &y, double lambda) {
  vec out(y.n_elem);
  for (arma::uword i = 0; i < y.n_elem; ++i) out(i) = std::isfinite(y(i)) ? boxcox(y(i), lambda) : arma::datum::nan;
  return out;
}

double guerreroLambda(const vec &y, int period, double lower, double upper) {
  // Blocks of length max(2, period) over the last floor(n/len)*len
  // observations (the first n mod len are dropped), missing values skipped
  // within each block.
  const int len = std::max(2, period);
  const int n = (int)y.n_elem;
  const int numBlocks = n / len;
  // Lambda 1 when n <= 2*period for a seasonal period; for len = 2
  // (non-seasonal) two blocks are needed for a spread.
  if ((len > 2 && n <= 2 * len) || numBlocks < 2) return 1.0;
  arma::uvec finiteIdx = arma::find_finite(y);
  if (!finiteIdx.is_empty() && arma::any(y.elem(finiteIdx) <= 0)) lower = std::max(lower, 0.0);

  // Block means and standard deviations do not depend on lambda.
  const int first = n - numBlocks * len;
  vec bmean(numBlocks), bsd(numBlocks);
  for (int j = 0; j < numBlocks; ++j) {
    vec block = y.subvec(first + j * len, first + (j + 1) * len - 1);
    vec v = block.elem(arma::find_finite(block));
    bmean(j) = v.is_empty() ? arma::datum::nan : arma::mean(v);
    bsd(j) = v.n_elem < 2 ? arma::datum::nan : arma::stddev(v);
  }

  auto cv = [&](double lambda) -> double {
    vec ratio = bsd / arma::pow(bmean, 1.0 - lambda);
    ratio = ratio.elem(arma::find_finite(ratio));
    if (ratio.n_elem < 2) return arma::datum::inf;
    double m = arma::mean(ratio);
    if (m == 0) return arma::datum::inf;
    return arma::stddev(ratio) / m;
  };
  return goldenSectionMin(cv, lower, upper);
}

namespace {

struct Candidate {
  int p = 0, q = 0;
  std::vector<int> P, Q; // per seasonal factor
  bool mean = false;
};

std::vector<int> buildNoiseVec(const Candidate &c, int d, const std::vector<int> &D,
                               const std::vector<int> &periods) {
  std::vector<int> v = {c.p, d, c.q};
  for (size_t i = 0; i < periods.size(); ++i) {
    v.push_back(c.P[i]);
    v.push_back(D[i]);
    v.push_back(c.Q[i]);
  }
  for (int s : periods) v.push_back(s);
  return v;
}

Candidate candidateFromNoiseVec(const std::vector<int> &v, bool mean, int nSeason) {
  Candidate c;
  c.p = v[0];
  c.q = v[2];
  c.P.resize(nSeason);
  c.Q.resize(nSeason);
  for (int i = 0; i < nSeason; ++i) {
    c.P[i] = v[3 + 3 * i];
    c.Q[i] = v[3 + 3 * i + 2];
  }
  c.mean = mean;
  return c;
}

std::string candidateKey(const Candidate &c) {
  std::ostringstream ss;
  ss << c.p << "," << c.q << "|";
  for (int v : c.P) ss << v << ",";
  ss << "|";
  for (int v : c.Q) ss << v << ",";
  ss << "|" << (c.mean ? 1 : 0);
  return ss.str();
}

Candidate clampCandidate(Candidate c, const AutoArimaOptions &opts, const SeasonalBounds &sb) {
  c.p = clampInt(c.p, opts.minP, opts.maxP);
  c.q = clampInt(c.q, opts.minQ, opts.maxQ);
  for (size_t i = 0; i < c.P.size(); ++i) c.P[i] = clampInt(c.P[i], sb.minP[i], sb.maxP[i]);
  for (size_t i = 0; i < c.Q.size(); ++i) c.Q[i] = clampInt(c.Q[i], sb.minQ[i], sb.maxQ[i]);
  std::vector<int *> comps = {&c.p, &c.q};
  std::vector<int> floors = {opts.minP, opts.minQ};
  for (size_t i = 0; i < c.P.size(); ++i) { comps.push_back(&c.P[i]); floors.push_back(sb.minP[i]); }
  for (size_t i = 0; i < c.Q.size(); ++i) { comps.push_back(&c.Q[i]); floors.push_back(sb.minQ[i]); }
  auto total = [&] {
    int s = 0;
    for (auto *p : comps) s += *p;
    return s;
  };
  // Reducing below the per-component floor would violate a minimum the
  // caller explicitly asked for, so once every component sits at its own
  // floor this loop just stops -- maxOrder itself is then unreachable and
  // silently not enforced for this candidate (the floors take priority).
  while (total() > opts.maxOrder) {
    int bestIdx = -1, bestVal = -1;
    for (size_t i = 0; i < comps.size(); ++i)
      if (*comps[i] > floors[i] && *comps[i] > bestVal) { bestVal = *comps[i]; bestIdx = (int)i; }
    if (bestIdx < 0) break;
    (*comps[bestIdx])--;
  }
  return c;
}

// Builds one caller-fixed TF input's model-string component, either from
// its own hand-written DSL string (FixedInput::model, used verbatim when
// non-empty) or from numOrder/denOrder (the same free-parameter, dense-
// consecutive-lag convention as ordersToModelStrings' own TF-input
// codegen, naming u<ci>_b<j>/u<ci>_d<j> -- ci is this input's 1-based
// position among the model's components, matching that same convention).
std::string buildFixedInputString(int ci, const FixedInput &fi) {
  if (!fi.model.empty()) return fi.model;
  std::ostringstream unum;
  unum << "(";
  for (int j = 0; j <= fi.numOrder; ++j) {
    if (j > 0) unum << "+";
    unum << "u" << ci << "_b" << j;
    if (j > 0) unum << "*B" << j;
  }
  unum << ")";
  std::string comp = unum.str();
  if (fi.denOrder > 0) {
    std::ostringstream uden;
    uden << "(1";
    for (int j = 1; j <= fi.denOrder; ++j) uden << "-u" << ci << "_d" << j << "*B" << j;
    uden << ")";
    comp += "/" + uden.str();
  }
  return comp;
}

// Appends the caller's fixed-order/fixed-model additional inputs (never
// searched) and, if requested, a constant-regressor "mean" term, as
// model-string components + matching u columns. Shared by the search,
// the common-sample-size re-evaluation pass, and the final refit, so all
// three ever build a model the same way. With `drift` the constant's
// column is the time index 1..T instead of ones (AutoArimaOptions::
// allowDrift: a model with one difference, which turns it into a constant).
void appendFixedInputsAndMean(std::vector<std::string> &modelStrings, mat &u, bool mean,
                              const std::vector<FixedInput> &fixedInputs, arma::uword T, bool drift = false) {
  if (fixedInputs.empty() && !mean) return;
  u.set_size(T, fixedInputs.size() + (mean ? 1 : 0));
  arma::uword col = 0;
  for (auto &fi : fixedInputs) {
    int ci = (int)modelStrings.size(); // 1-based position among all components (noise is index 0)
    modelStrings.push_back(buildFixedInputString(ci, fi));
    u.col(col++) = fi.u;
  }
  if (mean) {
    int ci = (int)modelStrings.size();
    modelStrings.push_back("(u" + std::to_string(ci) + "_b0)");
    u.col(col) = drift ? arma::regspace<vec>(1.0, (double)T) : vec(T, arma::fill::ones);
  }
}

// Forecast horizon h (0 = none) of a final fit built by
// appendFixedInputsAndMean(). Without inputs it is a plain count; with
// inputs the future input values must be given as a matrix, since modelTF0
// reads a count as the next value of the *first* input and forecasts one
// step (so a model with a constant used to return a single meaningless
// forecast). The constant's column (the last one, when `mean`) is 1, or
// T+1..T+h for a drift (T = fo.u's rows); a
// caller's fixed input has no known future here, so its forecasts are NaN.
// Outlier dummies that modelTF's own detection appends are extended with
// zeros by modelTF0 itself.
void setForecastHorizon(ModelTFOptions &fo, int h, bool mean, bool drift = false) {
  if (h <= 0) {
    fo.nofs.empty = true;
    fo.nofs.isCount = false;
    return;
  }
  fo.nofs.empty = false;
  if (fo.u.n_cols == 0) {
    fo.nofs.isCount = true;
    fo.nofs.count = (double)h;
    return;
  }
  fo.nofs.isCount = false;
  fo.nofs.futureInputs = mat(h, fo.u.n_cols, arma::fill::value(arma::datum::nan));
  if (mean) {
    if (drift) {
      double T = (double)fo.u.n_rows;
      fo.nofs.futureInputs.col(fo.u.n_cols - 1) = arma::regspace<vec>(T + 1.0, T + (double)h);
    } else {
      fo.nofs.futureInputs.col(fo.u.n_cols - 1).ones();
    }
  }
}

struct EvalContext {
  const vec *y;
  std::vector<int> seasonalPeriods;
  std::vector<int> D;
  int d = 0;
  OptimizerMethod optimizer;
  InformationCriterion infoCriterion;
  const std::vector<FixedInput> *fixedInputs;

  // identificationMethod == HannanRissanen only (see IdentificationMethod's
  // doc comment in autoarima.h): wSearch is the already-differenced
  // (by ctx.d/ctx.D), gap-filled noise series fed to hannanRissanen();
  // wInputs is every fixedInputs column differenced/gap-filled the same
  // way, column-aligned with *fixedInputs. Both precomputed once in
  // modelTFauto() (d/D are fixed for the whole search), not per candidate.
  IdentificationMethod identificationMethod = IdentificationMethod::FullML;
  const vec *wSearch = nullptr;
  const mat *wInputs = nullptr;
  bool hrBiasCorrect = true;

  // The search's constant (Candidate::mean) is a drift (d+sum(D_i)==1, see
  // AutoArimaOptions::allowDrift): its column is the time index, and
  // driftStep is what the differencing turns it into (1 for d = 1, the
  // period for one seasonal difference) -- Hannan-Rissanen's intercept on
  // the differenced series divided by it is the drift's gain.
  bool drift = false;
  double driftStep = 1.0;

  // FullML only: score the candidates by exact ML, sigma^2 counted in the
  // criteria (AutoArimaOptions::exactSearchMaxN), instead of conditional ML.
  bool exact = false;
};

// Rejects a Hannan-Rissanen candidate whose implied AR or MA polynomial
// (regular, or any seasonal factor's own, each checked independently --
// HR approximates the multiplicative structure by its additive lag set,
// see hannanrissanen.h, so checking each polynomial on its own is exactly
// consistent with that approximation) has a root within modelspec.cpp's
// own near-unit-root threshold (0.997, on the scale of the polynomial's
// own lags: |c| > 0.997 for 1+c*B^s) -- mirrors evaluateCandidate()'s
// checkUnitRoots() call for the FullML path, but computed directly from
// HR's own coefficients instead of round-tripping through the DSL parser.
bool hrPolyHasNearUnitRoot(const Poly &p) {
  return anyRootModulusAbove(p, 0.997);
}

bool hrUnitRootReject(const HRResult &hr, int p, int q, const std::vector<int> &P, const std::vector<int> &Q,
                      const std::vector<int> &periods) {
  if (p > 0) {
    Poly ar(p + 1, arma::fill::zeros);
    ar(0) = 1.0;
    for (int j = 1; j <= p; ++j) ar(j) = -hr.arCoef(j - 1);
    if (hrPolyHasNearUnitRoot(ar)) return true;
  }
  if (q > 0) {
    Poly ma(q + 1, arma::fill::zeros);
    ma(0) = 1.0;
    for (int j = 1; j <= q; ++j) ma(j) = hr.maCoef(j - 1);
    if (hrPolyHasNearUnitRoot(ma)) return true;
  }
  for (size_t f = 0; f < periods.size(); ++f) {
    int s = periods[f];
    if (P[f] > 0) {
      Poly sar((arma::uword)(s * P[f] + 1), arma::fill::zeros);
      sar(0) = 1.0;
      for (int j = 1; j <= P[f]; ++j) sar((arma::uword)(s * j)) = -hr.sarCoef[f](j - 1);
      if (hrPolyHasNearUnitRoot(sar)) return true;
    }
    if (Q[f] > 0) {
      Poly sma((arma::uword)(s * Q[f] + 1), arma::fill::zeros);
      sma(0) = 1.0;
      for (int j = 1; j <= Q[f]; ++j) sma((arma::uword)(s * j)) = hr.smaCoef[f](j - 1);
      if (hrPolyHasNearUnitRoot(sma)) return true;
    }
  }
  return false;
}

// Maps a HRResult's coefficients onto modelTF0's own parameter ordering
// for this candidate's model (parseModel()'s first-appearance order over
// the generated DSL string, read from `spec.paramNames` rather than
// re-derived by hand, so this can't silently drift out of sync with
// ordersToModelStrings()/buildFixedInputString()'s own naming). Needed
// because AutoArimaCandidate::par is later fed back into modelTF0 as
// `par0` with `estimate=false` (the post-search common-sample-size pass)
// -- that call evaluates the *real* residuals/likelihood at this par, so
// the search's final candidate comparison is always made on the genuine
// model, not on HR's own (approximate) sigma^2, regardless of which
// method scored the candidate during the stepwise walk.
// (`meanScale`: the constant's column after differencing -- 1 for a mean,
// EvalContext::driftStep for a drift -- so its gain is the differenced
// series' mean over meanScale. That mean is hr.impliedMean, not the
// regression's intercept hr.mean, which is mean * (1 - sum AR): with the
// intercept, every AR candidate with a constant was re-scored around the
// wrong level, and on series far from zero white noise won.)
vec hrResultToParVector(const HRResult &hr, const ModelSpec &spec, const Candidate &c,
                        const std::vector<int> &seasonalPeriods, const std::vector<FixedInput> &fixedInputs,
                        double meanScale = 1.0) {
  std::map<std::string, double> vals;
  for (int j = 1; j <= c.p; ++j) vals["ar" + std::to_string(j)] = hr.arCoef(j - 1);
  for (int j = 1; j <= c.q; ++j) vals["ma" + std::to_string(j)] = hr.maCoef(j - 1);
  for (size_t f = 0; f < seasonalPeriods.size(); ++f) {
    for (int j = 1; j <= c.P[f]; ++j)
      vals["sar" + std::to_string(f + 1) + "_" + std::to_string(j)] = hr.sarCoef[f](j - 1);
    for (int j = 1; j <= c.Q[f]; ++j)
      vals["sma" + std::to_string(f + 1) + "_" + std::to_string(j)] = hr.smaCoef[f](j - 1);
  }
  int nInputs = (int)fixedInputs.size();
  for (int k = 0; k < nInputs; ++k) {
    int ci = k + 1;
    for (int j = 0; j <= fixedInputs[k].numOrder; ++j)
      vals["u" + std::to_string(ci) + "_b" + std::to_string(j)] = hr.inputCoef[k](j);
  }
  if (c.mean) vals["u" + std::to_string(nInputs + 1) + "_b0"] = hr.impliedMean / meanScale;

  vec par(spec.paramNames.size(), arma::fill::zeros);
  for (size_t i = 0; i < spec.paramNames.size(); ++i) {
    auto it = vals.find(spec.paramNames[i]);
    if (it != vals.end()) par(i) = it->second;
  }
  return par;
}

// Rejects a Hannan-Rissanen candidate whose regular (or any seasonal
// factor's own) AR and MA polynomials share a near-common root -- a sign
// of overparametrization/cancellation, independent of hrUnitRootReject()'s
// own near-*unit*-root check above (a cancelling pair of roots need not be
// anywhere near the unit circle at all). Not itself from gomez-maravall.pdf's
// own sec 7.3.3 description of the BIC_{p,q} search (which only describes
// outright rejection for a root *within* the unit circle, p.184-185) --
// this is standard ARMA-identification practice (the same spirit as
// gomezDifferencing()'s own step 2 cancellation check, sec 7.3.2, just
// applied here to the order search instead of the differencing decision),
// added specifically because modelTFautoGM()'s own search is an
// *exhaustive* grid (unlike modelTFauto()'s greedy stepwise walk from a
// handful of seeds): rejecting an overparametrized, near-cancelling
// candidate doesn't lose anything here, since its reduced (one-order-lower)
// sibling is already independently evaluated as part of the same grid, and
// simply wins on BIC once the redundant richer candidate stops competing
// for it -- no separate "construct the reduced candidate" step is needed.
// Reuses gomezCancellationThreshold (the same scale gomezDifferencing()'s
// own cancellation check uses) rather than adding a dedicated parameter.
bool hrCancellationReject(const HRResult &hr, int p, int q, const std::vector<int> &P, const std::vector<int> &Q,
                          const std::vector<int> &periods, double cancellationThreshold) {
  auto nearPair = [&](const arma::cx_vec &a, const arma::cx_vec &b) {
    for (const auto &x : a)
      for (const auto &y : b)
        if (std::abs(x - y) < cancellationThreshold) return true;
    return false;
  };
  if (p > 0 && q > 0) {
    Poly ar(p + 1, arma::fill::zeros);
    ar(0) = 1.0;
    for (int j = 1; j <= p; ++j) ar(j) = -hr.arCoef(j - 1);
    Poly ma(q + 1, arma::fill::zeros);
    ma(0) = 1.0;
    for (int j = 1; j <= q; ++j) ma(j) = hr.maCoef(j - 1);
    if (nearPair(arma::roots(ar), arma::roots(ma))) return true;
  }
  for (size_t f = 0; f < periods.size(); ++f) {
    if (P[f] > 0 && Q[f] > 0) {
      int s = periods[f];
      Poly sar((arma::uword)(s * P[f] + 1), arma::fill::zeros);
      sar(0) = 1.0;
      for (int j = 1; j <= P[f]; ++j) sar((arma::uword)(s * j)) = -hr.sarCoef[f](j - 1);
      Poly sma((arma::uword)(s * Q[f] + 1), arma::fill::zeros);
      sma(0) = 1.0;
      for (int j = 1; j <= Q[f]; ++j) sma((arma::uword)(s * j)) = hr.smaCoef[f](j - 1);
      if (nearPair(arma::roots(sar), arma::roots(sma))) return true;
    }
  }
  return false;
}

std::vector<HRInput> buildHRInputs(const std::vector<FixedInput> &fixedInputs) {
  std::vector<HRInput> hrInputs;
  for (size_t i = 0; i < fixedInputs.size(); ++i)
    hrInputs.push_back(HRInput{(arma::uword)i, fixedInputs[i].numOrder, 0, -1});
  return hrInputs;
}

// Fits one (p,q)(P,Q) combination via Hannan-Rissanen and rejects it
// (hr.ok forced false) on failure or a near-unit-root implied polynomial
// -- the common first step of both evaluateCandidateHR() (scores within
// modelTFauto()'s own HK stepwise search) and evaluateGM() (scores within
// modelTFautoGM()'s own sequential BIC search) below.
HRResult scoreHR(const vec &wSearch, const mat &wInputs, const std::vector<FixedInput> &fixedInputs, int p, int q,
                 const std::vector<int> &P, const std::vector<int> &Q, const std::vector<int> &seasonalPeriods,
                 bool mean, bool biasCorrect) {
  HRResult hr = hannanRissanen(wSearch, wInputs, buildHRInputs(fixedInputs), p, q, P, Q, seasonalPeriods, mean, 0,
                               biasCorrect);
  if (!hr.ok || !std::isfinite(hr.sigma2) || hr.sigma2 <= 0) { hr.ok = false; return hr; }
  if (hrUnitRootReject(hr, p, q, P, Q, seasonalPeriods)) { hr.ok = false; return hr; }
  return hr;
}

// Scores one candidate via the fast Hannan-Rissanen method instead of a
// qnpp fit (see IdentificationMethod::HannanRissanen's doc comment).
AutoArimaCandidate evaluateCandidateHR(const Candidate &c, const EvalContext &ctx) {
  AutoArimaCandidate result;
  result.includeMean = c.mean;
  try {
    auto noiseVec = buildNoiseVec(c, ctx.d, ctx.D, ctx.seasonalPeriods);
    result.noiseOrders = noiseVec;

    HRResult hr = scoreHR(*ctx.wSearch, *ctx.wInputs, *ctx.fixedInputs, c.p, c.q, c.P, c.Q, ctx.seasonalPeriods,
                          c.mean, ctx.hrBiasCorrect);
    if (!hr.ok) return result;

    double N = (double)hr.nobsUsed;
    int npar = hr.nParams;
    double ldsigma = std::log(hr.sigma2);
    // Same per-observation AIC/AICc/SBC/HQC convention modeltf.cpp's own
    // modelTF0() uses, so HR-mode scores stay comparable
    // to FullML-mode scores and to the post-search common-N re-ranking
    // pass's own (real-likelihood) recomputation.
    double AIC = ldsigma + 2.0 * npar / N;
    // (the correction over N too, as penalizeCriteria(); it was N times too
    // large until 2026-11-12)
    double AICc = AIC + 2.0 * npar * (npar + 1) / (N * (N - npar - 1));
    double SBC = ldsigma + npar * std::log(N) / N;
    double HQC = ldsigma + 2.0 * npar * std::log(std::log(N)) / N;
    double score = AICc;
    switch (ctx.infoCriterion) {
      case InformationCriterion::AIC: score = AIC; break;
      case InformationCriterion::SBC: score = SBC; break;
      case InformationCriterion::HQC: score = HQC; break;
      case InformationCriterion::AICc: score = AICc; break;
    }
    if (!std::isfinite(score)) return result;

    // Only the resulting DSL strings (-> spec.paramNames) are used below;
    // dummyU's actual contents are discarded. Still sized by ctx.y's
    // length (the full, undifferenced series `fi.u` itself is that long),
    // not ctx.wSearch's shorter, differenced length -- appendFixedInputs
    // AndMean() assigns `fi.u` into it directly and would throw on a size
    // mismatch otherwise.
    std::vector<std::string> model = {ordersToModelStrings({noiseVec})[0]};
    mat dummyU;
    appendFixedInputsAndMean(model, dummyU, c.mean, *ctx.fixedInputs, ctx.y->n_elem, ctx.drift);
    ModelSpec spec = parseModel(model);
    result.par = hrResultToParVector(hr, spec, c, ctx.seasonalPeriods, *ctx.fixedInputs,
                                     ctx.drift ? ctx.driftStep : 1.0);

    result.aicc = AICc;
    result.score = score;
    result.infoN = N;
    result.ok = true;
  } catch (...) {
    // Same handling as evaluateCandidate(): a candidate that fails to
    // score is simply excluded from the search.
  }
  return result;
}

// One (p,q)(P,Q) combination tried during modelTFautoGM()'s own sequential
// BIC search. Unlike evaluateCandidateHR() above, `bic` is HR's own
// BIC_{p,q} (HRResult::bic) used as-is -- the exact quantity the book's
// algorithm compares (p.184) -- not converted to an AIC-family score (that
// conversion exists only so HR-mode scores stay comparable to FullML-mode
// ones within modelTFauto()'s *same* stepwise search; modelTFautoGM()
// never mixes with FullML, so there's nothing to stay comparable to).
struct GMCandidate {
  int p = 0, q = 0;
  std::vector<int> P, Q;
  double bic = arma::datum::inf;
  HRResult hr;
  bool ok = false;
};

GMCandidate evaluateGM(int p, int q, const std::vector<int> &P, const std::vector<int> &Q, const vec &wSearch,
                       const mat &wInputs, const std::vector<FixedInput> &fixedInputs,
                       const std::vector<int> &seasonalPeriods, bool mean, bool biasCorrect,
                       double cancellationThreshold) {
  GMCandidate c;
  c.p = p;
  c.q = q;
  c.P = P;
  c.Q = Q;
  try {
    HRResult hr = scoreHR(wSearch, wInputs, fixedInputs, p, q, P, Q, seasonalPeriods, mean, biasCorrect);
    if (!hr.ok) return c;
    if (hrCancellationReject(hr, p, q, P, Q, seasonalPeriods, cancellationThreshold)) return c;
    c.hr = hr;
    c.bic = hr.bic;
    c.ok = true;
  } catch (...) {
    // A candidate that fails to score is simply excluded, same handling as
    // evaluateCandidate()/evaluateCandidateHR() above.
  }
  return c;
}

// Every candidate is fitted from modelTF0's default start. Warm-starting a
// neighbour from its parent's estimates (new AR/MA terms at 0) was tried:
// the hourly search 24/168 went 1030 -> 660 ms, but candidates stopped at
// the optimum nearest the parent and the search chose worse models on 2 of
// 10 series (UKgas AICc -4.460 -> -4.258, WWWusage 2.317 -> 2.348).
AutoArimaCandidate evaluateCandidate(const Candidate &c, const EvalContext &ctx) {
  if (ctx.identificationMethod == IdentificationMethod::HannanRissanen) return evaluateCandidateHR(c, ctx);
  AutoArimaCandidate result;
  result.includeMean = c.mean;
  try {
    auto noiseVec = buildNoiseVec(c, ctx.d, ctx.D, ctx.seasonalPeriods);
    result.noiseOrders = noiseVec;
    std::vector<std::string> model = {ordersToModelStrings({noiseVec})[0]};
    mat u;
    appendFixedInputsAndMean(model, u, c.mean, *ctx.fixedInputs, ctx.y->n_elem, ctx.drift);
    TFCallArgs args;
    args.y = *ctx.y;
    args.u = u;
    args.model = model;
    // Exact ML (CML start, then EML, as the final fit) on short series,
    // sigma^2 counted in the criteria as a parameter; conditional ML
    // otherwise, much cheaper for a many-candidate search on long series
    // (AutoArimaOptions::exactSearchMaxN). Same (d,D) throughout either way.
    args.back = ctx.exact ? -2 : 0;
    if (ctx.exact) args.criterionExtraParams = 1;
    args.outlier = vec({0.0}); // no outlier detection during order search (see file comment)
    args.optimizer = ctx.optimizer;
    args.out = args.out2 = args.out3 = args.unit = false;
    // No infoCriterionRefN here: candidates are scored on their own
    // native sample size during the search and put on a common footing
    // afterward, once every candidate's fate is known (see the pass
    // after the stepwise loop in modelTFauto).
    TFResult res = modelTF0(args);

    ModelSpec spec = parseModel(args.model);
    auto [numFlag, denFlag] = checkUnitRoots(spec.components[0], res.par);
    if (numFlag || denFlag) return result; // reject near-unit-root candidates (ok stays false)

    result.aicc = res.AICc;
    result.score = criterionValue(res, ctx.infoCriterion);
    result.infoN = res.infoN;
    result.par = res.par;
    result.ok = std::isfinite(result.score);
  } catch (...) {
    // Leave ok=false: a candidate that fails to fit is simply excluded
    // from the search.
  }
  return result;
}

} // namespace

namespace {

// Index of `name` in the parameter list parseModel(model) would assign,
// or -1 if absent -- used instead of hardcoding positions so
// logLevelTest()/gomezDifferencing() don't have to assume parseModel's
// first-appearance parsing order (numerator names before denominator
// names within a component) matches any particular hand-picked layout.
int paramIndex(const std::vector<std::string> &model, const std::string &name) {
  ModelSpec spec = parseModel(model);
  for (size_t i = 0; i < spec.paramNames.size(); ++i)
    if (spec.paramNames[i] == name) return (int)i;
  return -1;
}

double parByName(const TFResult &r, const std::vector<std::string> &model, const std::string &name) {
  int idx = paramIndex(model, name);
  return (idx >= 0 && idx < (int)r.par.n_elem) ? r.par(idx) : 0.0;
}

// "(1+ma1*B)(1+sma1*Bs1)(1+sma2*Bs2).../(1-B)(1-Bs1)(1-Bs2)..." -- the
// airline model (0,1,1)(0,1,1)_{s_i}, one seasonal MA factor per
// seasonalPeriods entry, generalized the same way the rest of this file
// generalizes single-seasonality algorithms. Shared by logLevelTest()
// (fits it in both levels and logs) and modelTFautoRobust() (fits it as
// the default "robust" model, sec 7.4.3).
std::string airlineModelString(const std::vector<int> &seasonalPeriods) {
  std::ostringstream num, den;
  num << "(1+ma1*B)";
  den << "(1-B)";
  int k = 1;
  for (int s : seasonalPeriods) {
    num << "(1+sma" << k << "*B" << s << ")";
    den << "(1-B" << s << ")";
    ++k;
  }
  return num.str() + "/" + den.str();
}

// Inverse roots of 1 + sign*(c(0) x + ... + c(n-1) x^n), x = B or B^s
// (sign -1: an AR factor "(1-ar1*B-...)", +1: an MA factor "(1+ma1*B+...)").
arma::cx_vec factorInverseRoots(const vec &c, double sign) {
  if (c.is_empty()) return arma::cx_vec();
  Poly p(c.n_elem + 1);
  p(0) = 1.0;
  p.subvec(1, c.n_elem) = sign * c;
  return arma::roots(p);
}

// The largest real, positive inverse root of an AR factor (0 if none): a
// value near 1 is the factor (1 - x), a difference.
double largestPositiveRealInverseRoot(const vec &arCoefs) {
  double best = 0.0;
  for (auto &z : factorInverseRoots(arCoefs, -1.0))
    if (std::fabs(z.imag()) <= 1e-6 * std::max(1.0, std::abs(z)) && z.real() > best) best = z.real();
  return best;
}

// Coefficients prefix1..prefix<n> of `par` (0 where a name is absent).
vec coefsByName(const ModelSpec &spec, const vec &par, const std::string &prefix, int n) {
  vec c(std::max(n, 0), arma::fill::zeros);
  for (int j = 1; j <= n; ++j)
    for (size_t i = 0; i < spec.paramNames.size() && i < par.n_elem; ++i)
      if (spec.paramNames[i] == prefix + std::to_string(j)) c(j - 1) = par(i);
  return c;
}

// Which AR factors the unit-root step below converted.
struct UnitRootConversion {
  bool regular = false;
  std::vector<bool> seasonal;
  bool any() const { return regular || std::find(seasonal.begin(), seasonal.end(), true) != seasonal.end(); }
};

// AutoArimaOptions::unitRootDifferencing: in a fit whose noise model was
// built by ordersToModelStrings() from (cand, d, D), every AR factor
// (regular, or seasonal factor f's) with a real inverse root w > threshold
// loses one order and gains one difference of its own lag, within the
// order/differencing bounds -- unless an MA root of the same factor type
// lies within 0.15 of w, which is AR/MA cancellation (both should go, not
// become a difference). The mean is dropped, since the search only allows
// it without differencing. Updates cand/d/D in place.
UnitRootConversion unitRootsToDifferences(const TFResult &fit, const ModelSpec &spec, double threshold,
                                          Candidate &cand, int &d, std::vector<int> &D, int minP, int maxD,
                                          const std::vector<int> &minSP, const std::vector<int> &maxSD) {
  UnitRootConversion conv;
  conv.seasonal.assign(D.size(), false);
  if (threshold <= 0 || spec.paramNames.size() != fit.par.n_elem) return conv;
  auto converts = [&](const vec &ar, const vec &ma) {
    double w = largestPositiveRealInverseRoot(ar);
    if (w <= threshold) return false;
    for (auto &z : factorInverseRoots(ma, 1.0))
      if (std::abs(z - std::complex<double>(w, 0.0)) < 0.15) return false;
    return true;
  };
  if (cand.p > minP && d < maxD &&
      converts(coefsByName(spec, fit.par, "ar", cand.p), coefsByName(spec, fit.par, "ma", cand.q))) {
    cand.p--;
    d++;
    conv.regular = true;
  }
  for (size_t f = 0; f < D.size(); ++f) {
    std::string k = std::to_string(f + 1) + "_";
    if (cand.P[f] > minSP[f] && D[f] < maxSD[f] &&
        converts(coefsByName(spec, fit.par, "sar" + k, cand.P[f]),
                 coefsByName(spec, fit.par, "sma" + k, cand.Q[f]))) {
      cand.P[f]--;
      D[f]++;
      conv.seasonal[f] = true;
    }
  }
  if (conv.any()) cand.mean = false;
  return conv;
}

// Over-differencing guard for the refit after unitRootsToDifferences(): a
// converted factor type whose MA part now has a near-unit root says the
// new difference was not needed.
bool overdifferenced(const TFResult &fit, const ModelSpec &spec, const Candidate &cand,
                     const UnitRootConversion &conv, double threshold) {
  if (spec.paramNames.size() != fit.par.n_elem) return true;
  auto nearUnit = [&](const vec &ma) { return !ma.is_empty() && anyRootModulusAbove(join_cols(vec{1.0}, ma), threshold); };
  if (conv.regular && nearUnit(coefsByName(spec, fit.par, "ma", cand.q))) return true;
  for (size_t f = 0; f < conv.seasonal.size(); ++f)
    if (conv.seasonal[f] && nearUnit(coefsByName(spec, fit.par, "sma" + std::to_string(f + 1) + "_", cand.Q[f])))
      return true;
  return false;
}

} // namespace

LogLevelTestResult logLevelTest(const vec &yIn, const std::vector<int> &seasonalPeriods, OptimizerMethod optimizer) {
  arma::uvec finite = arma::find_finite(yIn);
  if (finite.n_elem < 2) throw std::invalid_argument("logLevelTest: needs at least 2 finite observations");
  if (arma::any(yIn.elem(finite) <= 0))
    throw std::invalid_argument("logLevelTest: requires strictly positive data (needed for the log transform)");

  double geoMean = std::exp(arma::mean(arma::log(yIn.elem(finite))));

  auto fitSS = [&](const vec &series) -> double {
    std::vector<std::string> model = {airlineModelString(seasonalPeriods)};
    mat u;
    std::vector<FixedInput> noInputs;
    appendFixedInputsAndMean(model, u, /*mean=*/true, noInputs, series.n_elem);
    ModelTFOptions opts;
    opts.model = model;
    opts.u = u;
    opts.method = "EML";
    opts.outlier = vec({0});
    opts.nofs.empty = true;
    opts.optimizer = optimizer;
    opts.covariance = false; // only the residuals are used
    TFResult r = modelTF(series, opts);
    arma::uvec fin = arma::find_finite(r.e);
    return arma::dot(r.e.elem(fin), r.e.elem(fin));
  };

  LogLevelTestResult result;
  result.geometricMean = geoMean;
  result.scoreLevels = fitSS(yIn);
  vec logY = boxcoxTransform(yIn, 0.0);
  result.scoreLog = fitSS(logY) * geoMean * geoMean;
  result.preferLogs = result.scoreLog < result.scoreLevels;
  return result;
}

GomezDifferencingResult gomezDifferencing(const vec &yIn, const std::vector<int> &seasonalPeriods,
                                          double unitRootThreshold, double invertibilityThreshold,
                                          double cancellationThreshold, double meanTCritical,
                                          int maxStep2Iterations, OptimizerMethod optimizer) {
  vec yClean = fillGapsForHeuristics(yIn); // same plain fill ndiffs()/nsdiffs() already use for their own regressions
  int nSeason = (int)seasonalPeriods.size();
  std::vector<FixedInput> noInputs;

  // --- Step 1: AR(2) x AR(1)_{s_i} with mean.
  std::ostringstream den1;
  den1 << "(1-ar1*B-ar2*B2)";
  {
    int k = 1;
    for (int s : seasonalPeriods) { den1 << "(1-sar" << k << "*B" << s << ")"; ++k; }
  }
  std::vector<std::string> model1 = {"1/" + den1.str()};
  mat u1;
  appendFixedInputsAndMean(model1, u1, true, noInputs, yClean.n_elem);
  ModelTFOptions opts1;
  opts1.model = model1;
  opts1.u = u1;
  opts1.method = "EML";
  opts1.outlier = vec({0});
  opts1.nofs.empty = true;
  opts1.optimizer = optimizer;
  TFResult r1 = modelTF(yClean, opts1);

  int dRoots = 0;
  {
    Poly arPoly = {1.0, -parByName(r1, model1, "ar1"), -parByName(r1, model1, "ar2")};
    arma::cx_vec roots = arma::roots(arPoly);
    for (auto &c : roots)
      if (std::abs(c) > unitRootThreshold) ++dRoots;
  }

  GomezDifferencingResult result;
  result.d = std::min(dRoots, 2);
  result.D.assign(nSeason, 0);
  for (int i = 0; i < nSeason; ++i) {
    double sarCoef = parByName(r1, model1, "sar" + std::to_string(i + 1));
    if (std::fabs(sarCoef) > unitRootThreshold) result.D[i] = 1;
  }

  // --- Step 2: iteratively check ARMA(1,1) x ARMA(1,1)_{s_i} with mean.
  std::vector<std::string> lastModel2;
  TFResult lastR2;
  bool haveStep2Fit = false;
  while (result.step2Iterations < maxStep2Iterations) {
    vec w = yClean;
    for (int i = 0; i < nSeason; ++i)
      for (int k = 0; k < result.D[i]; ++k) w = diffSeries(w, seasonalPeriods[i]);
    for (int k = 0; k < result.d; ++k) w = diffSeries(w, 1);
    if (w.n_elem < 8) break; // too short to usefully check further -- stop differencing here

    std::ostringstream num2, den2;
    num2 << "(1+ma1*B)";
    den2 << "(1-ar1*B)";
    {
      int k = 1;
      for (int s : seasonalPeriods) {
        num2 << "(1+sma" << k << "*B" << s << ")";
        den2 << "(1-sar" << k << "*B" << s << ")";
        ++k;
      }
    }
    std::vector<std::string> model2 = {num2.str() + "/" + den2.str()};
    mat u2;
    appendFixedInputsAndMean(model2, u2, true, noInputs, w.n_elem);
    ModelTFOptions opts2;
    opts2.model = model2;
    opts2.u = u2;
    opts2.method = "EML";
    opts2.outlier = vec({0});
    opts2.nofs.empty = true;
    opts2.optimizer = optimizer;
    TFResult r2 = modelTF(w, opts2);
    ++result.step2Iterations;
    lastModel2 = model2;
    lastR2 = r2;
    haveStep2Fit = true;

    bool bump = false;
    double ar1 = parByName(r2, model2, "ar1"), ma1 = parByName(r2, model2, "ma1");
    if (std::fabs(ar1) > invertibilityThreshold && std::fabs(ar1 - ma1) > cancellationThreshold) {
      result.d += 1;
      bump = true;
    }
    for (int i = 0; i < nSeason; ++i) {
      double sar = parByName(r2, model2, "sar" + std::to_string(i + 1));
      double sma = parByName(r2, model2, "sma" + std::to_string(i + 1));
      if (std::fabs(sar) > invertibilityThreshold && std::fabs(sar - sma) > cancellationThreshold) {
        result.D[i] += 1;
        bump = true;
      }
    }
    if (!bump) break;
  }

  // --- Step 3: significance of the last step-2 fit's own mean coefficient.
  if (haveStep2Fit) {
    int idx = paramIndex(lastModel2, "u1_b0");
    if (idx >= 0 && idx < (int)lastR2.par.n_elem && idx < (int)lastR2.covpar.n_rows) {
      double variance = lastR2.covpar(idx, idx);
      double se = std::sqrt(std::fabs(variance));
      double t = se > 0 ? std::fabs(lastR2.par(idx) / se) : 0.0;
      result.includeMean = t > meanTCritical;
    }
  }

  return result;
}

AutoArimaResult modelTFauto(const vec &yIn, const AutoArimaOptions &opts) {
  for (auto &fi : opts.fixedInputs)
    if (fi.u.n_elem != yIn.n_elem)
      throw std::invalid_argument("modelTFauto: a fixedInputs regressor's length doesn't match y");

  if (opts.identificationMethod == IdentificationMethod::HannanRissanen) {
    for (auto &fi : opts.fixedInputs) {
      if (!fi.model.empty())
        throw std::invalid_argument("modelTFauto: identificationMethod=HannanRissanen doesn't support a "
                                    "fixedInputs hand-written DSL model string (FixedInput::model) -- use "
                                    "numOrder/denOrder instead, or identificationMethod=FullML");
      if (fi.denOrder > 0)
        throw std::invalid_argument("modelTFauto: identificationMethod=HannanRissanen doesn't support a "
                                    "fixedInputs denominator order > 0 (dynamic/rational input) -- use "
                                    "numOrder only (static distributed lag), or identificationMethod=FullML");
    }
  }

  double lambda = 1.0;
  bool boxcoxApplied = false;
  vec yWork = yIn;
  if (opts.boxcox != BoxCoxMode::None) {
    arma::uvec finiteIdx = arma::find_finite(yIn);
    if (finiteIdx.is_empty() || arma::any(yIn.elem(finiteIdx) <= 0))
      throw std::invalid_argument("modelTFauto: Box-Cox requires strictly positive data");
    if (opts.boxcox == BoxCoxMode::Auto) {
      int period = opts.seasonalPeriods.empty()
                       ? 2
                       : *std::max_element(opts.seasonalPeriods.begin(), opts.seasonalPeriods.end());
      lambda = guerreroLambda(yIn, period, opts.boxcoxSearchLower, opts.boxcoxSearchUpper);
    } else if (opts.boxcox == BoxCoxMode::LogLevelTest) {
      LogLevelTestResult llt = logLevelTest(yIn, opts.seasonalPeriods, opts.optimizer);
      lambda = llt.preferLogs ? 0.0 : 1.0;
    } else {
      lambda = opts.boxcoxLambda;
    }
    yWork = boxcoxTransform(yIn, lambda);
    boxcoxApplied = true;
  }

  // Seasonal-aware fill (see fillGapsSeasonal's doc comment) for this one
  // up-front differencing-decision fill, using the smallest configured
  // seasonal period -- more cycles available to find a complete nearby
  // one, and typically the most locally-dominant seasonal pattern when
  // several periods are configured. No seasonality configured (period 0)
  // falls back to the plain linear/hold-at-endpoint fill unchanged.
  int seasonalFillPeriod =
      opts.seasonalPeriods.empty() ? 0 : *std::min_element(opts.seasonalPeriods.begin(), opts.seasonalPeriods.end());
  vec yClean = fillGapsSeasonal(yWork, seasonalFillPeriod);

  int nSeason = (int)opts.seasonalPeriods.size();
  SeasonalBounds sb = resolveSeasonalBounds(opts, nSeason);
  std::vector<int> D(nSeason, 0);
  vec working = yClean;
  int d = 0;
  if (opts.differencingMethod == DifferencingMethod::GomezMaravall) {
    // Fully replaces the KPSS-based decision below -- not a blend of the
    // two -- see DifferencingMethod's own doc comment. gomezDifferencing()
    // works from yClean directly (same gap-filled series the KPSS path
    // uses for its own decision), and `working` is still built here (by
    // applying its own D[i]/d) purely so the rest of this function (which
    // only reads D/d/working, not which method produced them) is
    // unaffected either way.
    GomezDifferencingResult gd = gomezDifferencing(yClean, opts.seasonalPeriods, opts.gomezUnitRootThreshold,
                                                    opts.gomezInvertibilityThreshold, opts.gomezCancellationThreshold,
                                                    opts.gomezMeanTCritical, opts.gomezMaxStep2Iterations,
                                                    opts.optimizer);
    D = gd.D;
    for (int i = 0; i < nSeason; ++i) D[i] = clampInt(D[i], sb.minD[i], sb.maxD[i]);
    d = clampInt(gd.d, opts.minD, opts.maxD);
    for (int i = 0; i < nSeason; ++i)
      for (int k = 0; k < D[i]; ++k) working = diffSeries(working, opts.seasonalPeriods[i]);
  } else {
    if (!opts.fixedSeasonalD.empty() && (int)opts.fixedSeasonalD.size() != nSeason)
      throw std::invalid_argument("modelTFauto: fixedSeasonalD must have one entry per seasonal period");
    // SeasonalTest::SeasonalStrength: on the transformed series itself
    // (gaps filled linearly by seasonalStrength()), one seasonal period only
    const bool byStrength = opts.fixedSeasonalD.empty() && opts.seasonalTest == SeasonalTest::SeasonalStrength &&
                            nSeason == 1 && opts.seasonalPeriods[0] > 1;
    for (int i = 0; i < nSeason; ++i) {
      if (!opts.fixedSeasonalD.empty())
        D[i] = clampInt(opts.fixedSeasonalD[i], sb.minD[i], sb.maxD[i]);
      else if (byStrength)
        D[i] = clampInt(seasonalStrengthDiffs(yWork, opts.seasonalPeriods[i], opts.seasonalStrengthThreshold,
                                              opts.seasonalStrengthWindow),
                        sb.minD[i], sb.maxD[i]);
      else
        D[i] = nsdiffs(working, opts.seasonalPeriods[i], sb.minD[i], sb.maxD[i], opts.seasonalDiffThreshold);
      for (int k = 0; k < D[i]; ++k) working = diffSeries(working, opts.seasonalPeriods[i]);
    }
    d = ndiffs(working, opts.minD, opts.maxD, opts.kpssCritical05);
  }

  // identificationMethod == HannanRissanen only: precompute the fully
  // differenced (seasonal D[i] at each period, then d regular), gap-filled
  // noise series and fixed-input columns once -- d/D are fixed for the
  // whole stepwise search, so this is shared across every candidate
  // evaluateCandidateHR() scores, not recomputed per candidate. `working`
  // above is `yClean` (already seasonally differenced by the loop just
  // above) -- applying `d` more regular diffs on top of it gives exactly
  // the same differencing path every candidate's noise component
  // implies, reusing the same seasonal-aware fill (fillGapsSeasonal, via
  // yClean) the d/D decision itself was based on, rather than inventing a
  // separate fill just for this.
  vec wSearch;
  mat wInputs;
  if (opts.identificationMethod == IdentificationMethod::HannanRissanen) {
    wSearch = working;
    for (int k = 0; k < d; ++k) wSearch = diffSeries(wSearch, 1);

    if (!opts.fixedInputs.empty()) {
      wInputs.set_size(wSearch.n_elem, opts.fixedInputs.size());
      for (size_t i = 0; i < opts.fixedInputs.size(); ++i) {
        // Plain linear fill (fillGapsForHeuristics), not the seasonal-
        // aware one -- same choice this file already makes for every
        // other regression-based heuristic (ndiffs/nsdiffs/
        // kpssStatistic/guerreroLambda); the real fit's own fixedInputs
        // handling (modelTF0, via FullML) is unaffected either way.
        vec col = fillGapsForHeuristics(opts.fixedInputs[i].u);
        for (int f = 0; f < nSeason; ++f)
          for (int k = 0; k < D[f]; ++k) col = diffSeries(col, opts.seasonalPeriods[f]);
        for (int k = 0; k < d; ++k) col = diffSeries(col, 1);
        wInputs.col(i) = col;
      }
    }
  }

  int totalDiff = d;
  for (int Di : D) totalDiff += Di;
  // The search's constant term (Candidate::mean): an intercept without
  // differences, a drift with one (opts.allowDrift), none
  // with more. The unit-root conversion below, which adds differences,
  // drops it, so it never meets a model with another difference.
  bool driftSearch = opts.allowDrift && totalDiff == 1;
  bool meanAllowed = (opts.allowMean && totalDiff == 0) || driftSearch;
  double driftStep = 1.0;
  if (driftSearch && d == 0)
    for (int i = 0; i < nSeason; ++i)
      if (D[i] == 1) driftStep = (double)opts.seasonalPeriods[i];

  EvalContext ctx;
  // yWork (Box-Cox-transformed but with real NaN gaps left in place), not
  // yClean (linearly filled): every candidate fit goes through modelTF0,
  // which already has a proper (model-based, forecast-driven) missing-
  // value treatment (auxTFfun's interpolation loop) -- reusing it here
  // keeps the search's AICc comparisons consistent with how the final
  // refit below treats missing data, instead of scoring candidates against
  // a cruder linear fill that only the ndiffs/nsdiffs/Guerrero heuristics
  // actually need (they run their own regressions, outside modelTF0).
  ctx.y = &yWork;
  ctx.seasonalPeriods = opts.seasonalPeriods;
  ctx.D = D;
  ctx.d = d;
  ctx.optimizer = opts.optimizer;
  ctx.infoCriterion = opts.infoCriterion;
  ctx.fixedInputs = &opts.fixedInputs;
  ctx.identificationMethod = opts.identificationMethod;
  ctx.wSearch = &wSearch;
  ctx.wInputs = &wInputs;
  ctx.hrBiasCorrect = opts.hrBiasCorrect;
  ctx.drift = driftSearch;
  ctx.driftStep = driftStep;
  ctx.exact = opts.identificationMethod == IdentificationMethod::FullML && opts.exactSearchMaxN > 0 &&
              yWork.n_elem <= (arma::uword)opts.exactSearchMaxN &&
              std::all_of(opts.seasonalPeriods.begin(), opts.seasonalPeriods.end(),
                          [&](int s) { return s <= opts.exactSearchMaxPeriod; });

  std::vector<AutoArimaCandidate> tried;
  std::set<std::string> seen;
  AutoArimaCandidate best;
  Candidate bestCand;

  auto tryEvaluate = [&](const Candidate &cIn) -> bool {
    Candidate c = clampCandidate(cIn, opts, sb);
    std::string key = candidateKey(c);
    if (seen.count(key)) return false;
    seen.insert(key);
    AutoArimaCandidate fit = evaluateCandidate(c, ctx);
    tried.push_back(fit);
    if (fit.ok && fit.score < best.score) {
      best = fit;
      bestCand = c;
      return true;
    }
    return false;
  };

  // No common-sample-size reference is fixed up front here (an earlier
  // version of this tried to, from a hypothetical "worst case" model at
  // p=maxP/P=maxSeasonalP -- see the post-search pass below for why that
  // doesn't work once real, uninterpolated NaN gaps are in play). Every
  // candidate below is fit and scored on its own native sample size
  // first; they get put on a common footing afterward, once it's known
  // which ones actually fit at all.
  std::vector<Candidate> seeds;
  {
    Candidate a;
    a.p = 2;
    a.q = 2;
    a.P.assign(nSeason, 1);
    a.Q.assign(nSeason, 1);
    a.mean = meanAllowed;
    Candidate b;
    b.P.assign(nSeason, 0);
    b.Q.assign(nSeason, 0);
    b.mean = meanAllowed;
    Candidate cc;
    cc.p = 1;
    cc.P.assign(nSeason, 1);
    cc.Q.assign(nSeason, 0);
    cc.mean = meanAllowed;
    Candidate dd;
    dd.q = 1;
    dd.P.assign(nSeason, 0);
    dd.Q.assign(nSeason, 1);
    dd.mean = meanAllowed;
    seeds = {a, b, cc, dd};
  }
  for (auto &s : seeds) tryEvaluate(s);

  if (!best.ok) {
    // Nothing among the seeds fit cleanly (degenerate/very short series):
    // fall back to the plain white-noise model for this (d,D).
    Candidate fallback;
    fallback.P.assign(nSeason, 0);
    fallback.Q.assign(nSeason, 0);
    tryEvaluate(fallback);
  }

  bool improved = true;
  while (improved) {
    improved = false;
    Candidate c = bestCand;
    std::vector<Candidate> neighbors;
    { Candidate nb = c; nb.p++; neighbors.push_back(nb); }
    if (c.p > opts.minP) { Candidate nb = c; nb.p--; neighbors.push_back(nb); }
    { Candidate nb = c; nb.q++; neighbors.push_back(nb); }
    if (c.q > opts.minQ) { Candidate nb = c; nb.q--; neighbors.push_back(nb); }
    for (int i = 0; i < nSeason; ++i) {
      { Candidate nb = c; nb.P[i]++; neighbors.push_back(nb); }
      if (c.P[i] > sb.minP[i]) { Candidate nb = c; nb.P[i]--; neighbors.push_back(nb); }
      { Candidate nb = c; nb.Q[i]++; neighbors.push_back(nb); }
      if (c.Q[i] > sb.minQ[i]) { Candidate nb = c; nb.Q[i]--; neighbors.push_back(nb); }
    }
    if (meanAllowed) { Candidate nb = c; nb.mean = !nb.mean; neighbors.push_back(nb); }
    for (auto &nb : neighbors)
      if (tryEvaluate(nb)) improved = true;
  }

  // Put every successful candidate on a common sample size: the minimum
  // infoN actually achieved among them (not a hypothetical worst case --
  // see the comment above the search). This needs no re-optimization:
  // infoCriterionRefN only restricts which of the already-computed
  // residuals count toward the reported SIGMA/AIC, it doesn't change
  // what was fitted, so a cheap re-evaluation at each candidate's own
  // already-fitted `par` (estimate=false) is enough. It also can't newly
  // fail the way re-fitting from scratch at some larger hypothetical
  // order could with a NaN gap in the way: capping only ever *shrinks*
  // the counted window of residuals that already exist. Re-ranks by the
  // now-common-N score (whichever criterion AutoArimaOptions::infoCriterion
  // selects) afterward, so the winner reported is the best candidate *on a
  // fair footing*, not just the best one the greedy walk happened to reach
  // first under each candidate's own (possibly different) sample size.
  // With the exact search (ctx.exact) every candidate already has the same
  // sample (all observations, same d/D), so this pass only runs when gaps
  // made the counts differ, and then re-scores with the exact likelihood
  // and sigma^2 counted, as the search did.
  {
    double commonN = -1, maxN = -1;
    for (auto &c : tried)
      if (c.ok) {
        if (commonN < 0 || c.infoN < commonN) commonN = c.infoN;
        if (c.infoN > maxN) maxN = c.infoN;
      }
    if (ctx.exact && maxN == commonN) commonN = -1;
    if (commonN > 0) {
      AutoArimaCandidate *newBest = nullptr;
      for (auto &c : tried) {
        if (!c.ok) continue;
        std::vector<std::string> model = {ordersToModelStrings({c.noiseOrders})[0]};
        mat u;
        appendFixedInputsAndMean(model, u, c.includeMean, opts.fixedInputs, yWork.n_elem, driftSearch);
        TFCallArgs args;
        args.y = yWork;
        args.u = u;
        args.model = model;
        args.back = ctx.exact ? -1 : 0;
        args.exactCriteria = ctx.exact;
        args.outlier = vec({0.0});
        args.optimizer = opts.optimizer;
        args.out = args.out2 = args.out3 = args.unit = false;
        args.estimate = false;
        args.par0 = c.par;
        args.infoCriterionRefN = (int)commonN;
        try {
          TFResult res = modelTF0(args);
          // estimate=false counts no parameters: add back each candidate's
          // own penalty (without it every criterion was just log SIGMA, and
          // the re-ranking favoured the largest models); sigma^2 too with
          // the exact search.
          penalizeCriteria(res.AIC, res.AICc, res.SBC, res.HQC, res.infoN, (int)c.par.n_elem + (ctx.exact ? 1 : 0));
          c.aicc = res.AICc;
          c.score = criterionValue(res, opts.infoCriterion);
          c.infoN = res.infoN;
        } catch (...) {
          c.ok = false; // shouldn't happen per the reasoning above, but stay safe
        }
        if (c.ok && (!newBest || c.score < newBest->score)) newBest = &c;
      }
      if (newBest) {
        best = *newBest;
        bestCand = candidateFromNoiseVec(newBest->noiseOrders, newBest->includeMean, nSeason);
      }
    }
  }

  AutoArimaResult result;
  result.tried = std::move(tried);
  result.boxcoxApplied = boxcoxApplied;
  result.boxcoxLambda = lambda;
  if (!best.ok) {
    // Truly nothing fit; report the failed attempt so the caller can see why.
    result.noiseOrders = buildNoiseVec(bestCand, d, D, opts.seasonalPeriods);
    result.includeMean = bestCand.mean;
    return result;
  }

  auto buildAndFit = [&](const Candidate &cand) -> std::pair<NumericModelOrders, TFResult> {
    auto noiseVec = buildNoiseVec(cand, d, D, opts.seasonalPeriods);
    std::vector<std::string> model = {ordersToModelStrings({noiseVec})[0]};
    mat u;
    appendFixedInputsAndMean(model, u, cand.mean, opts.fixedInputs, yWork.n_elem, driftSearch);
    ModelTFOptions fo;
    fo.model = model;
    fo.u = u;
    fo.method = opts.finalMethod;
    fo.outlier = vec({0});
    fo.optimizer = opts.optimizer;
    fo.forecastVarianceDf = opts.forecastVarianceDf;
    setForecastHorizon(fo, opts.h, cand.mean, driftSearch);
    NumericModelOrders orders;
    orders.push_back(noiseVec);
    // On the Box-Cox scale when boxcoxApplied -- see AutoArimaResult::fit's
    // doc comment; boxcoxInv() converts values back if needed.
    return {orders, modelTF(yWork, fo)};
  };

  auto [finalOrders, finalFit] = buildAndFit(bestCand);
  result.fit = std::move(finalFit);

  // Final significance pruning (AutoArimaOptions::minAbsTStat, see its doc
  // comment): each noise polynomial (AR, MA, each seasonal factor's AR/MA)
  // is checked independently against this same initial fit -- if its own
  // trailing (highest-lag) coefficient has |t| below the threshold, that
  // one order is reduced by 1. All qualifying reductions are collected
  // first, then applied together in a single refit -- no cascading (a
  // freshly-exposed new trailing coefficient is never itself re-checked),
  // and never below a component's own min bound.
  if (opts.minAbsTStat > 0) {
    std::vector<std::string> finalModel = {ordersToModelStrings({finalOrders[0]})[0]};
    mat finalU;
    appendFixedInputsAndMean(finalModel, finalU, bestCand.mean, opts.fixedInputs, yWork.n_elem, driftSearch);
    ModelSpec spec = parseModel(finalModel);
    int npar = (int)result.fit.par.n_elem;
    if (npar > 0 && (int)spec.paramNames.size() == npar) {
      auto trailingAbsT = [&](const std::string &name) -> double {
        for (int i = 0; i < npar; ++i) {
          if (spec.paramNames[i] != name) continue;
          double var = result.fit.covpar(i, i);
          double se = var >= 0 ? std::sqrt(var) : std::sqrt(std::fabs(var));
          return se > 0 ? std::fabs(result.fit.par(i) / se) : 0.0;
        }
        return arma::datum::inf; // not found -- e.g. order is 0 -- never prune
      };

      Candidate reduced = bestCand;
      bool changed = false;
      if (bestCand.p > opts.minP && trailingAbsT("ar" + std::to_string(bestCand.p)) < opts.minAbsTStat) {
        reduced.p--;
        changed = true;
      }
      if (bestCand.q > opts.minQ && trailingAbsT("ma" + std::to_string(bestCand.q)) < opts.minAbsTStat) {
        reduced.q--;
        changed = true;
      }
      for (int f = 0; f < nSeason; ++f) {
        if (bestCand.P[f] > sb.minP[f] &&
            trailingAbsT("sar" + std::to_string(f + 1) + "_" + std::to_string(bestCand.P[f])) < opts.minAbsTStat) {
          reduced.P[f]--;
          changed = true;
        }
        if (bestCand.Q[f] > sb.minQ[f] &&
            trailingAbsT("sma" + std::to_string(f + 1) + "_" + std::to_string(bestCand.Q[f])) < opts.minAbsTStat) {
          reduced.Q[f]--;
          changed = true;
        }
      }
      if (changed) {
        bestCand = reduced;
        auto refit = buildAndFit(bestCand);
        finalOrders = refit.first;
        result.fit = std::move(refit.second);
      }
    }
  }

  // Near-unit AR roots become differences (AutoArimaOptions::
  // unitRootDifferencing), once; buildAndFit reads d/D by reference.
  if (opts.unitRootDifferencing > 0) {
    auto specOf = [&](const std::vector<int> &noiseVec, bool mean) {
      std::vector<std::string> model = {ordersToModelStrings({noiseVec})[0]};
      mat uTmp;
      appendFixedInputsAndMean(model, uTmp, mean, opts.fixedInputs, yWork.n_elem, driftSearch);
      return parseModel(model);
    };
    Candidate converted = bestCand;
    int d0 = d;
    std::vector<int> D0 = D;
    UnitRootConversion conv = unitRootsToDifferences(result.fit, specOf(finalOrders[0], bestCand.mean),
                                                     opts.unitRootDifferencing, converted, d, D, opts.minP,
                                                     opts.maxD, sb.minP, sb.maxD);
    bool accepted = false;
    if (conv.any()) {
      try {
        auto refit = buildAndFit(converted);
        if (!overdifferenced(refit.second, specOf(refit.first[0], converted.mean), converted, conv,
                             opts.unitRootDifferencing)) {
          bestCand = converted;
          finalOrders = refit.first;
          result.fit = std::move(refit.second);
          result.unitRootsDifferenced = true;
          accepted = true;
        }
      } catch (...) {
        // keep the fit before the conversion
      }
    }
    if (!accepted) {
      d = d0;
      D = D0;
    }
  }

  result.noiseOrders = finalOrders[0];
  result.includeMean = bestCand.mean;
  return result;
}

// The genuine Gómez / Gómez-Maravall automatic ARIMA identification
// procedure (gomez-maravall.pdf, sec. 7.3) -- see AutoArimaGMOptions' own
// doc comment in autoarima.h for how this differs from modelTFauto()'s own
// Hyndman & Khandakar stepwise search.
AutoArimaResult modelTFautoGM(const vec &yIn, const AutoArimaGMOptions &opts) {
  for (auto &fi : opts.fixedInputs) {
    if (fi.u.n_elem != yIn.n_elem)
      throw std::invalid_argument("modelTFautoGM: a fixedInputs regressor's length doesn't match y");
    if (!fi.model.empty())
      throw std::invalid_argument("modelTFautoGM: a fixedInputs hand-written DSL model string (FixedInput::model) "
                                  "isn't supported -- use numOrder/denOrder instead");
    if (fi.denOrder > 0)
      throw std::invalid_argument("modelTFautoGM: a fixedInputs denominator order > 0 (dynamic/rational input) "
                                  "isn't supported -- use numOrder only (static distributed lag)");
  }
  if (opts.mr < 0 || opts.ms < 0) throw std::invalid_argument("modelTFautoGM: mr/ms must be >= 0");

  // --- Box-Cox (sec 7.3.1) -- LogLevelTest is the default (see
  // AutoArimaGMOptions::boxcox's own doc comment).
  double lambda = 1.0;
  bool boxcoxApplied = false;
  vec yWork = yIn;
  if (opts.boxcox != BoxCoxMode::None) {
    arma::uvec finiteIdx = arma::find_finite(yIn);
    if (finiteIdx.is_empty() || arma::any(yIn.elem(finiteIdx) <= 0))
      throw std::invalid_argument("modelTFautoGM: Box-Cox requires strictly positive data");
    if (opts.boxcox == BoxCoxMode::Auto) {
      int period = opts.seasonalPeriods.empty()
                       ? 2
                       : *std::max_element(opts.seasonalPeriods.begin(), opts.seasonalPeriods.end());
      lambda = guerreroLambda(yIn, period, opts.boxcoxSearchLower, opts.boxcoxSearchUpper);
    } else if (opts.boxcox == BoxCoxMode::LogLevelTest) {
      LogLevelTestResult llt = logLevelTest(yIn, opts.seasonalPeriods, opts.optimizer);
      lambda = llt.preferLogs ? 0.0 : 1.0;
    } else {
      lambda = opts.boxcoxLambda;
    }
    yWork = boxcoxTransform(yIn, lambda);
    boxcoxApplied = true;
  }

  int seasonalFillPeriod =
      opts.seasonalPeriods.empty() ? 0 : *std::min_element(opts.seasonalPeriods.begin(), opts.seasonalPeriods.end());
  vec yClean = fillGapsSeasonal(yWork, seasonalFillPeriod);
  int nSeason = (int)opts.seasonalPeriods.size();

  // --- Differencing + mean (sec 7.3.2): gomezDifferencing() is the only
  // differencing procedure this function uses -- unlike modelTFauto(),
  // there's no KPSS alternative to choose between here (this *is* the GM
  // identification path).
  GomezDifferencingResult gd =
      gomezDifferencing(yClean, opts.seasonalPeriods, opts.gomezUnitRootThreshold, opts.gomezInvertibilityThreshold,
                        opts.gomezCancellationThreshold, opts.gomezMeanTCritical, opts.gomezMaxStep2Iterations,
                        opts.optimizer);
  std::vector<int> D = gd.D;
  int d = gd.d;
  bool mean = opts.allowMean && gd.includeMean;

  vec working = yClean;
  for (int i = 0; i < nSeason; ++i)
    for (int k = 0; k < D[i]; ++k) working = diffSeries(working, opts.seasonalPeriods[i]);
  vec wSearch = working;
  for (int k = 0; k < d; ++k) wSearch = diffSeries(wSearch, 1);

  mat wInputs;
  if (!opts.fixedInputs.empty()) {
    wInputs.set_size(wSearch.n_elem, opts.fixedInputs.size());
    for (size_t i = 0; i < opts.fixedInputs.size(); ++i) {
      vec col = fillGapsForHeuristics(opts.fixedInputs[i].u);
      for (int f = 0; f < nSeason; ++f)
        for (int k = 0; k < D[f]; ++k) col = diffSeries(col, opts.seasonalPeriods[f]);
      for (int k = 0; k < d; ++k) col = diffSeries(col, 1);
      wInputs.col(i) = col;
    }
  }

  // --- Sequential HR/BIC search (sec 7.3.3, "Optimization of BIC_{p,q}",
  // p.184). See AutoArimaGMOptions::ms's own doc comment for how steps 1/3
  // generalize to several seasonal factors (a joint grid over every
  // factor's own (P_i,Q_i), not just one).
  std::map<std::string, GMCandidate> tried;
  auto key = [](int p, int q, const std::vector<int> &P, const std::vector<int> &Q) {
    std::ostringstream ss;
    ss << p << "," << q << "|";
    for (int v : P) ss << v << ",";
    ss << "|";
    for (int v : Q) ss << v << ",";
    return ss.str();
  };
  auto eval = [&](int p, int q, const std::vector<int> &P, const std::vector<int> &Q) -> const GMCandidate & {
    std::string k = key(p, q, P, Q);
    auto it = tried.find(k);
    if (it != tried.end()) return it->second;
    GMCandidate c = evaluateGM(p, q, P, Q, wSearch, wInputs, opts.fixedInputs, opts.seasonalPeriods, mean,
                               opts.hrBiasCorrect, opts.gomezCancellationThreshold);
    return tried.emplace(k, std::move(c)).first->second;
  };
  auto searchSeasonal = [&](int pr, int qr, std::vector<int> &outP, std::vector<int> &outQ) {
    double bestBic = arma::datum::inf;
    std::vector<int> P(nSeason, 0), Q(nSeason, 0);
    std::function<void(int)> rec = [&](int f) {
      if (f == nSeason) {
        const GMCandidate &c = eval(pr, qr, P, Q);
        if (c.ok && c.bic < bestBic) {
          bestBic = c.bic;
          outP = P;
          outQ = Q;
        }
        return;
      }
      for (int pv = 0; pv <= opts.ms; ++pv) {
        P[f] = pv;
        for (int qv = 0; qv <= opts.ms; ++qv) {
          Q[f] = qv;
          rec(f + 1);
        }
      }
    };
    rec(0);
  };

  // Step 1: regular fixed at the literal ARMA(3,0) the book specifies.
  std::vector<int> bestP(nSeason, 0), bestQ(nSeason, 0);
  searchSeasonal(3, 0, bestP, bestQ);

  // Step 2: seasonal fixed at step 1's result, search regular in [0,mr].
  int bestPr = 0, bestQr = 0;
  {
    double bestBic = arma::datum::inf;
    for (int p = 0; p <= opts.mr; ++p)
      for (int q = 0; q <= opts.mr; ++q) {
        const GMCandidate &c = eval(p, q, bestP, bestQ);
        if (c.ok && c.bic < bestBic) {
          bestBic = c.bic;
          bestPr = p;
          bestQr = q;
        }
      }
  }

  // Step 3: regular fixed at step 2's result, search seasonal again.
  searchSeasonal(bestPr, bestQr, bestP, bestQ);

  int finalPr = bestPr, finalQr = bestQr;
  std::vector<int> finalP = bestP, finalQ = bestQ;

  // --- Parsimony/balance postprocessing (p.184-185). The book names no
  // specific threshold ("a certain number") -- see
  // AutoArimaGMOptions::parsimonyThreshold's own doc comment.
  {
    std::vector<const GMCandidate *> ok;
    for (auto &kv : tried)
      if (kv.second.ok) ok.push_back(&kv.second);
    std::sort(ok.begin(), ok.end(), [](const GMCandidate *a, const GMCandidate *b) { return a->bic < b->bic; });
    if (!ok.empty()) {
      const GMCandidate *best = ok[0];
      auto seasonalTotal = [](const GMCandidate &c) {
        int s = 0;
        for (int v : c.P) s += v;
        for (int v : c.Q) s += v;
        return s;
      };
      auto hasSeasonal = [](const GMCandidate &c) {
        for (int v : c.P)
          if (v > 0) return true;
        for (int v : c.Q)
          if (v > 0) return true;
        return false;
      };
      bool bestHasSeasonal = hasSeasonal(*best);
      const GMCandidate *chosen = best;
      size_t limit = std::min<size_t>(5, ok.size());
      for (size_t i = 1; i < limit; ++i) {
        const GMCandidate *cand = ok[i];
        if (std::fabs(cand->bic - best->bic) >= opts.parsimonyThreshold) continue;
        if (!bestHasSeasonal || !hasSeasonal(*cand)) continue;
        if (seasonalTotal(*cand) >= seasonalTotal(*chosen)) continue;
        chosen = cand;
      }
      if (chosen != best) {
        // Balance tiebreak among candidates tied on (minimal) seasonal total.
        for (size_t i = 1; i < limit; ++i) {
          const GMCandidate *cand = ok[i];
          if (std::fabs(cand->bic - best->bic) >= opts.parsimonyThreshold) continue;
          if (seasonalTotal(*cand) != seasonalTotal(*chosen)) continue;
          bool candBalanced = (cand->p + d) == cand->q;
          bool chosenBalanced = (chosen->p + d) == chosen->q;
          if (candBalanced && !chosenBalanced) chosen = cand;
        }
      }
      finalPr = chosen->p;
      finalQr = chosen->q;
      finalP = chosen->P;
      finalQ = chosen->Q;
    }
  }

  Candidate finalCand;
  finalCand.p = finalPr;
  finalCand.q = finalQr;
  finalCand.P = finalP;
  finalCand.Q = finalQ;
  finalCand.mean = mean;

  AutoArimaResult result;
  result.boxcoxApplied = boxcoxApplied;
  result.boxcoxLambda = lambda;
  result.tried.reserve(tried.size());
  for (auto &kv : tried) {
    const GMCandidate &gc = kv.second;
    AutoArimaCandidate ac;
    Candidate cTmp{gc.p, gc.q, gc.P, gc.Q, mean};
    ac.noiseOrders = buildNoiseVec(cTmp, d, D, opts.seasonalPeriods);
    ac.includeMean = mean;
    ac.score = gc.bic;
    ac.aicc = gc.bic; // GM's own criterion is its BIC_{p,q}; no separate AICc is computed here
    ac.ok = gc.ok;
    if (gc.ok) {
      std::vector<std::string> model = {ordersToModelStrings({ac.noiseOrders})[0]};
      mat dummyU;
      appendFixedInputsAndMean(model, dummyU, mean, opts.fixedInputs, yIn.n_elem);
      ModelSpec spec = parseModel(model);
      ac.par = hrResultToParVector(gc.hr, spec, cTmp, opts.seasonalPeriods, opts.fixedInputs);
      ac.infoN = gc.hr.nobsUsed;
    }
    result.tried.push_back(std::move(ac));
  }

  auto fitCandidate = [&](const Candidate &cand, int dd, const std::vector<int> &DD,
                          std::vector<int> &noiseVec, ModelSpec &spec) {
    noiseVec = buildNoiseVec(cand, dd, DD, opts.seasonalPeriods);
    std::vector<std::string> model = {ordersToModelStrings({noiseVec})[0]};
    mat u;
    appendFixedInputsAndMean(model, u, cand.mean, opts.fixedInputs, yWork.n_elem);
    spec = parseModel(model);
    ModelTFOptions fo;
    fo.model = model;
    fo.u = u;
    fo.method = opts.finalMethod;
    fo.outlier = vec({0});
    fo.optimizer = opts.optimizer;
    fo.forecastVarianceDf = opts.forecastVarianceDf;
    setForecastHorizon(fo, opts.h, cand.mean);
    return modelTF(yWork, fo);
  };
  std::vector<int> noiseVec;
  ModelSpec spec;
  result.fit = fitCandidate(finalCand, d, D, noiseVec, spec);

  // Near-unit AR roots become differences, as in modelTFauto(); GM has no
  // order bounds, so only the book's universe caps them (d <= 2, D_i <= 1).
  if (opts.unitRootDifferencing > 0) {
    Candidate converted = finalCand;
    int d1 = d;
    std::vector<int> D1 = D;
    UnitRootConversion conv =
        unitRootsToDifferences(result.fit, spec, opts.unitRootDifferencing, converted, d1, D1, 0, 2,
                               std::vector<int>(nSeason, 0), std::vector<int>(nSeason, 1));
    if (conv.any()) {
      try {
        std::vector<int> noiseVec1;
        ModelSpec spec1;
        TFResult fit1 = fitCandidate(converted, d1, D1, noiseVec1, spec1);
        if (!overdifferenced(fit1, spec1, converted, conv, opts.unitRootDifferencing)) {
          finalCand = converted;
          noiseVec = noiseVec1;
          result.fit = std::move(fit1);
          result.unitRootsDifferenced = true;
        }
      } catch (...) {
        // keep the fit before the conversion
      }
    }
  }
  result.noiseOrders = noiseVec;
  result.includeMean = finalCand.mean;
  return result;
}

RobustAutoArimaResult modelTFautoRobust(const vec &yIn, const RobustAutoArimaOptions &opts) {
  if (opts.criticalValues.empty())
    throw std::invalid_argument("modelTFautoRobust: criticalValues must have at least one entry");
  if (opts.maxRounds < 1) throw std::invalid_argument("modelTFautoRobust: maxRounds must be >= 1");

  auto critFor = [&](int round) { return opts.criticalValues[std::min((size_t)round, opts.criticalValues.size() - 1)]; };
  std::vector<FixedInput> noInputs;

  // Fits `noiseModel` (+ mean if requested) against the ORIGINAL series
  // yIn, with AO/IO/LS/TC outlier detection at critical value C -- never
  // against a previously-robustified series, matching modelTF0's own
  // outlier loop (which always starts from the real data and finds its
  // own corrections, rather than compounding a prior round's correction
  // on top of another).
  auto fitWithOutliers = [&](const std::vector<std::string> &noiseModel, bool mean, double C,
                             const std::string &method, bool forecast) -> TFResult {
    std::vector<std::string> model = noiseModel;
    mat u;
    appendFixedInputsAndMean(model, u, mean, noInputs, yIn.n_elem);
    ModelTFOptions fo;
    fo.model = model;
    fo.u = u;
    fo.method = method;
    fo.optimizer = opts.identificationOptions.optimizer;
    fo.outlier = vec({C, 1, 1, 1, 1, opts.tcCoef, (double)opts.outlierMaxIterations});
    fo.forecastVarianceDf = opts.forecastVarianceDf;
    setForecastHorizon(fo, forecast ? opts.h : 0, mean);
    return modelTF(yIn, fo);
  };

  RobustAutoArimaResult result;

  // --- Round 0 (sec 7.4.3's "robustify"): the airline model, no mean, at
  // this round's (highest) critical value -- a deliberately robust
  // default, not yet the real identified model, used only to get a
  // cleaner series for the first real identification pass below.
  std::vector<std::string> lastNoiseModel = {airlineModelString(opts.identificationOptions.seasonalPeriods)};
  bool lastMean = false;
  double lastC = critFor(0);
  // The rounds only feed the robustified series y0 and the orders forward:
  // they run on CML, the kept round's fit is redone by opts.method below.
  const std::string roundMethod = "CML";
  TFResult fit = fitWithOutliers(lastNoiseModel, lastMean, lastC, roundMethod, /*forecast=*/false);
  result.criticalValuesUsed.push_back(lastC);
  result.roundsRun = 1;
  vec yRobust = fit.y0;

  std::vector<int> prevOrders;
  bool prevMean = false;
  bool havePrev = false;

  for (int round = 1; round < opts.maxRounds; ++round) {
    // engine == HK (default): identical to the original, single-engine
    // code -- this branch, and therefore every existing caller's
    // behavior/cost, is completely unchanged by GM's addition below.
    AutoArimaResult ar;
    if (opts.engine == RobustIdentificationEngine::GM) {
      // seasonalPeriods/optimizer always come from identificationOptions
      // (the single source of truth -- see RobustAutoArimaOptions::
      // gmOptions' own doc comment), not from gmOptions itself.
      AutoArimaGMOptions gm = opts.gmOptions;
      gm.seasonalPeriods = opts.identificationOptions.seasonalPeriods;
      gm.optimizer = opts.identificationOptions.optimizer;
      gm.finalMethod = opts.method;
      ar = modelTFautoGM(yRobust, gm);
    } else {
      AutoArimaOptions hk = opts.identificationOptions;
      hk.finalMethod = roundMethod;
      ar = modelTFauto(yRobust, hk);
    }
    result.identification = ar;

    lastNoiseModel = {ordersToModelStrings({ar.noiseOrders})[0]};
    lastMean = ar.includeMean;
    lastC = critFor(round);
    fit = fitWithOutliers(lastNoiseModel, lastMean, lastC, roundMethod, /*forecast=*/false);
    result.criticalValuesUsed.push_back(lastC);
    result.roundsRun = round + 1;
    yRobust = fit.y0;

    bool same = havePrev && ar.noiseOrders == prevOrders && ar.includeMean == prevMean;
    prevOrders = ar.noiseOrders;
    prevMean = ar.includeMean;
    havePrev = true;
    if (same) {
      result.converged = true;
      break;
    }
  }

  // Redo only the kept (last-run) round's fit by opts.method, with
  // forecasting enabled -- decoupled from the loop above so early
  // convergence (a break before the nominal last round) still gets it,
  // without having to guess inside the loop which iteration will end up
  // being the one actually kept.
  if (opts.h > 0 || opts.method != roundMethod)
    fit = fitWithOutliers(lastNoiseModel, lastMean, lastC, opts.method, /*forecast=*/opts.h > 0);

  result.fit = std::move(fit);
  return result;
}

} // namespace tf
