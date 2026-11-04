#pragma once

/*************************************
 * modeltf.h — the recursive estimation driver (modelTF/modelTF0):
 * missing-value interpolation, conditional/exact ML via qnpp, AO/IO/LS/TC
 * outlier detection with iterative re-estimation, unit-root warnings,
 * forecasting, and a plain-text report.
 ************************************/
#include <string>
#include <variant>
#include <vector>

#include "modelspec.h"

namespace tf {

// Numeric shorthand for `model`, as an alternative to writing out the
// DSL strings by hand: the same `std::vector` slot the string form
// occupies, but with each entry an order/period vector instead of a
// string. Translated to the equivalent model strings by
// `ordersToModelStrings()` before anything else sees it.
//   Component 0 (the noise model): [p d q  P1 D1 Q1  P2 D2 Q2 ...  s1 s2 ...]
//     p/d/q: non-seasonal AR/differencing/MA orders.
//     One (Pi, Di, Qi) triple per seasonal factor, followed by every
//     factor's period si, in the same order -- i.e. length 3 + 4*k for k
//     seasonal factors (k=0 is a plain, non-seasonal ARIMA(p,d,q)).
//     Generates a standard multiplicative SARIMA polynomial: numerator
//     (1+ma1*B+...)(1+sma_i,1*B^si+...)..., denominator
//     (1-ar1*B-...)(1-B)^d (1-sar_i,1*B^si-...)(1-B^si)^Di ..., every
//     coefficient a distinct free parameter (named ar<i>/ma<i>/
//     sar<f>_<i>/sma<f>_<i>).
//   Components 1..Nu (transfer-function inputs): [orderNumerator orderDenominator]
//     Generates a fully free-parameter numerator (b0+b1*B+...+b_n*B^n)
//     over denominator (1-d1*B-...-d_m*B^m) (denominator omitted when
//     orderDenominator is 0).
using NumericModelOrders = std::vector<std::vector<int>>;
using ModelInput = std::variant<std::vector<std::string>, NumericModelOrders>;

std::vector<std::string> ordersToModelStrings(const NumericModelOrders &orders);
std::vector<std::string> resolveModelInput(const ModelInput &model);

// Forecast-horizon spec. Only the two shapes the deterministic-input /
// plain-count forecasting paths actually need are supported here;
// stochastic-input forecasting (forecasting each input from its own
// model) is out of scope.
// Which qnpp local solver / line search estimates the parameters:
// TrustRegion maps to qnpp::trustRegion (a trust-region method), Armijo
// and Fletcher both map to qnpp::quasiNewton (a quasi-Newton method)
// with, respectively, the simple backtracking-Armijo line search or the
// stronger Wolfe-conditions Fletcher line search -- see qnpp.h's
// LineSearchMethod/TrustRegionSubproblem doc comments.
enum class OptimizerMethod { TrustRegion, Armijo, Fletcher };

struct Nofs {
  bool empty = true;
  bool isCount = false;
  double count = 0;
  mat futureInputs; // rows = horizon, cols = Nu
};

struct TFCallArgs {
  vec y;                          // may contain NaN
  mat u;                          // (T x Nu); Nu may be 0
  std::vector<std::string> model; // one entry per component, size Nu+1 (+ outliers)
  Nofs nofs;
  int back = -2; // -2: CML then EML (default); -1: EML only; 0: CML only
  vec outlier = {0, 1, 1, 1, 1, 0.7, 3}; // outlier(1..7), 1-based indexing convention kept
  vec par0;                              // empty => -0.1 * ones(npar), constant inputs at mean(DIFF y) (seedConstantInputs)
  OptimizerMethod optimizer = OptimizerMethod::TrustRegion;
  // AIC/AICc/SBC/HQC/log-likelihood are computed from the residuals of
  // the *differenced* series, so their sample size (TFResult::infoN)
  // shrinks as d/D/seasonal periods grow -- comparing them directly
  // across models with different differencing orders compares
  // likelihoods over different effective sample sizes (and, more
  // fundamentally, over different random variables, Delta^d y vs
  // Delta^d' y); a fully rigorous fix needs a state-space/Kalman-filter
  // exact likelihood instead. This is the practical partial fix: when
  // comparing several already-fitted candidates, set infoCriterionRefN
  // to the smallest of their TFResult::infoN values and refit each one
  // (same par/covpar either way -- only the reported criteria change) so
  // every candidate's criteria are computed over that same trailing
  // window of the (each model's own) differenced residuals. 0 (default)
  // uses the model's own full residual count, as before.
  int infoCriterionRefN = 0;
  // Optional per-parameter constraints, by position in the parameter
  // vector (same order as par). Vectors shorter than npar leave the
  // remaining parameters free -- in particular the outlier terms the
  // detection loop appends. lower/upper: box [lower(i), upper(i)] (+-inf =
  // unbounded), passed to qnpp as constPar code 2 (clamped after every
  // step; par0 is clamped too). fixedPar: indices held at their par0 value
  // (qnpp code 1: never moved, gradient zeroed, out of the convergence
  // test); a fixed parameter still counts in npar, so AIC & co. treat it
  // as estimated, but gets a NaN covpar row/column and no standard error.
  // fixedValues (optional, parallel to fixedPar) overrides par0 at those
  // indices -- so par0 itself can stay empty (default starting values and
  // the default CML-then-EML route). modelTF() drives all of this from
  // ModelTFOptions::lower/upper (see there).
  vec lower, upper;
  arma::uvec fixedPar;
  vec fixedValues;
  // Exact (adjoint) gradient of the conditional and exact-ML objectives
  // instead of central finite differences (see auxTFgradCML/auxTFgradEML).
  bool analyticGradient = true;
  // Exact ML (back = -1) with a given par0: fit the conditional likelihood
  // from par0 first and the exact one from there (as without par0), instead
  // of the exact one from par0 directly. For rough starting values, e.g.
  // the ES seeds; not passed on to the outlier-detection refits.
  bool conditionalFirst = false;
  // Starting Hessian of the exact stage when it is entered directly (back =
  // -1 with a par0), e.g. the outlier loop's final exact refit seeded from
  // the conditional fit of the same model (see TFResult::hessian). Empty =
  // qnpp's default start.
  mat exactHess0;
  bool out = true;
  bool out2 = true;
  bool out3 = true;
  bool estimate = true;
  bool unit = true;
};

struct TFResult {
  vec e;
  vec py;
  vec stdpy;
  std::vector<std::pair<Poly, Poly>> polysnum;
  vec par;
  vec grad;    // objective gradient w.r.t. par at the final optimizer stage's solution (same order as par)
  mat covpar;
  vec y0;
  mat tfout;
  mat u;                          // final u, with outlier dummy columns appended
  std::vector<std::string> model; // final model, with outlier terms appended
  double AIC = 0, AICc = 0, SBC = 0, HQC = 0, obj = 0;
  double infoN = 0; // sample size AIC/AICc/SBC/HQC/log-likelihood were actually computed from
  int convergenceFlag = 0;   // qnpp::stopCriteria code from the final optimizer stage, 0 if never estimated
  std::string convergence;   // human-readable label for convergenceFlag (see convergenceLabel() in modeltf.cpp)
  std::vector<std::string> atBound; // modelTF() with lower/upper: parameters held on a bound (see ModelTFOptions)
  mat hessian; // the last optimizer stage's direct Hessian approximation (TrustRegion; empty otherwise), to seed refits
  std::string table; // human-readable report
};

TFResult modelTF0(const TFCallArgs &args);

// Translates a "EML"/"CML"/"NONE" method string to modelTF0's back code
// ("NONE": no estimation at all, parameters held at par0) and fills in the
// outlier-vector defaults.
//
// lower/upper (by parameter position; shorter vectors leave the rest free,
// +-inf = unbounded): box constraints, with an active-set loop on top of
// qnpp's per-step clamping. Clamping alone doesn't reach the constrained
// optimum when a bound is active -- the step of the other parameters still
// assumes the bounded one moves, the gradient never vanishes (misleading
// stop reason) and the BFGS Hessian, hence covpar, treats it as free -- so
// after each fit any parameter on a bound is held fixed there (fixedPar/
// fixedValues) and the model refitted from the same starting values, until
// no new parameter reaches a bound. Held parameters are listed in
// TFResult::atBound, keep their place in par (and count in AIC & co.), and
// have no standard error. A held parameter is never released (no KKT sign
// check): it only ends on a bound when the data push it there.
struct ModelTFOptions {
  mat u;
  ModelInput model = std::vector<std::string>{};
  Nofs nofs = []{ Nofs n; n.empty=false; n.isCount=true; n.count=12; return n; }(); // default forecast horizon
  std::string method = "EML";
  vec outlier = {0};
  vec par0;
  OptimizerMethod optimizer = OptimizerMethod::TrustRegion;
  int infoCriterionRefN = 0; // see TFCallArgs::infoCriterionRefN
  vec lower, upper;          // see above and TFCallArgs::lower/upper
  // false: no parameter/statistics block in `table` and no unit-root or
  // cancellation checks (TFCallArgs::out/unit) -- for callers that only use
  // the numbers, e.g. the candidates of an automatic search. Everything in
  // TFResult other than `table` is unaffected.
  bool report = true;
  // false: covpar is NaN and the observed Hessian behind it (2 gradients
  // per parameter) is skipped (TFCallArgs::out3) -- for fits whose standard
  // errors are never read, e.g. the candidates of an automatic search.
  bool covariance = true;
  bool analyticGradient = true; // see TFCallArgs::analyticGradient
  bool conditionalFirst = false; // see TFCallArgs::conditionalFirst
};

TFResult modelTF(const vec &y, const ModelTFOptions &opts);

// A fit re-evaluated without estimation (TFCallArgs::estimate = false, or
// method "NONE") counts no estimated parameters, so its AIC/AICc/SBC/HQC
// are just the log residual variance. This adds the penalty of k estimated
// parameters over n residuals (the same formulas as modelTF0's), for
// re-scoring already-fitted models, e.g. on a common sample size.
void penalizeCriteria(double &AIC, double &AICc, double &SBC, double &HQC, double n, int k);

// arma2tsi: impulse response of filter(ma, ar, ·), length n.
vec arma2tsi(const Poly &ar, const Poly &ma, int n);

// Gap interpolation (each missing value: the model's one-step-ahead
// prediction from everything before it; see the .cpp), shared by auxTFfun
// (at every likelihood evaluation) and modelTF0 (the `y0` output).
// `polys`: evaluatePolys() of the model at the parameters in use.
vec interpolateGaps(const vec &y, const mat &u, const std::vector<std::pair<Poly, Poly>> &polys,
                    const std::vector<arma::uvec> &nans);

// The filled values depend on the polynomial coefficients. For weights w
// (one per element of y; only the points the recursion fills count), the
// gradient of sum_t w_t * interpolateGaps(...)_t with respect to every
// coefficient, component by component (gNum[i]/gDen[i] parallel to
// polys[i]). Used by the analytic CML gradient (auxTFgradCML).
struct GapAdjoint {
  std::vector<vec> gNum, gDen;
};
GapAdjoint interpolateGapsAdjoint(const vec &y, const mat &u, const std::vector<std::pair<Poly, Poly>> &polys,
                                  const std::vector<arma::uvec> &nans, const vec &w);

// Contiguous runs of NaN in y (0-based indices), the `nans` the functions
// above and auxTFfun take.
std::vector<arma::uvec> gapRuns(const vec &y);

// Plain-ARMA and ARMAX forecasting.
vec parma(const vec &x, const Poly &b, const Poly &a, int nofs, const vec &e);
vec parmax(const mat &x, const mat &b, const Poly &a, const Poly &c, const mat &nofs, const vec &e);

} // namespace tf
