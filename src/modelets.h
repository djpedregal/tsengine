#pragma once

/*************************************
 * modelets.h — modelETS: Exponential Smoothing (SES/Holt/damped-trend,
 * with additive seasonal variants), built directly on top of modelTF:
 * the ES model is translated into an equivalent ARIMA "reduced form"
 * DSL string and fit via the existing modelTF()/modelTF0() machinery --
 * the ES smoothing parameters (level/slope/seasonal/damp) are literally
 * the named free parameters of that reduced-form polynomial, so
 * modelTF's own `par` output already *is* the ES parameter vector, no
 * separate estimation step needed; the forecasts are the reduced form's
 * too. A second pass -- the innovations (single source of error)
 * recursions from a least-squares initial state, without the full state
 * space (see innovationsDecompose() in modelets.cpp) -- then decomposes the
 * (TF-input-corrected) series into level/seasonal/irregular components,
 * with the errors at missing observations estimated as well (smoothed
 * components).
 ************************************/
#include "autoarima.h" // BoxCoxMode, InformationCriterion, boxcox()/boxcoxTransform()/guerreroLambda() -- reused as-is by modelETSauto()
#include "modeltf.h"

namespace tf {

// The six ES model shapes, parsed from a code like "AA12":
// first letter -- N(one)/A(dditive)/D(amped) trend; second letter --
// N(one)/A(dditive) seasonal; trailing digits -- the seasonal period
// (default 12), meaningless for the no-seasonal types.
enum class ETSType { NN, AN, DN, NA, AA, DA };

// Parameter restrictions for modelETS. None (default): the reduced form's
// coefficients are unrestricted.
// Usual: the usual ES region,
//   eps <= level <= 1-eps, eps <= slope/level <= 1-eps,
//   eps <= seasonal/(1-level) <= 1-eps, 0.8 <= damp <= 0.98, eps = 1e-4,
// i.e. 0 < level < 1, 0 < slope < level, 0 < seasonal < 1-level. The
// optimizer works on level, slope/level, seasonal/(1-level) and damp, each
// in a box (qnpp's clamping). With several seasonal periods the seasonal
// condition is joint, 0 < seasonal_i and seasonal_1+...+seasonal_K <
// 1-level (all K components are updated by the same innovation), imposed
// by "stick-breaking" shares, each in a box:
//   seasonal_i = (1-level)*(1-r_1)*...*(1-r_{i-1})*r_i, r_i in [eps, 1-eps]. A parameter that ends on its bound is then
// held fixed there and the rest re-estimated from scratch (repeated while
// new ones reach a bound): projecting each step onto the box doesn't on
// its own reach the constrained optimum (the step of the remaining
// parameters assumes the bounded one moves too), and leaves a meaningless
// convergence label and covariance. The reported par/covpar/table are on
// the natural scale (level, slope, seasonal, damp; delta method), with
// parameters on a bound listed in ETSResult::atBound and no standard error.
enum class ETSBounds { None, Usual };

struct ModelETSOptions {
  mat u;                                     // optional TF inputs, same convention as ModelTFOptions::u
  ModelInput model = std::vector<std::string>{"AA12"}; // component 0: the ES type code; 1..Nu: TF inputs (strings or numeric orders)
  Nofs nofs = []{ Nofs n; n.empty = false; n.isCount = true; n.count = 12; return n; }();
  std::string method = "EML";
  vec outlier = {0};
  vec par0;
  OptimizerMethod optimizer = OptimizerMethod::TrustRegion;
  // See TFCallArgs::infoCriterionRefN / modelETSauto() below: 0 (default)
  // uses this fit's own full residual count for AIC/AICc/SBC/HQC/infoN,
  // as before; modelETSauto() sets this to compare several ETS types
  // (each with its own, generally different, differencing/presample-loss
  // pattern) on a common sample size.
  int infoCriterionRefN = 0;
  ETSBounds bounds = ETSBounds::None; // see ETSBounds; par0, if given, is on the natural scale either way

  // Several additive seasonal components. Empty (default): single-period
  // behavior, the seasonal period taken from the type code's own
  // trailing digits (e.g. "DA12"). A vector of 2+ periods (e.g. {7,
  // 365}) switches NA/AA/DA (only -- there's no NN/AN/DN analog, since
  // those have no seasonal component at all) onto a programmatically-
  // expanded reduced form with one free `seasonal<i>` parameter per period;
  // the periods are sorted, so seasonal<i> belongs to the i-th smallest
  // one (this keeps `par` in level[, slope][, damp], seasonal1..K order).
  // Repeated periods throw. A single-element vector is equivalent to the
  // single-period path at that period (the type code's own digits, if
  // any, are then ignored). `ETSBounds::Usual` works for any K (see
  // ETSBounds). `ETSResult::comp` gets one seasonal column per period.
  std::vector<int> seasonalPeriods;
  // false: skip the decomposition entirely (no seed, no missing-error
  // solve); ETSResult::comp and compNames come back empty. Everything else
  // (par, forecasts, criteria, table) is unaffected.
  bool components = true;
  // false: ModelTFOptions::report off for the reduced-form fit (no
  // parameter/statistics block in `table`, no unit-root/cancellation
  // checks). modelETSauto() uses it for its candidates.
  bool report = true;
  // false: ModelTFOptions::covariance off (covpar NaN, no observed
  // Hessian). modelETSauto() uses it for its candidates.
  bool covariance = true;
};

struct ETSResult {
  vec e;                  // residuals, padded at the front with their own mean back up to length N
  vec py;                 // forecasts -- always modelTF's own (the ARIMA reduced form's)
  vec stdpy;               // forecast standard deviations -- always modelTF's own
  // N x (2+max(K,1)+Nu): level, seasonal (one column per period when there
  // are K >= 2: seasonal1..K, smallest period first), irregular, [TF
  // contributions...]; column names in compNames. The irregular is NaN at
  // missing observations.
  mat comp;                // empty when ModelETSOptions::components is false
  std::vector<std::string> compNames;
  mat tfout;               // modelTF's own: the contribution of each input (outlier terms included), on y's scale
  vec par;                 // == modelTF's own par (level/slope/seasonal/damp, named, in that first-appearance order)
  mat covpar;
  vec y0;
  std::string table;       // modelTF's own report table, retitled "Exponential Smoothing Estimation Results"
  // Passed straight through from the underlying modelTF fit (see
  // modeltf.h's TFResult), so a caller can compare/select models without
  // parsing `table`; modelETSauto() below uses these directly.
  double AIC = 0, AICc = 0, SBC = 0, HQC = 0, obj = 0;
  double infoN = 0;
  int convergenceFlag = 0;
  std::string convergence;
  std::vector<std::string> atBound; // ETSBounds::Usual only: ES parameters held on a bound ("level"/"slope"/"seasonal"/"damp")
};

ETSResult modelETS(const vec &y, const ModelETSOptions &opts);

// The decomposition of a fitted ES model (ETSResult::comp/compNames), from
// the pieces of the fit: the series it was fitted to (`y`), its type code
// and seasonal periods (ModelETSOptions::model[0]/seasonalPeriods), its
// natural-scale parameters (ETSResult::par) and the inputs' contributions
// (ETSResult::tfout, at least y.n_elem rows). Exactly what modelETS with
// components = true computes, without fitting anything: for a fit made
// with components = false.
void etsDecompose(const vec &y, const std::string &code, const std::vector<int> &seasonalPeriods,
                  const vec &par, const mat &tfout, mat &comp, std::vector<std::string> &compNames);

// modelETSauto: automatic ES *type* selection -- fits every ES shape
// applicable to `y` (NN/AN/DN always; NA/AA/DA too when
// AutoETSOptions::seasonalPeriods is non-empty) via modelETS() above, and
// picks the one with the best information criterion. Deliberately narrow
// in scope, mirroring modelTFauto's own division of labor: the
// *differencing* implied by each ES type (one (1-B) for NN, two for
// AN/DN, one seasonal (1-B^s) [or the K-period lcm, see modelets.h's
// ModelETSOptions::seasonalPeriods comment] plus one (1-B) for NA/AA/DA)
// is a structural part of that type, never searched or overridden here
// (only Box-Cox lambda is). The seasonal *periods* themselves are
// likewise a fixed input, not searched (same convention as
// AutoArimaOptions::seasonalPeriods).
struct AutoETSOptions {
  // One or more additive seasonal periods for the NA/AA/DA candidates --
  // same convention as ModelETSOptions::seasonalPeriods (sorted
  // internally, repeated periods throw; periods <= 1 are ignored). Empty
  // (or only periods <= 1) skips the three seasonal types entirely; a
  // single element reproduces the original
  // scalar-seasonalPeriod behavior; 2+ elements fits one seasonal
  // component per period in every seasonal candidate, via
  // ModelETSOptions::seasonalPeriods -- see "Several seasonal periods" in
  // modelets.h for how K>=2 is handled (bounds, Box-Cox, the
  // common-sample-size pass, the decomposition).
  std::vector<int> seasonalPeriods = {12};
  std::string method = "EML";
  OptimizerMethod optimizer = OptimizerMethod::TrustRegion;
  InformationCriterion infoCriterion = InformationCriterion::AICc; // which criterion selects the winner (see autoarima.h)
  ETSBounds bounds = ETSBounds::None; // applied to every candidate and the final fit
  int h = 12; // forecast horizon of the final fit (AutoETSResult::fit's py/stdpy); must be >= 1 -- modelETS has no empty-horizon mode

  BoxCoxMode boxcox = BoxCoxMode::None; // see autoarima.h -- reused as-is; LogLevelTest uses logLevelTest() with seasonalPeriods
  double boxcoxLambda = 1.0;            // used only when boxcox == Fixed
  double boxcoxSearchLower = -1.0, boxcoxSearchUpper = 2.0; // Guerrero search range, used only when boxcox == Auto

  // Optional transfer-function inputs, included identically in every
  // candidate type (and the final refit) -- never searched, same
  // convention as AutoArimaOptions::fixedInputs. One column per input;
  // inputModels holds each input's model string (same DSL as
  // ModelETSOptions::model's components 1..Nu). Empty inputModels with a
  // non-empty u gives every input a static gain, "(u<i>_b0)". The Box-Cox
  // transform, if any, applies to y only, never to u.
  mat u;
  std::vector<std::string> inputModels;
  // Decomposition of the final fit (ModelETSOptions::components); the
  // candidates are never decomposed.
  bool components = true;
};

// One ES type tried, and how it fared. `par` is kept (not just the
// scores) so the common-sample-size re-ranking pass below can re-evaluate
// the model at it without re-fitting.
struct AutoETSCandidate {
  ETSType type = ETSType::NN;
  std::string code;                 // e.g. "AA12", "NN" -- the exact ModelETSOptions::model[0] this candidate used
  double aicc = arma::datum::inf;   // always the AICc value, for reference, regardless of infoCriterion
  double score = arma::datum::inf;  // the value of AutoETSOptions::infoCriterion -- what selection actually compares
  double infoN = 0;                 // sample size score/aicc were computed over -- common across every ok candidate after re-ranking
  bool ok = false;
  vec par;
};

struct AutoETSResult {
  ETSType bestType = ETSType::NN;
  std::string bestCode;
  ETSResult fit;                        // final fit of the winning type, on the Box-Cox scale when boxcoxApplied
  std::vector<AutoETSCandidate> tried;  // every ES type tried, for inspection
  bool boxcoxApplied = false;
  double boxcoxLambda = 1.0;            // meaningful only when boxcoxApplied; see boxcox()/boxcoxInv() (autoarima.h) to convert `fit` back
};

AutoETSResult modelETSauto(const vec &y, const AutoETSOptions &opts);

} // namespace tf
