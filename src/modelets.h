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
 * (TF-input-corrected) series into level/[slope/]seasonal/irregular components,
 * with the errors at missing observations estimated as well (smoothed
 * components).
 ************************************/
#include "autoarima.h" // BoxCoxMode, InformationCriterion, boxcox()/boxcoxTransform()/guerreroLambda() -- reused as-is by modelETSauto()
#include "modeltf.h"

namespace tf {

// The ES model shapes, parsed from a code like "AA12":
// first letter -- N(one)/A(dditive)/D(amped) trend; second letter --
// N(one)/A(dditive)/T(rigonometric) seasonal; trailing digits -- the
// seasonal period (default 12), meaningless for the no-seasonal types and
// not allowed for the trigonometric ones (their cycles come from
// ModelETSOptions::cycles/harmonicsOf).
enum class ETSType { NN, AN, DN, NA, AA, DA, NT, AT, DT };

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
  // expanded reduced form with one free `season<i>` parameter per period;
  // the periods are sorted, so season<i> belongs to the i-th smallest
  // one (this keeps `par` in level[, slope][, damp], season1..K order).
  // Repeated periods throw. A single-element vector is equivalent to the
  // single-period path at that period (the type code's own digits, if
  // any, are then ignored). `ETSBounds::Usual` works for any K (see
  // ETSBounds). `ETSResult::comp` gets one seasonal column per period.
  std::vector<int> seasonalPeriods;
  // Trigonometric seasonality (types NT/AT/DT; harmonicsOf required there,
  // neither field allowed otherwise). harmonicsOf: the periods m_1 < ... <
  // m_K of the seasonalities (real, >= 2, distinct; sorted here). cycles:
  // the periods of the cycles, each one harmonic of two states rotating at
  // frequency lambda = 2*pi/p (p = 2, the Nyquist frequency, has a single
  // state):
  //   s_t  =  cos(lambda) s_{t-1} + sin(lambda) s*_{t-1} + g_1 d_t
  //   s*_t = -sin(lambda) s_{t-1} + cos(lambda) s*_{t-1} + g_2 d_t,
  // s_{t-1} entering the one-step prediction, as in TBATS (De Livera,
  // Hyndman & Snyder 2011). Every cycle is a harmonic p = m_i/k of one
  // seasonality i, with period above m_{i-1} (with {24, 168}: 168/k for k =
  // 1..6 and 24/k for k = 1..12; a cycle that is no such harmonic throws),
  // and its gains come from that seasonality's single smoothing parameter
  // season<i> (i = its rank in harmonicsOf, from 1):
  //   g_1 = (2/m_i) season<i> cos(lambda), g_2 = -(2/m_i) season<i> sin(lambda)
  // (g_1 = -season<i>/m_i at p = 2), the phase of the standard seasonal
  // model; with all the harmonics of m, NT with (level, season1) is NA with
  // period m and (level - season1/m, season1). par: level[, slope][, damp],
  // then season<i> for each seasonality with a cycle, i increasing.
  // ETSBounds::Usual restricts level, slope and damp as for the other
  // types; the seasonal parameters are free (the exact likelihood's
  // invertibility penalty, with weight 100 for these types --
  // ModelTFOptions::invertibilityWeight --, keeps the fit invertible). The
  // information criteria count the cycles' initial states as parameters
  // (two per cycle, one at p = 2; ModelTFOptions::criterionExtraParams), as
  // a harmonic added to a seasonality adds no smoothing parameter. The
  // decomposition (ETSResult::comp) has one column per seasonality with
  // cycles, season<i> (named as its parameter), the sum of its cycles'
  // parts of y_t, s_{t-1} + g_1 d_t each.
  //
  // cycles empty: the cycles are selected among the harmonics of
  // harmonicsOf (par0 not allowed). Steps (see modelETSCyclesAuto() in
  // modelets.cpp):
  //   1. screening data: y and the inputs minus their centred moving
  //      averages of length L, the longest period rounded (2xL for even
  //      L; not detrended, with a linear trend in the regression, when
  //      N <= 2L + 20). That trend estimate cancels every harmonic of L,
  //      so the detrended series keeps them all; the one-step innovations
  //      of a model with an adaptive level, screened until 2026-11-09,
  //      are high-passed and hid slow cycles (weekly ones of half-hourly
  //      data). A candidate's p-value is the score test of adding its
  //      cosine and sine (cosine at period 2) to the regression of the
  //      detrended y on a constant, the detrended inputs and the cycles
  //      kept, with AR errors (an AR(p <= 10, AIC) fitted to that
  //      regression's residuals whitens everything: GLS), chi-square with
  //      2 (1) degrees of freedom, missing values dropping out. The first
  //      screening (no cycle) gives CycleSelection::pValues;
  //   2. the fundamental of every seasonality (the period itself, m_i/1),
  //      fitted together by EML from the default seeds, always kept: the
  //      seasonalities are the user's choice. If that fit fails, step 3
  //      starts from the non-seasonal type with the same trend (NN for NT,
  //      AN for AT, DN for DT) fitted by EML, its first successful fit
  //      kept;
  //   3. forward selection: the candidates left are screened given the
  //      cycles kept (step 1), and the
  //      strongest, if its p-value is below 0.05, is added to the cycles
  //      kept and kept when that improves armaCriterion (from the exact
  //      likelihood, ModelTFOptions::exactCriteria, both models on the
  //      larger one's sample, the cycles' initial states counted; fits by
  //      EML, each started from the previous one's estimates, every
  //      parameter estimated); three failures in a row of a seasonality
  //      drop its remaining candidates (the others are still searched);
  //      until no candidate is left or none is significant;
  //   4. the selected cycles, by decreasing period, fitted with every other
  //      option (method, outliers, ARMA identification...) as if given.
  // ETSResult::cycles and cycleSelection hold the outcome.
  std::vector<double> cycles;
  std::vector<double> harmonicsOf;
  // ModelTFOptions::exactCriteria (criteria from the exact likelihood also
  // for "CML"/"NONE").
  bool exactCriteria = false;
  // Parameters held at their par0 values (positions in par; par0 required):
  // ModelTFOptions::fixedPar.
  arma::uvec fixedPar;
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
  // ARMA(armaP, armaQ) errors: the innovations that drive the states become
  // d_t, (1-ar1*B-...-arp*B^p) d_t = (1+ma1*B+...+maq*B^q) e_t, so the
  // reduced form gets the MA factor in its numerator and the AR factor in
  // its denominator. Both are stationary/invertible by construction: the
  // optimizer works on their partial autocorrelations, each in
  // [-0.997, 0.997] (see withArmaErrors() in modelets.cpp); one that ends on
  // its bound is held there and the coefficient of the same index is listed
  // in ETSResult::atBound. par, covpar (delta method) and the
  // table are on the natural coefficients, after the ES parameters:
  // level[, slope][, damp], seasonal..., ma1..maq, ar1..arp, then the
  // inputs. They start at 0 (white noise); par0, if given, holds them on the
  // natural scale (moved just inside the region if outside it). 0, 0
  // (default): white-noise errors, as before. The decomposition then runs
  // the recursions with d_t and estimates the seed and missing values on
  // the innovations (see innovationsDecompose() in modelets.cpp).
  int armaP = 0, armaQ = 0;
  // Automatic identification of the ARMA orders (armaP/armaQ are then
  // ignored; par0 not allowed): the ES model is fitted with white-noise
  // errors (by identMethod, CML by default), every ARMA(p,q) with p, q <= armaMaxOrder is fitted to
  // its residuals by Hannan-Rissanen (hannanrissanen.h; estimates outside
  // the stationary/invertible region discarded) and the best by
  // armaCriterion chosen; if it isn't white noise, the ES model with those
  // ARMA errors is fitted jointly (identMethod, seeded with the white-noise ES
  // estimates and the Hannan-Rissanen coefficients) and kept only when it
  // beats the white-noise fit on armaCriterion over a common sample size
  // (both re-evaluated at their estimates, as modelETSauto's candidates).
  // The kept model is then fitted by `method` (with outliers etc., seeded
  // from that joint fit). Then, as AutoArimaOptions::minAbsTStat: if the
  // trailing coefficient of the AR or of the MA polynomial of that fit has
  // |t| below minAbsTStat, that order is reduced by one (both checked on
  // the same fit, applied together) and the model refitted once, seeded
  // from the joint fit without the dropped coefficients (no cascading; to
  // white noise when both orders reach 0; a coefficient on its bound, or a
  // fit without covpar, is never pruned). The outcome is in
  // ETSResult::arma*.
  bool armaAuto = false;
  double minAbsTStat = 1.5; // armaAuto's pruning threshold; 0 disables it
  // Estimation method of armaAuto's identification fits (the white-noise
  // fit whose residuals Hannan-Rissanen reads, the joint ES + ARMA fit, and
  // the comparison of the two): "CML" (default, the conditional residuals
  // and their criteria) or "EML" (exact ML, Hannan-Rissanen on the exact
  // likelihood's standardized prediction errors, and both fits compared by
  // the exact likelihood's criteria, ModelTFOptions::exactCriteria, on
  // their common sample). The kept model is fitted by `method` either way.
  std::string identMethod = "CML";
  // The conditional likelihood with its initial conditions estimated
  // instead of zero (ModelTFOptions::estimateInitial): for a reduced form
  // the fit with the initial states estimated. false: the zero start.
  bool estimateInitial = false;
  // The forecast variance with its degrees-of-freedom correction
  // (ModelTFOptions::forecastVarianceDf; the initial states estimated with
  // estimateInitial count among the parameters).
  bool forecastVarianceDf = true;
  // Largest p and q tried by armaAuto. < 0 (default):
  // min(max(2, s - 4), 6), s the smallest seasonal period (seasonalPeriods,
  // else the type code's period for a seasonal type), 5 without seasonality.
  // The margin keeps the ARMA lags away from the seasonal ones the ES model
  // already carries; the cap of 6 keeps long periods (52, 168, 365) from
  // grids of thousands of models and joint fits of very high orders.
  int armaMaxOrder = -1;
  InformationCriterion armaCriterion = InformationCriterion::AICc; // armaAuto's and harmonicsOf's criterion
};

// The automatic selection of the cycles (ModelETSOptions::harmonicsOf).
struct CycleSelection {
  bool done = false;
  std::vector<double> fundamentals; // harmonicsOf, sorted
  std::vector<double> candidates;   // every harmonic, by increasing p-value of the first screening
  std::vector<double> pValues;      // their p-values in the first screening (detrended series, no cycle)
  std::vector<double> tried;        // the candidates fitted, in order: the fundamentals first (fitted together, always kept)
  std::vector<double> triedPValues; // the p-value of each when tried (given the cycles kept by then; the fundamentals': the first screening's)
  std::vector<bool> accepted;       // whether each was kept
  std::vector<double> scores;       // the criterion of each fit tried (on its own sample)
  std::vector<double> selected;     // the cycles kept, by decreasing period
};

struct ETSResult {
  vec e;                  // residuals, padded at the front with their own mean back up to length N
  vec py;                 // forecasts -- always modelTF's own (the ARIMA reduced form's)
  vec stdpy;               // forecast standard deviations -- always modelTF's own
  // N x Ncols: level, slope (types with a trend), season1..K (seasonal
  // types, one column per period, smallest period first; trigonometric
  // types, one per seasonality with cycles, the sum of its harmonics),
  // irregular, [TF
  // contributions...]; column names in compNames. The slope is a state,
  // not a part of y: the other columns sum to y. The irregular is NaN at
  // missing observations.
  mat comp;                // empty when ModelETSOptions::components is false
  std::vector<std::string> compNames;
  mat tfout;               // modelTF's own: the contribution of each input (outlier terms included), on y's scale
  vec par;                 // level/slope/damp/season<i> (first-appearance order), then ma/ar (armaQ/armaP), then the inputs
  mat covpar;
  vec y0;
  std::string table;       // modelTF's own report table, retitled "Exponential Smoothing Estimation Results"
  // Passed straight through from the underlying modelTF fit (see
  // modeltf.h's TFResult), so a caller can compare/select models without
  // parsing `table`; modelETSauto() below uses these directly.
  double AIC = 0, AICc = 0, SBC = 0, HQC = 0, obj = 0;
  double infoN = 0;
  int initialParams = 0; // TFResult::initialParams of the reduced-form fit
  vec innovations; // the residuals: modelTF's (TFResult::innovations), not padded (N minus the differencing order)
  int convergenceFlag = 0;
  std::string convergence;
  std::vector<std::string> atBound; // held on a bound: ES parameters (ETSBounds::Usual), "ma<j>"/"ar<j>" (partial autocorrelation j)
  int armaP = 0, armaQ = 0; // orders of the ARMA errors fitted (0, 0: white noise)
  // ModelETSOptions::armaAuto only (armaIdentified true): the largest order
  // tried, the Hannan-Rissanen choice (it can be rejected by the joint fit:
  // then armaP = armaQ = 0), and the armaCriterion values, at the common
  // sample size, of the white-noise and the ARMA fit (NaN when the
  // Hannan-Rissanen choice was white noise, so no joint fit was made).
  bool armaIdentified = false;
  int armaMaxOrder = 0, armaHrP = 0, armaHrQ = 0;
  // The pruning (ModelETSOptions::minAbsTStat): whether it reduced an
  // order, and the orders of the fit it was applied to.
  bool armaPruned = false;
  int armaPrunedFromP = 0, armaPrunedFromQ = 0;
  double armaScoreWhite = arma::datum::nan, armaScoreArma = arma::datum::nan;
  std::vector<double> cycles;    // the cycles fitted (trigonometric types), in the order of comp's columns
  CycleSelection cycleSelection; // ModelETSOptions's cycle selection only (done true)
};

ETSResult modelETS(const vec &y, const ModelETSOptions &opts);

// The candidate cycles of ModelETSOptions::harmonicsOf: for each period m_i
// (sorted), its harmonics m_i/k, k = 1, 2, ..., of period at least 2 and
// above m_{i-1} (period 2 exactly 2), in that order. Throws on a period
// below 2 or repeated.
std::vector<double> harmonicCandidates(const std::vector<double> &fundamentals);

// The decomposition of a fitted ES model (ETSResult::comp/compNames), from
// the pieces of the fit: the series it was fitted to (`y`), its type code
// and seasonal periods (ModelETSOptions::model[0]/seasonalPeriods), its
// natural-scale parameters (ETSResult::par) and the inputs' contributions
// (ETSResult::tfout, at least y.n_elem rows), and its ARMA orders
// (ETSResult::armaP/armaQ; par then holds ma1..maq, ar1..arp after the ES
// parameters). Exactly what modelETS with components = true computes,
// without fitting anything: for a fit made with components = false. For a
// trigonometric type, `cycles` and `harmonicsOf` (ModelETSOptions's;
// seasonalPeriods empty) and the columns level, [slope,] season<i> (one per
// seasonality of harmonicsOf with cycles, the sum of its harmonics),
// irregular, inputs.
void etsDecompose(const vec &y, const std::string &code, const std::vector<int> &seasonalPeriods,
                  const vec &par, const mat &tfout, mat &comp, std::vector<std::string> &compNames, int armaP = 0,
                  int armaQ = 0, const std::vector<double> &cycles = {},
                  const std::vector<double> &harmonicsOf = {});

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
  std::string method = "EML"; // the final fit of the winning type
  // How the candidates are fitted and compared: "CML" (default) fits them by
  // conditional ML and compares their conditional criteria on the common
  // sample; "EML" fits them by exact ML and compares the exact likelihood's
  // criteria (ModelTFOptions::exactCriteria) on the common sample. Also the
  // identMethod of the final fit's armaAuto. In trigonometric mode (below)
  // the candidates and the cycle selection are always exact, whatever this.
  std::string identMethod = "CML";
  // ModelETSOptions::estimateInitial, for every candidate and the final fit.
  bool estimateInitial = false;
  // ModelETSOptions::forecastVarianceDf of the final fit.
  bool forecastVarianceDf = true;
  OptimizerMethod optimizer = OptimizerMethod::TrustRegion;
  InformationCriterion infoCriterion = InformationCriterion::AICc; // which criterion selects the winner (see autoarima.h)
  ETSBounds bounds = ETSBounds::None; // applied to every candidate and the final fit
  int h = 12; // forecast horizon of the final fit (AutoETSResult::fit's py/stdpy); must be >= 1 -- modelETS has no empty-horizon mode

  BoxCoxMode boxcox = BoxCoxMode::None; // see autoarima.h -- reused as-is; LogLevelTest uses logLevelTest() with seasonalPeriods
  double boxcoxLambda = 1.0;            // used only when boxcox == Fixed
  double boxcoxSearchLower = -1.0, boxcoxSearchUpper = 2.0; // Guerrero search range, used only when boxcox == Auto
  // On the log scale (Box-Cox applied with lambda exactly 0), leave the
  // types with an undamped additive trend (AN, AA, AT) out of the
  // selection: an additive trend on the logs is an exponential trend in
  // levels, which the selection picked on short series whose growth slows.
  // The damped types still compete. false: every type, the behaviour
  // before 2026-11-23. A given ES type (no selection) is never affected.
  bool dampedTrendOnLog = true;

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
  // ARMA errors of fixed orders (ModelETSOptions::armaP/armaQ) in every
  // candidate and the final fit; the orders are not searched.
  int armaP = 0, armaQ = 0;
  // Automatic ARMA identification (ModelETSOptions::armaAuto, with
  // infoCriterion) on the selected type only: the candidates are compared
  // with white-noise errors (armaP/armaQ ignored). armaMaxOrder < 0: the
  // default of ModelETSOptions::armaMaxOrder from seasonalPeriods (also when
  // the selected type is not seasonal).
  bool armaAuto = false;
  int armaMaxOrder = -1;
  double minAbsTStat = 1.5; // ModelETSOptions::minAbsTStat, for armaAuto
  // Trigonometric seasonality (ModelETSOptions::harmonicsOf/cycles):
  // harmonicsOf non-empty (the periods of the seasonalities), the seasonal
  // candidates are NT/AT/DT instead of NA/AA/DA (NN/AN/DN still compete with
  // them); seasonalPeriods then only sets the Box-Cox period (Guerrero's
  // blocks, the log/level test's airline model; the longest period of
  // harmonicsOf, rounded, when empty), and the default ARMA order comes from
  // the cycles (the shortest, rounded down). With cycles given, NT/AT/DT
  // have those; with cycles empty they are selected: NN/AN/DN are fitted
  // first, the cycles are selected with the trigonometric type of the best
  // one's trend (AN -> AT), and NT/AT/DT with those cycles then compete.
  // In this mode every candidate is fitted by EML and compared by the exact
  // likelihood's criteria on the common sample (ModelTFOptions::
  // exactCriteria; the conditional criteria of the trigonometric fits,
  // which end on or next to the invertibility boundary, are dominated by
  // the zero-presample transients and couldn't rank them).
  // AutoETSResult::cycles/cycleSelection hold the outcome.
  std::vector<double> cycles;
  std::vector<double> harmonicsOf;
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
  std::vector<double> cycles;           // trigonometric mode: the cycles of NT/AT/DT (given or selected)
  CycleSelection cycleSelection;        // AutoETSOptions's cycle selection only
};

AutoETSResult modelETSauto(const vec &y, const AutoETSOptions &opts);

} // namespace tf
