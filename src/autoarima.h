#pragma once

/*************************************
 * autoarima.h — modelTFauto: automatic SARIMA order identification,
 * after Hyndman & Khandakar (2008), Journal of Statistical Software 27(3).
 * Not a translation of anything else in this repo -- it fills a role
 * alongside modelTF0 that nothing else here provides.
 *
 * Generalized here from the paper's single-seasonality algorithm to any
 * number of seasonal periods (`AutoArimaOptions::seasonalPeriods`, e.g.
 * {7, 365} for daily data with weekly and annual seasonality). See
 * autoarima.cpp's file comment for exactly where and why this departs
 * from the original paper -- in particular, the seasonal-differencing
 * decision: Canova-Hansen (the paper's own default) and OCSB (its other
 * option) only have published critical values for specific periods
 * (quarterly/monthly), not arbitrary or multiple seasonal periods, so
 * this uses a simpler, explicitly-heuristic AR(s)-coefficient test
 * instead -- a real, documented simplification, not a hidden one.
 *
 * The stepwise (p,q,P,Q) search always fixes d and the seasonal D_i
 * before comparing information criteria across (p,q,P,Q,mean) candidates
 * -- exactly like the original algorithm -- specifically because AIC-type
 * criteria are NOT valid for comparing models with different
 * differencing orders (see modeltf.h's TFCallArgs::infoCriterionRefN, which this
 * uses as a defensive belt-and-suspenders check on top of that -- see
 * autoarima.cpp). Which criterion drives the search itself (AIC, AICc,
 * SBC, or HQC) is `AutoArimaOptions::infoCriterion`, default AICc --
 * the same default the paper itself uses.
 ************************************/
#include "modeltf.h"

namespace tf {

// None: fit y as given (default, unchanged behavior). Fixed: apply the
// Box-Cox transform with the caller's own boxcoxLambda. Auto: estimate
// lambda via Guerrero's (1993) method before doing anything else, then
// transform. LogLevelTest: a discrete choice between exactly lambda=0
// (logs) and lambda=1 (levels) via Gómez & Maravall's (2001) sec. 7.3.1
// likelihood-based test (logLevelTest() below) -- different in kind from
// Auto's continuous golden-section search over a whole range, and from a
// different source (gomez-maravall.pdf, not Guerrero 1993). Either way
// the *seasonal periods* (AutoArimaOptions::seasonalPeriods) are counts
// of observations and stay exactly as given -- Box-Cox transforms
// values, not the time index.
enum class BoxCoxMode { None, Fixed, Auto, LogLevelTest };

// Which procedure decides the differencing orders (d, D_i) before the
// stepwise order search runs (AutoArimaOptions::differencingMethod).
// KPSS (default, unchanged behavior): this file's own ndiffs()/
// nsdiffs() heuristic (see their doc comments). GomezMaravall: Gómez (1998) / Gómez &
// Maravall (2001) sec. 7.3.2's two-stage unit-root procedure
// (gomezDifferencing() below, gomez-maravall.pdf) -- a different,
// likelihood-based method, offered as an alternative rather than
// replacing the default.
enum class DifferencingMethod { KPSS, GomezMaravall };

// How the KPSS path decides the seasonal differences
// (AutoArimaOptions::seasonalTest). SeasonalStrength (default): one
// difference when the seasonal strength of an STL decomposition
// (seasonalStrength(), stl.h: 1 - Var(R)/Var(S + R), seasonal window 11) of
// the (Box-Cox transformed) series exceeds seasonalStrengthThreshold (0.64);
// none with at most two periods of data or a constant series. Used with a
// single seasonal period; with several, each factor falls back to
// ARCoefficient. ARCoefficient: nsdiffs()'s AR(s)-coefficient heuristic
// (seasonalDiffThreshold).
enum class SeasonalTest { SeasonalStrength, ARCoefficient };

// Which information criterion the stepwise search compares candidates on
// (AutoArimaOptions::infoCriterion) -- AIC/AICc/SBC/HQC are all always
// computed and reported on the final fit regardless (TFResult::AIC/
// AICc/SBC/HQC), this only selects which one drives the search itself
// (the seed/neighbor comparisons in modelTFauto()) and the final
// re-ranking on a common sample size. AICc (the default) is the choice
// the Hyndman & Khandakar paper itself uses; SBC/HQC penalize additional
// parameters more heavily and tend to favor more parsimonious models.
enum class InformationCriterion { AIC, AICc, SBC, HQC };

// Which estimator scores candidates during the stepwise search (the
// seed/neighbor fits in modelTFauto() -- NOT the final refit of the
// winning model, which always uses the existing modelTF0/qnpp machinery
// either way, via EML, regardless of this setting). FullML (default,
// unchanged behavior): each candidate is fit via modelTF0/qnpp
// (conditional ML), exactly as before. HannanRissanen: each candidate is
// instead scored via the fast, linear-least-squares Hannan-Rissanen
// method (hannanrissanen.h -- see gomez-maravall.pdf sec. 7.3.3),
// orders of magnitude cheaper than a nonlinear qnpp fit, at the cost of
// an approximate (not maximum-likelihood) score during the search. The
// post-search common-sample-size re-ranking pass still re-evaluates
// every candidate's residuals via the real modelTF0 machinery at each
// candidate's own fitted `par` (estimate=false, so no re-optimization),
// so the actual winner is still chosen by the real likelihood, not by
// HR's own approximate one -- HR only needs to guide the greedy stepwise
// walk toward reasonable orders, not to deliver the final numbers.
// Restrictions while this is HannanRissanen (modelTFauto() throws
// std::invalid_argument otherwise): no fixedInputs entry may set its own
// hand-written `model` DSL string, and none may have denOrder > 0 (a
// dynamic/rational input) -- see hannanrissanen.h's file comment for why
// (HR approximates such an input with a truncated distributed lag that
// doesn't correspond to the DSL's own {numerator, denominator}
// parameterization, so it can't be used to seed the common-sample-size
// pass's real-likelihood re-evaluation).
enum class IdentificationMethod { FullML, HannanRissanen };

// A caller-supplied transfer-function input, included in every candidate
// model at exactly this order/model -- never searched. modelTFauto only
// ever identifies the ARIMA/SARIMA noise orders (p,d,q)(P,D,Q)_s and
// whether to include a constant; any additional regressor's own dynamics
// are the caller's decision to make, not this algorithm's (there is no
// well-defined AICc-based way to search transfer-function numerator/
// denominator orders and ARIMA noise orders jointly with the same
// stepwise machinery, and Hyndman & Khandakar's own algorithm doesn't
// attempt it either).
struct FixedInput {
  vec u;              // regressor column, same length as y
  int numOrder = 0;   // orderNumerator, fixed (see ordersToModelStrings); ignored when `model` is set
  int denOrder = 0;   // orderDenominator, fixed; 0 => no denominator; ignored when `model` is set
  // Optional: a hand-written DSL string for this input's own component
  // (e.g. "(gain)/(1-decay*B)"), used verbatim in place of numOrder/
  // denOrder when non-empty -- the same free-form string form modelTF's
  // own std::vector<std::string> model already accepts, so a caller can
  // give this input arbitrary/sparse dynamics and choose its own
  // parameter names, not just a dense consecutive-lag u<ci>_b<j>/
  // u<ci>_d<j> pair.
  std::string model;
};

struct AutoArimaOptions {
  std::vector<int> seasonalPeriods; // e.g. {12}, {7, 365}; fixed -- never searched. Empty = plain ARIMA(p,d,q)
  std::vector<FixedInput> fixedInputs; // additional TF inputs at caller-fixed orders/models; empty = pure ARIMA (default)

  // Order search bounds: every one of these is searched between its min
  // and max (inclusive), except the seasonal *periods* above, which are
  // never searched -- only the seasonal AR/MA/differencing *orders*
  // P_i/Q_i/D_i are. minX defaults to 0 (the original behavior); set it
  // above 0 to force at least that much AR/MA/differencing regardless of
  // what the search or the differencing heuristics would otherwise pick.
  int minP = 0, maxP = 5, minQ = 0, maxQ = 5;                     // non-seasonal AR/MA

  // Seasonal AR/MA/differencing bounds, one entry per seasonalPeriods
  // factor (same indexing/order), so periods with very different
  // characteristic scales (e.g. {7, 365}: weekly and annual) don't have
  // to share one bound -- an annual-period seasonal AR(2) is a very
  // different (and very differently costed) thing from a weekly-period
  // one. Empty (the default) means every factor uses the scalar default
  // noted alongside each vector below, exactly like a single shared bound
  // did before; a non-empty vector's length must equal
  // seasonalPeriods.size() (checked in modelTFauto(), which throws
  // std::invalid_argument otherwise) -- there is no partial/recycling
  // rule, to avoid silently applying a bound to the wrong period when a
  // vector's length is subtly wrong for a caller-supplied
  // seasonalPeriods with several entries.
  std::vector<int> minSeasonalP, maxSeasonalP; // default per factor: 0, 2
  std::vector<int> minSeasonalQ, maxSeasonalQ; // default per factor: 0, 2
  int minD = 0, maxD = 2;                                          // non-seasonal differencing (KPSS-driven above minD)
  std::vector<int> minSeasonalD, maxSeasonalD; // default per factor: 0, 1
  // Seasonal differences decided by the caller (one per seasonal factor,
  // clamped to minSeasonalD/maxSeasonalD), replacing seasonalTest below.
  // Empty (the default): seasonalTest decides. Only the initial decision:
  // the unit-root conversion after the search can still add one, within
  // maxSeasonalD. Ignored by DifferencingMethod::GomezMaravall.
  std::vector<int> fixedSeasonalD;
  int maxOrder = 5;                 // cap on p+q+sum(P_i)+sum(Q_i) during the stepwise search

  bool allowMean = true;            // consider an intercept when d+sum(D_i)==0
  // Consider a drift when d+sum(D_i)==1: the constant term of the search
  // (Candidate::mean, toggled like the intercept) is then the time index
  // 1..T, which differences to a constant, and its future values are
  // T+1..T+h. Off by default here so the robust and Gomez-Maravall
  // procedures, which reuse these options and only know an intercept, are
  // unchanged; tf() turns it on (allow_drift).
  bool allowDrift = false;
  double kpssCritical05 = 0.463;    // KPSS level-stationarity 5% critical value (KPSS 1992, Table 1)
  // Seasonal differences on the KPSS path: see SeasonalTest. The robust
  // procedure's rounds use ARCoefficient (robustIdentificationDefaults()).
  SeasonalTest seasonalTest = SeasonalTest::SeasonalStrength;
  double seasonalStrengthThreshold = 0.64; // SeasonalStrength: one difference above this strength
  int seasonalStrengthWindow = 11;         // SeasonalStrength: STL seasonal window
  double seasonalDiffThreshold = 0.8; // ARCoefficient: AR(s)-coefficient threshold of nsdiffs()

  // Which procedure decides d/D_i -- see DifferencingMethod's own doc
  // comment above. The gomez* fields below are passed straight through
  // to gomezDifferencing()'s own same-named arguments and are ignored
  // when differencingMethod == KPSS.
  DifferencingMethod differencingMethod = DifferencingMethod::KPSS;
  double gomezUnitRootThreshold = 0.97;
  double gomezInvertibilityThreshold = 0.88;
  double gomezCancellationThreshold = 0.15;
  double gomezMeanTCritical = 1.96;
  int gomezMaxStep2Iterations = 3;

  BoxCoxMode boxcox = BoxCoxMode::None;
  double boxcoxLambda = 1.0;        // used only when boxcox == Fixed
  double boxcoxSearchLower = -1.0, boxcoxSearchUpper = 2.0; // Guerrero search range, used only when boxcox == Auto

  OptimizerMethod optimizer = OptimizerMethod::TrustRegion;
  InformationCriterion infoCriterion = InformationCriterion::AICc; // which criterion drives model selection

  // See IdentificationMethod's own doc comment above. hrBiasCorrect is
  // passed straight through to hannanRissanen()'s own biasCorrect
  // argument; ignored when identificationMethod == FullML.
  IdentificationMethod identificationMethod = IdentificationMethod::FullML;
  bool hrBiasCorrect = true;

  // Forecast horizon of the final refit (AutoArimaResult::fit's py/stdpy):
  // a plain count of steps, exactly like ModelTFOptions::nofs with
  // isCount=true; 0 means no forecasts. The search itself never forecasts.
  // With fixedInputs the future values of those inputs are handled by
  // modelTF's own count-based convention (same as a plain modelTF() call).
  int h = 12;

  // Estimation method of the final refit (and of the refit after the
  // significance pruning): "EML" or "CML", as ModelTFOptions::method. The
  // search scores by exactSearchMaxN's rule below (or Hannan-Rissanen).
  std::string finalMethod = "EML";

  // The final refit's ModelTFOptions::forecastVarianceDf (the forecast
  // variance with its degrees-of-freedom correction).
  bool forecastVarianceDf = true;

  // Likelihood the ML search (identificationMethod == FullML) compares its
  // candidates by. Exact ML when the series has at most exactSearchMaxN
  // observations and no seasonal period above exactSearchMaxPeriod: every
  // observation enters the likelihood, so every candidate (same d/D) is
  // scored on the same sample, and the criteria count sigma^2 as a
  // parameter (ModelTFOptions::criterionExtraParams). Conditional ML
  // otherwise (cheaper on long series): each candidate loses its own
  // initial observations and the candidates are then re-scored on their
  // common trailing window. On short series (e.g. yearly, 14-40
  // observations) the conditional scores chose larger models than the
  // exact likelihood would (M3 yearly, 2026-11-17). 100 keeps nearly all of
  // 150's gain at less than half its cost (M3: MASE 1.448 vs 1.443, and
  // 1.468 conditional; CPU 162 s vs 368 s, and 72 s). 0: always conditional
  // (the behaviour before 2026-11-17).
  int exactSearchMaxN = 100;
  // Largest seasonal period the exact search above applies to (any number
  // of seasonal factors, each at most this). Longer periods (24, 52, 168)
  // are conditional by default: the exact likelihood costs more there, but
  // the conditional one loses a whole period of observations per seasonal
  // AR order, which on weekly series of a few years is a large part of the
  // sample.
  int exactSearchMaxPeriod = 12;

  // Final significance pruning, after the stepwise search converges: for
  // each of the winning model's noise polynomials (AR, MA, and each
  // seasonal factor's AR/MA) independently, checks only that polynomial's
  // own trailing (highest-lag) coefficient in the initial fit, and drops
  // it -- reducing that one order by exactly 1 -- if its |t| is below
  // this threshold. Every polynomial is evaluated against the same
  // (pre-reduction) fit, all qualifying reductions are applied together,
  // and the model is refit once; no further/cascading reduction is
  // attempted even if the new trailing coefficient would itself also be
  // insignificant, and no polynomial is ever pruned below its own
  // AutoArimaOptions::minP/minQ/minSeasonalP/minSeasonalQ floor. This
  // never produces a "gapped" polynomial (an interior lag can't be
  // dropped while a higher one survives) and never touches the mean (not
  // itself a polynomial coefficient) or a caller-fixed input's own
  // coefficients (AutoArimaOptions::fixedInputs). 0 disables this step.
  double minAbsTStat = 1.5;

  // Near-unit AR roots become differences, after the pruning above: in the
  // final fit, an AR factor (regular, or a seasonal factor's) with a real
  // inverse root above this threshold loses one order and gains one
  // difference of its own lag ((1-B) or (1-B^s)), and the model is refit
  // once (without the mean, which the search only allows undifferenced).
  // Not done when an MA root of the same factor type is within 0.15 of
  // that root (AR/MA cancellation), beyond maxD/maxSeasonalD, or below
  // minP/minSeasonalP; the refit is discarded (the earlier fit kept) if the
  // converted factor type's MA part then has a root above the threshold
  // (over-differencing). The default is checkUnitRoots()'s own threshold:
  // only fits it would flag as non-stationary are converted. The search
  // itself never compares models with different differencing, so this is
  // a rule on the root, not an information-criterion choice. 0 disables it.
  // AutoArimaResult::unitRootsDifferenced says whether it was applied.
  double unitRootDifferencing = 0.997;
};

// One (p,d,q,P,D,Q,mean) point visited during the search, and how it fared.
struct AutoArimaCandidate {
  std::vector<int> noiseOrders; // [p d q P1 D1 Q1 ... s1 ...]
  bool includeMean = false;
  double aicc = arma::datum::inf;  // always the AICc value, for reference/diagnostics, regardless of infoCriterion
  double score = arma::datum::inf; // the value of AutoArimaOptions::infoCriterion -- what the search actually compares
  double infoN = 0; // sample size score/aicc were computed over -- constant across every ok candidate here
  bool ok = false;  // fit converged and passed the stationarity/invertibility check
  vec par;          // the fitted parameter vector (only meaningful when ok) -- kept so the
                     // common-sample-size pass can cheaply recompute score/infoN without refitting
};

struct AutoArimaResult {
  std::vector<int> noiseOrders; // the winning [p d q ...] vector, AFTER significance pruning --
                                 // always the exact orders `fit` was estimated at (pruning never
                                 // leaves a gap, so this dense vector is always the full story).
  bool includeMean = false;
  TFResult fit;                       // final exact-ML refit of the winning model, ON THE BOX-COX SCALE
                                       // when boxcoxApplied (outlier detection off -- see file comment)
  std::vector<AutoArimaCandidate> tried; // every candidate the search visited, for inspection
  bool boxcoxApplied = false;
  double boxcoxLambda = 1.0; // meaningful only when boxcoxApplied; see boxcox()/boxcoxInv() to convert `fit` back
  // True when near-unit AR roots of the searched model were turned into
  // differences (AutoArimaOptions::unitRootDifferencing): noiseOrders/fit
  // are then the converted model, which is not among `tried`.
  bool unitRootsDifferenced = false;
};

AutoArimaResult modelTFauto(const vec &y, const AutoArimaOptions &opts);

// Options for modelTFautoGM() below: the genuine Gómez (1998) / Gómez &
// Maravall (2001) automatic identification procedure (gomez-maravall.pdf,
// sec. 7.3), run end to end -- unlike AutoArimaOptions::identificationMethod
// == HannanRissanen (which only swaps the *scoring* function inside
// modelTFauto()'s own Hyndman & Khandakar stepwise search), this function
// never runs that stepwise search at all. Its own search strategy is the
// book's own sequential 3-step BIC_{p,q} procedure (sec 7.3.3, "Optimization
// of BIC_{p,q}", p.184), not a stepwise greedy walk from seed models.
// d/D_i/mean always come from gomezDifferencing() (sec 7.3.2); Box-Cox
// defaults to logLevelTest() (sec 7.3.1) rather than None, matching the
// book's own default pipeline (modelTFauto()'s own default stays None/KPSS/
// FullML, unaffected by this).
struct AutoArimaGMOptions {
  std::vector<int> seasonalPeriods; // fixed, never searched -- same convention as AutoArimaOptions
  std::vector<FixedInput> fixedInputs; // same restrictions as AutoArimaOptions::identificationMethod==HannanRissanen:
                                        // no FixedInput::model, no denOrder>0 (modelTFautoGM() throws otherwise)

  // Sequential search bounds (p.184): step 1 always fixes the regular part
  // at the literal ARMA(3,0) the book specifies (not `mr`) and searches
  // every seasonal factor's own (P_i,Q_i) jointly in [0,ms]; step 2 fixes
  // the seasonal part at step 1's result and searches the regular part
  // (p_r,q_r) in [0,mr]; step 3 fixes the regular part at step 2's result
  // and repeats step 1's seasonal search. mr=3/ms=1 are the book's own
  // stated defaults ("The number m_r is selected by the user; the default
  // value is 3" / "...m_s...default value is 1"); the book also states an
  // overall assumed universe of 0<=p_r,q_r<=3 and 0<=p_s,q_s<=2, so values
  // of `ms` above 2 are outside what the book itself describes exploring
  // (not blocked here, just outside its own stated scope). The book
  // describes one seasonal factor only; searching every factor's (P_i,Q_i)
  // jointly in steps 1/3 (a (ms+1)^(2*seasonalPeriods.size()) grid) is a
  // documented generalization to several seasonal periods, same spirit as
  // the rest of this file's own generalizations of single-seasonality
  // algorithms -- note this one grows *exponentially* in the number of
  // seasonal periods (unlike modelTFauto()'s own stepwise neighbor search,
  // whose neighbor set grows only linearly), so it is best suited to a
  // handful of seasonal factors.
  // Note on interaction with the parsimony postprocessing below: step 1's
  // own fixed ARMA(3,0) candidate is evaluated regardless of `mr`, and stays
  // in the pool the parsimony step draws from -- so the *final* noiseOrders
  // can still come out p=3 (or q from whatever step1's own -- fixed --
  // (3,0) search found) even with a small `mr`, if that candidate ties or
  // wins on seasonal parsimony and has the better BIC; mr/ms only bound
  // what steps 2/3 themselves explore, not every candidate the parsimony
  // step is allowed to choose from. Verified concretely: mr=ms=0 on
  // log(airpas) leaves exactly two candidates tried ((3,0) from step 1,
  // (0,0) from steps 2/3, both with no seasonal part), and the parsimony
  // step picks the (3,0) one (better BIC, identical -- zero -- seasonal
  // total, so there's nothing to prefer the more seasonally parsimonious
  // one over).
  int mr = 3;
  int ms = 1;

  // Differencing (gomezDifferencing(), sec 7.3.2) -- same parameters/
  // defaults as AutoArimaOptions' own gomez* fields, passed straight
  // through to gomezDifferencing()'s own same-named arguments. Unlike
  // modelTFauto(), there is no KPSS alternative to pick between here --
  // gomezDifferencing() is the only differencing procedure this function
  // uses, by definition (this is the "GM" identification path).
  double gomezUnitRootThreshold = 0.97;
  double gomezInvertibilityThreshold = 0.88;
  double gomezCancellationThreshold = 0.15;
  double gomezMeanTCritical = 1.96;
  int gomezMaxStep2Iterations = 3;

  // Box-Cox (sec 7.3.1) -- LogLevelTest (the book's own test) is the
  // default here, unlike AutoArimaOptions::boxcox's own default of None.
  BoxCoxMode boxcox = BoxCoxMode::LogLevelTest;
  double boxcoxLambda = 1.0;        // used only when boxcox == Fixed
  double boxcoxSearchLower = -1.0, boxcoxSearchUpper = 2.0; // Guerrero search range, used only when boxcox == Auto

  bool allowMean = true;  // gomezDifferencing()'s own mean decision (sec 7.3.2 step 3) is still subject to this flag
  bool hrBiasCorrect = true; // passed straight through to hannanRissanen()'s own biasCorrect argument

  OptimizerMethod optimizer = OptimizerMethod::TrustRegion;

  // Parsimony/balance postprocessing (p.184-185): once the 3-step search
  // converges, the 5 smallest BIC_{p,q} values actually visited (across
  // all 3 steps) are compared to the best one; a less seasonally-
  // parameterized candidate within `parsimonyThreshold` of the best BIC is
  // preferred over it (provided it still has some seasonal structure of
  // its own), and among several such candidates the most parsimonious one
  // is chosen, with a remaining tie broken in favor of a balanced model
  // (regular AR degree including d equals the regular MA degree). The book
  // explicitly leaves this threshold a free choice ("a certain number"),
  // so this default is this implementation's own, not the book's --
  // caller-adjustable like modelTFautoRobust()'s own criticalValues.
  double parsimonyThreshold = 0.02;

  // Forecast horizon of the final refit (AutoArimaResult::fit's py/stdpy),
  // same convention as AutoArimaOptions::h. 0 = no forecasts.
  int h = 12;

  // Estimation method of the final refit, as AutoArimaOptions::finalMethod.
  // (The differencing step's own fits, sec 7.3.2, stay exact ML.)
  std::string finalMethod = "EML";

  // As AutoArimaOptions::forecastVarianceDf.
  bool forecastVarianceDf = true;

  // Near-unit AR roots of the final fit become differences, as
  // AutoArimaOptions::unitRootDifferencing; without order bounds here, d
  // stays <= 2 and each D_i <= 1 (the book's universe). 0 disables it.
  double unitRootDifferencing = 0.997;
};

// The genuine Gómez / Gómez-Maravall automatic ARIMA identification
// procedure (gomez-maravall.pdf, sec. 7.3), independent of
// modelTFauto()'s own Hyndman & Khandakar stepwise search -- see
// AutoArimaGMOptions' own doc comment above for exactly how it differs.
// Reuses AutoArimaResult as its return type (same fields apply:
// noiseOrders/includeMean/fit/tried/boxcoxApplied/boxcoxLambda), though
// AutoArimaCandidate::score/aicc here both hold the candidate's own
// BIC_{p,q} (HRResult::bic) -- GM's own selection criterion -- rather
// than an AIC-family value. Outlier detection is intentionally off
// throughout (this function only ever identifies noise orders), exactly
// like modelTFauto() -- modelTFautoRobust() is the place that layers
// outlier-robust rounds on top of an order-identification pass; it
// currently always calls modelTFauto() for that pass, not this function
// (a caller wanting the two combined runs this function once to get
// noiseOrders/includeMean, then drives modelTF()'s own outlier detection
// directly on that model).
AutoArimaResult modelTFautoGM(const vec &y, const AutoArimaGMOptions &opts);

// Box-Cox transform/inverse for a single value: (y^lambda - 1)/lambda
// for lambda != 0, log(y) for lambda == 0 (the usual continuity-at-0
// convention). Requires y > 0. Exposed so a caller can transform new
// data consistently with a fitted AutoArimaResult, or back-transform its
// `fit`'s residuals/forecasts (no bias-adjustment is applied here --
// boxcoxInv() is the plain algebraic inverse; back-transforming a
// *forecast mean* through a nonlinear function is itself biased, and
// that correction, if wanted, is the caller's responsibility).
double boxcox(double y, double lambda);
double boxcoxInv(double w, double lambda);
vec boxcoxTransform(const vec &y, double lambda); // element-wise, NaN-preserving

// Guerrero (1993) automatic Box-Cox lambda selection: splits the last
// floor(n/len)*len observations of `y` into non-overlapping blocks of
// length len = max(2, period) (missing values skipped within a block) and
// picks the lambda in [lower, upper] minimizing the coefficient of
// variation, across blocks, of (block std dev / block mean^(1-lambda)) --
// i.e. the lambda that most stabilizes variance across the mean level.
// Returns 1 with fewer than two blocks, or n <= 2*period for a seasonal
// period; lower is raised to 0 when y has values <= 0. `period` is
// normally the series' seasonal period (or 2 for non-seasonal data: 50
// blocks of 2 for 100 annual values); modelTFauto passes the largest of
// AutoArimaOptions::seasonalPeriods when there's more than one (a
// documented extension -- Guerrero's method is defined for one period).
// (Before 2026-10-26 `period` was taken as the number of blocks: Nile
// was split into 2 blocks of 50.)
double guerreroLambda(const vec &y, int period, double lower = -1.0, double upper = 2.0);

// KPSS (Kwiatkowski, Phillips, Schmidt & Shin 1992) level-stationarity
// test statistic. Exposed for testing/reuse.
double kpssStatistic(const vec &x);

// Repeated KPSS testing, differencing while the null of stationarity is
// rejected at the 5% level (or unconditionally while d < minD), up to
// maxD times total.
int ndiffs(const vec &y, int minD, int maxD, double criticalValue05 = 0.463);

// Seasonal-differencing heuristic at period `s` (see file comment):
// regresses y_t on y_{t-s} and differences while the fitted coefficient's
// magnitude stays at or above `threshold` (or unconditionally while
// D < minD), up to maxD times total.
int nsdiffs(const vec &y, int s, int minD, int maxD, double threshold = 0.8);

// Result of logLevelTest() below.
struct LogLevelTestResult {
  bool preferLogs = false;
  double scoreLevels = 0.0; // residual sum of squares, levels fit
  double scoreLog = 0.0;    // residual sum of squares, log fit, already Jacobian-penalized (x geometricMean^2)
  double geometricMean = 0.0;
};

// Gómez & Maravall (2001), "Automatic Modeling Methods for Univariate
// Series" sec. 7.3.1 (gomez-maravall.pdf): decides between no
// transformation (lambda=1) and logs (lambda=0) by fitting an airline
// model (0,1,1)(0,1,1)_{s_i} with mean -- one seasonal MA factor per
// entry of seasonalPeriods, a documented generalization of the paper's
// single-seasonality version, same spirit as this file's own
// generalization of Hyndman & Khandakar's algorithm elsewhere -- to the
// series in both levels and logs via exact ML, and comparing each fit's
// residual sum of squares, the log fit's penalized by the squared
// geometric mean of y (the Jacobian correction of the log transform) so
// the two are comparable on the same likelihood scale. Prefers logs when
// that penalized sum of squares is smaller. Requires strictly positive y
// (throws std::invalid_argument otherwise, same convention as ndiffs()/
// nsdiffs()/kpssStatistic()).
//
// Implementation note: the paper's own comparison quantity, S(w,T), is a
// GLS-type quadratic form through the fitted model's implied covariance
// (not a plain residual sum of squares in general); this uses this
// codebase's own already-computed, already-verified residual sum of
// squares (via modelTF()) as a practical stand-in instead of re-deriving
// that Cholesky-based quantity from scratch -- a documented
// simplification, not a hidden one.
LogLevelTestResult logLevelTest(const vec &y, const std::vector<int> &seasonalPeriods = {},
                                OptimizerMethod optimizer = OptimizerMethod::TrustRegion);

// Result of gomezDifferencing() below.
struct GomezDifferencingResult {
  int d = 0;
  std::vector<int> D;      // one per seasonalPeriods entry
  bool includeMean = false;
  int step2Iterations = 0; // how many times step 2 below actually ran
};

// Gómez (1998) / Gómez & Maravall (2001) sec. 7.3.2's two-stage unit-root
// procedure (gomez-maravall.pdf), as an alternative to this file's own
// KPSS-based ndiffs()/nsdiffs() (AutoArimaOptions::differencingMethod).
// Generalized here to any number of seasonal periods, same spirit as
// elsewhere in this file.
//   Step 1: fit AR(2) x AR(1)_{s_i} (one seasonal AR(1) factor per
//     period) with mean. Each factor's roots are checked independently;
//     a root with modulus > unitRootThreshold (default .97) counts as a
//     unit root -- the regular factor can therefore imply d up to 2, each
//     seasonal factor up to D_i=1 (an AR(1) has only one root).
//   Step 2: on the series differenced by step 1's (d, D), fit
//     ARMA(1,1) x ARMA(1,1)_{s_i} with mean. If a factor's own AR
//     coefficient has modulus > invertibilityThreshold (default .88) and
//     differs from its own MA coefficient by more than
//     cancellationThreshold (default .15, guarding against a near-
//     cancelling AR~MA pair being mistaken for a unit root), that
//     factor's differencing order is increased by 1 and step 2 repeats
//     (up to maxStep2Iterations times, default 3) on the newly
//     differenced series.
//   Step 3: the final step-2 fit's own mean coefficient is tested for
//     significance (|t| = |par/se| > meanTCritical, default 1.96) to
//     decide GomezDifferencingResult::includeMean.
// Estimation throughout uses this codebase's existing exact-ML machinery
// (modelTF(), method="EML") directly, not the fast Hannan-Rissanen path
// of AutoArimaOptions::identificationMethod -- unlike the many-candidate
// stepwise order search HR speeds up, this only ever estimates one or
// two small, fixed-order models, so HR's speed advantage doesn't apply
// here and there's no need to also resolve the paper's own HR-vs-
// unconditional-least-squares fallback nuance for this step (a
// deliberate scope reduction, documented here rather than silently
// assumed).
GomezDifferencingResult gomezDifferencing(const vec &y, const std::vector<int> &seasonalPeriods,
                                          double unitRootThreshold = 0.97, double invertibilityThreshold = 0.88,
                                          double cancellationThreshold = 0.15, double meanTCritical = 1.96,
                                          int maxStep2Iterations = 3,
                                          OptimizerMethod optimizer = OptimizerMethod::TrustRegion);

// Which identification function modelTFautoRobust() calls each round --
// see RobustAutoArimaOptions::engine's own doc comment below.
enum class RobustIdentificationEngine { HK, GM };

// AutoArimaOptions for the robust procedure's identification rounds: the
// defaults except the conditional-ML search (exactSearchMaxN = 0) and the
// AR(s)-coefficient seasonal heuristic (SeasonalTest::ARCoefficient), as
// before those options existed (2026-11-17), whatever the interface.
inline AutoArimaOptions robustIdentificationDefaults() {
  AutoArimaOptions o;
  o.exactSearchMaxN = 0;
  o.seasonalTest = SeasonalTest::ARCoefficient;
  return o;
}

// Options for modelTFautoRobust() below.
struct RobustAutoArimaOptions {
  // Used for every modelTFauto() identification round (bounds,
  // infoCriterion, boxcox, identificationMethod, differencingMethod,
  // optimizer, ...) -- its own seasonalPeriods also drives the robust
  // round's airline model, so there's a single source of truth for it,
  // regardless of `engine` below. Its own h/fixedInputs are unused here
  // (modelTFautoRobust has its own h below, and this function doesn't
  // support fixed TF inputs -- see file comment). Starts from
  // robustIdentificationDefaults().
  AutoArimaOptions identificationOptions = robustIdentificationDefaults();

  // Which identification function runs each round -- HK (default,
  // unchanged behavior): modelTFauto()'s own Hyndman & Khandakar stepwise
  // search, via identificationOptions above. GM: the genuine Gómez /
  // Gómez-Maravall procedure, modelTFautoGM() (see its own doc comment),
  // via gmOptions below -- this is what makes modelTFautoRobust() the
  // "robust GM" combination (sec 7.4.3-7.4.4's own algorithm run with its
  // own sec 7.3 identification engine throughout, not HK's). Picking GM
  // changes nothing about how modelTFautoGM() itself behaves when called
  // directly (on its own, outside this function) -- this struct's own
  // `engine` field doesn't exist inside AutoArimaGMOptions, and
  // modelTFautoGM() has no knowledge of modelTFautoRobust() at all, so
  // the standalone (non-robust) GM path has zero added cost or changed
  // behavior from this option existing.
  RobustIdentificationEngine engine = RobustIdentificationEngine::HK;

  // Used for every modelTFautoGM() identification round when engine == GM
  // (ignored otherwise). Its own seasonalPeriods/optimizer are overridden
  // from identificationOptions right before each call (same "single
  // source of truth" reasoning as identificationOptions' own
  // seasonalPeriods doc comment above) -- set here, they would be
  // silently ignored, so modelTFautoRobust() doesn't even read them from
  // this field. fixedInputs is not supported by modelTFautoRobust() at
  // all (see the file comment on scope) and is likewise ignored here
  // even if set.
  AutoArimaGMOptions gmOptions;

  // One AO/IO/LS/TC critical value per round, in round order -- sec 7.4.3
  // describes starting high and lowering it once a real model is known,
  // but a single flat 4.0 (the default) is the safer out-of-the-box
  // choice: a lower value in the final round (e.g. the paper-inspired
  // {4.0, 3.0}) was tried and over-detected on a 144-observation test
  // series (several AO/IO beyond the one genuine injected outlier), so
  // this stays flat unless the caller explicitly asks for a decreasing
  // schedule by passing more than one entry. A round beyond
  // criticalValues.size() reuses its last entry; the paper itself gives
  // no general formula for the sequence, so this is deliberately an
  // explicit, caller-adjustable list rather than an invented decay
  // formula either way.
  std::vector<double> criticalValues = {4.0};
  int maxRounds = 2; // round 0 is always the airline-model robustify step (sec 7.4.3); 1 => that step only

  double tcCoef = 0.7;          // TC AR(1) decay coefficient, same convention as TFCallArgs::outlier(6)
  int outlierMaxIterations = 3; // per-round outlier-loop iteration budget, same convention as outlier(7)

  // Forecast horizon of the final returned fit only (same convention as
  // AutoArimaOptions::h); intermediate rounds never forecast. 0 = none.
  int h = 12;

  // Estimation method ("EML"/"CML") of the returned fit. The rounds (the
  // robustify step, each identification and re-detection) only produce the
  // robustified series and the orders, and run on CML; the kept round's fit
  // is then redone once by this method (and forecasting) unless it is CML
  // with h = 0. The HK identification's finalMethod is CML in the rounds;
  // GM's is overridden with this method.
  std::string method = "EML";

  // The returned fit's ModelTFOptions::forecastVarianceDf, as
  // AutoArimaOptions::forecastVarianceDf.
  bool forecastVarianceDf = true;
};

struct RobustAutoArimaResult {
  TFResult fit;                      // final round's modelTF() fit, WITH its own detected outliers
  AutoArimaResult identification;    // final round's identification (modelTFauto() or modelTFautoGM(), per
                                      // RobustAutoArimaOptions::engine; empty/default if maxRounds==1)
  int roundsRun = 0;
  std::vector<double> criticalValuesUsed; // one per round actually run, in order
  bool converged = false; // true if a round's identified (noiseOrders, includeMean) matched the previous
                           // round's exactly, stopping before maxRounds
};

// Gómez & Maravall (2001) sec. 7.4.3-7.4.4's combined algorithm
// (gomez-maravall.pdf): robustify the series with a default (airline)
// model and a high outlier-detection critical value, identify a real
// ARIMA model from the robustified series (modelTFauto() or
// modelTFautoGM(), per RobustAutoArimaOptions::engine -- with
// engine==HK, the default, this inherits every search option
// modelTFauto() already offers -- HR vs. full ML, KPSS vs.
// Gómez-Maravall differencing, Box-Cox, ...; with engine==GM, every
// round's identification is the genuine sec 7.3 procedure, making this
// the "robust GM" combination -- sec 7.4's own algorithm run with sec
// 7.3's own identification engine throughout, not a mix), then
// re-detect outliers for that identified model on the *original* series
// at a lower critical value, repeating the identify/re-detect cycle
// (each time against the newest round's own outlier-corrected series)
// up to maxRounds times or until the identified model stops changing
// between rounds.
//
// Scope, by explicit request matching this file's own
// AutoArimaOptions::fixedInputs precedent: no trading-day/Easter/
// intervention regression effects (sec 7.5.2-7.5.3) and no caller-fixed
// transfer-function inputs here -- this function only ever identifies
// the noise ARIMA/SARIMA orders and detects/corrects AO/IO/LS/TC
// outliers, exactly like modelTFauto() itself only ever identifies noise
// orders. A caller wanting both fixed inputs and this outlier-robust
// identification can run modelTFautoRobust() on `y` alone to get a
// robust noise-order/outlier picture, then feed those orders into a
// direct modelTF() call with fixedInputs added by hand.
RobustAutoArimaResult modelTFautoRobust(const vec &y, const RobustAutoArimaOptions &opts);

} // namespace tf
