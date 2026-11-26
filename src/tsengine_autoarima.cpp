// tsengine_autoarima.cpp -- Rcpp glue between R and the C++
// tf::modelTFauto engine (autoarima.h). Conversion only, same rule as
// tsengine_modelTF.cpp: no search/identification logic is reimplemented
// here.
#include <RcppArmadillo.h>

#include "autoarima.h"
#include "tsengine_convert.h"

// [[Rcpp::depends(RcppArmadillo)]]

namespace {

Rcpp::List candidateToList(const tf::AutoArimaCandidate &c) {
  return Rcpp::List::create(
      Rcpp::Named("noiseOrders") = c.noiseOrders,
      Rcpp::Named("includeMean") = c.includeMean,
      Rcpp::Named("aicc") = c.aicc,
      Rcpp::Named("score") = c.score,
      Rcpp::Named("infoN") = c.infoN,
      Rcpp::Named("ok") = c.ok,
      Rcpp::Named("par") = c.par);
}

}  // namespace

// [[Rcpp::export]]
Rcpp::List tsengine_modelTFauto_cpp(Rcpp::NumericVector y,
                                    std::vector<int> seasonalPeriods,
                                    Rcpp::Nullable<Rcpp::NumericMatrix> fixedU,
                                    std::vector<int> fixedNumOrders,
                                    std::vector<int> fixedDenOrders,
                                    std::vector<std::string> fixedModels,
                                    int minP, int maxP, int minQ, int maxQ,
                                    std::vector<int> minSeasonalP, std::vector<int> maxSeasonalP,
                                    std::vector<int> minSeasonalQ, std::vector<int> maxSeasonalQ,
                                    int minD, int maxD,
                                    std::vector<int> minSeasonalD, std::vector<int> maxSeasonalD,
                                    std::vector<int> fixedSeasonalD,
                                    int maxOrder,
                                    bool allowMean,
                                    bool allowDrift,
                                    double kpssCritical05,
                                    double seasonalDiffThreshold,
                                    std::string boxcox,
                                    double boxcoxLambda,
                                    double boxcoxSearchLower,
                                    double boxcoxSearchUpper,
                                    std::string optimizer,
                                    std::string infoCriterion,
                                    double minAbsTStat,
                                    int h,
                                    std::string identificationMethod,
                                    std::string method,
                                    int exactSearchMaxN,
                                    int exactSearchMaxPeriod,
                                    std::string seasonalTest,
                                    bool forecastVarianceDf) {
  tf::AutoArimaOptions opts;
  opts.seasonalPeriods = seasonalPeriods;

  if (fixedU.isNotNull()) {
    arma::mat fu = Rcpp::as<arma::mat>(fixedU);
    if (fu.n_cols != fixedNumOrders.size() || fu.n_cols != fixedDenOrders.size() ||
        fu.n_cols != fixedModels.size()) {
      Rcpp::stop("fixedU's number of columns must match length(fixedNumOrders), length(fixedDenOrders) and length(fixedModels)");
    }
    opts.fixedInputs.reserve(fu.n_cols);
    for (arma::uword j = 0; j < fu.n_cols; ++j) {
      tf::FixedInput fi;
      fi.u = fu.col(j);
      fi.numOrder = fixedNumOrders[j];
      fi.denOrder = fixedDenOrders[j];
      fi.model = fixedModels[j];
      opts.fixedInputs.push_back(fi);
    }
  }

  opts.minP = minP;
  opts.maxP = maxP;
  opts.minQ = minQ;
  opts.maxQ = maxQ;
  opts.minSeasonalP = minSeasonalP;
  opts.maxSeasonalP = maxSeasonalP;
  opts.minSeasonalQ = minSeasonalQ;
  opts.maxSeasonalQ = maxSeasonalQ;
  opts.minD = minD;
  opts.maxD = maxD;
  opts.minSeasonalD = minSeasonalD;
  opts.maxSeasonalD = maxSeasonalD;
  opts.fixedSeasonalD = fixedSeasonalD;
  opts.maxOrder = maxOrder;
  opts.allowMean = allowMean;
  opts.allowDrift = allowDrift;
  opts.kpssCritical05 = kpssCritical05;
  opts.seasonalDiffThreshold = seasonalDiffThreshold;
  opts.boxcox = tsengine::parseBoxCoxMode(boxcox);
  opts.boxcoxLambda = boxcoxLambda;
  opts.boxcoxSearchLower = boxcoxSearchLower;
  opts.boxcoxSearchUpper = boxcoxSearchUpper;
  opts.optimizer = tsengine::parseOptimizer(optimizer);
  opts.infoCriterion = tsengine::parseInfoCriterion(infoCriterion);
  opts.minAbsTStat = minAbsTStat;
  opts.h = h;
  opts.identificationMethod = tsengine::parseIdentificationMethod(identificationMethod);
  opts.finalMethod = method;
  opts.forecastVarianceDf = forecastVarianceDf;
  opts.exactSearchMaxN = exactSearchMaxN;
  opts.exactSearchMaxPeriod = exactSearchMaxPeriod;
  if (seasonalTest == "seas") opts.seasonalTest = tf::SeasonalTest::SeasonalStrength;
  else if (seasonalTest == "ar") opts.seasonalTest = tf::SeasonalTest::ARCoefficient;
  else Rcpp::stop("seasonalTest must be \"seas\" or \"ar\"");

  arma::vec yv = Rcpp::as<arma::vec>(y);

  tf::AutoArimaResult res = tf::modelTFauto(yv, opts);

  Rcpp::List tried(res.tried.size());
  for (size_t i = 0; i < res.tried.size(); ++i) tried[i] = candidateToList(res.tried[i]);

  return Rcpp::List::create(
      Rcpp::Named("noiseOrders") = res.noiseOrders,
      Rcpp::Named("includeMean") = res.includeMean,
      Rcpp::Named("fit") = tsengine::tfResultToList(res.fit),
      Rcpp::Named("tried") = tried,
      Rcpp::Named("boxcoxApplied") = res.boxcoxApplied,
      Rcpp::Named("boxcoxLambda") = res.boxcoxLambda,
      Rcpp::Named("unitRootsDifferenced") = res.unitRootsDifferenced);
}

// [[Rcpp::export]]
Rcpp::List tsengine_modelTFautoGM_cpp(Rcpp::NumericVector y,
                                      std::vector<int> seasonalPeriods,
                                      Rcpp::Nullable<Rcpp::NumericMatrix> fixedU,
                                      std::vector<int> fixedNumOrders,
                                      std::vector<int> fixedDenOrders,
                                      std::vector<std::string> fixedModels,
                                      int mr, int ms,
                                      double gomezUnitRootThreshold,
                                      double gomezInvertibilityThreshold,
                                      double gomezCancellationThreshold,
                                      double gomezMeanTCritical,
                                      int gomezMaxStep2Iterations,
                                      std::string boxcox,
                                      double boxcoxLambda,
                                      double boxcoxSearchLower,
                                      double boxcoxSearchUpper,
                                      bool allowMean,
                                      bool hrBiasCorrect,
                                      std::string optimizer,
                                      double parsimonyThreshold,
                                      int h,
                                      std::string method,
                                    bool forecastVarianceDf) {
  tf::AutoArimaGMOptions opts;
  opts.seasonalPeriods = seasonalPeriods;

  if (fixedU.isNotNull()) {
    arma::mat fu = Rcpp::as<arma::mat>(fixedU);
    if (fu.n_cols != fixedNumOrders.size() || fu.n_cols != fixedDenOrders.size() ||
        fu.n_cols != fixedModels.size()) {
      Rcpp::stop("fixedU's number of columns must match length(fixedNumOrders), length(fixedDenOrders) and length(fixedModels)");
    }
    opts.fixedInputs.reserve(fu.n_cols);
    for (arma::uword j = 0; j < fu.n_cols; ++j) {
      tf::FixedInput fi;
      fi.u = fu.col(j);
      fi.numOrder = fixedNumOrders[j];
      fi.denOrder = fixedDenOrders[j];
      fi.model = fixedModels[j];
      opts.fixedInputs.push_back(fi);
    }
  }

  opts.mr = mr;
  opts.ms = ms;
  opts.gomezUnitRootThreshold = gomezUnitRootThreshold;
  opts.gomezInvertibilityThreshold = gomezInvertibilityThreshold;
  opts.gomezCancellationThreshold = gomezCancellationThreshold;
  opts.gomezMeanTCritical = gomezMeanTCritical;
  opts.gomezMaxStep2Iterations = gomezMaxStep2Iterations;
  opts.boxcox = tsengine::parseBoxCoxMode(boxcox);
  opts.boxcoxLambda = boxcoxLambda;
  opts.boxcoxSearchLower = boxcoxSearchLower;
  opts.boxcoxSearchUpper = boxcoxSearchUpper;
  opts.allowMean = allowMean;
  opts.hrBiasCorrect = hrBiasCorrect;
  opts.optimizer = tsengine::parseOptimizer(optimizer);
  opts.parsimonyThreshold = parsimonyThreshold;
  opts.h = h;
  opts.finalMethod = method;
  opts.forecastVarianceDf = forecastVarianceDf;

  arma::vec yv = Rcpp::as<arma::vec>(y);

  tf::AutoArimaResult res = tf::modelTFautoGM(yv, opts);

  Rcpp::List tried(res.tried.size());
  for (size_t i = 0; i < res.tried.size(); ++i) tried[i] = candidateToList(res.tried[i]);

  return Rcpp::List::create(
      Rcpp::Named("noiseOrders") = res.noiseOrders,
      Rcpp::Named("includeMean") = res.includeMean,
      Rcpp::Named("fit") = tsengine::tfResultToList(res.fit),
      Rcpp::Named("tried") = tried,
      Rcpp::Named("boxcoxApplied") = res.boxcoxApplied,
      Rcpp::Named("boxcoxLambda") = res.boxcoxLambda,
      Rcpp::Named("unitRootsDifferenced") = res.unitRootsDifferenced);
}

// HK parameters (identificationOptions) are the same fields/defaults as
// tsengine_modelTFauto_cpp(), minus fixedInputs (unsupported here, see
// autoarima.h's own file comment on scope) and boxcox (always forced
// None below -- Box-Cox is resolved in R before this call, same as
// model_tf()'s own convention, since it must be applied once up front,
// not per round). GM parameters (gmOptions) are likewise the same as
// tsengine_modelTFautoGM_cpp(), minus fixedInputs/boxcox for the same
// two reasons. The remaining parameters are shared, or
// RobustAutoArimaOptions' own (criticalValue/maxRounds/tcCoef/
// outlierMaxIterations/h).
// [[Rcpp::export]]
Rcpp::List tsengine_modelTFautoRobust_cpp(Rcpp::NumericVector y,
                                          std::vector<int> seasonalPeriods,
                                          std::string engine,
                                          int minP, int maxP, int minQ, int maxQ,
                                          std::vector<int> minSeasonalP, std::vector<int> maxSeasonalP,
                                          std::vector<int> minSeasonalQ, std::vector<int> maxSeasonalQ,
                                          int minD, int maxD,
                                          std::vector<int> minSeasonalD, std::vector<int> maxSeasonalD,
                                          int maxOrder,
                                          double kpssCritical05,
                                          double seasonalDiffThreshold,
                                          std::string infoCriterion,
                                          double minAbsTStat,
                                          int mr, int ms,
                                          double gomezUnitRootThreshold,
                                          double gomezInvertibilityThreshold,
                                          double gomezCancellationThreshold,
                                          double gomezMeanTCritical,
                                          int gomezMaxStep2Iterations,
                                          bool hrBiasCorrect,
                                          double parsimonyThreshold,
                                          bool allowMean,
                                          std::string optimizer,
                                          double criticalValue, int maxRounds, double tcCoef,
                                          int outlierMaxIterations, int h,
                                          std::string identificationMethod,
                                          std::string method,
                                          int exactSearchMaxN,
                                          int exactSearchMaxPeriod,
                                    bool forecastVarianceDf) {
  tf::RobustAutoArimaOptions opts;
  opts.identificationOptions.seasonalPeriods = seasonalPeriods;
  opts.identificationOptions.minP = minP;
  opts.identificationOptions.maxP = maxP;
  opts.identificationOptions.minQ = minQ;
  opts.identificationOptions.maxQ = maxQ;
  opts.identificationOptions.minSeasonalP = minSeasonalP;
  opts.identificationOptions.maxSeasonalP = maxSeasonalP;
  opts.identificationOptions.minSeasonalQ = minSeasonalQ;
  opts.identificationOptions.maxSeasonalQ = maxSeasonalQ;
  opts.identificationOptions.minD = minD;
  opts.identificationOptions.maxD = maxD;
  opts.identificationOptions.minSeasonalD = minSeasonalD;
  opts.identificationOptions.maxSeasonalD = maxSeasonalD;
  opts.identificationOptions.maxOrder = maxOrder;
  opts.identificationOptions.allowMean = allowMean;
  opts.identificationOptions.kpssCritical05 = kpssCritical05;
  opts.identificationOptions.seasonalDiffThreshold = seasonalDiffThreshold;
  opts.identificationOptions.boxcox = tf::BoxCoxMode::None;
  opts.identificationOptions.optimizer = tsengine::parseOptimizer(optimizer);
  opts.identificationOptions.infoCriterion = tsengine::parseInfoCriterion(infoCriterion);
  opts.identificationOptions.minAbsTStat = minAbsTStat;
  opts.identificationOptions.identificationMethod = tsengine::parseIdentificationMethod(identificationMethod);
  // the identification rounds' likelihood (AutoArimaOptions::exactSearchMaxN;
  // 0, conditional, is robustIdentificationDefaults()'s)
  opts.identificationOptions.exactSearchMaxN = exactSearchMaxN;
  opts.identificationOptions.exactSearchMaxPeriod = exactSearchMaxPeriod;
  opts.identificationOptions.h = 0; // intermediate rounds never need a forecast of their own

  opts.engine = (engine == "GM") ? tf::RobustIdentificationEngine::GM : tf::RobustIdentificationEngine::HK;

  opts.gmOptions.mr = mr;
  opts.gmOptions.ms = ms;
  opts.gmOptions.gomezUnitRootThreshold = gomezUnitRootThreshold;
  opts.gmOptions.gomezInvertibilityThreshold = gomezInvertibilityThreshold;
  opts.gmOptions.gomezCancellationThreshold = gomezCancellationThreshold;
  opts.gmOptions.gomezMeanTCritical = gomezMeanTCritical;
  opts.gmOptions.gomezMaxStep2Iterations = gomezMaxStep2Iterations;
  opts.gmOptions.boxcox = tf::BoxCoxMode::None;
  opts.gmOptions.allowMean = allowMean;
  opts.gmOptions.hrBiasCorrect = hrBiasCorrect;
  opts.gmOptions.parsimonyThreshold = parsimonyThreshold;
  opts.gmOptions.h = 0; // same reasoning as identificationOptions.h above
  // gmOptions.seasonalPeriods/optimizer are overridden by modelTFautoRobust() itself from
  // identificationOptions (the single source of truth, see its own doc comment), so left unset here.

  opts.criticalValues = {criticalValue};
  opts.maxRounds = maxRounds;
  opts.tcCoef = tcCoef;
  opts.outlierMaxIterations = outlierMaxIterations;
  opts.h = h;
  opts.method = method;
  opts.forecastVarianceDf = forecastVarianceDf;

  arma::vec yv = Rcpp::as<arma::vec>(y);
  tf::RobustAutoArimaResult res = tf::modelTFautoRobust(yv, opts);

  Rcpp::List tried(res.identification.tried.size());
  for (size_t i = 0; i < res.identification.tried.size(); ++i) tried[i] = candidateToList(res.identification.tried[i]);
  Rcpp::List identification = Rcpp::List::create(
      Rcpp::Named("noiseOrders") = res.identification.noiseOrders,
      Rcpp::Named("includeMean") = res.identification.includeMean,
      Rcpp::Named("unitRootsDifferenced") = res.identification.unitRootsDifferenced,
      Rcpp::Named("tried") = tried);

  return Rcpp::List::create(
      Rcpp::Named("fit") = tsengine::tfResultToList(res.fit),
      Rcpp::Named("identification") = identification,
      Rcpp::Named("roundsRun") = res.roundsRun,
      Rcpp::Named("criticalValuesUsed") = res.criticalValuesUsed,
      Rcpp::Named("converged") = res.converged);
}

// The remaining exports are thin wrappers around autoarima.h's standalone
// helper functions (not modelTFauto() itself) -- exposed directly since
// they're independently useful diagnostics, not just modelTFauto()
// internals.

// [[Rcpp::export]]
Rcpp::NumericVector tsengine_boxcox_cpp(Rcpp::NumericVector y, double lambda) {
  return Rcpp::wrap(tf::boxcoxTransform(Rcpp::as<arma::vec>(y), lambda));
}

// [[Rcpp::export]]
Rcpp::NumericVector tsengine_boxcoxInv_cpp(Rcpp::NumericVector w, double lambda) {
  arma::vec wv = Rcpp::as<arma::vec>(w);
  arma::vec out(wv.n_elem);
  for (arma::uword i = 0; i < wv.n_elem; ++i) out(i) = tf::boxcoxInv(wv(i), lambda);
  return Rcpp::wrap(out);
}

// [[Rcpp::export]]
double tsengine_guerreroLambda_cpp(Rcpp::NumericVector y, int period, double lower, double upper) {
  return tf::guerreroLambda(Rcpp::as<arma::vec>(y), period, lower, upper);
}

// [[Rcpp::export]]
Rcpp::List tsengine_logLevelTest_cpp(Rcpp::NumericVector y, std::vector<int> seasonalPeriods, std::string optimizer) {
  tf::LogLevelTestResult r =
      tf::logLevelTest(Rcpp::as<arma::vec>(y), seasonalPeriods, tsengine::parseOptimizer(optimizer));
  return Rcpp::List::create(Rcpp::Named("preferLogs") = r.preferLogs,
                            Rcpp::Named("scoreLevels") = r.scoreLevels,
                            Rcpp::Named("scoreLog") = r.scoreLog,
                            Rcpp::Named("geometricMean") = r.geometricMean);
}

// [[Rcpp::export]]
double tsengine_kpssStatistic_cpp(Rcpp::NumericVector x) {
  return tf::kpssStatistic(Rcpp::as<arma::vec>(x));
}

// [[Rcpp::export]]
int tsengine_ndiffs_cpp(Rcpp::NumericVector y, int minD, int maxD, double criticalValue05) {
  return tf::ndiffs(Rcpp::as<arma::vec>(y), minD, maxD, criticalValue05);
}

// [[Rcpp::export]]
int tsengine_nsdiffs_cpp(Rcpp::NumericVector y, int s, int minD, int maxD, double threshold) {
  return tf::nsdiffs(Rcpp::as<arma::vec>(y), s, minD, maxD, threshold);
}
