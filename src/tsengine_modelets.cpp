// tsengine_modelets.cpp -- Rcpp glue between R and the C++ tf::modelETS /
// tf::modelETSauto (modelets.h). Conversion only, same rule as
// tsengine_modelTF.cpp/tsengine_autoarima.cpp: no ES/type-selection logic is
// reimplemented here.
#include <RcppArmadillo.h>

#include "modelets.h"
#include "tsengine_convert.h"

// [[Rcpp::depends(RcppArmadillo)]]

namespace {

Rcpp::List cycleSelectionToList(const tf::CycleSelection &s) {
  return Rcpp::List::create(
      Rcpp::Named("fundamentals") = s.fundamentals,
      Rcpp::Named("candidates") = s.candidates,
      Rcpp::Named("pValues") = s.pValues,
      Rcpp::Named("tried") = s.tried,
      Rcpp::Named("triedPValues") = s.triedPValues,
      Rcpp::Named("accepted") = s.accepted,
      Rcpp::Named("scores") = s.scores,
      Rcpp::Named("selected") = s.selected);
}

Rcpp::List etsResultToList(const tf::ETSResult &r) {
  Rcpp::NumericMatrix comp = Rcpp::wrap(r.comp);
  if (r.comp.n_cols > 0 && r.compNames.size() == r.comp.n_cols) Rcpp::colnames(comp) = Rcpp::wrap(r.compNames);
  Rcpp::List out = Rcpp::List::create(
      Rcpp::Named("residuals") = r.innovations,
      Rcpp::Named("py") = r.py,
      Rcpp::Named("stdpy") = r.stdpy,
      Rcpp::Named("comp") = comp,
      Rcpp::Named("tfout") = r.tfout,
      Rcpp::Named("par") = r.par,
      Rcpp::Named("covpar") = r.covpar,
      Rcpp::Named("y0") = r.y0,
      Rcpp::Named("AIC") = r.AIC,
      Rcpp::Named("AICc") = r.AICc,
      Rcpp::Named("SBC") = r.SBC,
      Rcpp::Named("HQC") = r.HQC,
      Rcpp::Named("obj") = r.obj,
      Rcpp::Named("infoN") = r.infoN,
      Rcpp::Named("convergenceFlag") = r.convergenceFlag,
      Rcpp::Named("convergence") = r.convergence,
      Rcpp::Named("atBound") = r.atBound,
      Rcpp::Named("table") = r.table);
  out.push_back(Rcpp::IntegerVector::create(Rcpp::Named("p") = r.armaP, Rcpp::Named("q") = r.armaQ), "arma");
  if (r.armaIdentified) {
    out.push_back(Rcpp::List::create(
                      Rcpp::Named("maxOrder") = r.armaMaxOrder,
                      Rcpp::Named("hrOrders") = Rcpp::IntegerVector::create(Rcpp::Named("p") = r.armaHrP,
                                                                           Rcpp::Named("q") = r.armaHrQ),
                      Rcpp::Named("scoreWhiteNoise") = r.armaScoreWhite,
                      Rcpp::Named("scoreArma") = r.armaScoreArma,
                      Rcpp::Named("kept") = r.armaP + r.armaQ > 0,
                      Rcpp::Named("pruned") = r.armaPruned,
                      Rcpp::Named("prunedFrom") = Rcpp::IntegerVector::create(Rcpp::Named("p") = r.armaPrunedFromP,
                                                                             Rcpp::Named("q") = r.armaPrunedFromQ)),
                  "armaIdentification");
  }
  out.push_back(r.cycles, "cycles");
  if (r.cycleSelection.done) out.push_back(cycleSelectionToList(r.cycleSelection), "cycleSelection");
  return out;
}

tf::ETSBounds parseETSBounds(const std::string &b) {
  if (b == "none") return tf::ETSBounds::None;
  if (b == "usual") return tf::ETSBounds::Usual;
  Rcpp::stop("bounds must be \"none\" or \"usual\"");
}

}  // namespace

// [[Rcpp::export]]
Rcpp::List tsengine_modelETS_cpp(Rcpp::NumericVector y,
                                 Rcpp::Nullable<Rcpp::NumericMatrix> u,
                                 std::vector<std::string> model,
                                 bool nofs_empty,
                                 bool nofs_is_count,
                                 double nofs_count,
                                 Rcpp::Nullable<Rcpp::NumericMatrix> nofs_future,
                                 std::string method,
                                 Rcpp::NumericVector outlier,
                                 Rcpp::Nullable<Rcpp::NumericVector> par0,
                                 std::string optimizer,
                                 int infoCriterionRefN,
                                 std::string bounds,
                                 std::vector<int> seasonalPeriods,
                                 bool components,
                                 int armaP,
                                 int armaQ,
                                 bool armaAuto,
                                 int armaMaxOrder,
                                 std::string armaCriterion,
                                 std::vector<double> cycles,
                                 std::vector<double> harmonicsOf,
                                 bool exactCriteria,
                                 double minAbsTStat,
                                 std::string identMethod,
                                 bool estimateInitial,
                                 bool forecastVarianceDf) {
  tf::ModelETSOptions opts;
  opts.estimateInitial = estimateInitial;
  opts.forecastVarianceDf = forecastVarianceDf;
  if (u.isNotNull()) opts.u = Rcpp::as<arma::mat>(u);
  opts.model = model;
  opts.seasonalPeriods = seasonalPeriods;

  tf::Nofs nofs;
  nofs.empty = nofs_empty;
  nofs.isCount = nofs_is_count;
  nofs.count = nofs_count;
  if (nofs_future.isNotNull()) nofs.futureInputs = Rcpp::as<arma::mat>(nofs_future);
  opts.nofs = nofs;

  opts.method = method;
  opts.outlier = Rcpp::as<arma::vec>(outlier);
  if (par0.isNotNull()) opts.par0 = Rcpp::as<arma::vec>(par0);
  opts.optimizer = tsengine::parseOptimizer(optimizer);
  opts.infoCriterionRefN = infoCriterionRefN;
  opts.bounds = parseETSBounds(bounds);
  opts.components = components;
  opts.armaP = armaP;
  opts.armaQ = armaQ;
  opts.armaAuto = armaAuto;
  opts.armaMaxOrder = armaMaxOrder;
  opts.armaCriterion = tsengine::parseInfoCriterion(armaCriterion);
  opts.cycles = cycles;
  opts.harmonicsOf = harmonicsOf;
  opts.exactCriteria = exactCriteria;
  opts.minAbsTStat = minAbsTStat;
  opts.identMethod = identMethod;

  tf::ETSResult r = tf::modelETS(Rcpp::as<arma::vec>(y), opts);
  return etsResultToList(r);
}

// The candidate cycles of the automatic cycle selection
// (tf::harmonicCandidates), for the tests.
// [[Rcpp::export]]
std::vector<double> tsengine_harmonicCandidates_cpp(std::vector<double> fundamentals) {
  return tf::harmonicCandidates(fundamentals);
}

// The decomposition of a fitted ES model, from its pieces (tf::etsDecompose):
// y on the model scale, the type code and periods it was fitted with, its
// natural-scale par, its tfout, its ARMA orders and, for a trigonometric
// type, its cycle periods and the periods of its seasonalities.
// [[Rcpp::export]]
Rcpp::NumericMatrix tsengine_etsComponents_cpp(Rcpp::NumericVector y,
                                               std::string code,
                                               std::vector<int> seasonalPeriods,
                                               Rcpp::NumericVector par,
                                               Rcpp::NumericMatrix tfout,
                                               int armaP,
                                               int armaQ,
                                               std::vector<double> cycles,
                                               std::vector<double> harmonicsOf) {
  arma::mat comp;
  std::vector<std::string> names;
  tf::etsDecompose(Rcpp::as<arma::vec>(y), code, seasonalPeriods, Rcpp::as<arma::vec>(par),
                   Rcpp::as<arma::mat>(tfout), comp, names, armaP, armaQ, cycles, harmonicsOf);
  Rcpp::NumericMatrix out = Rcpp::wrap(comp);
  Rcpp::colnames(out) = Rcpp::wrap(names);
  return out;
}

// [[Rcpp::export]]
Rcpp::List tsengine_modelETSauto_cpp(Rcpp::NumericVector y,
                                     std::vector<int> seasonalPeriods,
                                     std::string method,
                                     std::string optimizer,
                                     std::string infoCriterion,
                                     std::string boxcox,
                                     double boxcoxLambda,
                                     double boxcoxSearchLower,
                                     double boxcoxSearchUpper,
                                     int h,
                                     Rcpp::Nullable<Rcpp::NumericMatrix> u,
                                     std::vector<std::string> inputModels,
                                     std::string bounds,
                                     bool components,
                                     int armaP,
                                     int armaQ,
                                     bool armaAuto,
                                     int armaMaxOrder,
                                     std::vector<double> cycles,
                                     std::vector<double> harmonicsOf,
                                     double minAbsTStat,
                                     std::string identMethod,
                                     bool dampedTrendOnLog,
                                     bool estimateInitial,
                                 bool forecastVarianceDf) {
  tf::AutoETSOptions opts;
  opts.dampedTrendOnLog = dampedTrendOnLog;
  opts.estimateInitial = estimateInitial;
  opts.forecastVarianceDf = forecastVarianceDf;
  opts.cycles = cycles;
  opts.harmonicsOf = harmonicsOf;
  if (u.isNotNull()) opts.u = Rcpp::as<arma::mat>(u);
  opts.inputModels = inputModels;
  opts.seasonalPeriods = seasonalPeriods;
  opts.method = method;
  opts.optimizer = tsengine::parseOptimizer(optimizer);
  opts.infoCriterion = tsengine::parseInfoCriterion(infoCriterion);
  opts.boxcox = tsengine::parseBoxCoxMode(boxcox);
  opts.boxcoxLambda = boxcoxLambda;
  opts.boxcoxSearchLower = boxcoxSearchLower;
  opts.boxcoxSearchUpper = boxcoxSearchUpper;
  opts.h = h;
  opts.bounds = parseETSBounds(bounds);
  opts.components = components;
  opts.armaP = armaP;
  opts.armaQ = armaQ;
  opts.armaAuto = armaAuto;
  opts.armaMaxOrder = armaMaxOrder;
  opts.minAbsTStat = minAbsTStat;
  opts.identMethod = identMethod;

  tf::AutoETSResult res = tf::modelETSauto(Rcpp::as<arma::vec>(y), opts);

  Rcpp::List tried(res.tried.size());
  for (size_t i = 0; i < res.tried.size(); ++i) {
    const tf::AutoETSCandidate &c = res.tried[i];
    tried[i] = Rcpp::List::create(
        Rcpp::Named("code") = c.code,
        Rcpp::Named("aicc") = c.aicc,
        Rcpp::Named("score") = c.score,
        Rcpp::Named("infoN") = c.infoN,
        Rcpp::Named("ok") = c.ok,
        Rcpp::Named("par") = c.par);
  }

  Rcpp::List out = Rcpp::List::create(
      Rcpp::Named("bestCode") = res.bestCode,
      Rcpp::Named("fit") = etsResultToList(res.fit),
      Rcpp::Named("tried") = tried,
      Rcpp::Named("boxcoxApplied") = res.boxcoxApplied,
      Rcpp::Named("boxcoxLambda") = res.boxcoxLambda,
      Rcpp::Named("cycles") = res.cycles);
  if (res.cycleSelection.done) out.push_back(cycleSelectionToList(res.cycleSelection), "cycleSelection");
  return out;
}
