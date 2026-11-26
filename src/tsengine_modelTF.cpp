// tsengine_modelTF.cpp -- Rcpp glue between R and the C++ tf::modelTF
// engine (modeltf.h). Conversion only: no modelTF logic is reimplemented
// here.
//
// RcppArmadillo.h must be included before modeltf.h (which pulls in
// tfcommon.h's `#include <armadillo>`) so that Armadillo's header-guarded
// config comes from RcppArmadillo (riding on R's BLAS/LAPACK) rather than
// a second, differently-configured inclusion. Makevars additionally forces
// RcppArmadillo.h via `-include` ahead of every synced .cpp file for the
// same reason -- see the comment there.
#include <RcppArmadillo.h>

#include "auxtf.h"
#include "modeltf.h"
#include "tsengine_convert.h"

// [[Rcpp::depends(RcppArmadillo)]]

namespace {

// R's lower/upper -> ModelTFOptions::lower/upper (by parameter position).
// A named vector is matched against the model's parameter names, as the
// C++ parser numbers them; an unnamed one is taken by position. NA means
// unbounded (`fill`, -Inf or Inf).
arma::vec resolveBounds(const Rcpp::Nullable<Rcpp::NumericVector> &b, const std::vector<std::string> &names,
                        double fill, const char *what) {
  if (b.isNull()) return arma::vec();
  Rcpp::NumericVector v(b.get());
  arma::vec out(names.size(), arma::fill::value(fill));
  Rcpp::RObject nmAttr = v.attr("names");
  if (!nmAttr.isNULL()) {
    Rcpp::CharacterVector nm(nmAttr);
    for (R_xlen_t j = 0; j < v.size(); ++j) {
      std::string key = Rcpp::as<std::string>(nm[j]);
      auto it = std::find(names.begin(), names.end(), key);
      if (it == names.end()) {
        std::string known;
        for (auto &n : names) known += (known.empty() ? "" : ", ") + n;
        Rcpp::stop("%s: unknown parameter '%s' (model parameters: %s)", what, key, known);
      }
      if (!Rcpp::NumericVector::is_na(v[j])) out(it - names.begin()) = v[j];
    }
  } else {
    if ((size_t)v.size() > names.size())
      Rcpp::stop("%s has %d elements but the model has %d parameters", what, (int)v.size(), (int)names.size());
    for (R_xlen_t j = 0; j < v.size(); ++j)
      if (!Rcpp::NumericVector::is_na(v[j])) out(j) = v[j];
  }
  return out;
}

}  // namespace

// [[Rcpp::export]]
Rcpp::List tsengine_modelTF_cpp(Rcpp::NumericVector y,
                                Rcpp::Nullable<Rcpp::NumericMatrix> u,
                                bool model_is_orders,
                                std::vector<std::string> model_strings,
                                Rcpp::List model_orders,
                                bool nofs_empty,
                                bool nofs_is_count,
                                double nofs_count,
                                Rcpp::Nullable<Rcpp::NumericMatrix> nofs_future,
                                std::string method,
                                Rcpp::NumericVector outlier,
                                Rcpp::Nullable<Rcpp::NumericVector> par0,
                                std::string optimizer,
                                int infoCriterionRefN,
                                Rcpp::Nullable<Rcpp::NumericVector> lower,
                                Rcpp::Nullable<Rcpp::NumericVector> upper,
                                bool analyticGradient,
                                bool estimateInitial,
                                bool forecastVarianceDf) {
  tf::ModelTFOptions opts;
  if (u.isNotNull()) opts.u = Rcpp::as<arma::mat>(u);

  if (model_is_orders) {
    tf::NumericModelOrders orders;
    orders.reserve(model_orders.size());
    for (R_xlen_t i = 0; i < model_orders.size(); ++i) {
      Rcpp::IntegerVector iv = Rcpp::as<Rcpp::IntegerVector>(model_orders[i]);
      orders.emplace_back(iv.begin(), iv.end());
    }
    opts.model = orders;
  } else {
    opts.model = model_strings;
  }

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
  opts.analyticGradient = analyticGradient;
  opts.estimateInitial = estimateInitial;
  opts.forecastVarianceDf = forecastVarianceDf;
  if (lower.isNotNull() || upper.isNotNull()) {
    std::vector<std::string> names = tf::parseModel(tf::resolveModelInput(opts.model)).paramNames;
    opts.lower = resolveBounds(lower, names, -arma::datum::inf, "lower");
    opts.upper = resolveBounds(upper, names, arma::datum::inf, "upper");
  }

  arma::vec yv = Rcpp::as<arma::vec>(y);

  tf::TFResult m = tf::modelTF(yv, opts);

  return tsengine::tfResultToList(m);
}

// The conditional objective and its analytic gradient at `par` (NaN in y =
// missing), for testing the gradient against finite differences.
// [[Rcpp::export]]
Rcpp::List tsengine_cmlGradient_cpp(Rcpp::NumericVector y,
                                    Rcpp::Nullable<Rcpp::NumericMatrix> u,
                                    std::vector<std::string> model,
                                    Rcpp::NumericVector par) {
  tf::ModelSpec spec = tf::parseModel(model);
  arma::mat um;
  if (u.isNotNull()) um = Rcpp::as<arma::mat>(u);
  arma::vec yv = Rcpp::as<arma::vec>(y);
  tf::AuxGrad g = tf::auxTFgradCML(Rcpp::as<arma::vec>(par), yv, um, spec, tf::gapRuns(yv), spec.diffOperator);
  return Rcpp::List::create(Rcpp::Named("obj") = g.obj, Rcpp::Named("grad") = g.grad);
}

// The exact-ML objective (auxTFfun, back = -1, with the block size modelTF0
// uses) and its analytic gradient at `par`, for testing.
// [[Rcpp::export]]
Rcpp::List tsengine_emlGradient_cpp(Rcpp::NumericVector y,
                                    Rcpp::Nullable<Rcpp::NumericMatrix> u,
                                    std::vector<std::string> model,
                                    Rcpp::NumericVector par) {
  tf::ModelSpec spec = tf::parseModel(model);
  arma::mat um;
  if (u.isNotNull()) um = Rcpp::as<arma::mat>(u);
  arma::vec yv = Rcpp::as<arma::vec>(y), x = Rcpp::as<arma::vec>(par);
  auto polys = tf::evaluatePolys(spec, x);
  int ini = (polys[0].first.n_elem == 1) ? (int)polys[0].second.n_elem - (int)spec.diffOperator.n_elem
                                         : (int)yv.n_elem - (int)spec.diffOperator.n_elem + 1;
  auto nans = tf::gapRuns(yv);
  tf::AuxOut o = tf::auxTFfun(x, yv, um, spec, -1, nans, ini, spec.diffOperator, arma::mat());
  tf::AuxGrad g = tf::auxTFgradEML(x, yv, um, spec, nans, ini, spec.diffOperator, true);
  return Rcpp::List::create(Rcpp::Named("obj") = o.obj, Rcpp::Named("obj_grad") = g.obj,
                            Rcpp::Named("grad") = g.grad);
}


// The exact -2 log-likelihood (sigma^2 concentrated) of a stationary ARMA
// w ~ num(B)/ar(B) e by the square-root factorization and by Durbin-Levinson,
// with both exact predictors, for testing.
// [[Rcpp::export]]
Rcpp::List tsengine_armaExact_cpp(Rcpp::NumericVector w, Rcpp::NumericVector num, Rcpp::NumericVector ar, int nfor) {
  arma::vec wv = Rcpp::as<arma::vec>(w), nv = Rcpp::as<arma::vec>(num), av = Rcpp::as<arma::vec>(ar);
  tf::ArmaSqrtOut sq = tf::armaExactSqrt(wv, nv, av, nfor);
  return Rcpp::List::create(Rcpp::Named("obj_sqrt") = sq.obj, Rcpp::Named("S") = sq.S,
                            Rcpp::Named("obj_levinson") = tf::armaExactLevinson(wv, nv, av),
                            Rcpp::Named("forecast_sqrt") = sq.forecast,
                            Rcpp::Named("forecast_levinson") = tf::exactArmaForecast(wv, nv, av, nfor));
}
