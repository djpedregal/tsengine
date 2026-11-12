// tsengine_convert.h -- small Rcpp <-> tf:: conversion helpers shared by
// tsengine_modelTF.cpp and tsengine_autoarima.cpp. Conversion only, same
// rule as the rest of src/: no modelTF/modelTFauto logic lives here.
#pragma once

#include <RcppArmadillo.h>

#include <algorithm>
#include <cctype>
#include <string>

#include "autoarima.h"
#include "modeltf.h"

namespace tsengine {

// tf::ModelTFOptions::optimizer / tf::AutoArimaOptions::optimizer are a
// C++ enum; R spells it as a lowercase
// string ("trustregion"/"armijo"/"fletcher").
inline tf::OptimizerMethod parseOptimizer(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                  [](unsigned char c) { return std::tolower(c); });
  if (s == "armijo") return tf::OptimizerMethod::Armijo;
  if (s == "fletcher") return tf::OptimizerMethod::Fletcher;
  return tf::OptimizerMethod::TrustRegion;
}

// tf::TFResult -> the Rcpp::List modelTF()/modelTF.auto()'s $fit share.
inline Rcpp::List tfResultToList(const tf::TFResult &m) {
  Rcpp::List polysnum(m.polysnum.size());
  for (size_t i = 0; i < m.polysnum.size(); ++i) {
    polysnum[i] = Rcpp::List::create(Rcpp::Named("num") = m.polysnum[i].first,
                                      Rcpp::Named("den") = m.polysnum[i].second);
  }

  Rcpp::List out = Rcpp::List::create(
      Rcpp::Named("residuals") = m.innovations,
      Rcpp::Named("py") = m.py,
      Rcpp::Named("stdpy") = m.stdpy,
      Rcpp::Named("polysnum") = polysnum,
      Rcpp::Named("par") = m.par,
      Rcpp::Named("grad") = m.grad,
      Rcpp::Named("covpar") = m.covpar,
      Rcpp::Named("y0") = m.y0,
      Rcpp::Named("tfout") = m.tfout,
      Rcpp::Named("u") = m.u,
      Rcpp::Named("model") = m.model,
      Rcpp::Named("AIC") = m.AIC,
      Rcpp::Named("AICc") = m.AICc,
      Rcpp::Named("SBC") = m.SBC,
      Rcpp::Named("HQC") = m.HQC,
      Rcpp::Named("obj") = m.obj,
      Rcpp::Named("infoN") = m.infoN,
      Rcpp::Named("convergenceFlag") = m.convergenceFlag,
      Rcpp::Named("convergence") = m.convergence,
      Rcpp::Named("table") = m.table);
  // List::create takes at most 20 elements; further ones are appended.
  out.push_back(Rcpp::wrap(m.atBound), "atBound");
  return out;
}

inline tf::InformationCriterion parseInfoCriterion(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                  [](unsigned char c) { return std::tolower(c); });
  if (s == "aic") return tf::InformationCriterion::AIC;
  if (s == "sbc") return tf::InformationCriterion::SBC;
  if (s == "hqc") return tf::InformationCriterion::HQC;
  return tf::InformationCriterion::AICc;
}

// "HR" -> HannanRissanen, "ML" -> FullML (AutoArimaOptions::identificationMethod).
inline tf::IdentificationMethod parseIdentificationMethod(std::string s) {
  if (s == "HR") return tf::IdentificationMethod::HannanRissanen;
  if (s == "ML") return tf::IdentificationMethod::FullML;
  Rcpp::stop("identification_method must be \"ML\" or \"HR\"");
}

inline tf::BoxCoxMode parseBoxCoxMode(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                  [](unsigned char c) { return std::tolower(c); });
  if (s == "fixed") return tf::BoxCoxMode::Fixed;
  if (s == "auto") return tf::BoxCoxMode::Auto;
  if (s == "loglevel") return tf::BoxCoxMode::LogLevelTest;
  return tf::BoxCoxMode::None;
}

}  // namespace tsengine
