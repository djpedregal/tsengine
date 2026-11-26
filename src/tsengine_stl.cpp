// tsengine_stl.cpp -- Rcpp glue between R and the C++ STL decomposition
// and seasonal strength (stl.h). Conversion only.
#include <RcppArmadillo.h>

#include "stl.h"

// [[Rcpp::depends(RcppArmadillo)]]

// Windows/degrees/jumps/iterations as tf::StlOptions (0 or -1: its default).
// [[Rcpp::export]]
Rcpp::List tsengine_stl_cpp(Rcpp::NumericVector y, int period, int seasonalWindow, int seasonalDegree,
                            int trendWindow, int trendDegree, int lowpassWindow, int lowpassDegree,
                            int seasonalJump, int trendJump, int lowpassJump, bool robust,
                            int innerIterations, int outerIterations) {
  tf::StlOptions o;
  o.period = period;
  o.seasonalWindow = seasonalWindow;
  o.seasonalDegree = seasonalDegree;
  o.trendWindow = trendWindow;
  o.trendDegree = trendDegree;
  o.lowpassWindow = lowpassWindow;
  o.lowpassDegree = lowpassDegree;
  o.seasonalJump = seasonalJump;
  o.trendJump = trendJump;
  o.lowpassJump = lowpassJump;
  o.robust = robust;
  o.innerIterations = innerIterations;
  o.outerIterations = outerIterations;
  tf::StlResult r;
  try {
    r = tf::stl(Rcpp::as<arma::vec>(y), o);
  } catch (const std::exception &e) {
    Rcpp::stop(e.what());
  }
  return Rcpp::List::create(Rcpp::Named("seasonal") = Rcpp::NumericVector(r.seasonal.begin(), r.seasonal.end()),
                            Rcpp::Named("trend") = Rcpp::NumericVector(r.trend.begin(), r.trend.end()),
                            Rcpp::Named("remainder") = Rcpp::NumericVector(r.remainder.begin(), r.remainder.end()),
                            Rcpp::Named("weights") = Rcpp::NumericVector(r.weights.begin(), r.weights.end()));
}

// [[Rcpp::export]]
double tsengine_seasonalStrength_cpp(Rcpp::NumericVector y, int period, int seasonalWindow) {
  return tf::seasonalStrength(Rcpp::as<arma::vec>(y), period, seasonalWindow);
}
