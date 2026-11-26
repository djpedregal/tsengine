#pragma once
// Seasonal-trend decomposition by loess (STL; Cleveland, Cleveland, McRae
// and Terpenning 1990, Journal of Official Statistics 6, 3-73), and the
// seasonal-strength measure built on it (Wang, Smith and Hyndman 2006).
//
// y = seasonal + trend + remainder for a series with a single seasonal
// period. Each inner pass (1) detrends, (2) smooths every cycle-subseries
// (the observations one period apart) by loess, extended one period beyond
// each end, (3) low-pass filters that (moving averages of length period,
// period and 3, then loess) and subtracts it, so the seasonal component
// keeps no trend, and (4) smooths the deseasonalized series by loess for
// the trend. The optional outer passes downweight large remainders
// (bisquare robustness weights, 6 times the median absolute remainder).
// Loess here: tricube weights over the `window` nearest points (widened
// when the window exceeds the series), local degree 0 or 1, evaluated
// every `jump` points and linearly interpolated in between.
//
// Without outer passes the components agree with R's stats::stl() to
// ~1e-14 (M1, M3, M4, VN1 and synthetic series; several windows, degrees
// and jumps; 2026-11-17). With them they agree while that function's
// partial sort returns the true middle order statistics; from about the
// third outer pass it sometimes takes another one for one of the two (e.g.
// the 14th instead of the 54th of 108 absolute remainders), and the
// results then differ: here the scale is always the exact median, as in
// the paper.
#include <armadillo>

namespace tf {

using arma::vec;

struct StlOptions {
  int period = 0;              // seasonal period (>= 2)
  int seasonalWindow = 11;     // loess span of the cycle-subseries smoothing (odd, >= 3; made so)
  int seasonalDegree = 0;      // 0 or 1
  int trendWindow = 0;         // 0: nextOdd(ceil(1.5 * period / (1 - 1.5 / seasonalWindow)))
  int trendDegree = 1;         // 0 or 1
  int lowpassWindow = 0;       // 0: nextOdd(period)
  int lowpassDegree = -1;      // -1: trendDegree
  // loess evaluation steps; 0: ceil(window / 10), from the windows as given
  // (before they are made odd and >= 3)
  int seasonalJump = 0, trendJump = 0, lowpassJump = 0;
  bool robust = false;
  int innerIterations = 0;     // 0: 2, or 1 when robust
  int outerIterations = -1;    // -1: 0, or 15 when robust
};

struct StlResult {
  vec seasonal, trend, remainder;
  vec weights;                 // final robustness weights (all 1 without outer passes)
};

// Throws std::invalid_argument for a period < 2, fewer than two full
// periods, or non-finite values (fill gaps first).
StlResult stl(const vec &y, const StlOptions &opts);

// Seasonal strength max(0, min(1, 1 - Var(R) / Var(S + R))) of the default
// STL decomposition with the given seasonal window (S seasonal, R
// remainder). 0 when the series has at most two periods, is constant
// (mean absolute deviation from its first value at most 1.5e-8 times its
// mean absolute value, or absolutely when that is below 1.5e-8), or S + R
// has no variance. NaN gaps are filled linearly first (held constant
// beyond the ends).
double seasonalStrength(const vec &y, int period, int seasonalWindow = 11);

// Seasonal differences by seasonal strength: 1 when seasonalStrength() >
// threshold, else 0.
int seasonalStrengthDiffs(const vec &y, int period, double threshold = 0.64, int seasonalWindow = 11);

} // namespace tf
