#include "stl.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace tf {

namespace {

// Nearest odd integer at or above round(x) (ties to even, as the default
// floating-point rounding).
int nextOdd(double x) {
  long r = std::lrint(x);
  if (r % 2 == 0) ++r;
  return static_cast<int>(r);
}

// Loess fit at abscissa xs, positions being 1..n, from the points
// nleft..nright (1-based, inclusive) of y. `window` is the nominal span q:
// the tricube bandwidth is the larger distance from xs to the ends of the
// neighbourhood, widened by floor((q - n) / 2) when q exceeds n. Points
// within 0.1% of the bandwidth get weight 1, those beyond 99.9% weight 0.
// Degree 1 adds the local slope, unless the weighted spread of the
// positions is negligible (at most 0.1% of n - 1). rw (nullable): robustness
// weights. w: scratch of length >= n. Returns false when every weight
// vanishes (out untouched).
bool loessAt(const double *y, int n, int window, int degree, double xs, int nleft, int nright,
             const double *rw, double *w, double &out) {
  const double range = static_cast<double>(n) - 1.0;
  double h = std::max(xs - nleft, nright - xs);
  if (window > n) h += static_cast<double>((window - n) / 2);
  const double hHigh = 0.999 * h, hLow = 0.001 * h;
  double total = 0.0;
  for (int j = nleft; j <= nright; ++j) {
    double wj = 0.0;
    const double r = std::fabs(static_cast<double>(j) - xs);
    if (r <= hHigh) {
      if (r <= hLow) {
        wj = 1.0;
      } else {
        const double q = r / h;
        const double t = 1.0 - q * q * q;
        wj = t * t * t;
      }
      if (rw) wj *= rw[j - 1];
      total += wj;
    }
    w[j - 1] = wj;
  }
  if (total <= 0.0) return false;
  for (int j = nleft; j <= nright; ++j) w[j - 1] /= total;
  if (h > 0.0 && degree > 0) {
    double centre = 0.0;
    for (int j = nleft; j <= nright; ++j) centre += w[j - 1] * static_cast<double>(j);
    double slope = xs - centre;
    double spread = 0.0;
    for (int j = nleft; j <= nright; ++j) {
      const double dj = static_cast<double>(j) - centre;
      spread += w[j - 1] * dj * dj;
    }
    if (std::sqrt(spread) > 0.001 * range) {
      slope /= spread;
      for (int j = nleft; j <= nright; ++j) w[j - 1] *= slope * (static_cast<double>(j) - centre) + 1.0;
    }
  }
  double fit = 0.0;
  for (int j = nleft; j <= nright; ++j) fit += w[j - 1] * y[j - 1];
  out = fit;
  return true;
}

// Loess smoothing of y[0..n-1] into ys: evaluated at positions 1, 1 + jump,
// ... and n, each on the `window` nearest points (all of them when window
// >= n; centred otherwise, shifted inside at the ends), linear interpolation
// in between. The last point, when not on the grid, reuses the
// neighbourhood of the last grid point (the same as its own unless jump
// exceeds half the window). A point whose weights all vanish keeps y.
void loessSmooth(const double *y, int n, int window, int degree, int jump, const double *rw, double *ys,
                 double *w) {
  if (n < 2) {
    ys[0] = y[0];
    return;
  }
  const int step = std::max(1, std::min(jump, n - 1));
  const int half = (window + 1) / 2;
  int nleft = 1, nright = n;
  auto neighbourhood = [&](int i) {
    if (window >= n) {
      nleft = 1;
      nright = n;
    } else {
      nleft = std::min(std::max(i - half + 1, 1), n - window + 1);
      nright = nleft + window - 1;
    }
  };
  int last = 1;
  for (int i = 1; i <= n; i += step) {
    neighbourhood(i);
    if (!loessAt(y, n, window, degree, static_cast<double>(i), nleft, nright, rw, w, ys[i - 1])) ys[i - 1] = y[i - 1];
    last = i;
  }
  if (step == 1) return;
  for (int i = 1; i <= n - step; i += step) {
    const double delta = (ys[i + step - 1] - ys[i - 1]) / static_cast<double>(step);
    for (int j = i + 1; j < i + step; ++j) ys[j - 1] = ys[i - 1] + delta * static_cast<double>(j - i);
  }
  if (last != n) {
    if (!loessAt(y, n, window, degree, static_cast<double>(n), nleft, nright, rw, w, ys[n - 1])) ys[n - 1] = y[n - 1];
    if (last != n - 1) {
      const double delta = (ys[n - 1] - ys[last - 1]) / static_cast<double>(n - last);
      for (int j = last + 1; j < n; ++j) ys[j - 1] = ys[last - 1] + delta * static_cast<double>(j - last);
    }
  }
}

// Moving average of length len (running sum): x.size() - len + 1 values.
std::vector<double> movingAverage(const std::vector<double> &x, int len) {
  const int n = static_cast<int>(x.size());
  const int m = n - len + 1;
  std::vector<double> out(m);
  const double flen = static_cast<double>(len);
  double v = 0.0;
  for (int i = 0; i < len; ++i) v += x[i];
  out[0] = v / flen;
  for (int j = 1; j < m; ++j) {
    v = v - x[j - 1] + x[j + len - 1];
    out[j] = v / flen;
  }
  return out;
}

struct StlSettings {
  int np, ns, nt, nl;          // period and (odd, >= 3) windows
  int sdeg, tdeg, ldeg;
  int sjump, tjump, ljump;
  int inner, outer;
};

// Bisquare robustness weights of the residuals y - fit, scaled by six times
// their median absolute value.
void robustnessWeights(const vec &y, const std::vector<double> &fit, std::vector<double> &rw) {
  const int n = static_cast<int>(y.n_elem);
  std::vector<double> r(n);
  for (int i = 0; i < n; ++i) r[i] = std::fabs(y[i] - fit[i]);
  std::vector<double> s = r;
  std::sort(s.begin(), s.end());
  const int mid1 = n / 2 + 1, mid2 = n - mid1 + 1; // 1-based
  const double cmad = 3.0 * (s[mid1 - 1] + s[mid2 - 1]);
  const double cHigh = 0.999 * cmad, cLow = 0.001 * cmad;
  for (int i = 0; i < n; ++i) {
    if (r[i] <= cLow) {
      rw[i] = 1.0;
    } else if (r[i] <= cHigh) {
      const double u = r[i] / cmad;
      const double t = 1.0 - u * u;
      rw[i] = t * t;
    } else {
      rw[i] = 0.0;
    }
  }
}

// One inner pass: cycle-subseries smoothing, low-pass filtering, seasonal
// component, then the trend of the deseasonalized series.
void innerPass(const vec &y, const StlSettings &p, bool useWeights, const std::vector<double> &rw,
               std::vector<double> &season, std::vector<double> &trend) {
  const int n = static_cast<int>(y.n_elem);
  const int np = p.np;
  std::vector<double> detrended(n), cycle(n + 2 * np), w(n + 2 * np);
  for (int i = 0; i < n; ++i) detrended[i] = y[i] - trend[i];

  const int kmax = (n - 1) / np + 1;
  std::vector<double> sub(kmax), subw(kmax), ext(kmax + 2);
  for (int j = 1; j <= np; ++j) {
    const int k = (n - j) / np + 1;
    for (int i = 1; i <= k; ++i) {
      sub[i - 1] = detrended[(i - 1) * np + j - 1];
      if (useWeights) subw[i - 1] = rw[(i - 1) * np + j - 1];
    }
    const double *sw = useWeights ? subw.data() : nullptr;
    loessSmooth(sub.data(), k, p.ns, p.sdeg, p.sjump, sw, ext.data() + 1, w.data());
    // one period before the start and one after the end
    if (!loessAt(sub.data(), k, p.ns, p.sdeg, 0.0, 1, std::min(p.ns, k), sw, w.data(), ext[0])) ext[0] = ext[1];
    if (!loessAt(sub.data(), k, p.ns, p.sdeg, static_cast<double>(k + 1), std::max(1, k - p.ns + 1), k, sw, w.data(),
                 ext[k + 1]))
      ext[k + 1] = ext[k];
    for (int m = 1; m <= k + 2; ++m) cycle[(m - 1) * np + j - 1] = ext[m - 1];
  }

  // low-pass filter of the extended cycle-subseries
  std::vector<double> lowpass = movingAverage(movingAverage(movingAverage(cycle, np), np), 3);
  std::vector<double> smoothLowpass(n);
  loessSmooth(lowpass.data(), n, p.nl, p.ldeg, p.ljump, nullptr, smoothLowpass.data(), w.data());
  for (int i = 0; i < n; ++i) season[i] = cycle[np + i] - smoothLowpass[i];

  std::vector<double> deseasonalized(n);
  for (int i = 0; i < n; ++i) deseasonalized[i] = y[i] - season[i];
  loessSmooth(deseasonalized.data(), n, p.nt, p.tdeg, p.tjump, useWeights ? rw.data() : nullptr, trend.data(),
              w.data());
}

int oddAtLeast3(int x) {
  x = std::max(3, x);
  if (x % 2 == 0) ++x;
  return x;
}

// Sample variance with a long double accumulator and a refined mean.
double sampleVariance(const vec &x) {
  const arma::uword n = x.n_elem;
  if (n < 2) return arma::datum::nan;
  long double sum = 0.0L;
  for (arma::uword i = 0; i < n; ++i) sum += x[i];
  long double mean = sum / n;
  long double corr = 0.0L;
  for (arma::uword i = 0; i < n; ++i) corr += x[i] - mean;
  mean += corr / n;
  long double ss = 0.0L;
  for (arma::uword i = 0; i < n; ++i) {
    const long double d = x[i] - mean;
    ss += d * d;
  }
  return static_cast<double>(ss / (n - 1));
}

// Linear interpolation of NaN gaps; held constant beyond the first and last
// finite values. Empty when there is no finite value.
vec fillLinear(const vec &y) {
  arma::uvec ok = arma::find_finite(y);
  if (ok.is_empty()) return vec();
  vec x = y;
  const arma::uword n = y.n_elem;
  for (arma::uword i = 0; i < ok[0]; ++i) x[i] = y[ok[0]];
  for (arma::uword i = ok[ok.n_elem - 1] + 1; i < n; ++i) x[i] = y[ok[ok.n_elem - 1]];
  for (arma::uword k = 0; k + 1 < ok.n_elem; ++k) {
    const arma::uword a = ok[k], b = ok[k + 1];
    for (arma::uword i = a + 1; i < b; ++i)
      x[i] = y[a] + (y[b] - y[a]) * (static_cast<double>(i - a) / static_cast<double>(b - a));
  }
  return x;
}

bool isConstantSeries(const vec &x) {
  const double meanAbs = arma::mean(arma::abs(x));
  const double meanDev = arma::mean(arma::abs(x - x[0]));
  const double tol = 1.5e-8;
  return (meanAbs > tol) ? meanDev / meanAbs <= tol : meanDev <= tol;
}

} // namespace

StlResult stl(const vec &y, const StlOptions &o) {
  const int n = static_cast<int>(y.n_elem);
  if (o.period < 2) throw std::invalid_argument("stl: period must be at least 2");
  if (n <= 2 * o.period) throw std::invalid_argument("stl: the series must have more than two periods");
  if (!y.is_finite()) throw std::invalid_argument("stl: the series has non-finite values");
  if (o.seasonalDegree < 0 || o.seasonalDegree > 1 || o.trendDegree < 0 || o.trendDegree > 1 || o.lowpassDegree > 1)
    throw std::invalid_argument("stl: loess degrees must be 0 or 1");

  StlSettings p;
  p.np = o.period;
  const int sw = o.seasonalWindow;
  const int tw = o.trendWindow > 0 ? o.trendWindow
                                   : nextOdd(std::ceil(1.5 * o.period / (1.0 - 1.5 / static_cast<double>(sw))));
  const int lw = o.lowpassWindow > 0 ? o.lowpassWindow : nextOdd(static_cast<double>(o.period));
  p.sjump = o.seasonalJump > 0 ? o.seasonalJump : static_cast<int>(std::ceil(sw / 10.0));
  p.tjump = o.trendJump > 0 ? o.trendJump : static_cast<int>(std::ceil(tw / 10.0));
  p.ljump = o.lowpassJump > 0 ? o.lowpassJump : static_cast<int>(std::ceil(lw / 10.0));
  p.ns = oddAtLeast3(sw);
  p.nt = oddAtLeast3(tw);
  p.nl = oddAtLeast3(lw);
  p.sdeg = o.seasonalDegree;
  p.tdeg = o.trendDegree;
  p.ldeg = o.lowpassDegree < 0 ? o.trendDegree : o.lowpassDegree;
  p.inner = o.innerIterations > 0 ? o.innerIterations : (o.robust ? 1 : 2);
  p.outer = o.outerIterations >= 0 ? o.outerIterations : (o.robust ? 15 : 0);

  std::vector<double> season(n, 0.0), trend(n, 0.0), rw(n, 1.0), fit(n);
  bool useWeights = false;
  for (int pass = 0;;) {
    for (int it = 0; it < p.inner; ++it) innerPass(y, p, useWeights, rw, season, trend);
    if (++pass > p.outer) break;
    for (int i = 0; i < n; ++i) fit[i] = trend[i] + season[i];
    robustnessWeights(y, fit, rw);
    useWeights = true;
  }
  if (p.outer <= 0) std::fill(rw.begin(), rw.end(), 1.0);

  StlResult res;
  res.seasonal = vec(season);
  res.trend = vec(trend);
  res.remainder = (y - res.seasonal) - res.trend;
  res.weights = vec(rw);
  return res;
}

double seasonalStrength(const vec &y, int period, int seasonalWindow) {
  vec x = fillLinear(y);
  if (x.is_empty() || static_cast<int>(x.n_elem) <= 2 * period || period < 2) return 0.0;
  if (isConstantSeries(x)) return 0.0;
  StlResult r;
  try {
    StlOptions o;
    o.period = period;
    o.seasonalWindow = seasonalWindow;
    r = stl(x, o);
  } catch (...) {
    return 0.0;
  }
  const vec rs = r.remainder + r.seasonal;
  const double vr = sampleVariance(r.remainder), vrs = sampleVariance(rs);
  if (!(vrs > 0.0) || !std::isfinite(vr)) return 0.0;
  return std::max(0.0, std::min(1.0, 1.0 - vr / vrs));
}

int seasonalStrengthDiffs(const vec &y, int period, double threshold, int seasonalWindow) {
  return seasonalStrength(y, period, seasonalWindow) > threshold ? 1 : 0;
}

} // namespace tf
