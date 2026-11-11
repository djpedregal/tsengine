#pragma once

/*************************************
 * tfcommon.h — small numeric building blocks shared by the modelTF code.
 *
 * A "Poly" here is a polynomial-in-B convention: arma::vec indexed by
 * ascending power of the backshift operator B, so Poly(0) is the B^0
 * (constant) coefficient, Poly(1) the B^1 coefficient, etc. -- matching
 * what conv()/filter()-style routines expect for coefficient vectors
 * given left-to-right in that order.
 ************************************/
#include <armadillo>
#include <string>
#include <vector>

namespace tf {

using arma::mat;
using arma::vec;
using Poly = arma::vec;

// Polynomial long division a/b, assuming b divides a exactly (remainder
// discarded/ignored; only used where the caller already knows the
// division is exact, e.g. factoring the differencing operator out of a
// noise denominator).
Poly deconv(const Poly &a, const Poly &b);

// Double-double arithmetic: a value hi + lo carried to about 32
// significant digits by error-free transformations (Dekker's split, no
// fused multiply-add needed), hi the value rounded to double. For
// polynomial products that cancel heavily: the factors 1-2cos(l)B+B^2 of
// nearby frequencies multiply out to intermediate coefficients orders of
// magnitude above the result's, and in plain double the result inherited
// their rounding (errors ~1e-6 with 21 hourly cycles, depending on the
// order of the factors).
struct DoubleDouble {
  double hi = 0.0, lo = 0.0;
  DoubleDouble() = default;
  DoubleDouble(double v) : hi(v) {}
  double value() const { return hi; }
};
DoubleDouble operator+(const DoubleDouble &a, const DoubleDouble &b);
DoubleDouble operator-(const DoubleDouble &a);
DoubleDouble operator*(const DoubleDouble &a, const DoubleDouble &b);

// The product of the polynomials in `factors`, accumulated in
// double-double and rounded once: every coefficient correct to about its
// own rounding, whatever the order of the factors ({1} for none). Zero
// coefficients are skipped (sparse seasonal factors cost their nonzeros).
Poly convProductAccurate(const std::vector<Poly> &factors);

// Whether some root z of p(0) z^n + p(1) z^(n-1) + ... + p(n) (arma::roots'
// coefficient order) is near the unit circle on the scale of p's own lags:
// |z|^e > threshold, with e the gcd g of the lags of p's nonzero
// coefficients after p(0), or `lagScale` when that is larger. A seasonal
// factor 1 + c*B^168 (g = 168) is thus flagged for |c| > threshold, like
// 1 + c*B, not by its roots' moduli |c|^(1/168) (with 0.997 that flagged
// every |c| > 0.997^168 = 0.60). `lagScale` does the same for a dense
// polynomial whose roots lie on rings of radius c^(1/m): an ES reduced form
// of period m. p is z^r times a polynomial in w = z^g, whose roots decide
// it: one root instead of 168 there (a 168x168 eigenproblem took ~23 ms).
bool anyRootModulusAbove(const Poly &p, double threshold, double lagScale = 1.0);

// filter(b, a, x): direct-form transposed IIR/FIR filtering with
// zero initial conditions,
//   a(1) y(n) = b(1) x(n) + b(2) x(n-1) + ... - a(2) y(n-1) - ...
// Normalizes by a(0) so callers don't need a monic `a`.
vec filterSignal(const Poly &b, const Poly &a, const vec &x);

// Transpose of filterSignal(b, a, .) as a linear map (zero initial
// conditions): the same filter on the time-reversed sequence, reversed
// back. With r = filterSignal(b, a, x), d(w'r)/dx = filterAdjoint(b, a, w).
vec filterAdjoint(const Poly &b, const Poly &a, const vec &w);

// out(j) = sum_t w(t) * s(t-j), j = 0..n-1 (terms with t-j outside s
// skipped): with a polynomial's coefficient j multiplying B^j s, the
// derivative of w'(that) with respect to that coefficient.
vec laggedProducts(const vec &w, const vec &s, arma::uword n);

// laggedProducts() at the lags in `lags` only (those >= n ignored), the
// other entries zero: for gradients that read few of a long polynomial's
// coefficients (multiplied-out seasonal factors).
vec laggedProductsAt(const vec &w, const vec &s, arma::uword n, const arma::uvec &lags);

// r(k) = sum_t s(t) * s(t+k), k = 0..n-1 (n = length of s): the lag
// products of a finite sequence, e.g. the autocovariances of an impulse
// response. Over the nonzero entries only when s is sparse (a pure MA's
// response), by FFT (O(n log n)) for long dense sequences, directly
// otherwise.
vec lagProducts(const vec &s);

// r(k) = sum_t p(t) * s(t+k), k = 0..nOut-1 (cross lag products; FFT for
// long sequences).
vec crossLagProducts(const vec &p, const vec &s, arma::uword nOut);

// The first nOut terms of the convolution a * b (FFT for long sequences).
vec convolveHead(const vec &a, const vec &b, arma::uword nOut);

// r(t) = sum_k g(k) * (s(t+k) + s(t-k)), t = 0..nOut-1 (terms outside s
// zero): crossLagProducts(g, s, nOut) + convolveHead(g, s, nOut), the
// adjoint of lagProducts. Over the nonzero s(j) only when there are few,
// otherwise by FFT with the two sharing one product and inverse transform.
vec twoSidedLagSums(const vec &g, const vec &s, arma::uword nOut);

// Solves T x = b for the symmetric positive-definite Toeplitz T with first
// column gamma, by Levinson's algorithm (Golub & Van Loan, alg. 4.7.2):
// O(n^2) time, O(n) memory. If `firstCol` is given it also gets the first
// column of inv(T) from the same pass, in O(n): the Durbin vector y of
// order n-1 that Levinson carries (T_{n-1} y = -gamma(1..n-1), normalized)
// gives inv(T) e1 = (1, y) / (beta * gamma(0)), beta = 1 + r'y.
vec toeplitzSolve(const vec &gamma, const vec &b, vec *firstCol = nullptr);

// s(k) = sum of the k-th superdiagonal of inv(T) (s(0) its trace), T the
// symmetric positive-definite Toeplitz with first column gamma, from the
// Gohberg-Semencul formula inv(T) = (L(u)L(u)' - L(v)L(v)')/u(0), u the first
// column of inv(T), v = (0, u(n-1), ..., u(1)), L(c) the lower-triangular
// Toeplitz with first column c: O(n^2) for u, O(n log n) for the sums.
// tr(inv(T) * Toeplitz(c)) = c(0)*s(0) + 2*sum_{k>=1} c(k)*s(k).
vec toeplitzInverseDiagonalSums(const vec &gamma);
// The same sums from u = the first column of inv(T) already at hand (e.g.
// from toeplitzSolve's `firstCol`): O(n log n).
vec toeplitzInverseDiagonalSumsFromFirstColumn(const vec &u);

// NaN-aware reductions built on Armadillo's find_finite (Armadillo has
// no nanmean/nanmedian/... of its own). All ignore non-finite (NaN/Inf)
// entries; return NaN if nothing finite remains.
double nanmean(const vec &x);
double nanmedian(const vec &x);
double nanmax(const vec &x);
// nanmax also reporting the (0-based) index of the max, -1 if none finite.
double nanmax(const vec &x, arma::uword &idx);
double nansum(const vec &x);
// Sample covariance of a single series (variance of the finite entries).
double nancov(const vec &x);

// Plain (non-pivoted) LDL^T decomposition of a symmetric positive
// definite matrix A: A = L*D*L^T, L unit lower triangular, D diagonal
// (returned as a plain vector of diagonal entries, not a matrix -- every
// caller in this codebase only ever wants the diagonal). See auxtf.h for
// why this doesn't need to match a pivoted ldl() implementation
// bit-for-bit.
void ldl(const mat &A, mat &L, vec &D);

// Durbin-Levinson recursion for a symmetric Toeplitz covariance matrix
// given only by its lag-k sequence `lagCov` (lagCov(k) = autocovariance
// at lag k, length n): overwrites `e` in place with its sequence of
// one-step-ahead prediction errors (e(0) is left as the "prediction
// error" of the first observation, i.e. unchanged), and returns the
// matching sequence of prediction-error variances in `D` (D(0) =
// lagCov(0)). This gives exactly the (residual, variance) pairs the
// prediction-error decomposition of the exact-ML Gaussian likelihood
// needs (see auxtf.cpp) -- the same information `ldl()` on the dense
// n x n Toeplitz matrix built from `lagCov` would give -- but the dense
// matrix is never formed: O(n) memory (one coefficient vector, grown in
// place each step) and O(n^2) time, instead of O(n^2) memory and O(n^3)
// time for a generic dense LDL. Standard result (Brockwell & Davis,
// "Time Series: Theory and Methods", ch. 5): the two algorithms predict
// from different bases (Durbin-Levinson from past raw values, `ldl`'s
// implicit "innovations algorithm" from past whitened residuals) but are
// mathematically guaranteed to produce the identical one-step-ahead
// prediction-error/variance sequence, since that one-step predictor is
// unique regardless of the basis used to express it.
void durbinLevinsonWhiten(const vec &lagCov, vec &e, vec &D);

// Levinson-Durbin recursion solving the Yule-Walker normal equations for
// an AR(order) model from a lag-covariance sequence (lagCov(0..order)):
// returns the coefficient vector phi such that
//   x_t = phi(0)*x_{t-1} + phi(1)*x_{t-2} + ... + phi(order-1)*x_{t-order} + e_t
// is the best (in mean-square) linear predictor implied by that covariance
// sequence. Same recursion as durbinLevinsonWhiten() above (computes and
// discards the same intermediate phi/D sequence), but returns the
// final-order coefficient vector itself instead of using it to whiten a
// residual sequence in place -- a different enough contract that it's its
// own small function rather than a shared helper, used by
// hannanrissanen.cpp to fit the long autoregression that proxies the
// unobserved innovations in the Hannan-Rissanen method.
vec levinsonDurbinAR(const vec &lagCov, arma::uword order);

// CDF of the Student-t distribution with `df` degrees of freedom.
// Armadillo has no distribution CDFs (only random generation), so this
// is a self-contained implementation via the regularized incomplete
// beta function (continued fraction, Numerical Recipes formulation).
double tcdf(double t, double df);

// `v` in fixed notation with `decimals` decimals ("NaN"/"Inf"/"-Inf" if not
// finite).
std::string fmtFixed(double v, int decimals = 6);

// Plain-text table (one '\n'-terminated line per row, rows[0] the header):
// column 0 left-aligned, the others right-aligned, each column as wide as
// its widest cell plus a separating space (two for the right-aligned ones,
// one after column 0), or minWidths[j] if larger. Cells with the same
// number of decimals (fmtFixed) thus line up on the decimal point however
// long a name or a value is.
std::string alignedTable(const std::vector<std::vector<std::string>> &rows, const std::vector<size_t> &minWidths);

// alignedTable() with a separator line under the header: the parameter
// tables of the reports ("PARAM ESTIMATE ...", "PARAM VALUE").
std::string paramTable(const std::vector<std::vector<std::string>> &rows, const std::vector<size_t> &minWidths);

} // namespace tf
