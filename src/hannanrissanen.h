#pragma once

/*************************************
 * hannanrissanen.h -- fast, linear-least-squares ARMA(X) identification
 * (Hannan & Rissanen 1982, as organized by Gómez (1998) / Gómez & Maravall
 * (2001), "Automatic Modeling Methods for Univariate Series", chapter 7 of
 * "A Course in Time Series Analysis" -- see gomez-maravall.pdf, sec.
 * 7.3.3, "The Hannan-Rissanen method").
 *
 * This is a standalone numeric building block. Given an already-stationary (differenced, gap-free)
 * series `w` -- and optionally fixed-order exogenous transfer-function
 * inputs -- it estimates a (possibly multiplicative seasonal) ARMA
 * model's coefficients by ordinary least squares instead of nonlinear
 * maximum likelihood, so it's orders of magnitude cheaper than a
 * qnpp-based fit. It's meant for *screening* candidate orders (ARIMA
 * order search); the actual reported/final parameter estimates for
 * whichever model is eventually chosen still go through the existing
 * modelTF0/qnpp machinery unchanged -- this file doesn't touch it, and
 * doesn't add any Kalman-filter code (see below).
 *
 * Deliberate scope/approximations (matching an explicit request to keep
 * this fast and to not reprogram the Kalman filter):
 *  - Multiplicative seasonal AR/MA terms are approximated by their
 *    *additive* lag set (lags 1..p and s,2s,...,P*s), not the full
 *    multiplicative cross-product polynomial a real SARIMA model implies
 *    -- adequate for order screening, since whichever model is finally
 *    chosen still gets refit with the exact multiplicative structure via
 *    the existing modelTF0/qnpp machinery.
 *  - A fixed transfer-function input with a nonzero denominator order
 *    (rational/dynamic, not just a static distributed lag) is
 *    approximated by a longer *truncated* distributed lag rather than
 *    estimating its rational numerator/denominator directly -- same
 *    reasoning: only used here for scoring candidates, never for final
 *    reported coefficients.
 *  - Uses the original Hannan-Rissanen sigma^2 = (regression residual
 *    sum of squares)/n (PDF eq. 7.9 and the paragraph right after it),
 *    not Gómez (1998)'s own refinement of recomputing residuals via an
 *    exact Kalman filter pass (PDF p. 183) -- that refinement is optional
 *    in the original method and is skipped here by explicit request, to
 *    avoid any new Kalman-filter code in this codebase.
 *
 * Sign convention: `arCoef`/`maCoef`/`sarCoef`/`smaCoef` use this
 * codebase's own polynomial convention (see modeltf.cpp's
 * ordersToModelStrings(): noise denominator "(1-ar1*B-...)", numerator
 * "(1+ma1*B+...)"), i.e. w_t = sum arCoef_j*w_{t-j} + sum
 * maCoef_j*ahat_{t-j} + ... -- NOT the PDF's own phi(B)=1+phi_1*B+...
 * convention (which has the opposite AR sign). This is so a caller can
 * later use these coefficients directly, with no sign translation, e.g.
 * as a qnpp warm start.
 ************************************/
#include "tfcommon.h"
#include <string>
#include <vector>

namespace tf {

// One fixed transfer-function input's orders, mirroring
// AutoArimaOptions::FixedInput's numeric-order form (see autoarima.h) --
// a hand-written DSL model string is not supported here, since HR builds
// its design matrix directly from explicit lags, not the modelspec AST.
struct HRInput {
  arma::uword column = 0; // 0-based column index into the `u` matrix
  int numOrder = 0;       // input lags b0..b_numOrder (static distributed-lag part)
  int denOrder = 0;       // >0 marks a dynamic/rational input (approximated, see file comment)
  int approxLags = -1;    // total distributed-lag terms approximating a dynamic
                           // input (denOrder>0); -1 = auto (numOrder + 4*denOrder + 4)
};

struct HRResult {
  bool ok = false;

  vec arCoef;                 // non-seasonal AR(1..p), this codebase's sign convention
  vec maCoef;                 // non-seasonal MA(1..q)
  std::vector<vec> sarCoef;   // per seasonal factor, AR(1..P_i) at lag s_i*j
  std::vector<vec> smaCoef;   // per seasonal factor, MA(1..Q_i) at lag s_i*j
  std::vector<vec> inputCoef; // per fixed input (HRInput order): numerator coefficients
                               // b0..b_numOrder when denOrder==0; a length-`approxLags`
                               // truncated-distributed-lag approximation when denOrder>0
                               // (NOT a {numerator, denominator} pair in that case -- see
                               // file comment)
  double mean = 0.0;          // the regression's intercept c (includeMean), NOT the process mean
  double impliedMean = 0.0;   // the process mean of w (includeMean): its sample mean, the value the
                               // model's constant takes (a mean, or after differencing a drift's gain
                               // times its step); also what the bias correction centres w on

  double sigma2 = 0.0; // regression residual sum of squares / nobsUsed
  int nParams = 0;     // total free coefficients (ar+ma+sar+sma+inputs+mean)
  int nobsUsed = 0;    // regression sample size actually used (n - presample rows)
  double bic = 0.0;    // Hannan & Rissanen's BIC_{p,q} (PDF eq. 7.8), generalized to
                        // count every free coefficient above, not just p+q
  int longArOrder = 0; // long-AR proxy order actually used (0 if skipped, see below)
};

// Gómez (1998)'s default long-AR proxy order (PDF p. 182):
// N = max(floor(log(n)^2), 2*max(p, q, max_i P_i, max_i Q_i)).
int hrDefaultLongArOrder(int n, int p, int q, const std::vector<int> &P, const std::vector<int> &Q);

// Core two-stage (optionally three-stage, bias-corrected) Hannan-Rissanen
// estimation of a multiplicative-seasonal-order ARMA(p,q)(P_i,Q_i)_{s_i}
// model for `w` (already differenced, gap-free -- throws
// std::invalid_argument otherwise), optionally with fixed-order
// exogenous inputs `u`/`inputs` (already differenced the same way as
// `w`, same row count as `w`) and an intercept.
//
// `longArOrder` <= 0 uses hrDefaultLongArOrder(); the long-AR/innovations-
// proxy stage is skipped entirely (HRResult::longArOrder left 0, no ahat
// needed) when q==0 and every entry of Q is 0 (PDF: "In the first step
// of the HR method, which takes place only if there is a moving-average
// part").
//
// `biasCorrect` applies the Zhao-Guo (1985) bias-correction regression
// (PDF sec. 7.3.3, p. 183) -- to the *regular* (non-seasonal, non-input)
// AR/MA coefficients only; seasonal/input coefficients from the base
// regression are left as estimated. This is a deliberate scope
// restriction (the PDF only defines the correction for the plain ARMA(p,q)
// case) and doesn't affect order-selection validity, since bias in the
// point estimates doesn't bias the regression's own residual sum of
// squares / BIC used for comparing candidates.
HRResult hannanRissanen(const vec &w, const mat &u, const std::vector<HRInput> &inputs,
                         int p, int q, const std::vector<int> &P, const std::vector<int> &Q,
                         const std::vector<int> &seasonalPeriods, bool includeMean,
                         int longArOrder = 0, bool biasCorrect = true);

// Every ARMA(p,q) with 0 <= p <= maxP, 0 <= q <= maxQ (no mean, seasonal
// terms or inputs) by hannanRissanen()'s regression step, for screening
// orders cheaply: one long-AR innovations proxy for all of them (order
// longArOrder, <= 0 hrDefaultLongArOrder(n, maxP, maxQ)), one common sample
// (t >= max(maxP, maxQ), so the criteria of all candidates share their n),
// and the cross products of [w, w lags, innovation lags] formed once, each
// candidate solving its own sub-system (residuals then computed exactly).
// No bias correction: the residual variance is the regression's either way
// (see hannanRissanen()); refit the chosen orders with hannanRissanen() for
// corrected coefficients. sigma2(p, q) is NaN where the regression failed.
struct HRGridResult {
  bool ok = false;
  mat sigma2;                       // (maxP+1) x (maxQ+1), RSS / nobsUsed
  std::vector<std::vector<vec>> ar; // ar[p][q], this codebase's sign convention
  std::vector<std::vector<vec>> ma; // ma[p][q]
  int nobsUsed = 0;
  int longArOrder = 0;
};
HRGridResult hannanRissanenGrid(const vec &w, int maxP, int maxQ, int longArOrder = 0);

} // namespace tf
