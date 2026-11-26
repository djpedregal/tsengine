#pragma once

/*************************************
 * modelspec.h — the modelTF model-string DSL, parsed directly to a
 * numeric AST (no string-codegen-plus-eval step involved).
 *
 * A model is a cell of strings, e.g.
 *   {"(1+a1*B)(1+a12*B12)/(1-B)(1-B12)", "0"}
 * component 0 is always the noise model Z(B)/P(B); components 1..k are
 * the transfer functions Bi(B)/Di(B) for each input; components beyond
 * that (appended during outlier detection) are the outlier regressors.
 *
 * Only the subset of the DSL modelTF0's own outlier loop actually
 * generates/needs is supported: sums of `[sign] [coef[*]] [B[power]]`
 * terms inside parenthesized factors multiplied together, optionally
 * divided by more such factors, plus the bare forms the outlier loop
 * appends ("AO23", "(IO50)(1+a1*B).../(1-B)...", "(LS80)/(1-B)",
 * "(TC80)/(1-0.7*B)") and a bare numeric literal ("0").
 *
 * A term's coefficient may also be any closed-form expression over named
 * parameters and numbers: + - * / ^, parentheses, and the functions exp,
 * log, log10, sqrt, abs, sin, cos, tan, atan, tanh, logistic (1/(1+e^-v)),
 * min, max -- e.g. "(1+a*B+(a+b)*B2)" (a sum constraint), "(1-exp(b)*B)"
 * (a positive coefficient), "(1+(2*logistic(c)-1)*B)" (one in (-1,1)).
 * The power of B goes last ("exp(b)*B2", not "B2*exp(b)"). Malformed
 * strings (unbalanced parentheses, text between factors, unknown
 * functions, ...) throw std::invalid_argument instead of being misread.
 ************************************/
#include <complex>
#include <functional>
#include <string>
#include <vector>

#include "tfcommon.h"

namespace tf {

struct Term {
  int power = 0;
  bool isParam = false;
  int paramIndex = -1; // index into the shared parameter vector x
  double coef = 1.0;   // isParam: sign (+1/-1) multiplying x[paramIndex]
                        // !isParam: the fixed numeric coefficient (sign baked in)
  // Set only for a coefficient that's a general expression over named
  // parameters (e.g. modelETS's reduced-form strings, which need sums like
  // "level+slope-1" and products like "damp*(1-level)", or user-written
  // constraints like "exp(b)" -- outside what the single-param-or-constant
  // isParam/coef pair above can express).
  // When set, takes priority over isParam/coef in Factor::evaluate(); the
  // plain DSL string grammar (parseTerm/parseCoefExpr in modelspec.cpp)
  // only ever sets this for a coefficient that isn't already a bare
  // identifier or number, so every pre-existing model string is unaffected.
  std::function<double(const vec &)> exprFn;
  // d exprFn / d x(k), set together with exprFn.
  std::function<double(const vec &, int)> dexprFn;
};

struct Factor {
  std::vector<Term> terms;
  int maxPower() const;
  bool isNumeric() const; // no parameter terms
  Poly evaluate(const vec &x) const;
  Poly derivative(const vec &x, int k) const; // d evaluate(x) / d x(k), same length
};

struct PolyExpr {
  std::vector<Factor> factors;
  Poly evaluate(const vec &x) const; // convolution of all factors
  Poly derivative(const vec &x, int k) const; // d evaluate(x) / d x(k), same length
};

struct ComponentSpec {
  PolyExpr numerator;
  PolyExpr denominator;
};

// The noise model Theta(B) ma(B) / (Delta(B) ar(B)) in factored form, for
// the exact likelihood without multiplying the polynomials out
// (factoredExact() in auxtf.h): Theta(B) = det(I - A*B) (so Theta's inverse
// roots are A's eigenvalues); Delta(B) = diffOperator, the product of
// diffFactors, each a unit-root factor (1-B, 1+B or 1-2cos(l)B+B^2) with
// its inverse root on the unit circle (for a quadratic, the one with
// positive imaginary part); ma(B) an extra MA factor and ar(B) a stationary
// AR factor (both with constant term 1, of low degree: their roots are
// computed from the coefficients; {1} when absent).
struct FactoredNoise {
  mat A;
  std::vector<Poly> diffFactors;
  std::vector<std::complex<double>> diffRoots;
  Poly ma = Poly({1.0});
  Poly ar = Poly({1.0});
};
// Builds the factored form at the parameters x (false: not available there).
using FactoredNoiseFn = std::function<bool(const vec &x, FactoredNoise &out)>;

struct ModelSpec {
  std::vector<ComponentSpec> components; // one per model{} element
  std::vector<std::string> paramNames;   // in x-index order
  Poly diffOperator;                     // from components[0].denominator
  // Multiplies the exact likelihood's invertibility penalty (see
  // invertibilityPenalty() in auxtf.cpp); set from
  // ModelTFOptions::invertibilityWeight, 1 after parseModel().
  double invertibilityWeight = 1.0;
  // Multiplies the exact likelihood's stationarity penalty (see
  // stationarityPenalty() in auxtf.cpp); set from
  // ModelTFOptions::stationarityWeight, 1 after parseModel().
  double stationarityWeight = 1.0;
  // The exact likelihood by the square-root factorization instead of
  // Durbin-Levinson (ModelTFOptions::squareRootExact); false after
  // parseModel().
  bool squareRootExact = false;
  // The conditional likelihood with its initial conditions estimated
  // instead of zero (ModelTFOptions::estimateInitial); false after
  // parseModel().
  bool estimateInitial = false;
  // The noise model's factored form (ModelTFOptions::factoredNoise): when
  // set, the exact likelihood, criteria and forecasts use it; empty after
  // parseModel().
  FactoredNoiseFn factoredNoise;
  int nPar() const { return (int)paramNames.size(); }
};

// Parses `model` (one string per component) into a ModelSpec. Parameter
// names are indexed in first-appearance order scanning components in
// order, numerator before denominator, left to right.
ModelSpec parseModel(const std::vector<std::string> &model);

// Numeric (numerator, denominator) pair per component, for parameter
// vector x.
std::vector<std::pair<Poly, Poly>> evaluatePolys(const ModelSpec &spec,
                                                  const vec &x);

// d/dx(k) of evaluatePolys(spec, x): the same (numerator, denominator)
// shapes, coefficient by coefficient (product rule over the factors; a
// compound coefficient differentiated through its expression).
std::vector<std::pair<Poly, Poly>> evaluatePolyDerivatives(const ModelSpec &spec, const vec &x, int k);

struct ArmaxForm {
  Poly A; // common AR denominator
  Poly C; // MA numerator (noise component's own numerator, w.r.t. A)
  mat B;  // one row per input, zero-padded to the widest numerator
};

// Combines the per-component (numerator, denominator) pairs into common-
// denominator ARMAX form (A, B, C).
ArmaxForm poly2armax(const std::vector<std::pair<Poly, Poly>> &polys);

// Unit-root check over the already-parsed AST: for component `compIdx`,
// checks whether any single *factor* of the numerator/denominator
// (evaluated at `par`) has a root near the unit circle: modulus >
// `threshold` on the scale of the factor's own lags (anyRootModulusAbove()
// in tfcommon.h: (1+c*B^168) is flagged for |c| > 0.997). `lagScale` sets
// that scale for every factor, at least (the ES reduced forms pass their
// longest period). Returns {numeratorFlag, denominatorFlag}.
std::pair<bool, bool> checkUnitRoots(const ComponentSpec &comp,
                                     const vec &par, double lagScale = 1.0, double threshold = 0.997);

// Cancellation check over the already-parsed AST: for component `comp`
// (evaluated at `par`), checks whether any numerator *factor* is within
// `threshold` of any denominator *factor* of the same degree (compared
// coefficient-by-coefficient, not by their roots -- see the .cpp's own
// doc comment on why root distance is unreliable here) -- a sign the
// numerator and denominator share a near-common factor, i.e. the model
// is overparameterized/close to non-identifiable in this component,
// independent of checkUnitRoots()'s own check (which only ever compares
// a factor's roots to the unit circle, never a numerator factor to a
// denominator factor of the same component). `threshold` defaults to
// the same scale AutoArimaGMOptions::gomezCancellationThreshold/
// gomezDifferencing()'s own cancellation check already use.
bool checkCancellation(const ComponentSpec &comp, const vec &par, double threshold = 0.15);

} // namespace tf
