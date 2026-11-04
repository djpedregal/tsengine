#include "modelets.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <iomanip>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace tf {

namespace {

// Parses a code like "AA12": first letter
// forced to 'A' unless it's 'D' or 'N'; second letter forced to 'A'
// unless it's 'N'; trailing digits give the seasonal period (default
// 12, unused by the no-seasonal types).
ETSType parseETSType(const std::string &codeIn, int &s) {
  std::string code = codeIn;
  for (auto &c : code) c = (char)std::toupper((unsigned char)c);
  if (code.size() < 2)
    throw std::invalid_argument("modelETS: model type code must have at least 2 characters (e.g. \"AA12\")");
  char c1 = code[0], c2 = code[1];
  if (c1 != 'D' && c1 != 'N') c1 = 'A';
  if (c2 != 'N') c2 = 'A';
  s = 12;
  if (code.size() > 2) s = std::stoi(code.substr(2));
  if (c1 == 'N' && c2 == 'N') return ETSType::NN;
  if (c1 == 'A' && c2 == 'N') return ETSType::AN;
  if (c1 == 'D' && c2 == 'N') return ETSType::DN;
  if (c1 == 'N' && c2 == 'A') return ETSType::NA;
  if (c1 == 'A' && c2 == 'A') return ETSType::AA;
  return ETSType::DA; // c1=='D' && c2=='A'
}

// The ARIMA "reduced form" DSL string per ES type, in minimal form: each
// one's transfer function equals that of the type's own innovations state
// space (the recursions in innovationsDecompose() below),
// H*adjoint(I-B*Phi)*E/det(I-B*Phi), with the parameter-free factors common
// to numerator and denominator cancelled (for NA and DA one (1-B): the
// level's (1-B) also divides 1-B^s; see commonAndLcmFactors below). The
// parameter first-appearance order matters: modelspec.cpp's DSL parser
// numbers parameters by first appearance in the string, and that order is
// what esSlots() below assumes.
std::string buildReducedFormString(ETSType type, int s) {
  std::ostringstream m;
  switch (type) {
    case ETSType::NN:
      m << "(1+(level-1)*B)/(1-B)";
      break;
    case ETSType::AN:
      m << "(1+(level+slope-2)*B+(1-level)*B2)/(1-B)(1-B)";
      break;
    case ETSType::DN:
      m << "(1+(level+slope*damp-1-damp)*B+(damp*(1-level))*B2)/(1-B)(1-damp*B)";
      break;
    case ETSType::NA:
      // The state space's 1+(level-1)*B+(seasonal-1)*B^s+(1-level-seasonal)*B^(s+1)
      // over (1-B)(1-B^s), divided by (1-B):
      m << "(1";
      for (int k = 1; k <= s - 1; ++k) m << "+level*B" << (k > 1 ? std::to_string(k) : "");
      m << "+(level+seasonal-1)*B" << s << ")/(1-B" << s << ")";
      break;
    case ETSType::AA:
      m << "(1+(level+slope-1)*B+";
      for (int k = 2; k <= s - 1; ++k) m << "slope*B" << k << "+";
      m << "(slope+seasonal-1)*B" << s << "+(1-level-seasonal)*B" << (s + 1) << ")/(1-B)(1-B" << s << ")";
      break;
    case ETSType::DA:
      // The state space's
      //   1+(level+slope*damp-damp-1)*B+damp*(1-level)*B^2+(seasonal-1)*B^s
      //   +(1+damp*(1-slope-seasonal)-level-seasonal)*B^(s+1)+damp*(level+seasonal-1)*B^(s+2)
      // over (1-B)(1-damp*B)(1-B^s), divided by (1-B). At seasonal=0 it is
      // DN's Theta(B) times (1-B^s)/(1-B).
      m << "(1+(level+slope*damp-damp)*B";
      for (int k = 2; k <= s - 1; ++k) m << "+(level+slope*damp-damp*level)*B" << k;
      m << "+(level+slope*damp-damp*level+seasonal-1)*B" << s << "+(damp*(1-level-seasonal))*B" << (s + 1)
        << ")/(1-damp*B)(1-B" << s << ")";
      break;
  }
  return m.str();
}

// --- Generalization to several seasonal periods (ModelETSOptions::seasonalPeriods, NA/DA only) ---
//
// Builds Theta(B)'s numerator programmatically for K seasonal periods,
// instead of a hand-written string per fixed period count, by a small
// symbolic-polynomial engine over the named ES parameters: every
// coefficient appearing anywhere in this construction is an exact
// integer linear combination of products of a few named parameters
// (never a fraction -- every structural building block below has pure
// +-1 coefficients), so a monomial is a sorted list of parameter names
// and a coefficient an exact `long`, with no floating-point rendering
// to worry about. Each type's Theta(B) is derived from the transfer
// function of its K-period state space (see buildThetaNA/AA/DA below;
// DA: Theta(B)=H(B)*prod(Si(B))+sum_i seasonal_i*R(B)*prod(Sj(B), j!=i),
// H(B)=c*R(B)+level+damp*(slope-level)*B, c=1-level-sum(seasonal_i),
// R(B)=(1-B)(1-damp*B); Si(B)=1-B^mi) and reduces, at K=1, to the
// single-period state-space numerator, coefficient for coefficient. The
// common factors with the denominator are then divided out (see
// commonAndLcmFactors).
using Monomial = std::vector<std::string>;
using CoefMap = std::map<Monomial, long long>;
using SymPoly = std::vector<CoefMap>; // index i = coefficient of B^i

Monomial monomialMul(const Monomial &a, const Monomial &b) {
  Monomial r = a;
  r.insert(r.end(), b.begin(), b.end());
  std::sort(r.begin(), r.end());
  return r;
}

CoefMap coefConst(long long c) {
  if (c == 0) return {};
  return CoefMap{{Monomial{}, c}};
}
CoefMap coefParam(const std::string &name) { return CoefMap{{Monomial{name}, 1}}; }

CoefMap coefAdd(const CoefMap &a, const CoefMap &b) {
  CoefMap r = a;
  for (auto &kv : b) {
    auto it = r.find(kv.first);
    if (it == r.end()) r[kv.first] = kv.second;
    else {
      it->second += kv.second;
      if (it->second == 0) r.erase(it);
    }
  }
  return r;
}
CoefMap coefNeg(const CoefMap &a) {
  CoefMap r;
  for (auto &kv : a) r[kv.first] = -kv.second;
  return r;
}
CoefMap coefSub(const CoefMap &a, const CoefMap &b) { return coefAdd(a, coefNeg(b)); }
CoefMap coefMul(const CoefMap &a, const CoefMap &b) {
  CoefMap r;
  for (auto &ka : a)
    for (auto &kb : b) {
      Monomial m = monomialMul(ka.first, kb.first);
      auto it = r.find(m);
      long long v = ka.second * kb.second;
      if (it == r.end()) r[m] = v;
      else {
        it->second += v;
        if (it->second == 0) r.erase(it);
      }
    }
  return r;
}

// modelspec.cpp numbers DSL parameters by first textual appearance, but
// CoefMap/Monomial are keyed for correct *arithmetic* (std::map, sorted
// alphabetically by name) -- rendering coefficients in that same
// alphabetical order would silently scramble the first-appearance
// parameter order callers rely on (esInitialPar0General's own
// level/slope/damp/seasonal<i> ordering, ETSResult::par's meaning, any
// caller-supplied par0/bounds by position). `order` gives each
// parameter's intended rank; renderCoef sorts monomials by their
// lowest-ranked name before printing (ties within a term don't matter --
// only which name is the *first* to ever appear in the whole string
// does), so the rendered string's first-appearance order matches
// `order` regardless of CoefMap's internal key order.
std::string renderCoef(const CoefMap &c, const std::map<std::string, int> &order) {
  if (c.empty()) return "0";
  auto rank = [&](const Monomial &m) {
    int best = (int)order.size();
    for (auto &name : m) {
      auto it = order.find(name);
      int r = it == order.end() ? (int)order.size() : it->second;
      if (r < best) best = r;
    }
    return best;
  };
  std::vector<std::pair<Monomial, long long>> terms(c.begin(), c.end());
  std::stable_sort(terms.begin(), terms.end(), [&](const auto &a, const auto &b) { return rank(a.first) < rank(b.first); });

  std::ostringstream out;
  bool first = true;
  for (auto &kv : terms) {
    long long coef = kv.second;
    if (coef == 0) continue;
    // Names within one monomial are also sorted by priority before
    // printing (Monomial's own storage order is alphabetical, for
    // correct arithmetic merging -- see monomialMul -- not the order
    // they should first appear in the rendered string: "damp*slope"
    // would otherwise introduce "damp" before "slope" even when `order`
    // ranks slope first, since both names are new to the string at
    // that same term).
    Monomial m = kv.first;
    std::stable_sort(m.begin(), m.end(), [&](const std::string &a, const std::string &b) {
      auto ia = order.find(a), ib = order.find(b);
      int ra = ia == order.end() ? (int)order.size() : ia->second;
      int rb = ib == order.end() ? (int)order.size() : ib->second;
      return ra < rb;
    });
    out << (coef < 0 ? "-" : (first ? "" : "+"));
    long long a = coef < 0 ? -coef : coef;
    bool needStar = false;
    if (m.empty() || a != 1) {
      out << a;
      needStar = true;
    }
    for (auto &name : m) {
      if (needStar) out << "*";
      out << name;
      needStar = true;
    }
    first = false;
  }
  std::string s = out.str();
  return s.empty() ? "0" : s;
}

SymPoly symConstPoly(long long c) {
  SymPoly p(1);
  p[0] = coefConst(c);
  return p;
}
SymPoly symBPoly() { // the polynomial "B" itself (0 + 1*B)
  SymPoly p(2);
  p[1] = coefConst(1);
  return p;
}
SymPoly symAdd(const SymPoly &a, const SymPoly &b) {
  SymPoly r(std::max(a.size(), b.size()));
  for (size_t i = 0; i < a.size(); ++i) r[i] = coefAdd(r[i], a[i]);
  for (size_t i = 0; i < b.size(); ++i) r[i] = coefAdd(r[i], b[i]);
  return r;
}
SymPoly symMulCoef(const SymPoly &a, const CoefMap &s) {
  SymPoly r(a.size());
  for (size_t i = 0; i < a.size(); ++i) r[i] = coefMul(a[i], s);
  return r;
}
SymPoly symMul(const SymPoly &a, const SymPoly &b) {
  if (a.empty() || b.empty()) return {};
  SymPoly r(a.size() + b.size() - 1);
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i].empty()) continue;
    for (size_t j = 0; j < b.size(); ++j) {
      if (b[j].empty()) continue;
      r[i + j] = coefAdd(r[i + j], coefMul(a[i], b[j]));
    }
  }
  return r;
}
// Si(B) = 1 - B^m
SymPoly seasonalDiffPoly(int m) {
  SymPoly p(m + 1);
  p[0] = coefConst(1);
  p[m] = coefConst(-1);
  return p;
}
// Ui(B) = 1 + B + ... + B^(m-1) = Si(B)/(1-B)
SymPoly seasonalSumPoly(int m) {
  SymPoly p(m);
  for (int k = 0; k < m; ++k) p[k] = coefConst(1);
  return p;
}

SymPoly symBPowPoly(int k) { // the polynomial "B^k" itself
  SymPoly p(k + 1);
  p[k] = coefConst(1);
  return p;
}

// --- Parameter-free factors common to Theta(B) and the denominator ---
//
// With a single innovation, y's reduced form is the sum of the
// components' transfer functions -- level alpha*B/(1-B), damped trend
// .../((1-B)(1-damp*B)), seasonal i gamma_i*B^mi/(1-B^mi) -- so its
// minimal denominator is the *least common multiple* of theirs, not their
// product: NA L(B), AA (1-B)*L(B), DA (1-damp*B)*L(B), with
// L(B) = lcm(1-B^m1, ..., 1-B^mK). Since 1-B^m is the product of the
// cyclotomic polynomials Phi_d(B) over d | m, L(B) is the product of
// Phi_d over every d dividing some period, once each. The product of the
// components' denominators carries the excess
//   G(B) = (1-B) * prod_d Phi_d(B)^(c_d - 1)   (NA, DA)
//   G(B) =         prod_d Phi_d(B)^(c_d - 1)   (AA),
// c_d = #{i : d | m_i} (Phi_1 = 1-B, c_1 = K), as an exact factor of
// Theta(B) for every parameter value, so the minimal numerator is
// Theta(B)/G(B). With one period G is (1-B) for NA/DA and 1 for AA; with
// nested periods (e.g. 24 and 168) L is just 1-B^168.
using IntPoly = std::vector<long long>; // index i = coefficient of B^i, constant term 1 throughout

IntPoly ipolyMul(const IntPoly &a, const IntPoly &b) {
  IntPoly r(a.size() + b.size() - 1, 0);
  for (size_t i = 0; i < a.size(); ++i)
    for (size_t j = 0; j < b.size(); ++j) r[i + j] += a[i] * b[j];
  return r;
}

// Exact division by g (g[0] == 1); throws if the remainder isn't 0.
IntPoly ipolyDivExact(const IntPoly &p, const IntPoly &g) {
  if (g.size() > p.size()) throw std::logic_error("modelETS: internal error, polynomial division degree");
  IntPoly q(p.size() - g.size() + 1, 0);
  for (size_t k = 0; k < p.size(); ++k) {
    long long v = p[k];
    for (size_t j = 1; j < g.size() && j <= k; ++j)
      if (k - j < q.size()) v -= g[j] * q[k - j];
    if (k < q.size()) q[k] = v;
    else if (v != 0) throw std::logic_error("modelETS: internal error, inexact polynomial division");
  }
  return q;
}

// Phi_n(B), normalized to constant term 1 (Phi_1 = 1-B).
IntPoly cyclotomic(int n) {
  static std::map<int, IntPoly> cache;
  auto it = cache.find(n);
  if (it != cache.end()) return it->second;
  IntPoly p(n + 1, 0);
  p[0] = 1;
  p[n] = -1; // 1 - B^n = prod_{d | n} Phi_d
  for (int d = 1; d < n; ++d)
    if (n % d == 0) p = ipolyDivExact(p, cyclotomic(d));
  cache[n] = p;
  return p;
}

// Exact division of a symbolic polynomial by an integer one (g[0] == 1);
// throws if the remainder isn't identically 0.
SymPoly symDivExact(const SymPoly &p, const IntPoly &g) {
  if (g.size() > p.size()) throw std::logic_error("modelETS: internal error, polynomial division degree");
  SymPoly q(p.size() - g.size() + 1);
  for (size_t k = 0; k < p.size(); ++k) {
    CoefMap v = p[k];
    for (size_t j = 1; j < g.size() && j <= k; ++j)
      if (k - j < q.size() && g[j] != 0) v = coefSub(v, coefMul(q[k - j], coefConst(g[j])));
    if (k < q.size()) q[k] = v;
    else if (!v.empty()) throw std::logic_error("modelETS: internal error, inexact polynomial division");
  }
  return q;
}

// "(1-B4)", "(1+B2+B4+B6+B8)", ... (DSL syntax; constant term 1).
std::string renderIntPoly(const IntPoly &p) {
  std::ostringstream m;
  m << "(1";
  for (size_t k = 1; k < p.size(); ++k) {
    if (p[k] == 0) continue;
    m << (p[k] < 0 ? "-" : "+");
    long long a = p[k] < 0 ? -p[k] : p[k];
    if (a != 1) m << a << "*";
    m << "B";
    if (k > 1) m << k;
  }
  m << ")";
  return m.str();
}

// G(B) above, and L(B) as DSL factors: periods from the largest down,
// each contributing the Phi_d not yet present -- the largest as
// "(1-B^mK)", a period dividing a larger one nothing (so 24 and 168 give
// just "(1-B168)"), 7 next to 365 "(1+B+...+B6)".
void commonAndLcmFactors(const std::vector<int> &periods, bool extraUnitRoot, IntPoly &G, std::string &lcm) {
  std::map<int, int> count; // c_d
  for (int m : periods)
    for (int d = 1; d <= m; ++d)
      if (m % d == 0) ++count[d];
  G = IntPoly{1};
  if (extraUnitRoot) G = ipolyMul(G, cyclotomic(1));
  for (auto &kv : count)
    for (int r = 1; r < kv.second; ++r) G = ipolyMul(G, cyclotomic(kv.first));

  std::ostringstream out;
  std::map<int, bool> present;
  for (auto pit = periods.rbegin(); pit != periods.rend(); ++pit) {
    int m = *pit;
    IntPoly part{1};
    for (int d = 1; d <= m; ++d)
      if (m % d == 0 && !present[d]) {
        part = ipolyMul(part, cyclotomic(d));
        present[d] = true;
      }
    if (part.size() > 1) out << renderIntPoly(part);
  }
  lcm = out.str();
}

SymPoly buildThetaNA(const std::vector<int> &periods) {
  // Theta(B) = H(B)*prod(Si(B)) + sum_i seasonal_i*B^mi*R(B)*prod(Sj(B), j!=i),
  // H(B)=1+(level-1)*B, R(B)=1-B.
  SymPoly H(2);
  H[0] = coefConst(1);
  H[1] = coefAdd(coefParam("level"), coefConst(-1));
  SymPoly R(2);
  R[0] = coefConst(1);
  R[1] = coefConst(-1);
  std::vector<SymPoly> S;
  SymPoly prodS = symConstPoly(1);
  for (int m : periods) {
    S.push_back(seasonalDiffPoly(m));
    prodS = symMul(prodS, S.back());
  }
  SymPoly theta = symMul(H, prodS);
  for (size_t i = 0; i < periods.size(); ++i) {
    SymPoly prodOthers = symConstPoly(1);
    for (size_t j = 0; j < S.size(); ++j)
      if (j != i) prodOthers = symMul(prodOthers, S[j]);
    SymPoly term = symMul(symBPowPoly(periods[i]), symMul(R, prodOthers));
    theta = symAdd(theta, symMulCoef(term, coefParam("seasonal" + std::to_string(i + 1))));
  }
  return theta;
}

SymPoly buildThetaDA(const std::vector<int> &periods) {
  CoefMap c = coefSub(coefConst(1), coefParam("level"));
  for (size_t i = 0; i < periods.size(); ++i) c = coefSub(c, coefParam("seasonal" + std::to_string(i + 1)));
  SymPoly R(3);
  R[0] = coefConst(1);
  R[1] = coefSub(coefConst(-1), coefParam("damp"));
  R[2] = coefParam("damp");
  SymPoly H = symMulCoef(R, c);
  H[0] = coefAdd(H[0], coefParam("level"));
  H[1] = coefAdd(H[1], coefSub(coefMul(coefParam("damp"), coefParam("slope")), coefMul(coefParam("damp"), coefParam("level"))));

  std::vector<SymPoly> S;
  SymPoly prodS = symConstPoly(1);
  for (int m : periods) {
    S.push_back(seasonalDiffPoly(m));
    prodS = symMul(prodS, S.back());
  }
  SymPoly theta = symMul(H, prodS);
  for (size_t i = 0; i < periods.size(); ++i) {
    SymPoly prodOthers = symConstPoly(1);
    for (size_t j = 0; j < S.size(); ++j)
      if (j != i) prodOthers = symMul(prodOthers, S[j]);
    SymPoly term = symMul(R, prodOthers);
    theta = symAdd(theta, symMulCoef(term, coefParam("seasonal" + std::to_string(i + 1))));
  }
  return theta;
}

// Theta(B) = [1+(level-1)*B]*prod(Si(B)) + slope*B*U0(B)*prod(Si(B), i!=0)
//            + sum_i seasonal_i*B^mi*R(B)*prod(Sj(B), j!=i),
// R(B)=1-B, Si(B)=1-B^mi, U0(B)=1+B+...+B^(m0-1)=S0(B)/R(B). Derived from
// AA's own state-space transfer function: unlike NA/DA, AA's raw
// state-space transfer function and its minimal (lowest-terms) reduced
// form share a genuine common factor of exactly one R(B)=(1-B) (the
// well-known undamped-trend ETS-to-ARIMA boundary quirk, also present
// in the K=1 string); the slope term's "U0"
// factor is exactly what's left over after that one shared (1-B)
// cancels against one of the Si(B) factors -- verified algebraically
// that the choice of *which* Si(B) absorbs it doesn't matter
// (Ui(B)*prod(Sj,j!=i) is the same polynomial for every i, since
// Ui(B)*Sk(B) = (1-B)*Ui(B)*Uk(B) = Uk(B)*Si(B) for any i!=k), and
// confirmed to reduce exactly to AA's K=1 string, and to the
// state space directly, across several (m1,...,mK) combinations.
SymPoly buildThetaAA(const std::vector<int> &periods) {
  SymPoly H(2);
  H[0] = coefConst(1);
  H[1] = coefAdd(coefParam("level"), coefConst(-1));
  SymPoly R(2);
  R[0] = coefConst(1);
  R[1] = coefConst(-1);
  std::vector<SymPoly> S;
  SymPoly prodS = symConstPoly(1);
  for (int m : periods) {
    S.push_back(seasonalDiffPoly(m));
    prodS = symMul(prodS, S.back());
  }
  SymPoly theta = symMul(H, prodS);

  SymPoly prodExceptFirst = symConstPoly(1);
  for (size_t j = 1; j < S.size(); ++j) prodExceptFirst = symMul(prodExceptFirst, S[j]);
  SymPoly slopeTerm = symMul(symBPoly(), symMul(seasonalSumPoly(periods[0]), prodExceptFirst));
  theta = symAdd(theta, symMulCoef(slopeTerm, coefParam("slope")));

  for (size_t i = 0; i < periods.size(); ++i) {
    SymPoly prodOthers = symConstPoly(1);
    for (size_t j = 0; j < S.size(); ++j)
      if (j != i) prodOthers = symMul(prodOthers, S[j]);
    SymPoly term = symMul(symBPowPoly(periods[i]), symMul(R, prodOthers));
    theta = symAdd(theta, symMulCoef(term, coefParam("seasonal" + std::to_string(i + 1))));
  }
  return theta;
}

std::string renderNumerator(const SymPoly &theta, const std::map<std::string, int> &order) {
  // By construction Theta(0) is always exactly the constant 1 (for every
  // type, any K): a defensive check, not a
  // normalization -- a future edit that breaks this invariant should
  // throw here rather than silently emit a malformed model.
  if (theta.empty() || theta[0].size() != 1 || theta[0].count(Monomial{}) == 0 || theta[0].at(Monomial{}) != 1)
    throw std::logic_error("modelETS: internal error building the multi-seasonal reduced form (Theta(0) != 1)");
  std::ostringstream m;
  m << "(1";
  for (size_t p = 1; p < theta.size(); ++p) {
    if (theta[p].empty()) continue;
    m << "+(" << renderCoef(theta[p], order) << ")*B";
    if (p > 1) m << p;
  }
  m << ")";
  return m.str();
}

// Builds the reduced-form DSL string for ModelETSOptions::seasonalPeriods
// with 2+ periods (increasing order) -- see the derivation comment above
// buildThetaNA/DA -- in minimal form: Theta(B) and the components'
// denominators share the parameter-free factor G(B) (see
// commonAndLcmFactors), which is divided out. `order` fixes the DSL's
// first-appearance parameter order (hence ETSResult::par's own order) to
// level[, slope, damp], seasonal1..K -- see renderCoef's own comment for
// why this needs to be forced rather than left to fall out of the
// symbolic engine's internal bookkeeping. (Dividing by G keeps it: each
// quotient coefficient q_k depends only on Theta's coefficients up to
// lag k, with Theta_k itself entering with weight 1.)
std::string buildReducedFormStringGeneral(ETSType type, const std::vector<int> &periods) {
  if (periods.size() < 2)
    throw std::invalid_argument("modelETS: buildReducedFormStringGeneral needs 2+ periods");
  SymPoly theta;
  std::string trendDenom;
  std::map<std::string, int> order;
  int rank = 0;
  order["level"] = rank++;
  if (type == ETSType::NA) {
    theta = buildThetaNA(periods);
  } else if (type == ETSType::AA) {
    order["slope"] = rank++;
    theta = buildThetaAA(periods);
    trendDenom = "(1-B)";
  } else if (type == ETSType::DA) {
    order["slope"] = rank++;
    order["damp"] = rank++;
    theta = buildThetaDA(periods);
    trendDenom = "(1-damp*B)";
  } else {
    throw std::invalid_argument(
        "modelETS: seasonalPeriods with 2+ periods is only implemented for the NA, AA and DA types");
  }
  for (size_t i = 0; i < periods.size(); ++i) order["seasonal" + std::to_string(i + 1)] = rank++;
  IntPoly G;
  std::string lcm;
  commonAndLcmFactors(periods, type != ETSType::AA, G, lcm);
  return renderNumerator(symDivExact(theta, G), order) + "/" + trendDenom + lcm;
}

vec esInitialPar0General(ETSType type, int K) {
  if (type == ETSType::NA) {
    vec p(1 + K);
    p(0) = 0.5;
    for (int i = 0; i < K; ++i) p(1 + i) = 0.1;
    return p;
  }
  if (type == ETSType::AA) {
    vec p(2 + K);
    p(0) = 0.5;
    p(1) = 0.1;
    for (int i = 0; i < K; ++i) p(2 + i) = 0.1;
    return p;
  }
  vec p(3 + K);
  p(0) = 0.5;
  p(1) = 0.1;
  p(2) = 0.9; // damp
  for (int i = 0; i < K; ++i) p(3 + i) = 0.1;
  return p;
}

// Starting values for the reduced-form estimation, per ES type -- always used (regardless of any caller-
// supplied par0) unless the caller asks to skip estimation entirely.
// These matter: the reduced-form likelihood surface has more than one
// local optimum (confirmed empirically -- starting from modelTF0's own
// generic default, -0.1 for every parameter, converges to a spurious
// non-invertible solution instead of the textbook ETS fit), so this
// starting point is necessary, not cosmetic.
vec esInitialPar0(ETSType type) {
  switch (type) {
    case ETSType::NN: return vec{0.5};
    case ETSType::AN: return vec{0.5, 0.1};
    case ETSType::DN: return vec{0.5, 0.1, 0.9};
    case ETSType::NA: return vec{0.5, 0.1};
    case ETSType::AA: return vec{0.5, 0.1, 0.1};
    case ETSType::DA: return vec{0.5, 0.1, 0.9, 0.1};
  }
  return vec{0.5};
}

// --- ETSBounds::Usual support (see modelets.h) ---

// Which ES parameter each leading slot of `par` is, in their
// first-appearance order in the reduced form: level[, slope][, damp],
// seasonal (one period) or seasonal1..K (several).
enum class ESRole { Level, Slope, Damp, Seasonal };

struct ESSlot {
  ESRole role;
  std::string name; // natural-scale parameter name in the reduced form
};

// K = 0: a single seasonal period (parameter "seasonal"); K >= 2: one
// "seasonal<i>" per period.
std::vector<ESSlot> esSlots(ETSType type, int K) {
  std::vector<ESSlot> v{{ESRole::Level, "level"}};
  if (type == ETSType::AN || type == ETSType::DN || type == ETSType::AA || type == ETSType::DA)
    v.push_back({ESRole::Slope, "slope"});
  if (type == ETSType::DN || type == ETSType::DA) v.push_back({ESRole::Damp, "damp"});
  if (type == ETSType::NA || type == ETSType::AA || type == ETSType::DA) {
    if (K == 0) v.push_back({ESRole::Seasonal, "seasonal"});
    for (int i = 1; i <= K; ++i) v.push_back({ESRole::Seasonal, "seasonal" + std::to_string(i)});
  }
  return v;
}

// The optimizer's (bounded-parameterization) name for a slot.
std::string esBoundedName(const ESSlot &sl) {
  return (sl.role == ESRole::Slope || sl.role == ESRole::Seasonal) ? sl.name + "_r" : sl.name;
}

const double kEsBoundEps = 1e-4;

// Box of the optimizer's own (bounded-parameterization) coordinate for
// each role: level, slope/level and each seasonal's share (see
// boundedReducedForm) in [eps, 1-eps]; damp in the usual [0.8, 0.98].
void esRoleBox(ESRole r, double &lo, double &hi) {
  if (r == ESRole::Damp) {
    lo = 0.8;
    hi = 0.98;
  } else {
    lo = kEsBoundEps;
    hi = 1.0 - kEsBoundEps;
  }
}

// Replaces whole-identifier occurrences of `word` in `s` by `by`.
std::string replaceIdentifier(const std::string &s, const std::string &word, const std::string &by) {
  auto isId = [](char c) { return std::isalnum((unsigned char)c) || c == '_' || c == '.'; };
  std::string out;
  size_t i = 0;
  while (i < s.size()) {
    bool hit = s.compare(i, word.size(), word) == 0 && (i == 0 || !isId(s[i - 1])) &&
               (i + word.size() == s.size() || !isId(s[i + word.size()]));
    if (hit) {
      out += by;
      i += word.size();
    } else {
      out += s[i++];
    }
  }
  return out;
}

// The reduced form `natural` on the bounded parameterization:
// slope = level*slope_r and, for the seasonal parameters in slot order,
// "stick-breaking" shares of what is left of 1-level:
//   seasonal_1 = (1-level)*r_1,
//   seasonal_i = (1-level)*(1-r_1)*...*(1-r_{i-1})*r_i,
// so each r_i in (0,1) gives exactly seasonal_i > 0 and
// seasonal_1+...+seasonal_K = (1-level)*(1-prod(1-r_i)) < 1-level. With a
// single seasonal parameter this is seasonal = (1-level)*seasonal_r.
// First-appearance order is unchanged (level, slope_r, [damp],
// seasonal*_r...): each r_j enters only through seasonal_i with i >= j,
// and the seasonal parameters first appear in slot order (checked by the
// caller).
std::string boundedReducedForm(const std::string &natural, const std::vector<ESSlot> &slots) {
  std::string m = natural;
  std::string earlier; // "*(1-r_1)*...*(1-r_{i-1})"
  for (const ESSlot &sl : slots) {
    if (sl.role == ESRole::Slope) {
      m = replaceIdentifier(m, sl.name, "(level*" + esBoundedName(sl) + ")");
    } else if (sl.role == ESRole::Seasonal) {
      m = replaceIdentifier(m, sl.name, "((1-level)" + earlier + "*" + esBoundedName(sl) + ")");
      earlier += "*(1-" + esBoundedName(sl) + ")";
    }
  }
  return m;
}

// Natural ES values (slot order) -> the optimizer's coordinates, clamped
// into their boxes (the inverse of boundedReducedForm's mapping). Level is
// always slot 0.
vec esNaturalToBounded(const std::vector<ESSlot> &slots, const vec &nat) {
  vec f(slots.size());
  double lo, hi;
  esRoleBox(ESRole::Level, lo, hi);
  double L = std::min(std::max(nat(0), lo), hi);
  double rest = 1.0 - L; // 1-level minus the seasonal parameters so far
  for (size_t i = 0; i < slots.size(); ++i) {
    double v = nat(i);
    if (slots[i].role == ESRole::Level) v = L;
    else if (slots[i].role == ESRole::Slope) v = nat(i) / L;
    else if (slots[i].role == ESRole::Seasonal) v = nat(i) / rest;
    esRoleBox(slots[i].role, lo, hi);
    f(i) = std::min(std::max(v, lo), hi);
    if (slots[i].role == ESRole::Seasonal) rest *= 1.0 - f(i);
  }
  return f;
}

// The optimizer's coordinates `f` (slot order first, then any further
// parameters, unchanged) -> natural values, and the Jacobian
// d(natural)/d(f) for the delta method.
void esBoundedToNatural(const std::vector<ESSlot> &slots, const vec &f, vec &nat, mat &J) {
  arma::uword n = f.n_elem;
  nat = f;
  J = arma::eye(n, n);
  double L = f(0);
  double P = 1.0;                          // prod (1 - r_j) over earlier seasonal slots
  std::vector<arma::uword> earlierSeasonal; // their positions
  for (arma::uword i = 0; i < slots.size() && i < n; ++i) {
    if (slots[i].role == ESRole::Slope) {
      nat(i) = L * f(i);
      J(i, 0) = f(i);
      J(i, i) = L;
    } else if (slots[i].role == ESRole::Seasonal) {
      double r = f(i);
      nat(i) = (1.0 - L) * P * r;
      J(i, 0) = -P * r;
      J(i, i) = (1.0 - L) * P;
      for (arma::uword j : earlierSeasonal) J(i, j) = -nat(i) / (1.0 - f(j));
      earlierSeasonal.push_back(i);
      P *= 1.0 - r;
    }
  }
}

// Rewrites the parameter rows of modelTF's report table (between the
// "PARAM" header, with the separator under it, and the next separator) for
// the natural-scale estimates, and inserts `note` (one or more
// '\n'-terminated lines) just before the separator above the header.
std::string rewriteParamTable(const std::string &table, const std::vector<std::string> &names, const vec &par,
                              const vec &se, const std::vector<bool> &onBound, const vec &grad,
                              const std::string &note) {
  size_t hdr = table.find("\nPARAM");
  if (hdr == std::string::npos) return table;
  size_t rowsStart = table.find('\n', hdr + 1);
  if (rowsStart != std::string::npos && table.compare(rowsStart + 1, 3, "---") == 0)
    rowsStart = table.find('\n', rowsStart + 1);
  size_t rowsEnd = table.find("\n---", rowsStart);
  if (rowsStart == std::string::npos || rowsEnd == std::string::npos) return table;
  // The header is rebuilt too, since the column widths follow the content.
  std::vector<std::vector<std::string>> rows = {{"PARAM", "ESTIMATE", "STERR", "T-TEST", "|GRADIENT|"}};
  for (arma::uword i = 0; i < par.n_elem && i < names.size(); ++i) {
    double g = i < grad.n_elem ? std::fabs(grad(i)) : arma::datum::nan;
    if (onBound[i]) rows.push_back({names[i], fmtFixed(par(i)), "at bound", "-", fmtFixed(g)});
    else rows.push_back({names[i], fmtFixed(par(i)), fmtFixed(se(i)), fmtFixed(std::fabs(par(i) / se(i))), fmtFixed(g)});
  }
  std::string out = table.substr(0, hdr + 1) + paramTable(rows, {10, 14, 14, 14, 14}) + table.substr(rowsEnd + 1);
  size_t sep = out.rfind("\n---", hdr - 1);
  if (sep != std::string::npos) out.insert(sep + 1, note);
  return out;
}

// --- The decomposition (ETSResult::comp) ---
//
// Through the innovations (single source of error) form, without the full
// state space:
//   yhat_t = l_{t-1} + damp*b_{t-1} + sum_i s_i,{t-m_i},  e_t = y_t - yhat_t,
//   l_t = l_{t-1} + damp*b_{t-1} + alpha*e_t,
//   b_t = damp*b_{t-1} + beta*e_t,
//   s_i,t = s_i,{t-m_i} + gamma_i*e_t
// (b = 0 without a slope; damp = 1 for an undamped one). Given the seed x0
// (l and b before the first observation, and the m_i values of each s_i in
// the cycle before it) every state is an exact function of x0 and the data:
// ADAM's eq. (5.9) (Svetunkov, "Forecasting and Analytics with ADAM"),
// with its errata corrected, gives for the lag-m block
//   v_{t+h-m} = F^(k-1) v_tau + sum_{j=1}^{k-1} F^(j-1) g e_{t+h-j*m},
//   k = ceil(h/m), tau = t+h-k*m,
// i.e. it starts from the state at the same phase in the last cycle (not
// v_t) and adds the errors at that phase (t+h-j*m, not t+m*k-j); evaluated
// step by step it is the recursion above. Its closed form makes the errors
// affine in x0, e(x0) = c + Z x0, so x0 is estimated by least squares (as in
// De Livera, Hyndman & Snyder 2011): the maximum-likelihood seed given the
// parameters, the one a diffuse Kalman smoother also finds, since with one
// source of error the smoothed states are exact functions of the seed.
//
// The error at a missing observation is not observed but still moves the
// states, so it is one more unknown: with the seed, the M missing errors
// eps minimize ||c + Z x0 + W eps||^2 + ||eps||^2 (observed errors, then the
// missing ones; all share one variance) -- the smoothed states (eps = 0
// would give the filtered ones). The irregular stays NaN there.
//
// Cost. Z'Z and Z'c (p = 1 [+1] + sum m_i columns) come from one pass of
// the recursions over p+1 columns at once (column 0: the data with a zero
// seed; column j: no data, the j-th unit seed), accumulated in blocks:
// O(n*p*K) time, O(p^2) memory. The missing errors never form columns:
// eliminating x0 leaves (I + W'PW) eps = -W'Pc, P the projection off the
// columns of Z, solved by conjugate gradients (eigenvalues >= 1), where each
// product needs two forward passes of the recursions and two of their
// adjoint, O(n*K) each; so many missing values cost O(n*K) per iteration
// and O(n + M + p^2) memory.
//
// x0 is not fully identified: a constant can move from the level to any
// seasonal and, for two periods with gcd g > 1, a g-periodic pattern from
// one seasonal to the other, leaving every error unchanged. The
// minimum-norm solution (on scaled columns) is put on this convention: each
// seasonal sums to zero over its period and has no pattern it shares with a
// smaller period (that part belongs to the smaller period's component). It
// only changes how level and seasonals split, never their sum.

struct InnovationsResult {
  vec level;      // N, l_t
  mat seasonal;   // N x K, s_i,t
  vec irregular;  // N, y_t - l_t - sum_i s_i,t (NaN where y_t is missing)
};

// The recursions of one ES model over the time points of z (NaN = missing).
// Inputs: the seed x0 (l, [b,] then one cycle of each seasonal, slot k of
// s_i being its value at the times congruent to k mod m_i), the errors at
// the missing time points, and optionally the data.
class InnovationsRecursion {
 public:
  InnovationsRecursion(const vec &z, double alpha, double beta, double damp, bool hasTrend, const vec &gammas,
                       const std::vector<int> &periods)
      : z_(z), alpha_(alpha), beta_(beta), phi_(hasTrend ? damp : 0.0), hasTrend_(hasTrend), gammas_(gammas),
        N_(z.n_elem), K_(periods.size()), off_(periods.size()), m_(periods.size()), missPos_(z.n_elem, 0) {
    p_ = hasTrend ? 2 : 1;
    for (arma::uword i = 0; i < K_; ++i) {
      off_[i] = p_;
      m_[i] = (arma::uword)periods[i];
      p_ += m_[i];
    }
    for (arma::uword t = 0; t < N_; ++t)
      if (!std::isfinite(z(t))) missPos_[t] = M_++;
  }

  arma::uword nSeed() const { return p_; }
  arma::uword nMissing() const { return M_; }
  bool observed(arma::uword t) const { return std::isfinite(z_(t)); }

  // The errors at the observed time points (0 at the missing ones).
  vec forward(const vec &x0, const vec &eMiss, bool withData) const {
    vec e(N_, arma::fill::zeros);
    run(x0, eMiss, withData, [&](arma::uword t, double et, double, const std::vector<vec> &) {
      if (observed(t)) e(t) = et;
    });
    return e;
  }

  // The states, with the data.
  InnovationsResult states(const vec &x0, const vec &eMiss) const {
    InnovationsResult r;
    r.level.set_size(N_);
    r.seasonal.set_size(N_, K_);
    r.irregular.set_size(N_);
    run(x0, eMiss, true, [&](arma::uword t, double, double l, const std::vector<vec> &S) {
      double sumS = 0.0;
      for (arma::uword i = 0; i < K_; ++i) {
        r.seasonal(t, i) = S[i](t % m_[i]);
        sumS += r.seasonal(t, i);
      }
      r.level(t) = l;
      r.irregular(t) = observed(t) ? z_(t) - l - sumS : arma::datum::nan;
    });
    return r;
  }

  // Transpose of forward() without the data: the gradient of
  // sum_{observed t} w_t*e_t with respect to the seed and the missing errors.
  void adjoint(const vec &w, vec &gSeed, vec &gMiss) const {
    double lamL = 0.0, lamB = 0.0;
    std::vector<vec> lamS(K_);
    for (arma::uword i = 0; i < K_; ++i) lamS[i].zeros(m_[i]);
    gMiss.zeros(M_);
    for (arma::uword t = N_; t-- > 0;) {
      // adjoint of e_t, through the updates of step t and its own output
      double eBar = alpha_ * lamL + beta_ * lamB;
      for (arma::uword i = 0; i < K_; ++i) eBar += gammas_(i) * lamS[i](t % m_[i]);
      double newB = phi_ * (lamL + lamB);
      if (observed(t)) {
        // e_t = y_t - (l + damp*b + sum_i s_i)
        eBar += w(t);
        lamL -= eBar;
        newB -= phi_ * eBar;
        for (arma::uword i = 0; i < K_; ++i) lamS[i](t % m_[i]) -= eBar;
      } else {
        gMiss(missPos_[t]) = eBar;
      }
      lamB = hasTrend_ ? newB : 0.0;
    }
    gSeed.zeros(p_);
    gSeed(0) = lamL;
    if (hasTrend_) gSeed(1) = lamB;
    for (arma::uword i = 0; i < K_; ++i) gSeed.subvec(off_[i], off_[i] + m_[i] - 1) = lamS[i];
  }

  // A = Z'Z and g = Z'c (c = forward(0, 0, true), Z x0 = forward(x0, 0,
  // false)), by one pass over p+1 columns.
  void seedGram(mat &A, vec &g) const {
    const arma::uword nc = p_ + 1;
    vec lev(nc, arma::fill::zeros), slo(nc, arma::fill::zeros);
    lev(1) = 1.0;
    if (hasTrend_) slo(2) = 1.0;
    std::vector<mat> S(K_);
    for (arma::uword i = 0; i < K_; ++i) {
      S[i].zeros(nc, m_[i]);
      for (arma::uword k = 0; k < m_[i]; ++k) S[i](1 + off_[i] + k, k) = 1.0;
    }
    mat G(nc, nc, arma::fill::zeros);
    const arma::uword blockSize = 256;
    mat buf(nc, blockSize);
    arma::uword nb = 0;
    vec e(nc);
    for (arma::uword t = 0; t < N_; ++t) {
      if (observed(t)) {
        e = -(lev + phi_ * slo);
        for (arma::uword i = 0; i < K_; ++i) e -= S[i].col(t % m_[i]);
        e(0) += z_(t);
        buf.col(nb++) = e;
        if (nb == blockSize) {
          G += buf * buf.t();
          nb = 0;
        }
      } else {
        e.zeros(); // the missing errors enter separately (eMiss)
      }
      lev += phi_ * slo + alpha_ * e;
      if (hasTrend_) slo = phi_ * slo + beta_ * e;
      for (arma::uword i = 0; i < K_; ++i) S[i].col(t % m_[i]) += gammas_(i) * e;
    }
    if (nb > 0) G += buf.cols(0, nb - 1) * buf.cols(0, nb - 1).t();
    A = G.submat(1, 1, p_, p_);
    g = G.submat(1, 0, p_, 0);
  }

  // The identification convention above, applied to a seed (largest period
  // first, so that every shared pattern ends up in the smallest period that
  // has it; the projections onto different g-periodic patterns commute,
  // being spanned by Fourier harmonics).
  void normalizeSeed(vec &x0, const std::vector<int> &periods) const {
    for (arma::uword j = K_; j-- > 1;) {
      for (arma::uword i = 0; i < j; ++i) {
        arma::uword gg = (arma::uword)std::gcd(periods[i], periods[j]);
        vec P(gg, arma::fill::zeros);
        for (arma::uword k = 0; k < m_[j]; ++k) P(k % gg) += x0(off_[j] + k);
        P /= (double)(m_[j] / gg);
        for (arma::uword k = 0; k < m_[j]; ++k) x0(off_[j] + k) -= P(k % gg);
        for (arma::uword k = 0; k < m_[i]; ++k) x0(off_[i] + k) += P(k % gg);
      }
    }
    if (K_ > 0) {
      double c = arma::mean(x0.subvec(off_[0], off_[0] + m_[0] - 1));
      x0.subvec(off_[0], off_[0] + m_[0] - 1) -= c;
      x0(0) += c;
    }
  }

 private:
  // One pass of the recursions; visit(t, e_t, l_t, s) after each step's
  // update (s[i](t % m_i) is then s_i,t).
  template <class Visit>
  void run(const vec &x0, const vec &eMiss, bool withData, Visit visit) const {
    double l = x0(0), b = hasTrend_ ? x0(1) : 0.0;
    std::vector<vec> S(K_);
    for (arma::uword i = 0; i < K_; ++i) S[i] = x0.subvec(off_[i], off_[i] + m_[i] - 1);
    for (arma::uword t = 0; t < N_; ++t) {
      double pred = l + phi_ * b;
      for (arma::uword i = 0; i < K_; ++i) pred += S[i](t % m_[i]);
      double et = observed(t) ? (withData ? z_(t) : 0.0) - pred : eMiss(missPos_[t]);
      l += phi_ * b + alpha_ * et;
      if (hasTrend_) b = phi_ * b + beta_ * et;
      for (arma::uword i = 0; i < K_; ++i) S[i](t % m_[i]) += gammas_(i) * et;
      visit(t, et, l, S);
    }
  }

  const vec &z_;
  double alpha_, beta_, phi_;
  bool hasTrend_;
  vec gammas_;
  arma::uword N_, K_, p_ = 0, M_ = 0;
  std::vector<arma::uword> off_, m_, missPos_;
};

InnovationsResult innovationsDecompose(const vec &z, double alpha, double beta, double damp, bool hasTrend,
                                       const vec &gammas, const std::vector<int> &periods) {
  InnovationsRecursion rec(z, alpha, beta, damp, hasTrend, gammas, periods);
  const arma::uword p = rec.nSeed(), M = rec.nMissing();

  // A generalized inverse of A = Z'Z: minimum norm on unit-diagonal scaling
  // (the slope's column grows like t), eigenvalues below 1e-10 of the
  // largest taken as 0.
  mat A;
  vec g;
  rec.seedGram(A, g);
  vec d = arma::sqrt(A.diag());
  d.transform([](double v) { return (v > 0 && std::isfinite(v)) ? v : 1.0; });
  mat As = A;
  As.each_col() /= d;
  As.each_row() /= d.t();
  vec lam;
  mat V;
  bool okEig = arma::eig_sym(lam, V, arma::symmatu(As)) && lam.n_elem > 0 && lam.max() > 0;
  vec lamInv(p, arma::fill::zeros);
  if (okEig)
    for (arma::uword j = 0; j < p; ++j)
      if (lam(j) > 1e-10 * lam.max()) lamInv(j) = 1.0 / lam(j);
  auto Ainv = [&](const vec &v) -> vec {
    if (!okEig) return vec(p, arma::fill::zeros);
    return vec((V * (lamInv % (V.t() * (v / d)))) / d);
  };

  // The missing errors, by conjugate gradients on (I + W'PW) eps = -W'Pc,
  // with Pv = v + Z x, x = -Ainv(Z'v).
  vec eps(M, arma::fill::zeros);
  vec zeroSeed(p, arma::fill::zeros), zeroMiss(M, arma::fill::zeros), gs, gm;
  if (M > 0) {
    auto op = [&](const vec &v) -> vec {
      rec.adjoint(rec.forward(zeroSeed, v, false), gs, gm);
      rec.adjoint(rec.forward(-Ainv(gs), v, false), gs, gm);
      return gm + v;
    };
    rec.adjoint(rec.forward(-Ainv(g), zeroMiss, true), gs, gm);
    vec r = -gm;
    double rhsNorm = arma::norm(r);
    if (rhsNorm > 0) {
      vec dir = r;
      double rs = arma::dot(r, r);
      const arma::uword maxIter = 10 * M + 100;
      for (arma::uword it = 0; it < maxIter && std::sqrt(rs) > 1e-10 * rhsNorm; ++it) {
        vec Ad = op(dir);
        double step = rs / arma::dot(dir, Ad);
        eps += step * dir;
        r -= step * Ad;
        double rsNew = arma::dot(r, r);
        dir = r + (rsNew / rs) * dir;
        rs = rsNew;
      }
    }
  }

  // The seed given the missing errors: x0 = -Ainv(Z'(c + W eps)).
  rec.adjoint(rec.forward(zeroSeed, eps, true), gs, gm);
  vec x0 = -Ainv(gs);
  rec.normalizeSeed(x0, periods);
  return rec.states(x0, eps);
}

} // namespace

void etsDecompose(const vec &y, const std::string &code, const std::vector<int> &seasonalPeriods,
                  const vec &par, const mat &tfout, mat &comp, std::vector<std::string> &compNames) {
  // Type and periods resolved as modelETS() does.
  int s = 12;
  ETSType type = parseETSType(code, s);
  std::vector<int> periods = seasonalPeriods;
  std::sort(periods.begin(), periods.end());
  bool multiSeason = periods.size() > 1;
  if (periods.size() == 1) s = periods[0];
  const std::vector<ESSlot> slots = esSlots(type, multiSeason ? (int)periods.size() : 0);
  const arma::uword N = y.n_elem;
  const arma::uword Ntf = tfout.n_cols;
  if (Ntf > 0 && tfout.n_rows < N)
    throw std::invalid_argument("etsDecompose: tfout must have at least as many rows as y");
  if (par.n_elem < slots.size())
    throw std::invalid_argument("etsDecompose: par has fewer elements than the ES type has parameters");

  bool hasSeasonal = (type == ETSType::NA || type == ETSType::AA || type == ETSType::DA);
  std::vector<int> compPeriods = multiSeason ? periods : (hasSeasonal ? std::vector<int>{s} : std::vector<int>{});
  arma::uword nSeasCols = std::max<arma::uword>(1, compPeriods.size());
  compNames = {"level"};
  if (multiSeason)
    for (size_t i = 1; i <= periods.size(); ++i) compNames.push_back("seasonal" + std::to_string(i));
  else
    compNames.push_back("seasonal");
  compNames.push_back("irregular");
  for (arma::uword i = 1; i <= Ntf; ++i) compNames.push_back("input" + std::to_string(i));

  comp.zeros(N, 2 + nSeasCols + Ntf);
  if (Ntf > 0) comp.submat(0, 2 + nSeasCols, N - 1, 1 + nSeasCols + Ntf) = tfout.rows(0, N - 1);

  vec zh = y;
  if (Ntf > 0) zh -= arma::sum(tfout.rows(0, N - 1), 1);

  // The components (see innovationsDecompose()), at the fitted
  // natural-scale parameters as they are.
  double alpha = 0, beta = 0, damp = 1;
  vec gammas(compPeriods.size(), arma::fill::zeros);
  arma::uword gi = 0;
  for (size_t i = 0; i < slots.size(); ++i) {
    switch (slots[i].role) {
      case ESRole::Level: alpha = par(i); break;
      case ESRole::Slope: beta = par(i); break;
      case ESRole::Damp: damp = par(i); break;
      case ESRole::Seasonal: if (gi < gammas.n_elem) gammas(gi++) = par(i); break;
    }
  }
  bool hasTrend = type == ETSType::AN || type == ETSType::DN || type == ETSType::AA || type == ETSType::DA;
  InnovationsResult ir = innovationsDecompose(zh, alpha, beta, damp, hasTrend, gammas, compPeriods);
  comp.col(0) = ir.level;
  if (!compPeriods.empty()) comp.cols(1, compPeriods.size()) = ir.seasonal;
  comp.col(1 + nSeasCols) = ir.irregular;
}

ETSResult modelETS(const vec &y, const ModelETSOptions &opts) {
  std::vector<std::string> modelStrings = resolveModelInput(opts.model);
  if (modelStrings.empty())
    throw std::invalid_argument("modelETS: model must have at least one component (the ES type code)");

  int s = 12;
  ETSType type = parseETSType(modelStrings[0], s);
  bool bounded = opts.bounds == ETSBounds::Usual;
  // Several periods are used in increasing order, so that seasonal<i>
  // belongs to the i-th smallest period: the seasonal parameters then
  // first appear in the reduced form in index order (seasonal<i>'s
  // lowest-lag term is at B^m_i for NA/AA), which keeps par in the
  // documented level[, slope][, damp], seasonal1..K order.
  std::vector<int> periods = opts.seasonalPeriods;
  std::sort(periods.begin(), periods.end());
  if (std::adjacent_find(periods.begin(), periods.end()) != periods.end())
    throw std::invalid_argument("modelETS: seasonalPeriods must not contain repeated periods");
  bool multiSeason = periods.size() > 1;
  if (periods.size() == 1) s = periods[0];
  const std::string naturalForm =
      multiSeason ? buildReducedFormStringGeneral(type, periods) : buildReducedFormString(type, s);
  const std::vector<ESSlot> slots = esSlots(type, multiSeason ? (int)periods.size() : 0);
  std::vector<std::string> reducedForm = modelStrings;
  reducedForm[0] = bounded ? boundedReducedForm(naturalForm, slots) : naturalForm;
  {
    // Defensive: the ES parameters (bounded coordinates) must be the
    // leading parameters, in slot order (par is indexed by slot below and
    // documented in that order).
    std::vector<std::string> pn = parseModel({reducedForm[0]}).paramNames;
    bool okOrder = pn.size() == slots.size();
    for (size_t i = 0; okOrder && i < slots.size(); ++i)
      okOrder = pn[i] == (bounded ? esBoundedName(slots[i]) : slots[i].name);
    if (!okOrder)
      throw std::logic_error("modelETS: internal error, unexpected parameter order in the reduced form");
  }

  ModelTFOptions tfOpts;
  tfOpts.u = opts.u;
  tfOpts.model = reducedForm;
  tfOpts.nofs = opts.nofs;
  tfOpts.method = opts.method;
  tfOpts.outlier = opts.outlier;
  // The reduced-form estimation is always seeded from a per-type
  // starting point (esInitialPar0, never modelTF0's generic -0.1
  // default) -- necessary, not cosmetic: the reduced-form likelihood
  // surface has more than one local optimum, and starting from -0.1
  // converges to a spurious non-invertible fit instead of the textbook
  // ETS solution (confirmed empirically). A caller-supplied opts.par0
  // overrides it, same convention as modelTF's own par0.
  if (!opts.par0.is_empty()) tfOpts.par0 = opts.par0;
  else if (multiSeason) tfOpts.par0 = esInitialPar0General(type, (int)periods.size());
  else tfOpts.par0 = esInitialPar0(type);
  // With a par0 modelTF would fit EML from the seed directly; the cheap
  // conditional fit first (and EML from its optimum, with its Hessian) is
  // what a modelTF fit without par0 does. Not for the damped types: their
  // reduced-form likelihoods are multimodal, and the conditional fit moved
  // to another optimum in 6 of 16 DN/DA fits tried (mostly worse, once to
  // a degenerate one), against none of 38 for the other types (where one
  // spurious optimum was avoided and long series fit ~20% faster).
  tfOpts.conditionalFirst = type != ETSType::DN && type != ETSType::DA;
  tfOpts.optimizer = opts.optimizer;
  tfOpts.infoCriterionRefN = opts.infoCriterionRefN;
  tfOpts.report = opts.report;
  tfOpts.covariance = opts.covariance;

  TFResult tfRes;
  std::vector<std::string> atBound;
  if (!bounded) {
    tfRes = modelTF(y, tfOpts);
  } else {
    // ETSBounds::Usual (see modelets.h): fit on the bounded
    // parameterization with every ES coordinate in its box. modelTF()'s
    // active-set loop (see ModelTFOptions) holds any that ends on a bound
    // fixed there and refits from the same starting point (not warm-started
    // from the previous optimum, which leaves qnpp's Hessian approximation
    // too crude for covpar -- see modelETSauto's final refit), until no new
    // parameter reaches a bound.
    arma::uword n0 = slots.size();
    vec natStart = multiSeason ? esInitialPar0General(type, (int)periods.size()) : esInitialPar0(type);
    vec extraStart; // caller-supplied starting values beyond the ES ones (inputs)
    if (!opts.par0.is_empty()) {
      arma::uword k = std::min(n0, opts.par0.n_elem);
      natStart.subvec(0, k - 1) = opts.par0.subvec(0, k - 1);
      if (opts.par0.n_elem > n0) extraStart = opts.par0.subvec(n0, opts.par0.n_elem - 1);
    }
    vec start = esNaturalToBounded(slots, natStart);
    vec lo(n0), hi(n0);
    for (arma::uword i = 0; i < n0; ++i) esRoleBox(slots[i].role, lo(i), hi(i));
    tfOpts.lower = lo;
    tfOpts.upper = hi;
    tfOpts.par0 = extraStart.is_empty() ? start : vec(arma::join_cols(start, extraStart));
    tfRes = modelTF(y, tfOpts);

    // Back to the natural scale (see boundedReducedForm); covpar by the
    // delta method, with a fixed coordinate contributing no variance and a
    // parameter on a bound getting no standard error (NaN row/column).
    vec f = tfRes.par;
    arma::uword n = f.n_elem;
    vec nat;
    mat J;
    esBoundedToNatural(slots, f, nat, J);
    std::vector<std::string> names = parseModel(tfRes.model).paramNames;
    names.resize(n);
    std::vector<bool> onBound(n, false);
    for (arma::uword i = 0; i < n0 && i < n; ++i)
      onBound[i] = std::find(tfRes.atBound.begin(), tfRes.atBound.end(), names[i]) != tfRes.atBound.end();
    mat C = tfRes.covpar;
    if (C.n_rows == n && C.n_cols == n) {
      for (arma::uword i = 0; i < n; ++i)
        if (onBound[i]) {
          C.row(i).zeros();
          C.col(i).zeros();
        }
      C = J * C * J.t();
      for (arma::uword i = 0; i < n; ++i)
        if (onBound[i]) {
          C.row(i).fill(arma::datum::nan);
          C.col(i).fill(arma::datum::nan);
        }
    }
    tfRes.par = nat;
    tfRes.covpar = C;

    for (arma::uword i = 0; i < n0 && i < n; ++i) {
      names[i] = slots[i].name;
      if (onBound[i]) atBound.push_back(names[i]);
    }
    vec se(n, arma::fill::value(arma::datum::nan));
    if (C.n_rows == n)
      for (arma::uword i = 0; i < n; ++i) se(i) = std::sqrt(std::fabs(C(i, i)));

    std::ostringstream note;
    note << "Bounds: usual\n";
    if (!atBound.empty()) {
      note << "At bound (held fixed):";
      for (auto &nm : atBound) note << " " << nm;
      note << "\n";
    }
    tfRes.table = rewriteParamTable(tfRes.table, names, nat, se, onBound, tfRes.grad, note.str());
    // "Model:" shows the reduced form in the natural parameters, matching
    // the rows above, not the internal slope_r/seasonal*_r one.
    size_t mpos = tfRes.table.find(reducedForm[0]);
    if (mpos != std::string::npos) tfRes.table.replace(mpos, reducedForm[0].size(), naturalForm);
  }

  arma::uword N = y.n_elem;

  // e = [nanmean(e)*ones(N-size(e,1),1); e] -- pad the front with the
  // residual mean back up to length N (modelTF0's own residuals are
  // shorter, having lost presample observations to differencing).
  vec e(N, arma::fill::zeros);
  {
    double m = tfRes.e.n_elem > 0 ? nanmean(tfRes.e) : 0.0;
    arma::uword pad = N - std::min(N, tfRes.e.n_elem);
    if (pad > 0) e.subvec(0, pad - 1).fill(m);
    if (tfRes.e.n_elem > 0) e.subvec(pad, N - 1) = tfRes.e.subvec(0, std::min(N, tfRes.e.n_elem) - 1);
  }

  // The decomposition (ModelETSOptions::components).
  mat comp;
  std::vector<std::string> compNames;
  if (opts.components) etsDecompose(y, modelStrings[0], opts.seasonalPeriods, tfRes.par, tfRes.tfout, comp, compNames);

  ETSResult result;
  result.e = e;
  result.py = tfRes.py;                   // always the reduced form's (ARIMA) forecasts
  result.stdpy = tfRes.stdpy;
  result.comp = comp;
  result.compNames = compNames;
  result.tfout = tfRes.tfout;
  result.par = tfRes.par;
  result.covpar = tfRes.covpar;
  result.y0 = tfRes.y0;
  result.table = tfRes.table;
  result.AIC = tfRes.AIC;
  result.AICc = tfRes.AICc;
  result.SBC = tfRes.SBC;
  result.HQC = tfRes.HQC;
  result.obj = tfRes.obj;
  result.infoN = tfRes.infoN;
  result.convergenceFlag = tfRes.convergenceFlag;
  result.convergence = tfRes.convergence;
  result.atBound = atBound;
  {
    static const std::string from = "Transfer Function Estimation Results";
    static const std::string to = "Exponential Smoothing Estimation Results";
    size_t pos = result.table.find(from);
    if (pos != std::string::npos) result.table.replace(pos, from.size(), to);
    // An ES reduced form is routinely close to non-invertible (MA roots
    // near 1 with long periods, or a parameter on a bound), so this
    // warning is not shown for ES models.
    static const std::string warn = "WARNING: non-invertible model!!!\n";
    pos = result.table.find(warn);
    if (pos != std::string::npos) result.table.erase(pos, warn.size());
  }
  return result;
}

namespace {

double criterionValue(const ETSResult &res, InformationCriterion crit) {
  switch (crit) {
    case InformationCriterion::AIC: return res.AIC;
    case InformationCriterion::AICc: return res.AICc;
    case InformationCriterion::SBC: return res.SBC;
    case InformationCriterion::HQC: return res.HQC;
  }
  return res.AICc;
}

// modelETSauto's own list of "possible" ES models: the three non-seasonal
// shapes always, plus the three seasonal ones when at least one real
// period is given (a seasonal shape isn't a meaningful candidate without
// one).
std::vector<ETSType> applicableTypes(const std::vector<int> &seasonalPeriods) {
  std::vector<ETSType> types = {ETSType::NN, ETSType::AN, ETSType::DN};
  if (!seasonalPeriods.empty()) {
    types.push_back(ETSType::NA);
    types.push_back(ETSType::AA);
    types.push_back(ETSType::DA);
  }
  return types;
}

bool isSeasonalEtsType(ETSType type) {
  return type == ETSType::NA || type == ETSType::AA || type == ETSType::DA;
}

// The exact code ModelETSOptions::model[0] gets for this candidate: a
// single period is still spelled out as trailing digits ("AA12",
// reproducing the original single-period behavior byte for byte); 2+
// periods use the digit-less code ("AA") with the periods carried
// separately via ModelETSOptions::seasonalPeriods, the same convention
// modelETS()'s own multi-period path requires (see modelets.h).
std::string codeFor(ETSType type, const std::vector<int> &seasonalPeriods) {
  switch (type) {
    case ETSType::NN: return "NN";
    case ETSType::AN: return "AN";
    case ETSType::DN: return "DN";
    case ETSType::NA:
    case ETSType::AA:
    case ETSType::DA: {
      std::string base = type == ETSType::NA ? "NA" : (type == ETSType::AA ? "AA" : "DA");
      if (seasonalPeriods.size() == 1) return base + std::to_string(seasonalPeriods[0]);
      return base;
    }
  }
  return "NN";
}

// The natural (unrestricted-scale) reduced-form string for a candidate,
// for checkUnitRoots() -- the single-period and K>=2 forms modelETS()
// itself dispatches between (buildReducedFormString/
// buildReducedFormStringGeneral), picked the same way. Non-seasonal types
// ignore `seasonalPeriods` entirely (buildReducedFormString's `s` argument
// is unused for NN/AN/DN).
std::string naturalReducedFormFor(ETSType type, const std::vector<int> &seasonalPeriods) {
  if (isSeasonalEtsType(type) && seasonalPeriods.size() > 1)
    return buildReducedFormStringGeneral(type, seasonalPeriods);
  int s = (isSeasonalEtsType(type) && seasonalPeriods.size() == 1) ? seasonalPeriods[0] : 12;
  return buildReducedFormString(type, s);
}

} // namespace

AutoETSResult modelETSauto(const vec &y, const AutoETSOptions &opts) {
  // Same seasonalPeriods convention as modelETS() itself: sorted, no
  // repeats, so seasonal<i> (when 2+ periods are used) belongs to the
  // i-th smallest one. Periods <= 1 carry no seasonality and are dropped,
  // so {1} (or {}) leaves only the non-seasonal types, as a scalar period
  // <= 1 did before seasonalPeriods became a vector.
  std::vector<int> seasonalPeriods;
  for (int s : opts.seasonalPeriods)
    if (s > 1) seasonalPeriods.push_back(s);
  std::sort(seasonalPeriods.begin(), seasonalPeriods.end());
  if (std::adjacent_find(seasonalPeriods.begin(), seasonalPeriods.end()) != seasonalPeriods.end())
    throw std::invalid_argument("modelETSauto: seasonalPeriods must not contain repeated periods");

  // Box-Cox, identical mechanism/convention to modelTFauto's own (see
  // autoarima.cpp) -- reused directly rather than reimplemented.
  vec yWork = y;
  bool boxcoxApplied = false;
  double lambda = 1.0;
  if (opts.boxcox != BoxCoxMode::None) {
    if (opts.boxcox == BoxCoxMode::Auto) {
      int period = seasonalPeriods.empty()
                       ? 2
                       : *std::max_element(seasonalPeriods.begin(), seasonalPeriods.end());
      lambda = guerreroLambda(y, period, opts.boxcoxSearchLower, opts.boxcoxSearchUpper);
    } else if (opts.boxcox == BoxCoxMode::LogLevelTest) {
      // Gómez & Maravall's log/level test, exactly as modelTFauto uses it:
      // an airline model (0,1,1)(0,1,1)_s with mean -- (0,1,1) with mean
      // without seasonality -- fitted in levels and in logs, Jacobian-
      // corrected; every ES type is then fitted on the chosen scale.
      // logLevelTest() already generalizes to several seasonal periods
      // (autoarima.cpp), so seasonalPeriods is passed through unchanged.
      lambda = logLevelTest(y, seasonalPeriods, opts.optimizer).preferLogs ? 0.0 : 1.0;
    } else {
      lambda = opts.boxcoxLambda;
    }
    yWork = boxcoxTransform(y, lambda);
    boxcoxApplied = true;
  }

  std::vector<ETSType> types = applicableTypes(seasonalPeriods);

  // Fixed TF inputs (AutoETSOptions::u/inputModels): the same components
  // are appended after the ES code in every candidate and the final refit.
  std::vector<std::string> inputModels = opts.inputModels;
  if (inputModels.empty())
    for (arma::uword i = 1; i <= opts.u.n_cols; ++i) inputModels.push_back("(u" + std::to_string(i) + "_b0)");
  if (inputModels.size() != opts.u.n_cols)
    throw std::invalid_argument("modelETSauto: inputModels must have one element per column of u");
  if (opts.u.n_cols > 0 && opts.u.n_rows != y.n_elem)
    throw std::invalid_argument("modelETSauto: u must have as many rows as y has elements");
  auto modelFor = [&](const std::string &code) {
    std::vector<std::string> m{code};
    m.insert(m.end(), inputModels.begin(), inputModels.end());
    return m;
  };

  // rescore: no estimation, the criteria of the model at `par` (with its
  // own parameter penalty) over the last refN residuals.
  auto fitOne = [&](ETSType type, int refN, const vec &par, bool rescore) -> AutoETSCandidate {
    AutoETSCandidate c;
    c.type = type;
    c.code = codeFor(type, seasonalPeriods);
    ModelETSOptions eopts;
    eopts.model = modelFor(c.code);
    eopts.u = opts.u;
    // Several periods only make sense for a seasonal type -- modelETS()
    // itself throws if ModelETSOptions::seasonalPeriods has 2+ entries for
    // NN/AN/DN (buildReducedFormStringGeneral only knows NA/AA/DA), so this
    // must stay empty for those, not just "unused."
    if (isSeasonalEtsType(type)) eopts.seasonalPeriods = seasonalPeriods;
    // Always CML here, regardless of opts.method (used only by the final
    // refit below) -- see the Pass 1/Pass 2 comment above for why this is
    // required for the cross-type comparison to be valid, not just a speed
    // choice (mirrors modelTFauto's own stepwise search, which is likewise
    // always CML regardless of any final-fit method setting).
    eopts.method = rescore ? "NONE" : "CML";
    eopts.outlier = {0};
    eopts.optimizer = opts.optimizer;
    eopts.infoCriterionRefN = refN;
    eopts.bounds = opts.bounds;
    eopts.par0 = par; // empty => modelETS's own per-type default seeding
    eopts.components = false; // candidates are only scored
    eopts.report = false;     // (their own unit-root check is below)
    eopts.covariance = false; // standard errors never read
    try {
      ETSResult res = modelETS(yWork, eopts);
      if (rescore) penalizeCriteria(res.AIC, res.AICc, res.SBC, res.HQC, res.infoN, (int)par.n_elem);
      // Reject a candidate whose fitted noise component is near-unit-root /
      // non-invertible -- the same guard modelTFauto's own stepwise search
      // applies (autoarima.cpp's evaluateCandidate(), via checkUnitRoots()).
      // Needed here for the same reason: nothing else stops an ES type from
      // "winning" the comparison by collapsing to a degenerate boundary
      // configuration instead of a genuine fit. Confirmed concretely: DA12
      // fitted alongside a TF input under ETSBounds::Usual converges to
      // level~0.9999/slope~0.0001/damp at its lower bound/seasonal=0 --
      // already printed as "WARNING: non-invertible model!!!" in its own
      // table -- which, once scoring switched to CML above, spuriously
      // outscored the textbook AA12 fit; this check rejects it and AA12
      // wins again. checkUnitRoots() is evaluated on the *natural*
      // (unbounded) reduced-form string, not the bounded reparametrization
      // ETSBounds::Usual may have actually optimized over, since res.par is
      // always reported on the natural scale (see ETSBounds's comment in
      // modelets.h) and that string's parameters share the same
      // first-appearance order/indices either way. Only a reduced form that
      // is non-invertible to rounding is rejected (|z|^m > 1 - 1e-6, m the
      // longest period; the degenerate case above has roots on the unit
      // circle, seasonal = 0), as the usual admissibility condition of ES
      // models, not checkUnitRoots()'s default margin (0.997): a seasonal type's MA
      // has its roots on rings of radius c^(1/m), and on the upper edge of
      // the usual region (level + seasonal = 1), where long-period fits
      // end, those at the lowest seasonal frequencies approach the circle
      // as 1 - O(1/m^2) even on that scale (hourly demand, m = 168:
      // |z|^168 = 1 - 2.6e-4). With the margin every seasonal type was
      // rejected there and the search fell back to a non-seasonal one.
      const double lagScale = isSeasonalEtsType(type) ? (double)seasonalPeriods.back() : 1.0;
      ModelSpec spec = parseModel({naturalReducedFormFor(type, seasonalPeriods)});
      auto [numFlag, denFlag] = checkUnitRoots(spec.components[0], res.par, lagScale, 1.0 - 1e-6);
      if (numFlag || denFlag) {
        c.ok = false;
        return c;
      }
      c.par = res.par;
      c.aicc = res.AICc;
      c.score = criterionValue(res, opts.infoCriterion);
      c.infoN = res.infoN;
      c.ok = std::isfinite(c.score);
    } catch (...) {
      c.ok = false;
    }
    return c;
  };

  // Pass 1: fit every applicable type at its own native sample size (each
  // ES type implies a different differencing/presample-loss pattern, per
  // the reduced-form strings above -- so these scores
  // aren't yet comparable to each other).
  //
  // Both this pass and Pass 2 below fit via CML (fitOne hardcodes it),
  // never the per-call opts.method -- not just for speed, but because CML
  // is what makes the cross-type comparison valid in the first place. A
  // one-step-ahead CML residual at time t, Delta^d y_t - its prediction,
  // is computed by conditioning on the *actual* observed y_{t-1},...,y_{t-d}
  // -- and since Delta^d y_t is an affine function of y_t with coefficient
  // exactly 1 given that conditioning set, that residual is identical
  // (same number) to the residual of modeling y_t directly given its true
  // history, regardless of d: p(y_t | history) = p(Delta^d y_t | history)
  // with Jacobian 1. So CML residuals from different-d types are already
  // directly comparable term-by-term; the only remaining requirement is
  // evaluating every type over the same trailing time window, which the
  // commonN pass below gets automatically (TFCallArgs::infoCriterionRefN
  // keeps the *tail* of each candidate's residuals -- modeltf.cpp's
  // `finiteE.tail(...)` -- and every candidate's residual series ends at
  // the same final observation, so "same count from the end" already means
  // "same actual time indices" for all of them).
  // EML does not have this property: its first few likelihood terms come
  // from the differenced series' own *unconditional* (stationary) initial
  // distribution via Durbin-Levinson, not from conditioning on the true
  // raw-y history, so two EML fits with different d are comparing a few
  // boundary terms that aren't the same random variable even on a common
  // sample size -- a real, if second-order (boundary-only), effect. Using
  // CML here sidesteps it entirely, exactly mirroring modelTFauto's own
  // stepwise search, which is likewise always CML regardless of any
  // final-fit method setting (see autoarima.h's OptimizerMethod/HR comment
  // and autoarima.cpp). opts.method (default "EML") still governs only the
  // final refit of the winning type below, same as modelTFauto's own final
  // refit is EML regardless of how its search scored candidates.
  std::vector<AutoETSCandidate> tried;
  for (ETSType t : types) tried.push_back(fitOne(t, 0, vec(), false));

  // Pass 2: put every successful candidate on a common sample size (the
  // minimum infoN actually achieved among them), then re-rank by the
  // now-common-N score -- exactly modelTFauto's own common-sample-size
  // step (see autoarima.cpp), and -- now that Pass 1/2 both fit via CML --
  // actually rigorous, not just equal-N, per the comment above.
  // No re-fit: infoCriterionRefN doesn't change what is fitted, only which
  // residuals count toward the criteria, so each candidate is re-evaluated
  // at its pass-1 par (method "NONE") and given back its own parameter
  // penalty (penalizeCriteria) -- the same as modelTFauto's own pass. It
  // used to re-fit every candidate, warm-started from that par.
  double commonN = -1;
  for (auto &c : tried)
    if (c.ok && (commonN < 0 || c.infoN < commonN)) commonN = c.infoN;
  if (commonN > 0) {
    for (auto &c : tried) {
      if (!c.ok) continue;
      AutoETSCandidate rescored = fitOne(c.type, (int)commonN, c.par, true);
      if (rescored.ok) c = rescored;
      else c.ok = false;
    }
  }

  AutoETSResult result;
  result.tried = tried;
  result.boxcoxApplied = boxcoxApplied;
  result.boxcoxLambda = lambda;

  const AutoETSCandidate *best = nullptr;
  for (auto &c : tried)
    if (c.ok && (!best || c.score < best->score)) best = &c;

  if (!best) {
    // Nothing fit; report NN (the simplest shape) so the caller gets a
    // well-formed (if unconverged) result to inspect rather than an
    // exception -- consistent with how a single modelETS()/modelTF() call
    // itself never throws merely because a fit didn't converge well.
    result.bestType = ETSType::NN;
    result.bestCode = "NN";
    return result;
  }

  result.bestType = best->type;
  result.bestCode = best->code;

  // Final refit of the winning type at its own full native sample size
  // (infoCriterionRefN=0) -- the common-N figure above exists only to
  // pick the winner fairly, not to under-use data the winning model can
  // actually use.
  //
  // Deliberately NOT warm-started from best->par here (unlike the
  // pass-2 rescoring above): confirmed empirically that doing so gives
  // the same `par` but a wildly unreliable `covpar` -- e.g. on
  // log(airpas)'s AA12 winner, warm-starting from the already-converged
  // optimum inflates the reported standard errors by ~20x (1.41/0.057/
  // 1.41 instead of the correct 0.066/0.011/0.076). Root cause: qnpp's
  // trust-region solver builds its Hessian approximation incrementally
  // over iterations, and converges in very few steps when started
  // already at the optimum, leaving that approximation too crude for a
  // trustworthy covpar even though `par` itself is correct either way.
  // This isn't a modelETSauto-specific bug (it would affect any modelTF
  // caller that warm-starts from a converged solution), but fixing the
  // optimizer's covariance estimation in general is out of scope here;
  // sidestepping it for this one call by always refitting the winner
  // from modelETS's own standard per-type seeding is enough to guarantee
  // AutoETSResult::fit reports the same, reliable covpar a standalone
  // modelETS() call at the winning type would.
  ModelETSOptions finalOpts;
  finalOpts.model = modelFor(best->code);
  finalOpts.u = opts.u;
  if (isSeasonalEtsType(best->type)) finalOpts.seasonalPeriods = seasonalPeriods;
  finalOpts.method = opts.method;
  finalOpts.outlier = {0};
  finalOpts.optimizer = opts.optimizer;
  finalOpts.bounds = opts.bounds;
  finalOpts.components = opts.components;
  finalOpts.nofs.empty = false;
  finalOpts.nofs.isCount = true;
  finalOpts.nofs.count = (double)opts.h;
  result.fit = modelETS(yWork, finalOpts);

  return result;
}

} // namespace tf
