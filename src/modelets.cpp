#include "modelets.h"
#include "auxtf.h"
#include "hannanrissanen.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <iomanip>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace tf {

namespace {

// Parses a code like "AA12": first letter
// forced to 'A' unless it's 'D' or 'N'; second letter forced to 'A'
// unless it's 'N' or 'T' (trigonometric); trailing digits give the
// seasonal period (default 12, unused by the no-seasonal types, not
// allowed for the trigonometric ones, whose cycles are an option).
ETSType parseETSType(const std::string &codeIn, int &s) {
  std::string code = codeIn;
  for (auto &c : code) c = (char)std::toupper((unsigned char)c);
  if (code.size() < 2)
    throw std::invalid_argument("modelETS: model type code must have at least 2 characters (e.g. \"AA12\")");
  char c1 = code[0], c2 = code[1];
  if (c1 != 'D' && c1 != 'N') c1 = 'A';
  if (c2 != 'N' && c2 != 'T') c2 = 'A';
  s = 12;
  if (c2 == 'T' && code.size() > 2)
    throw std::invalid_argument("modelETS: a trigonometric type code has no digits (\"AT\"); its cycles come from cycles");
  if (code.size() > 2) s = std::stoi(code.substr(2));
  if (c2 == 'T') return c1 == 'N' ? ETSType::NT : (c1 == 'A' ? ETSType::AT : ETSType::DT);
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
      // The state space's 1+(level-1)*B+(season1-1)*B^s+(1-level-season1)*B^(s+1)
      // over (1-B)(1-B^s), divided by (1-B):
      m << "(1";
      for (int k = 1; k <= s - 1; ++k) m << "+level*B" << (k > 1 ? std::to_string(k) : "");
      m << "+(level+season1-1)*B" << s << ")/(1-B" << s << ")";
      break;
    case ETSType::AA:
      m << "(1+(level+slope-1)*B+";
      for (int k = 2; k <= s - 1; ++k) m << "slope*B" << k << "+";
      m << "(slope+season1-1)*B" << s << "+(1-level-season1)*B" << (s + 1) << ")/(1-B)(1-B" << s << ")";
      break;
    case ETSType::DA:
      // The state space's
      //   1+(level+slope*damp-damp-1)*B+damp*(1-level)*B^2+(season1-1)*B^s
      //   +(1+damp*(1-slope-season1)-level-season1)*B^(s+1)+damp*(level+season1-1)*B^(s+2)
      // over (1-B)(1-damp*B)(1-B^s), divided by (1-B). At season1=0 it is
      // DN's Theta(B) times (1-B^s)/(1-B).
      m << "(1+(level+slope*damp-damp)*B";
      for (int k = 2; k <= s - 1; ++k) m << "+(level+slope*damp-damp*level)*B" << k;
      m << "+(level+slope*damp-damp*level+season1-1)*B" << s << "+(damp*(1-level-season1))*B" << (s + 1)
        << ")/(1-damp*B)(1-B" << s << ")";
      break;
    default:
      throw std::logic_error("modelETS: internal error, trigonometric types use buildReducedFormStringTrig()");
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
// level/slope/damp/season<i> ordering, ETSResult::par's meaning, any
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
    theta = symAdd(theta, symMulCoef(term, coefParam("season" + std::to_string(i + 1))));
  }
  return theta;
}

SymPoly buildThetaDA(const std::vector<int> &periods) {
  CoefMap c = coefSub(coefConst(1), coefParam("level"));
  for (size_t i = 0; i < periods.size(); ++i) c = coefSub(c, coefParam("season" + std::to_string(i + 1)));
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
    theta = symAdd(theta, symMulCoef(term, coefParam("season" + std::to_string(i + 1))));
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
    theta = symAdd(theta, symMulCoef(term, coefParam("season" + std::to_string(i + 1))));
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
// level[, slope, damp], season1..K -- see renderCoef's own comment for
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
  for (size_t i = 0; i < periods.size(); ++i) order["season" + std::to_string(i + 1)] = rank++;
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
    default: break; // trigonometric: esInitialPar0Trig()
  }
  return vec{0.5};
}

// --- ETSBounds::Usual support (see modelets.h) ---

// Which ES parameter each leading slot of `par` is, in their
// first-appearance order in the reduced form: level[, slope][, damp],
// season1 (one period) or season1..K (several).
enum class ESRole { Level, Slope, Damp, Seasonal, Cycle };

struct ESSlot {
  ESRole role;
  std::string name; // natural-scale parameter name in the reduced form
};

// K = 0: a single seasonal period (parameter "season1"); K >= 2: one
// "season<i>" per period.
std::vector<ESSlot> esSlots(ETSType type, int K) {
  std::vector<ESSlot> v{{ESRole::Level, "level"}};
  if (type == ETSType::AN || type == ETSType::DN || type == ETSType::AA || type == ETSType::DA)
    v.push_back({ESRole::Slope, "slope"});
  if (type == ETSType::DN || type == ETSType::DA) v.push_back({ESRole::Damp, "damp"});
  if (type == ETSType::NA || type == ETSType::AA || type == ETSType::DA) {
    if (K == 0) v.push_back({ESRole::Seasonal, "season1"});
    for (int i = 1; i <= K; ++i) v.push_back({ESRole::Seasonal, "season" + std::to_string(i)});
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
  } else if (r == ESRole::Cycle) {
    // a trigonometric cycle's parameters are free (see modelets.h)
    lo = -arma::datum::inf;
    hi = arma::datum::inf;
  } else {
    lo = kEsBoundEps;
    hi = 1.0 - kEsBoundEps;
  }
}

// --- Trigonometric seasonality (types NT/AT/DT, ModelETSOptions::cycles) ---
//
// A cycle of period p (lambda = 2*pi/p, c = cos(lambda), s = sin(lambda))
// has the states (s_t, s*_t) of modelets.h, updated by the ES innovation
// d_t with the gains g = (g_1, g_2); its contribution s_{t-1} to the
// prediction has the transfer function
//   C(B) = B*(g_1 + (s*g_2 - c*g_1)*B) / D(B),
//   D(B) = det(I - R*B) = 1 - 2c*B + B^2,
// (e1' adj(I - R B) g B, R the rotation), and for p = 2 (c = -1, s = 0, a
// single state) C(B) = g_1*B/(1+B).
//
// The gains come from one smoothing parameter per seasonality: cycle j is a
// harmonic of the fundamental period m of seasonality i (p = m/k), and
//   g_1 = (2/m)*season<i>*c,  g_2 = -(2/m)*season<i>*s  (g_1 = -season<i>/m at p = 2),
// the phase of the standard seasonal model: an innovation moves the
// seasonal pattern at the same season of the next periods. Then C(B) =
// (2/m)*season<i>*B*(c - B)/D(B) (-(season<i>/m)*B/(1+B) at p = 2), and
// with every harmonic of m, sum_k C_k(B) = season<i>*(B^m/(1-B^m) -
// (1/m)*B/(1-B)): NT with all the harmonics of m and (level, season1) is
// NA with period m and (level - season1/m, season1), the same model. The
// harmonics of a seasonality are those with period above the next smaller
// fundamental period (with {24, 168}: 168/k for k = 1..6, 24/k for k =
// 1..12), so each cycle belongs to one seasonality.
//
// With the trend part's own reduced form N(B)/T(B) (NN: (1+(level-1)B)/(1-B), AN,
// DN as above), y_t = [N/T + sum_j C_j] d_t, so
//   Theta(B) = N(B) prod_j D_j(B) + sum_j Cnum_j(B) T(B) prod_{k!=j} D_k(B)
// over T(B) prod_j D_j(B); D_j has its roots on the unit circle, so it is
// differenced out like 1-B^s (modelspec's isDifferenceFactor()). No factor
// is common to Theta and the denominator for generic parameters (Theta(1)
// = N(1) prod D_j(1) != 0, and Theta at a root of D_j is Cnum_j T prod D_k
// there). The coefficients are real (cosines), so the symbolic engine below
// is the integer one with double coefficients; numbers are written in fixed
// notation (the DSL reads no exponents), and terms below 1e-13 of the
// largest coefficient (rounding of exact cancellations) are dropped.

bool isTrigEtsType(ETSType type) { return type == ETSType::NT || type == ETSType::AT || type == ETSType::DT; }

void validateCycles(const std::vector<double> &cycles) {
  if (cycles.empty())
    throw std::invalid_argument("modelETS: the trigonometric types (NT, AT, DT) need at least one cycle period (cycles)");
  for (size_t i = 0; i < cycles.size(); ++i) {
    if (!std::isfinite(cycles[i]) || cycles[i] < 2.0)
      throw std::invalid_argument("modelETS: every cycle period must be a number >= 2");
    for (size_t j = 0; j < i; ++j)
      if (std::fabs(cycles[i] - cycles[j]) <= 1e-9 * cycles[i])
        throw std::invalid_argument("modelETS: cycles must not contain repeated periods");
  }
}

// a cycle at the Nyquist frequency (period 2) has one state
bool isNyquistCycle(double p) { return std::fabs(p - 2.0) < 1e-12; }

// Number of states of a cycle (two, one at period 2): its initial values,
// counted as parameters by the criteria (ModelTFOptions::criterionExtraParams).
int cycleStateCount(double p) { return isNyquistCycle(p) ? 1 : 2; }
int cycleStateCount(const std::vector<double> &cycles) {
  int k = 0;
  for (double p : cycles) k += cycleStateCount(p);
  return k;
}

// The fundamental periods of a trigonometric type (ModelETSOptions::
// harmonicsOf), validated and sorted.
std::vector<double> sortedFundamentals(const std::vector<double> &fundamentals) {
  if (fundamentals.empty())
    throw std::invalid_argument(
        "modelETS: the trigonometric types need the periods of their seasonalities (harmonicsOf)");
  std::vector<double> f = fundamentals;
  for (size_t i = 0; i < f.size(); ++i) {
    if (!std::isfinite(f[i]) || f[i] < 2.0)
      throw std::invalid_argument("modelETS: every period in harmonicsOf must be a number >= 2");
    for (size_t j = 0; j < i; ++j)
      if (std::fabs(f[i] - f[j]) <= 1e-9 * f[i])
        throw std::invalid_argument("modelETS: harmonicsOf must not contain repeated periods");
  }
  std::sort(f.begin(), f.end());
  return f;
}

// The harmonics of seasonality i of the sorted fundamentals f: m/k, k = 1,
// 2, ..., while the period is at least 2 and, for i > 0, above f[i-1]
// (period 2 exactly 2).
std::vector<double> harmonicsOfSeason(const std::vector<double> &f, size_t i) {
  std::vector<double> out;
  const double m = f[i];
  const int K = (int)std::floor(m / 2.0 + 1e-9);
  for (int k = 1; k <= K; ++k) {
    double c = m / k;
    if (i > 0 && c <= f[i - 1] * (1.0 + 1e-9)) break;
    if (std::fabs(c - 2.0) < 1e-9) c = 2.0;
    out.push_back(c);
  }
  return out;
}

// The cycles of a trigonometric type and the seasonality each belongs to.
struct TrigLayout {
  std::vector<double> cycles;       // in the order given
  std::vector<double> fundamentals; // sorted
  std::vector<size_t> season;       // per cycle: its seasonality (index into fundamentals)
  std::vector<size_t> present;      // the seasonalities with a cycle, increasing
};

TrigLayout trigLayout(const std::vector<double> &cycles, const std::vector<double> &fundamentals) {
  TrigLayout L;
  L.fundamentals = sortedFundamentals(fundamentals);
  validateCycles(cycles);
  L.cycles = cycles;
  for (double p : cycles) {
    bool found = false;
    for (size_t i = 0; i < L.fundamentals.size() && !found; ++i)
      for (double h : harmonicsOfSeason(L.fundamentals, i))
        if (std::fabs(h - p) <= 1e-8 * p) {
          L.season.push_back(i);
          found = true;
          break;
        }
    if (!found) {
      std::ostringstream m;
      m << "modelETS: the cycle of period " << std::setprecision(10) << p
        << " is not a harmonic of a seasonal period (harmonicsOf): each seasonal period m has the harmonics m/k "
           "of period at least 2 and above the next smaller seasonal period";
      throw std::invalid_argument(m.str());
    }
  }
  for (size_t i = 0; i < L.fundamentals.size(); ++i)
    if (std::find(L.season.begin(), L.season.end(), i) != L.season.end()) L.present.push_back(i);
  return L;
}

std::string seasonParamName(size_t i) { return "season" + std::to_string(i + 1); }

std::vector<ESSlot> esSlotsTrig(ETSType type, const TrigLayout &L) {
  std::vector<ESSlot> v{{ESRole::Level, "level"}};
  if (type == ETSType::AT || type == ETSType::DT) v.push_back({ESRole::Slope, "slope"});
  if (type == ETSType::DT) v.push_back({ESRole::Damp, "damp"});
  for (size_t i : L.present) v.push_back({ESRole::Cycle, seasonParamName(i)});
  return v;
}

// The gains (g_1, g_2) of cycle j per unit of its seasonality's parameter
// (see above).
void cycleGainsPerUnit(const TrigLayout &L, size_t j, double &a1, double &a2);

// (coefficients in double-double, see tfcommon.h: Theta multiplies out
// every cycle's 1-2cB+B^2, which cancel heavily for nearby frequencies)
using RCoef = std::map<Monomial, DoubleDouble>;
using RPoly = std::vector<RCoef>; // index i = coefficient of B^i

RCoef rConst(double c) { return c == 0.0 ? RCoef{} : RCoef{{Monomial{}, DoubleDouble(c)}}; }
RCoef rParam(const std::string &name, double c = 1.0) { return RCoef{{Monomial{name}, DoubleDouble(c)}}; }
RCoef rAdd(const RCoef &a, const RCoef &b) {
  RCoef r = a;
  for (auto &kv : b) r[kv.first] = r[kv.first] + kv.second;
  return r;
}
RCoef rMul(const RCoef &a, const RCoef &b) {
  RCoef r;
  for (auto &ka : a)
    for (auto &kb : b) {
      DoubleDouble &t = r[monomialMul(ka.first, kb.first)];
      t = t + ka.second * kb.second;
    }
  return r;
}
// the largest |coefficient| of any monomial of p
double rpMaxAbs(const std::vector<RCoef> &p) {
  double m = 0.0;
  for (auto &cf : p)
    for (auto &kv : cf) m = std::max(m, std::fabs(kv.second.value()));
  return m;
}
RPoly rpAdd(const RPoly &a, const RPoly &b) {
  RPoly r(std::max(a.size(), b.size()));
  for (size_t i = 0; i < a.size(); ++i) r[i] = rAdd(r[i], a[i]);
  for (size_t i = 0; i < b.size(); ++i) r[i] = rAdd(r[i], b[i]);
  return r;
}
RPoly rpMul(const RPoly &a, const RPoly &b) {
  if (a.empty() || b.empty()) return {};
  RPoly r(a.size() + b.size() - 1);
  for (size_t i = 0; i < a.size(); ++i)
    for (size_t j = 0; j < b.size(); ++j)
      if (!a[i].empty() && !b[j].empty()) r[i + j] = rAdd(r[i + j], rMul(a[i], b[j]));
  return r;
}
RPoly rpNumeric(const vec &p) {
  RPoly r(p.n_elem);
  for (arma::uword i = 0; i < p.n_elem; ++i) r[i] = rConst(p(i));
  return r;
}

// fixed notation, trailing zeros trimmed (the DSL reads digits and '.'
// only), with 17 significant digits also below 1 (17 decimals left 3e-12
// with 6)
std::string fmtDslNumber(double a) {
  std::ostringstream o;
  int decimals = 17;
  if (a != 0.0 && std::fabs(a) < 1.0) decimals = std::min(17 + (int)std::ceil(-std::log10(std::fabs(a))), 340);
  o << std::fixed << std::setprecision(decimals) << a;
  std::string s = o.str();
  if (s.find('.') != std::string::npos) {
    while (!s.empty() && s.back() == '0') s.pop_back();
    if (!s.empty() && s.back() == '.') s.pop_back();
  }
  return s;
}

// A real coefficient as a DSL expression, monomials by their lowest-ranked
// name (renderCoef's rule, so first appearance follows `order`). `zeros`:
// names appended as "0*name" terms at their rank, to place a parameter's
// first appearance (see buildReducedFormStringTrig).
std::string renderRCoef(const RCoef &c, const std::map<std::string, int> &order, double tiny,
                        const std::vector<std::string> &zeros = {}) {
  auto rankOf = [&](const std::string &name) {
    auto it = order.find(name);
    return it == order.end() ? (int)order.size() : it->second;
  };
  struct Item {
    int rank;
    bool neg;
    std::string text;
  };
  std::vector<Item> items;
  for (auto &kv : c) {
    double v = kv.second.value();
    if (std::fabs(v) <= tiny) continue;
    Monomial m = kv.first;
    std::stable_sort(m.begin(), m.end(), [&](const std::string &a, const std::string &b) { return rankOf(a) < rankOf(b); });
    int rank = (int)order.size();
    for (auto &nm : m) rank = std::min(rank, rankOf(nm));
    double a = std::fabs(v);
    std::string text;
    if (m.empty() || a != 1.0) text = fmtDslNumber(a);
    for (auto &nm : m) text += (text.empty() ? "" : "*") + nm;
    items.push_back({rank, v < 0, text});
  }
  for (auto &nm : zeros) items.push_back({rankOf(nm), false, "0*" + nm});
  std::stable_sort(items.begin(), items.end(), [](const Item &a, const Item &b) { return a.rank < b.rank; });
  std::string out;
  for (size_t i = 0; i < items.size(); ++i) out += (items[i].neg ? "-" : (i == 0 ? "" : "+")) + items[i].text;
  return out.empty() ? "0" : out;
}

// "(1-1.7320508075688772*B+B2)" / "(1+B)": a cycle's D(B), with
// coefficients within 1e-12 of an integer written as integers (so that
// e.g. p = 4, 1+B^2, takes modelspec's exact cyclotomic path).
std::string renderNumericFactor(const vec &d) {
  std::ostringstream m;
  m << "(1";
  for (arma::uword k = 1; k < d.n_elem; ++k) {
    double v = d(k);
    if (std::fabs(v - std::round(v)) < 1e-12) v = std::round(v);
    if (v == 0.0) continue;
    m << (v < 0 ? "-" : "+");
    if (std::fabs(std::fabs(v) - 1.0) > 0) m << fmtDslNumber(std::fabs(v)) << "*";
    m << "B";
    if (k > 1) m << k;
  }
  m << ")";
  return m.str();
}

// cos/sin of a cycle's frequency, with the exact values at quarter turns
void cycleCosSin(double p, double &c, double &s) {
  const double lambda = 2.0 * arma::datum::pi / p;
  c = std::cos(lambda);
  s = std::sin(lambda);
  if (std::fabs(c) < 1e-15) c = 0.0;
  if (std::fabs(s) < 1e-15) s = 0.0;
  if (std::fabs(std::fabs(c) - 1.0) < 1e-15) c = c > 0 ? 1.0 : -1.0;
}

// (a coefficient within 1e-12 of an integer is that integer, as
// renderNumericFactor() writes it, so the reduced form's numerator is built
// with the same denominator the string has: 2cos(2pi/6) = 1.0000000000000002
// is 1)
vec cycleDenominator(double p) {
  double c, s;
  cycleCosSin(p, c, s);
  if (isNyquistCycle(p)) return vec{1.0, 1.0};
  double b = -2.0 * c;
  if (std::fabs(b - std::round(b)) < 1e-12) b = std::round(b);
  return vec{1.0, b, 1.0};
}

void cycleGainsPerUnit(const TrigLayout &L, size_t j, double &a1, double &a2) {
  const double p = L.cycles[j], m = L.fundamentals[L.season[j]];
  if (isNyquistCycle(p)) {
    a1 = -1.0 / m;
    a2 = 0.0;
    return;
  }
  double c, s;
  cycleCosSin(p, c, s);
  a1 = 2.0 * c / m;
  a2 = -2.0 * s / m;
}

// Starting values of a trigonometric type: level 0.5, slope 0.1, damp 0.9
// as for the other types, and each seasonality's parameter 0.1 (the
// standard seasonal types' seed) with the sign that keeps the reduced form
// invertible. With small seasonal parameters Theta's roots sit next to
// D_j's, z_j = e^(i*lambda_j), on the unit circle; to first order the root
// moves by
//   dz = -Cnum_j(z_j) T(z_j) / (N(z_j) D_j'(z_j))
// (the other cycles' factors cancel), and it leaves the circle outwards,
// invertible, when Re(dz * conj(z_j)) > 0. Cnum_j is the seasonality's
// parameter times a fixed polynomial, so each cycle asks for a sign; the
// seed takes that of their sum, weighted by how far each root moves.
vec esInitialPar0Trig(ETSType type, const TrigLayout &L) {
  using cx = std::complex<double>;
  const double level = 0.5, slope = 0.1, damp = 0.9;
  vec N, T;
  if (type == ETSType::NT) {
    N = {1.0, level - 1.0};
    T = {1.0, -1.0};
  } else if (type == ETSType::AT) {
    N = {1.0, level + slope - 2.0, 1.0 - level};
    T = {1.0, -2.0, 1.0};
  } else {
    N = {1.0, level + slope * damp - 1.0 - damp, damp * (1.0 - level)};
    T = {1.0, -1.0 - damp, damp};
  }
  auto polyAt = [](const vec &p, cx z) {
    cx v = 0.0, zk = 1.0;
    for (arma::uword k = 0; k < p.n_elem; ++k, zk *= z) v += p(k) * zk;
    return v;
  };
  std::vector<double> start{level};
  if (type == ETSType::AT || type == ETSType::DT) start.push_back(slope);
  if (type == ETSType::DT) start.push_back(damp);
  for (size_t i : L.present) {
    double w = 0.0;
    for (size_t j = 0; j < L.cycles.size(); ++j) {
      if (L.season[j] != i) continue;
      const double p = L.cycles[j];
      double c, s, a1, a2;
      cycleCosSin(p, c, s);
      cycleGainsPerUnit(L, j, a1, a2);
      const bool nyq = isNyquistCycle(p);
      const cx z = nyq ? cx(-1.0, 0.0) : cx(c, s);
      const cx Dprime = nyq ? cx(1.0, 0.0) : cx(-2.0 * c, 0.0) + 2.0 * z;
      const cx k = -polyAt(T, z) / (polyAt(N, z) * Dprime);
      // Cnum_j(z) per unit: z*(a1 + (s*a2 - c*a1)*z) (a1*z at p = 2)
      const cx cnum = nyq ? a1 * z : z * (a1 + (s * a2 - c * a1) * z);
      w += std::real(k * cnum * std::conj(z));
    }
    start.push_back(w >= 0 ? 0.1 : -0.1);
  }
  return vec(start);
}

void pacfToCoef(const vec &r, vec &phi, mat &D); // ARMA errors' coordinates (below)

// The reduced form of a trigonometric type in factored form
// (ModelTFOptions::factoredNoise, FactoredNoise in modelspec.h): Theta(B) =
// det(I - A B) with A = F - g w', the transition of the trend and cycle
// states (each cycle's rotation [c s; -s c], [-1] at p = 2) minus the gains
// g times the observation row w -- by the matrix determinant lemma
// det(I - A B) = det(I - F B) (1 + B w'(I - F B)^{-1} g) = T(B) prod D_j(B)
// (N/T + sum_j C_j/D_j), the numerator of the partial fractions above.
// Trend: NT F = 1, w = 1, g = level; AT F = [1 1; 0 1], w = (1, 1), g =
// (level, slope); DT F = [1 damp; 0 damp], w = (1, damp), g = (level,
// slope) (det(I - F B) = (1-B)(1-damp B)). Delta's factors: the trend's
// unit roots (1-B, twice for AT) and every cycle's D_j; DT's (1 - damp B)
// is the stationary AR factor, times the ARMA errors' AR; the errors' MA
// is the extra MA factor. x: the ES slots (level[, slope][, damp],
// season<i>; `bounded`: slope = level * slope_r), then, with ARMA(P, Q)
// errors, the MA and the AR partial autocorrelations (ma = -phi(MA), ar =
// phi(AR), see pacfToCoef()).
FactoredNoiseFn trigFactoredNoise(ETSType type, const TrigLayout &L, bool bounded, int P = 0, int Q = 0) {
  return [type, L, bounded, P, Q](const vec &x, FactoredNoise &fn) -> bool {
    if (type != ETSType::NT && type != ETSType::AT && type != ETSType::DT) return false;
    const bool hasSlope = type != ETSType::NT, damped = type == ETSType::DT;
    const arma::uword nt = hasSlope ? 2 : 1;                       // trend states
    const arma::uword ns = nt + (damped ? 1 : 0);                  // trend slots
    const arma::uword n0 = ns + L.present.size();                 // ES slots
    if (x.n_elem < n0 + (arma::uword)(P + Q)) return false;
    const double level = x(0), slope = hasSlope ? (bounded ? x(0) * x(1) : x(1)) : 0.0;
    const double damp = damped ? x(2) : 1.0;
    std::vector<double> seasonOf(L.fundamentals.size(), 0.0);
    for (size_t k = 0; k < L.present.size(); ++k) seasonOf[L.present[k]] = x(ns + k);
    arma::uword q = nt;
    for (double p : L.cycles) q += isNyquistCycle(p) ? 1 : 2;
    mat F(q, q, arma::fill::zeros);
    vec g(q, arma::fill::zeros), w(q, arma::fill::zeros);
    fn.diffFactors.clear();
    fn.diffRoots.clear();
    fn.ar = Poly({1.0});
    fn.ma = Poly({1.0});
    F(0, 0) = 1.0;
    g(0) = level;
    w(0) = 1.0;
    fn.diffFactors.push_back(Poly({1.0, -1.0}));
    fn.diffRoots.push_back(1.0);
    if (hasSlope) {
      F(0, 1) = damp;
      F(1, 1) = damp;
      g(1) = slope;
      w(1) = damp;
      if (damped) {
        fn.ar = Poly({1.0, -damp});
      } else {
        fn.diffFactors.push_back(Poly({1.0, -1.0}));
        fn.diffRoots.push_back(1.0);
      }
    }
    arma::uword i = nt;
    for (size_t j = 0; j < L.cycles.size(); ++j) {
      const double p = L.cycles[j], s = seasonOf[L.season[j]];
      double a1, a2;
      cycleGainsPerUnit(L, j, a1, a2);
      if (isNyquistCycle(p)) {
        F(i, i) = -1.0;
        g(i) = a1 * s;
        w(i) = 1.0;
        fn.diffFactors.push_back(Poly({1.0, 1.0}));
        fn.diffRoots.push_back(-1.0);
        i += 1;
      } else {
        double c, sn;
        cycleCosSin(p, c, sn);
        F(i, i) = c;
        F(i, i + 1) = sn;
        F(i + 1, i) = -sn;
        F(i + 1, i + 1) = c;
        g(i) = a1 * s;
        g(i + 1) = a2 * s;
        w(i) = 1.0;
        fn.diffFactors.push_back(cycleDenominator(p));
        fn.diffRoots.push_back(std::complex<double>(c, sn));
        i += 2;
      }
    }
    fn.A = F - g * w.t();
    // ARMA errors: (1 + ma_1 B + ...) = 1 - phi_1(MA) B - ..., and
    // (1 - ar_1 B - ...) = 1 - phi_1(AR) B - ...
    vec phi;
    mat D;
    if (Q > 0) {
      pacfToCoef(x.subvec(n0, n0 + Q - 1), phi, D);
      fn.ma = arma::join_cols(vec({1.0}), vec(-phi));
    }
    if (P > 0) {
      pacfToCoef(x.subvec(n0 + Q, n0 + Q + P - 1), phi, D);
      fn.ar = arma::conv(fn.ar, Poly(arma::join_cols(vec({1.0}), vec(-phi))));
    }
    return true;
  };
}

// Starting values for NT/AT/DT by the factored exact likelihood: the
// default seed (esInitialPar0Trig) is rarely invertible with long clustered
// cycles (half-hourly demand, 12 weeks, {336/(1:3), 48/(1:10)}: none of the
// four sign combinations of AT at (0.5, 0.1)), and the optimizer can't leave
// a point where the likelihood is not computable. Coordinate search, two
// sweeps, over level {0.1, 0.3, 0.5, 0.7, 0.9}, slope/level {1e-4, 1e-3,
// 0.01, 0.1}, damp {0.8, 0.9, 0.98} and each seasonality's parameter (m/2) *
// {-0.1, -0.01, 0.001, 0.005, 0.02, 0.1, 0.3} (the gains per cycle
// 2*season/m: the optimum on that series had weekly 35-60, daily
// 0.11-0.14), on y with its gaps interpolated linearly, no inputs and white
// noise errors; only invertible points count. Only when `start` itself is
// not usable (not invertible, or its likelihood not computable): the search
// leaves the inputs out, and with a level-shift input on log airpas (NT,
// six harmonics) it moved a good default seed to a worse local optimum
// (log-likelihood 225.4 against 229.6). Natural coordinates (the ES slots);
// returns `start` when no point of the search is computable.
vec trigSeedSearch(const vec &yIn, ETSType type, const TrigLayout &L, const vec &start) {
  FactoredNoiseFn f = trigFactoredNoise(type, L, false);
  vec y = yIn;
  {
    arma::uvec ok = arma::find_finite(y);
    if (ok.n_elem < 2) return start;
    for (arma::uword t = 0; t < y.n_elem; ++t) {
      if (std::isfinite(y(t))) continue;
      arma::uvec after = arma::find(ok > t, 1);
      if (after.is_empty()) y(t) = y(ok(ok.n_elem - 1));
      else if (after(0) == 0) y(t) = y(ok(0));
      else {
        arma::uword a = ok(after(0) - 1), b = ok(after(0));
        y(t) = y(a) + (y(b) - y(a)) * (double)(t - a) / (double)(b - a);
      }
    }
  }
  auto objective = [&](const vec &p) -> double {
    FactoredNoise fn;
    if (!f(p, fn)) return arma::datum::inf;
    FactoredExactOut o = factoredExact(y, fn);
    return (o.ok && o.maxRho < 1.0) ? o.obj : arma::datum::inf;
  };
  const bool hasSlope = type != ETSType::NT, damped = type == ETSType::DT;
  const arma::uword ns = (hasSlope ? 2 : 1) + (damped ? 1 : 0);
  const std::vector<double> levels{0.1, 0.3, 0.5, 0.7, 0.9}, slopeRatios{1e-4, 1e-3, 0.01, 0.1},
      damps{0.8, 0.9, 0.98}, gains{-0.1, -0.01, 0.001, 0.005, 0.02, 0.1, 0.3};
  auto seasonScale = [&](size_t k) { return L.fundamentals[L.present[k]] / 2.0; };
  vec best = start;
  double fb = objective(best);
  if (std::isfinite(fb)) return start;
  for (double lv : levels) {
    vec p = start;
    p(0) = lv;
    if (hasSlope) p(1) = 1e-3 * lv;
    for (size_t k = 0; k < L.present.size(); ++k) p(ns + k) = 0.005 * seasonScale(k);
    double v = objective(p);
    if (v < fb) {
      fb = v;
      best = p;
    }
  }
  if (!std::isfinite(fb)) return start;
  for (int sweep = 0; sweep < 2; ++sweep) {
    for (arma::uword c = 0; c < best.n_elem && c < ns + L.present.size(); ++c) {
      std::vector<double> grid;
      if (c == 0) grid = levels;
      else if (hasSlope && c == 1)
        for (double r : slopeRatios) grid.push_back(r * best(0));
      else if (damped && c == 2)
        grid = damps;
      else
        for (double gn : gains) grid.push_back(gn * seasonScale(c - ns));
      for (double v : grid) {
        vec p = best;
        p(c) = v;
        double fv = objective(p);
        if (fv < fb) {
          fb = fv;
          best = p;
        }
      }
    }
  }
  return best;
}

// The reduced form of a trigonometric type (see the comment above). The
// seasonal parameters first appear in the B^1 coefficient (a "0*season<i>"
// term is added there, as a cycle of period 4 has no B^1 term), which keeps
// par in level[, slope][, damp], season<i> order (i increasing);
// stripSeasonZeroTerms() removes it from what the table shows.
std::string buildReducedFormStringTrig(ETSType type, const TrigLayout &L) {
  std::map<std::string, int> order;
  int rank = 0;
  order["level"] = rank++;
  // N(B) and T(B) of the trend part
  RPoly N, T;
  std::string trendDen;
  if (type == ETSType::NT) {
    N = {rConst(1), rAdd(rParam("level"), rConst(-1))};
    T = {rConst(1), rConst(-1)};
    trendDen = "(1-B)";
  } else if (type == ETSType::AT) {
    order["slope"] = rank++;
    N = {rConst(1), rAdd(rAdd(rParam("level"), rParam("slope")), rConst(-2)), rAdd(rConst(1), rParam("level", -1))};
    T = {rConst(1), rConst(-2), rConst(1)};
    trendDen = "(1-B)(1-B)";
  } else {
    order["slope"] = rank++;
    order["damp"] = rank++;
    RCoef sd = rMul(rParam("slope"), rParam("damp"));
    N = {rConst(1), rAdd(rAdd(rAdd(rParam("level"), sd), rConst(-1)), rParam("damp", -1)),
         rAdd(rParam("damp"), rMul(rParam("damp", -1), rParam("level")))};
    T = {rConst(1), rAdd(rConst(-1), rParam("damp", -1)), rParam("damp")};
    trendDen = "(1-B)(1-damp*B)";
  }
  std::vector<std::string> zeros;
  for (size_t i : L.present) {
    order[seasonParamName(i)] = rank++;
    zeros.push_back(seasonParamName(i));
  }

  const size_t K = L.cycles.size();
  std::vector<vec> D(K);
  std::vector<RPoly> Cnum(K);
  for (size_t j = 0; j < K; ++j) {
    const double p = L.cycles[j];
    D[j] = cycleDenominator(p);
    double c, s, a1, a2;
    cycleCosSin(p, c, s);
    cycleGainsPerUnit(L, j, a1, a2);
    const std::string g = seasonParamName(L.season[j]);
    if (isNyquistCycle(p)) {
      Cnum[j] = {RCoef{}, rParam(g, a1)};
    } else {
      // B*(g_1 + (s*g_2 - c*g_1)*B), g = (a1, a2)*season<i>
      Cnum[j] = {RCoef{}, rParam(g, a1), rParam(g, s * a2 - c * a1)};
    }
  }
  // scale: the largest coefficient of any partial product, whose
  // double-double rounding (~1e-32 of it) is what exact cancellations
  // leave behind
  double scale = 1.0;
  RPoly theta = N;
  for (size_t j = 0; j < K; ++j) {
    theta = rpMul(theta, rpNumeric(D[j]));
    scale = std::max(scale, rpMaxAbs(theta));
  }
  for (size_t j = 0; j < K; ++j) {
    RPoly term = rpMul(Cnum[j], T);
    for (size_t k = 0; k < K; ++k)
      if (k != j) {
        term = rpMul(term, rpNumeric(D[k]));
        scale = std::max(scale, rpMaxAbs(term));
      }
    theta = rpAdd(theta, term);
  }
  // terms below this are rounding of exact cancellations (with plain
  // doubles the cut was 1e-13 of the largest coefficient, and the
  // rounding it left in the kept ones moved the likelihood by hundreds)
  const double tiny = 1e-28 * scale;
  if (theta.empty() || std::fabs(theta[0][Monomial{}].value() - 1.0) > 1e-12 || theta[0].size() != 1)
    throw std::logic_error("modelETS: internal error building the trigonometric reduced form (Theta(0) != 1)");

  std::ostringstream m;
  m << "(1";
  for (size_t k = 1; k < theta.size(); ++k) {
    std::string coef = renderRCoef(theta[k], order, tiny, k == 1 ? zeros : std::vector<std::string>{});
    if (coef == "0") continue;
    m << "+(" << coef << ")*B";
    if (k > 1) m << k;
  }
  m << ")/" << trendDen;
  for (size_t j = 0; j < K; ++j) m << renderNumericFactor(D[j]);
  return m.str();
}

// The reduced form as the table shows it: without buildReducedFormStringTrig's
// "+0*season<i>" ordering terms.
std::string stripSeasonZeroTerms(const std::string &s) {
  std::string out;
  size_t i = 0;
  while (i < s.size()) {
    if (s.compare(i, 9, "+0*season") == 0) {
      size_t j = i + 9;
      while (j < s.size() && (std::isalnum((unsigned char)s[j]) || s[j] == '_')) ++j;
      i = j;
    } else {
      out += s[i++];
    }
  }
  return out;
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
// season*_r...): each r_j enters only through seasonal_i with i >= j,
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

// --- ARMA errors (ModelETSOptions::armaP/armaQ) ---
//
// The ES innovations become an ARMA(p,q) process d_t,
// (1-ar1*B-...-arp*B^p) d_t = (1+ma1*B+...+maq*B^q) e_t, which drives the
// states exactly as e_t did. The state space's transfer function from d_t
// to y_t is the ES type's own, Theta(B)/Delta(B), so the reduced form is
//   Theta(B)(1+ma1*B+...) / Delta(B)(1-ar1*B-...)
// (the ES string with one more factor on each side). Both ARMA polynomials
// are written in the form 1 - phi_1*B - ... - phi_k*B^k with phi given by
// partial autocorrelations r_j through the Durbin-Levinson recursion
//   phi^(j)_j = r_j,  phi^(j)_i = phi^(j-1)_i - r_j*phi^(j-1)_{j-i},
// which covers exactly the polynomials with every root outside the unit
// circle when |r_j| < 1 (Barndorff-Nielsen & Schou 1973; Jones 1980). The
// optimizer works on the r_j ("ar<j>_r", "ma<j>_r"), each in the box
// |r_j| <= kArmaPacfMax, so AR stationary and MA invertible; a r_j that
// ends on its bound is held there by modelTF's active-set loop (as the ES
// bounds) and reported in ETSResult::atBound under the coefficient's name.
// The box is not tanh(u_j) with u_j free: when the likelihood's optimum is
// on the unit circle (an AR(1) on a series that needs one more difference)
// u_j ran off to where tanh(u_j) is 1 in double precision, a unit root with
// a spuriously small standard error. The results are returned as
// ar_j = phi_j(AR) and ma_j = -phi_j(MA).

// The bound on each partial autocorrelation: checkUnitRoots()'s threshold,
// which it is exactly for an AR(1)/MA(1).
const double kArmaPacfMax = 0.997;

// Symbolic phi_1..phi_k (index 1..k; 0 unused) of the partial
// autocorrelations named in `r`.
std::vector<CoefMap> pacfToCoefSymbolic(const std::vector<std::string> &r) {
  std::vector<CoefMap> phi(1);
  for (size_t k = 1; k <= r.size(); ++k) {
    std::vector<CoefMap> next(k + 1);
    for (size_t i = 1; i < k; ++i) next[i] = coefSub(phi[i], coefMul(coefParam(r[k - 1]), phi[k - i]));
    next[k] = coefParam(r[k - 1]);
    phi = next;
  }
  return phi;
}

// The optimizer's name of the j-th partial autocorrelation coordinate of
// the AR ("ar") or MA ("ma") polynomial.
std::string armaCoordName(const std::string &prefix, int j) { return prefix + std::to_string(j) + "_r"; }

// The ARMA factor (DSL) on the optimizer's coordinates:
// (1-phi_1*B-...-phi_k*B^k), phi from <prefix><j>_r. Empty for k = 0.
// First appearance follows j: phi_1 = r_1 - r_1*r_2 - r_2*r_3 - ... -
// r_{k-1}*r_k, rendered by lowest-ranked name, introduces r_1..r_k in order.
std::string armaFactorConstrained(int k, const std::string &prefix) {
  if (k <= 0) return "";
  std::vector<std::string> r;
  std::map<std::string, int> order;
  for (int j = 1; j <= k; ++j) {
    r.push_back(armaCoordName(prefix, j));
    order[r.back()] = j - 1;
  }
  std::vector<CoefMap> phi = pacfToCoefSymbolic(r);
  std::ostringstream m;
  m << "(1";
  for (int j = 1; j <= k; ++j) {
    CoefMap c = coefNeg(phi[j]);
    if (c.empty()) continue;
    m << "+(" << renderCoef(c, order) << ")*B";
    if (j > 1) m << j;
  }
  m << ")";
  return m.str();
}

// The same factor on the natural coefficients, as in modelTF's ARIMA
// strings: "(1+ma1*B+...)" (MA) or "(1-ar1*B-...)" (AR). Empty for k = 0.
std::string armaFactorNatural(int k, bool ma) {
  if (k <= 0) return "";
  std::ostringstream m;
  m << "(1";
  for (int j = 1; j <= k; ++j) {
    m << (ma ? "+ma" : "-ar") << j << "*B";
    if (j > 1) m << j;
  }
  m << ")";
  return m.str();
}

// "NUM/DEN" -> "NUM" + numFactor + "/" + "DEN" + denFactor (split at the
// first '/' outside parentheses; the ES reduced forms have exactly one).
std::string appendFactors(const std::string &form, const std::string &numFactor, const std::string &denFactor) {
  if (numFactor.empty() && denFactor.empty()) return form;
  int depth = 0;
  for (size_t i = 0; i < form.size(); ++i) {
    char c = form[i];
    if (c == '(') ++depth;
    else if (c == ')') --depth;
    else if (c == '/' && depth == 0) return form.substr(0, i) + numFactor + "/" + form.substr(i + 1) + denFactor;
  }
  return form + numFactor + "/" + "1" + denFactor; // no denominator (not produced by any ES type)
}

// The ES reduced form `esForm` with ARMA(p,q) errors, on the natural
// coefficients (constrained = false) or the optimizer's coordinates.
std::string withArmaErrors(const std::string &esForm, int p, int q, bool constrained) {
  return appendFactors(esForm, constrained ? armaFactorConstrained(q, "ma") : armaFactorNatural(q, true),
                       constrained ? armaFactorConstrained(p, "ar") : armaFactorNatural(p, false));
}

// Partial autocorrelations r -> phi (1 - phi_1*B - ...), and D = dphi/dr.
void pacfToCoef(const vec &r, vec &phi, mat &D) {
  const arma::uword k = r.n_elem;
  phi.zeros(k);
  D.zeros(k, k);
  for (arma::uword j = 0; j < k; ++j) {
    vec phiOld = phi;
    mat Dold = D;
    for (arma::uword i = 0; i < j; ++i) {
      phi(i) = phiOld(i) - r(j) * phiOld(j - 1 - i);
      D.row(i) = Dold.row(i) - r(j) * Dold.row(j - 1 - i);
      D(i, j) -= phiOld(j - 1 - i);
    }
    phi(j) = r(j);
    D.row(j).zeros();
    D(j, j) = 1.0;
  }
}

// phi -> partial autocorrelations (the step-down recursion, inverse of
// pacfToCoef), each kept within |r| <= kArmaPacfMax (a polynomial outside
// the region, e.g. a caller's par0, gets a nearby one inside it).
vec coefToPacf(const vec &phiIn) {
  const double rmax = kArmaPacfMax;
  vec phi = phiIn;
  const arma::uword k = phi.n_elem;
  vec r(k, arma::fill::zeros);
  for (arma::uword j = k; j-- > 0;) {
    double rj = std::min(std::max(phi(j), -rmax), rmax);
    r(j) = rj;
    vec prev(j);
    for (arma::uword i = 0; i < j; ++i) prev(i) = (phi(i) + rj * phi(j - 1 - i)) / (1.0 - rj * rj);
    phi = prev;
  }
  return r;
}

// Natural ARMA coefficients (ma1..maq, then ar1..arp) -> the optimizer's
// coordinates r (same order).
vec armaNaturalToCoords(const vec &nat, int p, int q) {
  vec r(p + q);
  if (q > 0) r.head(q) = coefToPacf(-nat.head(q));
  if (p > 0) r.tail(p) = coefToPacf(nat.tail(p));
  return r;
}

// The optimizer's coordinates of the ARMA block (ma, then ar) starting at
// `pos` of `f` -> natural values in `nat`, and their block of the Jacobian
// d(natural)/d(f) in `J`.
void armaCoordsToNatural(const vec &f, arma::uword pos, int p, int q, vec &nat, mat &J) {
  auto block = [&](arma::uword start, int k, double sign) {
    if (k <= 0 || start + k > f.n_elem) return;
    vec phi;
    mat D;
    pacfToCoef(f.subvec(start, start + k - 1), phi, D);
    nat.subvec(start, start + k - 1) = sign * phi;
    J.submat(start, start, start + k - 1, start + k - 1) = sign * D;
  };
  block(pos, q, -1.0);
  block(pos + q, p, 1.0);
}

// Largest |partial autocorrelation| of 1 - phi_1*B - ... (the step-down
// recursion without clamping); >= 1 means a root on or inside the unit
// circle. Infinity when the recursion breaks down (|r| = 1 exactly).
double pacfAbsMax(const vec &phiIn) {
  vec phi = phiIn;
  double mx = 0.0;
  for (arma::uword j = phi.n_elem; j-- > 0;) {
    double rj = phi(j);
    mx = std::max(mx, std::fabs(rj));
    if (!(std::fabs(rj) < 1.0)) return arma::datum::inf;
    vec prev(j);
    for (arma::uword i = 0; i < j; ++i) prev(i) = (phi(i) + rj * phi(j - 1 - i)) / (1.0 - rj * rj);
    phi = prev;
  }
  return mx;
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

// The trigonometric types' seasonal rows of a report table in gain units.
// season<i> is on the scale of the standard seasonal parameter (see
// cycleGainsPerUnit()), which only applies with every harmonic of m: with
// a few of them it takes values far above 1 for moderate gains (taylor,
// AT{336,168,48,24}: season2 = 90, gain 0.54). Its row shows instead the
// gain of its cycles, |g| = (2/m)*season<i> with its sign ((1/m)*season<i>
// when its only cycle is period 2, which takes half the others' gain
// anyway), the standard error and |gradient| on that scale (the T-TEST is
// the same); par keeps season<i>. The rows are rebuilt from the table's
// own tokens ("at bound" is one), the header as it was.
std::string seasonRowsAsGains(const std::string &table, const TrigLayout &L, const std::vector<ESSlot> &slots,
                              const vec &par, const mat &covpar, const vec &grad) {
  size_t hdr = table.find("\nPARAM");
  if (hdr == std::string::npos) return table;
  size_t hdrEnd = table.find('\n', hdr + 1);
  size_t rowsStart = hdrEnd;
  if (rowsStart != std::string::npos && table.compare(rowsStart + 1, 3, "---") == 0)
    rowsStart = table.find('\n', rowsStart + 1);
  size_t rowsEnd = rowsStart == std::string::npos ? rowsStart : table.find("\n---", rowsStart);
  if (rowsEnd == std::string::npos) return table;
  auto tokens = [](const std::string &line) {
    std::istringstream is(line);
    std::vector<std::string> t;
    for (std::string w; is >> w;) {
      if (w == "bound" && !t.empty() && t.back() == "at") t.back() = "at bound";
      else t.push_back(w);
    }
    return t;
  };
  auto isNumber = [](const std::string &w) {
    char *end = nullptr;
    std::strtod(w.c_str(), &end);
    return !w.empty() && end == w.c_str() + w.size() && w != "NaN";
  };
  std::vector<std::vector<std::string>> rows = {tokens(table.substr(hdr + 1, hdrEnd - hdr - 1))};
  bool changed = false;
  std::istringstream body(table.substr(rowsStart + 1, rowsEnd - rowsStart - 1));
  for (std::string line; std::getline(body, line);) {
    std::vector<std::string> t = tokens(line);
    if (t.size() != rows[0].size()) return table;
    arma::uword k = 0;
    while (k < slots.size() && !(slots[k].role == ESRole::Cycle && slots[k].name == t[0])) ++k;
    if (k < slots.size() && k < par.n_elem) {
      size_t i = 0;
      while (i < L.fundamentals.size() && seasonParamName(i) != t[0]) ++i;
      if (i == L.fundamentals.size()) return table;
      bool onlyNyquist = true;
      for (size_t j = 0; j < L.cycles.size(); ++j)
        if (L.season[j] == i && !isNyquistCycle(L.cycles[j])) onlyNyquist = false;
      const double unit = (onlyNyquist ? 1.0 : 2.0) / L.fundamentals[i];
      t[1] = fmtFixed(unit * par(k));
      if (t.size() == 5) {
        if (isNumber(t[2])) {
          double se = k < covpar.n_rows && k < covpar.n_cols ? std::sqrt(std::fabs(covpar(k, k))) : std::strtod(t[2].c_str(), nullptr);
          t[2] = fmtFixed(unit * se);
        }
        if (k < grad.n_elem) t[4] = fmtFixed(std::fabs(grad(k)) / unit);
        else if (isNumber(t[4])) t[4] = fmtFixed(std::strtod(t[4].c_str(), nullptr) / unit);
      }
      changed = true;
    }
    rows.push_back(t);
  }
  if (!changed) return table;
  std::vector<size_t> widths = rows[0].size() == 5 ? std::vector<size_t>{10, 14, 14, 14, 14} : std::vector<size_t>{10, 14};
  return table.substr(0, hdr + 1) + paramTable(rows, widths) + table.substr(rowsEnd + 1);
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
// ARMA errors (ModelETSOptions::armaP/armaQ): the states move with the
// ARMA error d_t = y_t - yhat_t instead of e_t, and what is white, so what
// the least squares minimize, is the innovation a_t of
//   (1 - ar_1*B - ... - ar_p*B^p) d_t = (1 + ma_1*B + ... + ma_q*B^q) a_t,
// a_t = d_t - sum ar_j*d_{t-j} - sum ma_j*a_{t-j} (zero presample, as the
// conditional likelihood). At a missing observation the unknown is a_t
// (prior variance the same), and d_t = a_t + sum ar_j*d_{t-j} + sum
// ma_j*a_{t-j} still moves the states. Everything stays affine in the seed
// and the missing innovations, so the computation is the same with the
// ARMA memory added to the recursion, its adjoint and the Gram pass.
//
// x0 is not fully identified: a constant can move from the level to any
// seasonal and, for two periods with gcd g > 1, a g-periodic pattern from
// one seasonal to the other, leaving every error unchanged. The
// minimum-norm solution (on scaled columns) is put on this convention: each
// seasonal sums to zero over its period and has no pattern it shares with a
// smaller period (that part belongs to the smaller period's component). It
// only changes how level and seasonals split, never their sum.
//
// Trigonometric types (ModelETSOptions::cycles): each cycle j has two
// states rotating at lambda_j = 2*pi/p_j (one at p_j = 2), s_{j,t-1} in the
// prediction,
//   yhat_t = l_{t-1} + damp*b_{t-1} + sum_j s_{j,t-1},
//   s_{j,t}  =  cos(lambda_j) s_{j,t-1} + sin(lambda_j) s*_{j,t-1} + g_{j,1} d_t,
//   s*_{j,t} = -sin(lambda_j) s_{j,t-1} + cos(lambda_j) s*_{j,t-1} + g_{j,2} d_t
// (s_{j,t} = -s_{j,t-1} + g_{j,1} d_t at p_j = 2), so the seed has two
// values per cycle (one at p_j = 2) instead of m per seasonal. The cycle's
// component at t is its part of y_t, updated: s_{j,t-1} + g_{j,1} d_t (as a
// seasonal's is s_{i,t-m_i} + gamma_i d_t), so the irregular is again
// (1 - alpha - sum_j g_{j,1}) d_t. Distinct frequencies (validateCycles())
// make the seed identified: no convention is needed.
//
// The slope b_t is reported too (types with a trend), but it is a state,
// not a part of y_t: the level, seasonal, cycle and irregular components
// sum to y_t without it.

struct InnovationsResult {
  vec level;      // N, l_t
  vec slope;      // N, b_t (zeros without a trend)
  mat seasonal;   // N x K, s_i,t
  mat cycles;     // N x J, s_{j,t-1} + g_{j,1} d_t
  vec irregular;  // N, y_t - l_t - sum_i s_i,t - sum_j cycle_j,t (NaN where y_t is missing)
};

// A trigonometric cycle of the recursions (see above).
struct InnovationsCycle {
  double c = 1.0, s = 0.0; // cos/sin(2*pi/p)
  bool nyquist = false;    // p = 2: one state
  double g1 = 0.0, g2 = 0.0;
};

// The recursions of one ES model over the time points of z (NaN = missing).
// Inputs: the seed x0 (l, [b,] then one cycle of each seasonal, slot k of
// s_i being its value at the times congruent to k mod m_i), the errors
// (innovations, with ARMA errors) at the missing time points, and
// optionally the data. ar/ma: the ARMA errors' coefficients (empty: white
// noise). cycles: the trigonometric cycles (their seed values, s then s*,
// after the seasonals'; s only at p = 2).
class InnovationsRecursion {
 public:
  InnovationsRecursion(const vec &z, double alpha, double beta, double damp, bool hasTrend, const vec &gammas,
                       const std::vector<int> &periods, const vec &ar, const vec &ma,
                       const std::vector<InnovationsCycle> &cycles = {})
      : z_(z), alpha_(alpha), beta_(beta), phi_(hasTrend ? damp : 0.0), hasTrend_(hasTrend), gammas_(gammas),
        ar_(ar), ma_(ma), P_(ar.n_elem), Q_(ma.n_elem), cyc_(cycles),
        N_(z.n_elem), K_(periods.size()), J_(cycles.size()), off_(periods.size()), m_(periods.size()),
        offC_(cycles.size()), missPos_(z.n_elem, 0) {
    p_ = hasTrend ? 2 : 1;
    for (arma::uword i = 0; i < K_; ++i) {
      off_[i] = p_;
      m_[i] = (arma::uword)periods[i];
      p_ += m_[i];
    }
    for (arma::uword j = 0; j < J_; ++j) {
      offC_[j] = p_;
      p_ += cyc_[j].nyquist ? 1 : 2;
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
    run(x0, eMiss, withData, [&](arma::uword t, double et, double, double, const std::vector<vec> &, const vec &) {
      if (observed(t)) e(t) = et;
    });
    return e;
  }

  // The states, with the data.
  InnovationsResult states(const vec &x0, const vec &eMiss) const {
    InnovationsResult r;
    r.level.set_size(N_);
    r.slope.set_size(N_);
    r.seasonal.set_size(N_, K_);
    r.cycles.set_size(N_, J_);
    r.irregular.set_size(N_);
    run(x0, eMiss, true, [&](arma::uword t, double, double l, double b, const std::vector<vec> &S, const vec &cv) {
      r.slope(t) = b;
      double sumS = 0.0;
      for (arma::uword i = 0; i < K_; ++i) {
        r.seasonal(t, i) = S[i](t % m_[i]);
        sumS += r.seasonal(t, i);
      }
      for (arma::uword j = 0; j < J_; ++j) {
        r.cycles(t, j) = cv(j);
        sumS += cv(j);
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
    vec lamD(P_, arma::fill::zeros), lamA(Q_, arma::fill::zeros); // the ARMA memories (d_{t-1}, ... / a_{t-1}, ...)
    vec lamC(J_, arma::fill::zeros), lamCs(J_, arma::fill::zeros), newC(J_), newCs(J_); // the cycles' s, s*
    gMiss.zeros(M_);
    for (arma::uword t = N_; t-- > 0;) {
      // adjoint of d_t (the error that moves the states) and of e_t (the
      // innovation; equal without ARMA errors), through the updates of
      // step t, the memory shift and the step's own output
      double dBar = alpha_ * lamL + beta_ * lamB;
      for (arma::uword i = 0; i < K_; ++i) dBar += gammas_(i) * lamS[i](t % m_[i]);
      for (arma::uword j = 0; j < J_; ++j) {
        const InnovationsCycle &cy = cyc_[j];
        dBar += cy.g1 * lamC(j) + (cy.nyquist ? 0.0 : cy.g2 * lamCs(j));
        // the rotation's transpose
        newC(j) = cy.nyquist ? -lamC(j) : cy.c * lamC(j) - cy.s * lamCs(j);
        newCs(j) = cy.nyquist ? 0.0 : cy.s * lamC(j) + cy.c * lamCs(j);
      }
      double eBar = 0.0;
      if (P_ > 0) {
        dBar += lamD(0);
        for (arma::uword j = 0; j + 1 < P_; ++j) lamD(j) = lamD(j + 1);
        lamD(P_ - 1) = 0.0;
      }
      if (Q_ > 0) {
        eBar = lamA(0);
        for (arma::uword j = 0; j + 1 < Q_; ++j) lamA(j) = lamA(j + 1);
        lamA(Q_ - 1) = 0.0;
      }
      double newB = phi_ * (lamL + lamB);
      double memBar; // adjoint of sum ar_j*d_{t-j} + sum ma_j*e_{t-j}
      if (observed(t)) {
        // e_t = d_t - memory, d_t = y_t - (l + damp*b + sum_i s_i)
        eBar += w(t);
        dBar += eBar;
        memBar = -eBar;
        lamL -= dBar;
        newB -= phi_ * dBar;
        for (arma::uword i = 0; i < K_; ++i) lamS[i](t % m_[i]) -= dBar;
        newC -= dBar; // s_{j,t-1} in the prediction
      } else {
        // d_t = e_t + memory, e_t the unknown
        eBar += dBar;
        memBar = dBar;
        gMiss(missPos_[t]) = eBar;
      }
      for (arma::uword j = 0; j < P_; ++j) lamD(j) += ar_(j) * memBar;
      for (arma::uword j = 0; j < Q_; ++j) lamA(j) += ma_(j) * memBar;
      lamB = hasTrend_ ? newB : 0.0;
      lamC = newC;
      lamCs = newCs;
    }
    gSeed.zeros(p_);
    gSeed(0) = lamL;
    if (hasTrend_) gSeed(1) = lamB;
    for (arma::uword i = 0; i < K_; ++i) gSeed.subvec(off_[i], off_[i] + m_[i] - 1) = lamS[i];
    for (arma::uword j = 0; j < J_; ++j) {
      gSeed(offC_[j]) = lamC(j);
      if (!cyc_[j].nyquist) gSeed(offC_[j] + 1) = lamCs(j);
    }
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
    // the cycles' s and s* (column 1 + offC_j and the next one)
    mat Cs(nc, J_, arma::fill::zeros), Css(nc, J_, arma::fill::zeros);
    for (arma::uword j = 0; j < J_; ++j) {
      Cs(1 + offC_[j], j) = 1.0;
      if (!cyc_[j].nyquist) Css(1 + offC_[j] + 1, j) = 1.0;
    }
    mat G(nc, nc, arma::fill::zeros);
    const arma::uword blockSize = 256;
    mat buf(nc, blockSize);
    arma::uword nb = 0;
    vec d(nc), e(nc), mem(nc);
    mat Dh(nc, P_, arma::fill::zeros), Ah(nc, Q_, arma::fill::zeros); // ARMA memories, newest first
    for (arma::uword t = 0; t < N_; ++t) {
      mem.zeros();
      for (arma::uword j = 0; j < P_; ++j) mem += ar_(j) * Dh.col(j);
      for (arma::uword j = 0; j < Q_; ++j) mem += ma_(j) * Ah.col(j);
      if (observed(t)) {
        d = -(lev + phi_ * slo);
        for (arma::uword i = 0; i < K_; ++i) d -= S[i].col(t % m_[i]);
        for (arma::uword j = 0; j < J_; ++j) d -= Cs.col(j);
        d(0) += z_(t);
        e = d - mem;
        buf.col(nb++) = e;
        if (nb == blockSize) {
          G += buf * buf.t();
          nb = 0;
        }
      } else {
        e.zeros(); // the missing innovations enter separately (eMiss)
        d = mem;
      }
      lev += phi_ * slo + alpha_ * d;
      if (hasTrend_) slo = phi_ * slo + beta_ * d;
      for (arma::uword i = 0; i < K_; ++i) S[i].col(t % m_[i]) += gammas_(i) * d;
      for (arma::uword j = 0; j < J_; ++j) {
        const InnovationsCycle &cy = cyc_[j];
        if (cy.nyquist) {
          Cs.col(j) = -Cs.col(j) + cy.g1 * d;
        } else {
          vec sOld = Cs.col(j);
          Cs.col(j) = cy.c * sOld + cy.s * Css.col(j) + cy.g1 * d;
          Css.col(j) = -cy.s * sOld + cy.c * Css.col(j) + cy.g2 * d;
        }
      }
      for (arma::uword j = P_; j-- > 1;) Dh.col(j) = Dh.col(j - 1);
      if (P_ > 0) Dh.col(0) = d;
      for (arma::uword j = Q_; j-- > 1;) Ah.col(j) = Ah.col(j - 1);
      if (Q_ > 0) Ah.col(0) = e;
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
  // One pass of the recursions; visit(t, e_t, l_t, s, cv) after each step's
  // update (s[i](t % m_i) is then s_i,t; cv(j) cycle j's component,
  // s_{j,t-1} + g_{j,1} d_t; e_t the innovation).
  template <class Visit>
  void run(const vec &x0, const vec &eMiss, bool withData, Visit visit) const {
    double l = x0(0), b = hasTrend_ ? x0(1) : 0.0;
    std::vector<vec> S(K_);
    for (arma::uword i = 0; i < K_; ++i) S[i] = x0.subvec(off_[i], off_[i] + m_[i] - 1);
    vec cs(J_), css(J_, arma::fill::zeros), cv(J_);
    for (arma::uword j = 0; j < J_; ++j) {
      cs(j) = x0(offC_[j]);
      if (!cyc_[j].nyquist) css(j) = x0(offC_[j] + 1);
    }
    vec Dh(P_, arma::fill::zeros), Ah(Q_, arma::fill::zeros); // ARMA memories, newest first
    for (arma::uword t = 0; t < N_; ++t) {
      double mem = 0.0;
      for (arma::uword j = 0; j < P_; ++j) mem += ar_(j) * Dh(j);
      for (arma::uword j = 0; j < Q_; ++j) mem += ma_(j) * Ah(j);
      double dt, et;
      if (observed(t)) {
        double pred = l + phi_ * b;
        for (arma::uword i = 0; i < K_; ++i) pred += S[i](t % m_[i]);
        for (arma::uword j = 0; j < J_; ++j) pred += cs(j);
        dt = (withData ? z_(t) : 0.0) - pred;
        et = dt - mem;
      } else {
        et = eMiss(missPos_[t]);
        dt = et + mem;
      }
      l += phi_ * b + alpha_ * dt;
      if (hasTrend_) b = phi_ * b + beta_ * dt;
      for (arma::uword i = 0; i < K_; ++i) S[i](t % m_[i]) += gammas_(i) * dt;
      for (arma::uword j = 0; j < J_; ++j) {
        const InnovationsCycle &cy = cyc_[j];
        cv(j) = cs(j) + cy.g1 * dt;
        if (cy.nyquist) {
          cs(j) = -cs(j) + cy.g1 * dt;
        } else {
          double sOld = cs(j);
          cs(j) = cy.c * sOld + cy.s * css(j) + cy.g1 * dt;
          css(j) = -cy.s * sOld + cy.c * css(j) + cy.g2 * dt;
        }
      }
      for (arma::uword j = P_; j-- > 1;) Dh(j) = Dh(j - 1);
      if (P_ > 0) Dh(0) = dt;
      for (arma::uword j = Q_; j-- > 1;) Ah(j) = Ah(j - 1);
      if (Q_ > 0) Ah(0) = et;
      visit(t, et, l, b, S, cv);
    }
  }

  const vec &z_;
  double alpha_, beta_, phi_;
  bool hasTrend_;
  vec gammas_;
  vec ar_, ma_;
  arma::uword P_, Q_;
  std::vector<InnovationsCycle> cyc_;
  arma::uword N_, K_, J_, p_ = 0, M_ = 0;
  std::vector<arma::uword> off_, m_, offC_, missPos_;
};

InnovationsResult innovationsDecompose(const vec &z, double alpha, double beta, double damp, bool hasTrend,
                                       const vec &gammas, const std::vector<int> &periods, const vec &ar,
                                       const vec &ma, const std::vector<InnovationsCycle> &cycles = {}) {
  InnovationsRecursion rec(z, alpha, beta, damp, hasTrend, gammas, periods, ar, ma, cycles);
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

namespace {

// etsDecompose() for the trigonometric types: level, [slope,] one column per
// seasonality with cycles (season<i>, named as its parameter: the sum of its
// harmonics), irregular, inputs.
void etsDecomposeTrig(const vec &y, ETSType type, const std::vector<double> &cycles,
                      const std::vector<double> &fundamentals, const vec &par, const mat &tfout, mat &comp,
                      std::vector<std::string> &compNames, int armaP, int armaQ) {
  const TrigLayout L = trigLayout(cycles, fundamentals);
  const std::vector<ESSlot> slots = esSlotsTrig(type, L);
  const arma::uword N = y.n_elem, Ntf = tfout.n_cols, J = cycles.size();
  if (Ntf > 0 && tfout.n_rows < N)
    throw std::invalid_argument("etsDecompose: tfout must have at least as many rows as y");
  if (armaP < 0 || armaQ < 0) throw std::invalid_argument("etsDecompose: armaP and armaQ must be >= 0");
  if (par.n_elem < slots.size() + (arma::uword)(armaP + armaQ))
    throw std::invalid_argument("etsDecompose: par has fewer elements than the model has ES and ARMA parameters");

  const bool hasTrend = type == ETSType::AT || type == ETSType::DT;
  const arma::uword k = hasTrend ? 1 : 0; // the slope's column
  const arma::uword S = L.present.size(); // seasonal columns
  compNames = {"level"};
  if (hasTrend) compNames.push_back("slope");
  for (size_t i : L.present) compNames.push_back(seasonParamName(i));
  compNames.push_back("irregular");
  for (arma::uword i = 1; i <= Ntf; ++i) compNames.push_back("input" + std::to_string(i));
  comp.zeros(N, 2 + k + S + Ntf);
  if (Ntf > 0) comp.submat(0, 2 + k + S, N - 1, 1 + k + S + Ntf) = tfout.rows(0, N - 1);
  vec zh = y;
  if (Ntf > 0) zh -= arma::sum(tfout.rows(0, N - 1), 1);

  // par: level[, slope][, damp], then each seasonality's parameter
  // (esSlotsTrig() order), which sets its cycles' gains
  double alpha = 0, beta = 0, damp = 1;
  std::vector<double> gamma(L.fundamentals.size(), 0.0);
  size_t gi = 0;
  for (size_t i = 0; i < slots.size(); ++i) {
    switch (slots[i].role) {
      case ESRole::Level: alpha = par(i); break;
      case ESRole::Slope: beta = par(i); break;
      case ESRole::Damp: damp = par(i); break;
      case ESRole::Cycle: gamma[L.present[gi++]] = par(i); break;
      case ESRole::Seasonal: break; // not in a trigonometric type
    }
  }
  std::vector<InnovationsCycle> cyc(J);
  for (arma::uword j = 0; j < J; ++j) {
    cycleCosSin(cycles[j], cyc[j].c, cyc[j].s);
    cyc[j].nyquist = isNyquistCycle(cycles[j]);
    double a1, a2;
    cycleGainsPerUnit(L, j, a1, a2);
    cyc[j].g1 = a1 * gamma[L.season[j]];
    cyc[j].g2 = cyc[j].nyquist ? 0.0 : a2 * gamma[L.season[j]];
  }
  const arma::uword n0 = slots.size();
  vec ma = armaQ > 0 ? vec(par.subvec(n0, n0 + armaQ - 1)) : vec();
  vec ar = armaP > 0 ? vec(par.subvec(n0 + armaQ, n0 + armaQ + armaP - 1)) : vec();
  InnovationsResult ir = innovationsDecompose(zh, alpha, beta, damp, hasTrend, vec(), {}, ar, ma, cyc);
  comp.col(0) = ir.level;
  if (hasTrend) comp.col(1) = ir.slope;
  // each cycle into its seasonality's column (L.present is increasing)
  for (arma::uword j = 0; j < J; ++j) {
    const size_t col = std::lower_bound(L.present.begin(), L.present.end(), L.season[j]) - L.present.begin();
    comp.col(1 + k + col) += ir.cycles.col(j);
  }
  comp.col(1 + k + S) = ir.irregular;
}

} // namespace

void etsDecompose(const vec &y, const std::string &code, const std::vector<int> &seasonalPeriods,
                  const vec &par, const mat &tfout, mat &comp, std::vector<std::string> &compNames, int armaP,
                  int armaQ, const std::vector<double> &cycles, const std::vector<double> &harmonicsOf) {
  // Type and periods resolved as modelETS() does.
  int s = 12;
  ETSType type = parseETSType(code, s);
  if (isTrigEtsType(type)) {
    if (!seasonalPeriods.empty())
      throw std::invalid_argument("etsDecompose: the trigonometric types take their periods from harmonicsOf, not seasonalPeriods");
    etsDecomposeTrig(y, type, cycles, harmonicsOf, par, tfout, comp, compNames, armaP, armaQ);
    return;
  }
  if (!cycles.empty()) throw std::invalid_argument("etsDecompose: cycles are only for the trigonometric types (NT, AT, DT)");
  std::vector<int> periods = seasonalPeriods;
  std::sort(periods.begin(), periods.end());
  bool multiSeason = periods.size() > 1;
  if (periods.size() == 1) s = periods[0];
  const std::vector<ESSlot> slots = esSlots(type, multiSeason ? (int)periods.size() : 0);
  const arma::uword N = y.n_elem;
  const arma::uword Ntf = tfout.n_cols;
  if (Ntf > 0 && tfout.n_rows < N)
    throw std::invalid_argument("etsDecompose: tfout must have at least as many rows as y");
  if (armaP < 0 || armaQ < 0) throw std::invalid_argument("etsDecompose: armaP and armaQ must be >= 0");
  if (par.n_elem < slots.size() + (arma::uword)(armaP + armaQ))
    throw std::invalid_argument("etsDecompose: par has fewer elements than the model has ES and ARMA parameters");

  bool hasSeasonal = (type == ETSType::NA || type == ETSType::AA || type == ETSType::DA);
  std::vector<int> compPeriods = multiSeason ? periods : (hasSeasonal ? std::vector<int>{s} : std::vector<int>{});
  const arma::uword nSeasCols = compPeriods.size(); // none for the non-seasonal types
  bool hasTrend = type == ETSType::AN || type == ETSType::DN || type == ETSType::AA || type == ETSType::DA;
  const arma::uword k = hasTrend ? 1 : 0; // the slope's column
  compNames = {"level"};
  if (hasTrend) compNames.push_back("slope");
  for (arma::uword i = 1; i <= nSeasCols; ++i) compNames.push_back("season" + std::to_string(i));
  compNames.push_back("irregular");
  for (arma::uword i = 1; i <= Ntf; ++i) compNames.push_back("input" + std::to_string(i));

  comp.zeros(N, 2 + k + nSeasCols + Ntf);
  if (Ntf > 0) comp.submat(0, 2 + k + nSeasCols, N - 1, 1 + k + nSeasCols + Ntf) = tfout.rows(0, N - 1);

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
      case ESRole::Cycle: break; // not reached: trigonometric types return above
    }
  }
  // ARMA errors: ma1..maq, then ar1..arp, after the ES parameters
  const arma::uword n0 = slots.size();
  vec ma = armaQ > 0 ? vec(par.subvec(n0, n0 + armaQ - 1)) : vec();
  vec ar = armaP > 0 ? vec(par.subvec(n0 + armaQ, n0 + armaQ + armaP - 1)) : vec();
  InnovationsResult ir = innovationsDecompose(zh, alpha, beta, damp, hasTrend, gammas, compPeriods, ar, ma);
  comp.col(0) = ir.level;
  if (hasTrend) comp.col(1) = ir.slope;
  if (!compPeriods.empty()) comp.cols(1 + k, k + compPeriods.size()) = ir.seasonal;
  comp.col(1 + k + nSeasCols) = ir.irregular;
}

namespace {
ETSResult modelETSArmaAuto(const vec &y, const ModelETSOptions &opts);
ETSResult modelETSCyclesAuto(const vec &y, const ModelETSOptions &opts);
}

ETSResult modelETS(const vec &y, const ModelETSOptions &opts) {
  if (!opts.harmonicsOf.empty() && opts.cycles.empty()) return modelETSCyclesAuto(y, opts);
  if (opts.armaAuto) return modelETSArmaAuto(y, opts);
  std::vector<std::string> modelStrings = resolveModelInput(opts.model);
  if (modelStrings.empty())
    throw std::invalid_argument("modelETS: model must have at least one component (the ES type code)");

  int s = 12;
  ETSType type = parseETSType(modelStrings[0], s);
  bool bounded = opts.bounds == ETSBounds::Usual;
  // Several periods are used in increasing order, so that season<i>
  // belongs to the i-th smallest period: the seasonal parameters then
  // first appear in the reduced form in index order (season<i>'s
  // lowest-lag term is at B^m_i for NA/AA), which keeps par in the
  // documented level[, slope][, damp], season1..K order.
  std::vector<int> periods = opts.seasonalPeriods;
  std::sort(periods.begin(), periods.end());
  if (std::adjacent_find(periods.begin(), periods.end()) != periods.end())
    throw std::invalid_argument("modelETS: seasonalPeriods must not contain repeated periods");
  bool multiSeason = periods.size() > 1;
  if (periods.size() == 1) s = periods[0];
  const int P = opts.armaP, Q = opts.armaQ;
  if (P < 0 || Q < 0) throw std::invalid_argument("modelETS: armaP and armaQ must be >= 0");
  const bool hasArma = P + Q > 0;
  const bool trig = isTrigEtsType(type);
  if (trig && !opts.seasonalPeriods.empty())
    throw std::invalid_argument("modelETS: the trigonometric types take their periods from harmonicsOf, not seasonalPeriods");
  if (!trig && (!opts.cycles.empty() || !opts.harmonicsOf.empty()))
    throw std::invalid_argument("modelETS: cycles and harmonicsOf are only for the trigonometric types (NT, AT, DT)");
  const TrigLayout trigL = trig ? trigLayout(opts.cycles, opts.harmonicsOf) : TrigLayout{};
  const std::string naturalEsForm = trig ? buildReducedFormStringTrig(type, trigL)
                                    : multiSeason ? buildReducedFormStringGeneral(type, periods)
                                                  : buildReducedFormString(type, s);
  // With ARMA errors (see withArmaErrors()): what the table shows, on the
  // natural coefficients.
  const std::string naturalForm = withArmaErrors(trig ? stripSeasonZeroTerms(naturalEsForm) : naturalEsForm, P, Q, false);
  const std::vector<ESSlot> slots =
      trig ? esSlotsTrig(type, trigL) : esSlots(type, multiSeason ? (int)periods.size() : 0);
  // The trigonometric types (ARMA errors included): the factored exact
  // likelihood (see trigFactoredNoise()), and their seeds searched with it
  const bool trigFactored = trig;
  vec esStart = trig ? esInitialPar0Trig(type, trigL)
                     : multiSeason ? esInitialPar0General(type, (int)periods.size()) : esInitialPar0(type);
  if (trigFactored && opts.par0.is_empty() && opts.method != "NONE") esStart = trigSeedSearch(y, type, trigL, esStart);
  const arma::uword n0 = slots.size();
  std::vector<std::string> reducedForm = modelStrings;
  reducedForm[0] = withArmaErrors(bounded ? boundedReducedForm(naturalEsForm, slots) : naturalEsForm, P, Q, true);
  {
    // Defensive: the ES parameters (bounded coordinates) must be the
    // leading parameters, in slot order, then the MA and AR coordinates
    // (par is indexed that way below and documented in that order).
    std::vector<std::string> expected;
    for (const ESSlot &sl : slots) expected.push_back(bounded ? esBoundedName(sl) : sl.name);
    for (int j = 1; j <= Q; ++j) expected.push_back(armaCoordName("ma", j));
    for (int j = 1; j <= P; ++j) expected.push_back(armaCoordName("ar", j));
    if (parseModel({reducedForm[0]}).paramNames != expected)
      throw std::logic_error("modelETS: internal error, unexpected parameter order in the reduced form");
  }

  ModelTFOptions tfOpts;
  tfOpts.u = opts.u;
  tfOpts.model = reducedForm;
  tfOpts.nofs = opts.nofs;
  tfOpts.method = opts.method;
  tfOpts.outlier = opts.outlier;
  tfOpts.estimateInitial = opts.estimateInitial;
  tfOpts.forecastVarianceDf = opts.forecastVarianceDf;
  // The reduced-form estimation is always seeded from a per-type
  // starting point (esInitialPar0, never modelTF0's generic -0.1
  // default) -- necessary, not cosmetic: the reduced-form likelihood
  // surface has more than one local optimum, and starting from -0.1
  // converges to a spurious non-invertible fit instead of the textbook
  // ETS solution (confirmed empirically). A caller-supplied opts.par0
  // overrides it, same convention as modelTF's own par0.
  if (!opts.par0.is_empty()) tfOpts.par0 = opts.par0;
  else tfOpts.par0 = esStart;
  // With a par0 modelTF would fit EML from the seed directly; the cheap
  // conditional fit first (and EML from its optimum, with its Hessian) is
  // what a modelTF fit without par0 does. Not for the damped types: their
  // reduced-form likelihoods are multimodal, and the conditional fit moved
  // to another optimum in 6 of 16 DN/DA fits tried (mostly worse, once to
  // a degenerate one), against none of 38 for the other types (where one
  // spurious optimum was avoided and long series fit ~20% faster).
  // Nor for the trigonometric types: with small cycle parameters the
  // reduced form's MA has roots next to the unit circle, the conditional
  // objective is biased by the zero-presample transients (its value at the
  // true parameters of simulated series was up to 5x its optimum's), and
  // EML started from that optimum stayed at another local optimum.
  tfOpts.conditionalFirst = type != ETSType::DN && type != ETSType::DA && !trig;
  // A trigonometric reduced form can't reach its invertible mirror (its MA
  // is constrained by the cycle parameters), so the exact likelihood can
  // have an optimum outside the invertible region, which the default
  // penalty (built to pick between mirror optima) doesn't prevent: NT{24}
  // on hourly demand ended at a root of modulus 0.991, against an
  // invertible optimum (1.054) with a better exact likelihood. A weight of
  // 100 keeps the fit invertible to rounding; it changed no other fit tried
  // by more than 1e-5 in the objective (1e4 gave the same estimates).
  if (trig) tfOpts.invertibilityWeight = 100.0;
  // ...and their covariance, with several low, nearby cycle frequencies,
  // is too ill-conditioned for Durbin-Levinson (condition numbers up to
  // 1e21 on hourly data with cycles {168, 84, 24, 12}: NaN or objectives
  // off by hundreds): the square-root factorization takes over there (see
  // ModelTFOptions::squareRootExact; fits Durbin-Levinson handles are
  // unchanged, but for the forecast standard deviations).
  if (trig) tfOpts.squareRootExact = true;
  // ...but neither is accurate enough with many clustered cycles (13 on
  // half-hourly data: Durbin-Levinson NaN, the square root off by 30-15000
  // and not time-reversible, the optimizer stuck at the seed); the factored
  // form takes over (see ModelTFOptions::factoredNoise), the square root
  // remaining the fallback where it fails.
  if (trigFactored) tfOpts.factoredNoise = trigFactoredNoise(type, trigL, bounded, P, Q);
  // The cycles' initial states count as parameters in the criteria (two per
  // cycle, one at period 2): adding a harmonic to a seasonality adds no
  // smoothing parameter.
  if (trig) tfOpts.criterionExtraParams = cycleStateCount(opts.cycles);
  tfOpts.optimizer = opts.optimizer;
  tfOpts.infoCriterionRefN = opts.infoCriterionRefN;
  tfOpts.exactCriteria = opts.exactCriteria;
  tfOpts.fixedPar = opts.fixedPar;
  tfOpts.report = opts.report;
  tfOpts.covariance = opts.covariance;

  TFResult tfRes;
  std::vector<std::string> atBound;
  if (!bounded && !hasArma) {
    tfRes = modelTF(y, tfOpts);
  } else {
    // The optimizer works on other coordinates than the natural ones:
    // ETSBounds::Usual (see modelets.h) fits on the bounded
    // parameterization with every ES coordinate in its box (modelTF()'s
    // active-set loop, see ModelTFOptions, holds any that ends on a bound
    // fixed there and refits from the same starting point, until no new
    // parameter reaches a bound), and ARMA errors on the partial
    // autocorrelation coordinates (see withArmaErrors()).
    const arma::uword nArma = (arma::uword)(P + Q);
    vec natStart = esStart;
    natStart = arma::join_cols(natStart, vec(nArma, arma::fill::zeros)); // white-noise errors to start
    vec extraStart; // caller-supplied starting values beyond the ES and ARMA ones (inputs)
    if (!opts.par0.is_empty()) {
      arma::uword k = std::min(n0 + nArma, opts.par0.n_elem);
      natStart.subvec(0, k - 1) = opts.par0.subvec(0, k - 1);
      if (opts.par0.n_elem > n0 + nArma) extraStart = opts.par0.subvec(n0 + nArma, opts.par0.n_elem - 1);
    }
    vec start = natStart;
    if (bounded) start.head(n0) = esNaturalToBounded(slots, natStart.head(n0));
    if (hasArma) start.subvec(n0, n0 + nArma - 1) = armaNaturalToCoords(natStart.subvec(n0, n0 + nArma - 1), P, Q);
    {
      // Boxes: the ES coordinates' with ETSBounds::Usual (else free), the
      // partial autocorrelations' always.
      vec lo(n0 + nArma), hi(n0 + nArma);
      lo.fill(-arma::datum::inf);
      hi.fill(arma::datum::inf);
      for (arma::uword i = 0; bounded && i < n0; ++i) esRoleBox(slots[i].role, lo(i), hi(i));
      for (arma::uword i = n0; i < n0 + nArma; ++i) {
        lo(i) = -kArmaPacfMax;
        hi(i) = kArmaPacfMax;
      }
      tfOpts.lower = lo;
      tfOpts.upper = hi;
    }
    // modelTF pads a short par0 with its last value, so the inputs have
    // always started from the last ES coordinate; with ARMA coordinates
    // after it, that value is passed explicitly.
    if (extraStart.is_empty() && hasArma && opts.u.n_cols > 0)
      extraStart = vec(1, arma::fill::value(start(n0 - 1)));
    tfOpts.par0 = extraStart.is_empty() ? start : vec(arma::join_cols(start, extraStart));
    tfRes = modelTF(y, tfOpts);

    // Back to the natural scale (see boundedReducedForm and
    // armaCoordsToNatural); covpar by the delta method, with a fixed
    // coordinate contributing no variance and a parameter on a bound
    // getting no standard error (NaN row/column).
    vec f = tfRes.par;
    arma::uword n = f.n_elem;
    vec nat = f;
    mat J = arma::eye(n, n);
    if (bounded) esBoundedToNatural(slots, f, nat, J);
    if (hasArma) armaCoordsToNatural(f, n0, P, Q, nat, J);
    std::vector<std::string> names = parseModel(tfRes.model).paramNames;
    names.resize(n);
    std::vector<bool> onBound(n, false);
    for (arma::uword i = 0; i < n0 + nArma && i < n; ++i)
      if (bounded || i >= n0) onBound[i] = std::find(tfRes.atBound.begin(), tfRes.atBound.end(), names[i]) != tfRes.atBound.end();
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

    for (arma::uword i = 0; i < n0 && i < n; ++i) names[i] = slots[i].name;
    for (int j = 1; j <= Q && n0 + j - 1 < n; ++j) names[n0 + j - 1] = "ma" + std::to_string(j);
    for (int j = 1; j <= P && n0 + Q + j - 1 < n; ++j) names[n0 + Q + j - 1] = "ar" + std::to_string(j);
    for (arma::uword i = 0; i < n0 + nArma && i < n; ++i)
      if (onBound[i]) atBound.push_back(names[i]);
    vec se(n, arma::fill::value(arma::datum::nan));
    if (C.n_rows == n)
      for (arma::uword i = 0; i < n; ++i) se(i) = std::sqrt(std::fabs(C(i, i)));

    std::ostringstream note;
    if (bounded) note << "Bounds: usual\n";
    if (!atBound.empty()) {
      note << "At bound (held fixed):";
      for (auto &nm : atBound) note << " " << nm;
      note << "\n";
    }
    if (hasArma) note << "ARMA(" << P << "," << Q << ") errors: stationary and invertible\n";
    tfRes.table = rewriteParamTable(tfRes.table, names, nat, se, onBound, tfRes.grad, note.str());
    // "Model:" shows the reduced form in the natural parameters, matching
    // the rows above, not the internal slope_r/season*_r/ma*_r/ar*_r one.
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
  if (opts.components)
    etsDecompose(y, modelStrings[0], opts.seasonalPeriods, tfRes.par, tfRes.tfout, comp, compNames, P, Q, opts.cycles,
                 opts.harmonicsOf);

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
  result.initialParams = tfRes.initialParams;
  result.innovations = tfRes.innovations;
  result.convergenceFlag = tfRes.convergenceFlag;
  result.convergence = tfRes.convergence;
  result.atBound = atBound;
  result.armaP = P;
  result.armaQ = Q;
  if (trig) result.cycles = opts.cycles;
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
    if (trig) result.table = stripSeasonZeroTerms(result.table);
    if (trig && opts.report) result.table = seasonRowsAsGains(result.table, trigL, slots, result.par, result.covpar, tfRes.grad);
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

// ModelETSOptions::armaMaxOrder's default: min(max(2, s - 4), 6), s the
// smallest period above 1; 5 without one.
int defaultArmaMaxOrder(const std::vector<int> &periods) {
  int s = 0;
  for (int m : periods)
    if (m > 1 && (s == 0 || m < s)) s = m;
  return s == 0 ? 5 : std::min(std::max(2, s - 4), 6);
}

// ModelETSOptions::armaAuto (see modelets.h).
ETSResult modelETSArmaAuto(const vec &y, const ModelETSOptions &opts) {
  if (!opts.par0.is_empty())
    throw std::invalid_argument("modelETS: par0 can't be given with automatic ARMA identification");
  if (opts.method == "NONE")
    throw std::invalid_argument("modelETS: automatic ARMA identification needs an estimation method (EML or CML)");
  if (opts.identMethod != "CML" && opts.identMethod != "EML")
    throw std::invalid_argument("modelETS: identMethod must be \"CML\" or \"EML\"");
  const bool identExact = opts.identMethod == "EML";

  std::vector<std::string> modelStrings = resolveModelInput(opts.model);
  if (modelStrings.empty())
    throw std::invalid_argument("modelETS: model must have at least one component (the ES type code)");
  int s = 12;
  ETSType type = parseETSType(modelStrings[0], s);
  std::vector<int> periods;
  for (int m : opts.seasonalPeriods)
    if (m > 1) periods.push_back(m);
  if (periods.empty() && (type == ETSType::NA || type == ETSType::AA || type == ETSType::DA)) periods.push_back(s);
  if (isTrigEtsType(type))
    for (double p : opts.cycles) periods.push_back((int)std::floor(p)); // the shortest cycle sets the margin
  int maxOrder = opts.armaMaxOrder;
  if (maxOrder < 0) maxOrder = defaultArmaMaxOrder(periods);
  const arma::uword n0 =
      isTrigEtsType(type)
          ? esSlotsTrig(type, trigLayout(opts.cycles, opts.harmonicsOf)).size()
          : esSlots(type, opts.seasonalPeriods.size() > 1 ? (int)opts.seasonalPeriods.size() : 0).size();

  ModelETSOptions base = opts;
  base.armaAuto = false;
  base.armaP = base.armaQ = 0;

  // Candidates: identMethod (CML by default; EML with the exact likelihood's
  // criteria), no outliers, nothing reported (as modelETSauto's).
  auto candidateOpts = [&](int p, int q) {
    ModelETSOptions c = base;
    c.armaP = p;
    c.armaQ = q;
    c.method = opts.identMethod;
    if (identExact) c.exactCriteria = true;
    c.outlier = {0};
    c.components = false;
    c.report = false;
    c.covariance = false;
    return c;
  };
  ETSResult white = modelETS(y, candidateOpts(0, 0));

  // Hannan-Rissanen on the white-noise fit's residuals (the last infoN, its
  // own residual count; any non-finite one taken as 0): the conditional
  // residuals with identMethod CML, the exact likelihood's standardized
  // prediction errors with EML (their infoN counts every one of them).
  const vec &eFit = identExact ? white.innovations : white.e;
  vec e = eFit.tail(std::min<arma::uword>(eFit.n_elem, (arma::uword)std::max(0.0, white.infoN)));
  e.transform([](double v) { return std::isfinite(v) ? v : 0.0; });
  // The whole grid by hannanRissanenGrid() (one long AR, shared cross
  // products, one common sample): with 22 x 22 orders on hourly data, 529
  // separate hannanRissanen() calls took 11 s. Orders the series can't
  // take are cut down first.
  maxOrder = std::min(maxOrder, std::max(0, (int)e.n_elem / 4 - 2));
  int bestP = 0, bestQ = 0;
  double bestScore = arma::datum::inf;
  HRGridResult grid;
  try {
    grid = hannanRissanenGrid(e, maxOrder, maxOrder);
  } catch (...) {
    grid.ok = false;
  }
  for (int p = 0; grid.ok && p <= maxOrder; ++p) {
    for (int q = 0; q <= maxOrder; ++q) {
      double s2 = grid.sigma2(p, q);
      if (!std::isfinite(s2) || s2 <= 0) continue;
      // outside the region the fitted model can reach: discarded
      if (p > 0 && !(pacfAbsMax(grid.ar[p][q]) < kArmaPacfMax)) continue;
      if (q > 0 && !(pacfAbsMax(-grid.ma[p][q]) < kArmaPacfMax)) continue;
      // per-observation criteria, as modelTF's and the HK search's
      double N = (double)grid.nobsUsed, k = (double)(p + q);
      if (N - k - 1 <= 0) continue;
      double ld = std::log(s2), score = 0;
      switch (opts.armaCriterion) {
        case InformationCriterion::AIC: score = ld + 2.0 * k / N; break;
        // (per observation, as penalizeCriteria(): the correction over N)
        case InformationCriterion::AICc: score = ld + 2.0 * k / N + 2.0 * k * (k + 1) / (N * (N - k - 1)); break;
        case InformationCriterion::SBC: score = ld + k * std::log(N) / N; break;
        case InformationCriterion::HQC: score = ld + 2.0 * k * std::log(std::log(N)) / N; break;
      }
      if (score < bestScore) {
        bestScore = score;
        bestP = p;
        bestQ = q;
      }
    }
  }
  // the chosen orders' coefficients, bias-corrected, seed the joint fit
  vec seedAr, seedMa;
  if (bestP + bestQ > 0) {
    seedAr = grid.ar[bestP][bestQ];
    seedMa = grid.ma[bestP][bestQ];
    try {
      HRResult hr = hannanRissanen(e, mat(), {}, bestP, bestQ, {}, {}, {}, false, 0, true);
      if (hr.ok && hr.arCoef.is_finite() && hr.maCoef.is_finite()) {
        seedAr = hr.arCoef;
        seedMa = hr.maCoef;
      }
    } catch (...) {
    }
  }

  // The Hannan-Rissanen choice fitted jointly with the ES model, and both
  // compared on a common sample size (re-evaluated at their estimates,
  // without refitting, with their own parameter penalty).
  bool keep = false;
  double scoreWhite = arma::datum::nan, scoreArma = arma::datum::nan;
  vec jointPar;
  if (bestP + bestQ > 0) {
    try {
      vec seed = arma::join_cols(white.par.head(n0), seedMa, seedAr);
      if (white.par.n_elem > n0) seed = arma::join_cols(seed, white.par.tail(white.par.n_elem - n0));
      ModelETSOptions jo = candidateOpts(bestP, bestQ);
      jo.par0 = seed;
      ETSResult joint = modelETS(y, jo);
      double commonN = std::min(white.infoN, joint.infoN);
      auto rescore = [&](const ETSResult &fit, int p, int q) {
        ModelETSOptions ro = candidateOpts(p, q);
        ro.method = "NONE";
        ro.par0 = fit.par;
        ro.infoCriterionRefN = (int)commonN;
        ETSResult r = modelETS(y, ro);
        penalizeCriteria(r.AIC, r.AICc, r.SBC, r.HQC, r.infoN,
                         (int)fit.par.n_elem + (isTrigEtsType(type) ? cycleStateCount(opts.cycles) : 0) + r.initialParams);
        return criterionValue(r, opts.armaCriterion);
      };
      scoreWhite = rescore(white, 0, 0);
      scoreArma = rescore(joint, bestP, bestQ);
      keep = std::isfinite(scoreArma) && scoreArma < scoreWhite;
      jointPar = joint.par;
    } catch (...) {
      keep = false;
    }
  }

  ETSResult result;
  bool pruned = false;
  if (keep) {
    ModelETSOptions fo = base;
    fo.armaP = bestP;
    fo.armaQ = bestQ;
    fo.par0 = jointPar;
    result = modelETS(y, fo);
    // The trailing coefficients' significance (ModelETSOptions::
    // minAbsTStat): par = ES (n0), ma1..maq, ar1..arp, inputs; covpar on
    // the natural scale, NaN for a coefficient on its bound.
    if (opts.minAbsTStat > 0) {
      auto absT = [&](arma::uword i) {
        if (i >= result.par.n_elem || i >= result.covpar.n_rows || i >= result.covpar.n_cols) return arma::datum::inf;
        const double v = result.covpar(i, i);
        if (!std::isfinite(v) || v <= 0) return arma::datum::inf;
        return std::fabs(result.par(i)) / std::sqrt(v);
      };
      int p = bestP, q = bestQ;
      if (bestQ > 0 && absT(n0 + bestQ - 1) < opts.minAbsTStat) --q;
      if (bestP > 0 && absT(n0 + bestQ + bestP - 1) < opts.minAbsTStat) --p;
      if (p != bestP || q != bestQ) {
        pruned = true;
        if (p + q == 0) {
          result = modelETS(y, base);
        } else {
          // seeded from the joint fit (no outlier terms) without the dropped coefficients
          const arma::uword nAll = jointPar.n_elem;
          vec seed = jointPar.head(n0);
          if (q > 0) seed = arma::join_cols(seed, jointPar.subvec(n0, n0 + q - 1));
          if (p > 0) seed = arma::join_cols(seed, jointPar.subvec(n0 + bestQ, n0 + bestQ + p - 1));
          if (nAll > n0 + bestQ + bestP) seed = arma::join_cols(seed, jointPar.tail(nAll - n0 - bestQ - bestP));
          ModelETSOptions po = base;
          po.armaP = p;
          po.armaQ = q;
          po.par0 = seed;
          result = modelETS(y, po);
        }
      }
    }
  } else {
    result = modelETS(y, base);
  }
  result.armaPruned = pruned;
  result.armaPrunedFromP = keep ? bestP : 0;
  result.armaPrunedFromQ = keep ? bestQ : 0;
  result.armaIdentified = true;
  result.armaMaxOrder = maxOrder;
  result.armaHrP = bestP;
  result.armaHrQ = bestQ;
  result.armaScoreWhite = scoreWhite;
  result.armaScoreArma = scoreArma;
  // (no note in the table, on request 2026-11-11: the identification's
  // details are in the arma* fields above)
  return result;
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
    case ETSType::NT: return "NT";
    case ETSType::AT: return "AT";
    case ETSType::DT: return "DT";
  }
  return "NN";
}

// The natural (unrestricted-scale) reduced-form string for a candidate,
// for checkUnitRoots() -- the single-period and K>=2 forms modelETS()
// itself dispatches between (buildReducedFormString/
// buildReducedFormStringGeneral), picked the same way. Non-seasonal types
// ignore `seasonalPeriods` entirely (buildReducedFormString's `s` argument
// is unused for NN/AN/DN). A trigonometric type's keeps its "+0*cycle<j>_2"
// ordering terms, so that its parameters are in par's order.
std::string naturalReducedFormFor(ETSType type, const std::vector<int> &seasonalPeriods,
                                  const std::vector<double> &cycles = {},
                                  const std::vector<double> &fundamentals = {}) {
  if (isTrigEtsType(type)) return stripSeasonZeroTerms(buildReducedFormStringTrig(type, trigLayout(cycles, fundamentals)));
  if (isSeasonalEtsType(type) && seasonalPeriods.size() > 1)
    return buildReducedFormStringGeneral(type, seasonalPeriods);
  int s = (isSeasonalEtsType(type) && seasonalPeriods.size() == 1) ? seasonalPeriods[0] : 12;
  return buildReducedFormString(type, s);
}

// --- Automatic selection of the cycles (ModelETSOptions::harmonicsOf) ---

// The non-seasonal type with a trigonometric type's trend, and back.
ETSType trendTypeOf(ETSType type) {
  if (type == ETSType::AT) return ETSType::AN;
  if (type == ETSType::DT) return ETSType::DN;
  return ETSType::NN;
}
ETSType trigTypeOf(ETSType trend) {
  if (trend == ETSType::AN) return ETSType::AT;
  if (trend == ETSType::DN) return ETSType::DT;
  return ETSType::NT;
}

} // namespace

std::vector<double> harmonicCandidates(const std::vector<double> &fundamentals) {
  const std::vector<double> f = sortedFundamentals(fundamentals);
  std::vector<double> out;
  for (size_t i = 0; i < f.size(); ++i)
    for (double c : harmonicsOfSeason(f, i)) out.push_back(c);
  return out;
}

namespace {

// Centred moving average of length L (2xL for even L: weights 1/(2L) at the
// two ends), O(N) by prefix sums. Missing values are skipped and the weights
// renormalized; NaN where less than half the weight is observed, and at the
// ends, where the window doesn't fit.
vec centredMovingAverage(const vec &x, int L) {
  const arma::uword N = x.n_elem;
  vec out(N);
  out.fill(arma::datum::nan);
  const bool even = L % 2 == 0;
  const int h = even ? L / 2 : (L - 1) / 2;
  if (L < 2 || (arma::uword)(2 * h + 1) > N) return out;
  vec P(N + 1, arma::fill::zeros), C(N + 1, arma::fill::zeros); // prefix sums of values and of observed
  for (arma::uword i = 0; i < N; ++i) {
    const bool ok = std::isfinite(x(i));
    P(i + 1) = P(i) + (ok ? x(i) : 0.0);
    C(i + 1) = C(i) + (ok ? 1.0 : 0.0);
  }
  for (arma::uword t = (arma::uword)h; t + h < N; ++t) {
    // full-weight window: [t-h, t+h] (odd L) or [t-h+1, t+h-1] (even L)
    const arma::uword a = even ? t - h + 1 : t - h, b = even ? t + h - 1 : t + h;
    double s = P(b + 1) - P(a), w = C(b + 1) - C(a);
    if (even) {
      for (arma::uword e : {t - h, t + h})
        if (std::isfinite(x(e))) {
          s += 0.5 * x(e);
          w += 0.5;
        }
    }
    if (w >= 0.5 * L) out(t) = s / w;
  }
  return out;
}

// What the candidate cycles are screened on (see modelETSCyclesAuto()): y
// and the inputs minus their centred moving averages of length L, the
// longest seasonal period rounded. That trend estimate cancels every
// harmonic of L (and of the periods dividing it), so the detrended series
// keeps them all -- unlike the one-step innovations of a model with an
// adaptive level, a high-pass filter that hides slow cycles (the weekly
// one of half-hourly data). A series too short for the average (N <=
// 2L + 20) is not detrended; the regression then has a linear trend.
struct ScreeningData {
  vec d;                 // detrended y (NaN where unobserved or undefined)
  mat inputs;            // N x Nu, detrended the same way
  bool linearTrend = false;
};

ScreeningData screeningData(const vec &y, const mat &u, const std::vector<double> &fundamentals) {
  ScreeningData sd;
  const arma::uword N = y.n_elem;
  const int L = (int)std::lround(fundamentals.empty() ? 0.0 : fundamentals.back());
  const arma::uword Nu = (u.n_cols > 0 && u.n_rows >= N) ? u.n_cols : 0;
  sd.inputs.set_size(N, Nu);
  if (L >= 2 && N > (arma::uword)(2 * L + 20)) {
    sd.d = y - centredMovingAverage(y, L);
    for (arma::uword j = 0; j < Nu; ++j) {
      const vec uj = u.col(j).head(N);
      sd.inputs.col(j) = uj - centredMovingAverage(uj, L);
    }
  } else {
    sd.d = y;
    for (arma::uword j = 0; j < Nu; ++j) sd.inputs.col(j) = u.col(j).head(N);
    sd.linearTrend = true;
  }
  return sd;
}

// Screening p-values of the candidate periods `cand` given the cycles
// `kept`: the test of adding a candidate's cosine and sine (cosine only at
// period 2) to the regression of the detrended series on a constant, [a
// linear trend,] the inputs and the kept cycles' cosines and sines, with
// AR errors. The AR(p) (Yule-Walker, p <= 10 by AIC) is fitted to the
// residuals of the full regression, every candidate's regressors included,
// and whitens the series and every regressor (GLS, over the rows whose p
// lags are all observed); the error variance is that full regression's.
// (An AR fitted to the residuals without the candidates absorbs them: a
// sinusoid is an AR(2) with roots on the unit circle, and the whitening
// then removed the very cycles tested -- p = 0.56 for the yearly cycle of
// log airpas.) With too many candidates for the sample, no AR (p = 0).
// Chi-square with 2 (1) degrees of freedom. Missing values drop out.
std::vector<double> harmonicScreen(const ScreeningData &sd, const std::vector<double> &kept,
                                   const std::vector<double> &cand) {
  std::vector<double> pv(cand.size(), 1.0);
  const arma::uword N = sd.d.n_elem;
  auto addCycle = [&](std::vector<vec> &cols, double p) {
    const double w = 2.0 * arma::datum::pi / p;
    const vec t = arma::regspace<vec>(0, (double)N - 1);
    cols.push_back(arma::cos(w * t));
    if (!isNyquistCycle(p)) cols.push_back(arma::sin(w * t));
  };
  std::vector<vec> zc{vec(N, arma::fill::ones)};
  if (sd.linearTrend) zc.push_back(arma::regspace<vec>(0, (double)N - 1));
  for (arma::uword j = 0; j < sd.inputs.n_cols; ++j) zc.push_back(sd.inputs.col(j));
  for (double c : kept) addCycle(zc, c);
  mat Z(N, zc.size());
  for (size_t j = 0; j < zc.size(); ++j) Z.col(j) = zc[j];

  // the rows where the series and every regressor are observed
  std::vector<char> obs(N, 0);
  arma::uword nObs = 0;
  for (arma::uword t = 0; t < N; ++t)
    if (std::isfinite(sd.d(t)) && Z.row(t).is_finite()) {
      obs[t] = 1;
      ++nObs;
    }
  if (nObs < Z.n_cols + 10) return pv;

  // the candidates' regressors, and the full regression (Z and all of them)
  std::vector<mat> X(cand.size());
  arma::uword nx = 0;
  for (size_t i = 0; i < cand.size(); ++i) {
    std::vector<vec> xc;
    addCycle(xc, cand[i]);
    X[i].set_size(N, xc.size());
    for (size_t j = 0; j < xc.size(); ++j) X[i].col(j) = xc[j];
    nx += X[i].n_cols;
  }
  const bool fitAR = Z.n_cols + nx + 20 < nObs;
  mat Zfull = Z;
  if (fitAR)
    for (const mat &x : X) Zfull = arma::join_rows(Zfull, x);

  // OLS residuals of the full regression, zero where unobserved, for the
  // AR fit
  arma::uvec rows(nObs);
  for (arma::uword t = 0, k = 0; t < N; ++t)
    if (obs[t]) rows(k++) = t;
  mat Q0, R0;
  if (!arma::qr_econ(Q0, R0, mat(Zfull.rows(rows)))) return pv;
  const vec d0 = sd.d.elem(rows);
  vec r(N, arma::fill::zeros);
  r.elem(rows) = d0 - Q0 * (Q0.t() * d0);

  // AR(p) by Yule-Walker (Durbin-Levinson), p by AIC
  const int pmax = fitAR ? (int)std::min<arma::uword>(10, nObs / 10) : 0;
  vec g(pmax + 1, arma::fill::zeros);
  for (int k = 0; k <= pmax; ++k) {
    double s = 0;
    for (arma::uword t = (arma::uword)k; t < N; ++t)
      if (obs[t] && obs[t - k]) s += r(t) * r(t - k);
    g(k) = s / (double)nObs;
  }
  vec phi, best;
  if (g(0) > 0) {
    double v = g(0), bestAic = (double)nObs * std::log(v);
    for (int p = 1; p <= pmax; ++p) {
      double acc = g(p);
      for (int j = 1; j < p; ++j) acc -= phi(j - 1) * g(p - j);
      const double kp = acc / v;
      vec next(p);
      for (int j = 1; j < p; ++j) next(j - 1) = phi(j - 1) - kp * phi(p - j - 1);
      next(p - 1) = kp;
      phi = next;
      v *= (1.0 - kp * kp);
      if (!(v > 0)) break;
      const double aic = (double)nObs * std::log(v) + 2.0 * p;
      if (aic < bestAic) {
        bestAic = aic;
        best = phi;
      }
    }
  }
  const arma::uword p = best.n_elem;

  // whitened rows: t and its p lags observed
  std::vector<arma::uword> wr;
  for (arma::uword t = p; t < N; ++t) {
    bool ok = obs[t];
    for (arma::uword j = 1; ok && j <= p; ++j) ok = obs[t - j];
    if (ok) wr.push_back(t);
  }
  const arma::uword m = wr.size();
  if (m < Z.n_cols + 10) return pv;
  auto whiten = [&](const vec &x) {
    vec out(m);
    for (arma::uword i = 0; i < m; ++i) {
      double s = x(wr[i]);
      for (arma::uword j = 1; j <= p; ++j) s -= best(j - 1) * x(wr[i] - j);
      out(i) = s;
    }
    return out;
  };
  auto whitenCols = [&](const mat &A) {
    mat out(m, A.n_cols);
    for (arma::uword j = 0; j < A.n_cols; ++j) out.col(j) = whiten(A.col(j));
    return out;
  };
  mat Q, R;
  if (!arma::qr_econ(Q, R, whitenCols(Z))) return pv;
  const vec dw = whiten(sd.d);
  const vec e = dw - Q * (Q.t() * dw); // restricted residuals (no candidate)
  // the error variance: the full regression's (whitened), else e's
  double s2 = arma::dot(e, e) / (double)m;
  if (fitAR) {
    mat Qf, Rf;
    if (arma::qr_econ(Qf, Rf, whitenCols(Zfull)) && m > Zfull.n_cols + 10) {
      const vec ef = dw - Qf * (Qf.t() * dw);
      s2 = arma::dot(ef, ef) / (double)(m - Zfull.n_cols);
    }
  }
  if (!(s2 > 0)) return pv;
  for (size_t i = 0; i < cand.size(); ++i) {
    mat W = whitenCols(X[i]);
    W -= Q * (Q.t() * W);
    const vec We = W.t() * e;
    vec b;
    if (!arma::solve(b, mat(W.t() * W), We, arma::solve_opts::no_approx)) continue;
    const double stat = std::max(0.0, arma::dot(We, b)) / s2;
    pv[i] = isNyquistCycle(cand[i]) ? std::erfc(std::sqrt(stat / 2.0)) : std::exp(-stat / 2.0);
  }
  return pv;
}

ETSResult modelETSCyclesAuto(const vec &y, const ModelETSOptions &opts) {
  std::vector<std::string> modelStrings = resolveModelInput(opts.model);
  if (modelStrings.empty())
    throw std::invalid_argument("modelETS: model must have at least one component (the ES type code)");
  int s = 12;
  const ETSType type = parseETSType(modelStrings[0], s);
  if (!isTrigEtsType(type))
    throw std::invalid_argument("modelETS: harmonicsOf is only for the trigonometric types (NT, AT, DT)");
  if (!opts.par0.is_empty()) throw std::invalid_argument("modelETS: par0 can't be given with automatic cycle selection");

  CycleSelection sel;
  sel.done = true;
  sel.fundamentals = sortedFundamentals(opts.harmonicsOf);
  // the candidates (harmonicCandidates()' order) and the seasonality, index
  // into sel.fundamentals, of each
  std::vector<double> cand;
  std::vector<size_t> candSeason;
  for (size_t i = 0; i < sel.fundamentals.size(); ++i)
    for (double c : harmonicsOfSeason(sel.fundamentals, i)) {
      cand.push_back(c);
      candSeason.push_back(i);
    }

  // Every fit of the selection: white-noise errors under armaAuto (the
  // orders are identified on the selected model), no outliers, nothing
  // reported.
  const int P = opts.armaAuto ? 0 : opts.armaP, Q = opts.armaAuto ? 0 : opts.armaQ;
  auto selectionOpts = [&](const std::string &code) {
    ModelETSOptions o = opts;
    o.model = modelStrings;
    std::get<std::vector<std::string>>(o.model)[0] = code;
    o.armaAuto = false;
    o.armaP = P;
    o.armaQ = Q;
    o.outlier = {0};
    o.components = false;
    o.report = false;
    o.covariance = false;
    o.infoCriterionRefN = 0;
    o.exactCriteria = false;
    o.fixedPar.reset();
    o.par0.reset();
    return o;
  };
  const std::string trigCode = codeFor(type, {});

  // 1. The screening data (see screeningData(), harmonicScreen()): the
  // candidates are scored on the detrended series given the cycles kept,
  // never on a fitted model's innovations. The first screening, with no
  // cycle, orders sel.candidates.
  const ETSType trend = trendTypeOf(type);
  const arma::uword nT = esSlots(trend, 0).size();
  const ScreeningData sd = screeningData(y, opts.u, sel.fundamentals);
  auto screen = [&](const std::vector<double> &keptCycles, const std::vector<double> &periods) {
    return harmonicScreen(sd, keptCycles, periods);
  };
  const std::vector<double> pvFirst = screen({}, cand);
  {
    std::vector<size_t> order(cand.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return pvFirst[a] < pvFirst[b]; });
    for (size_t i : order) {
      sel.candidates.push_back(cand[i]);
      sel.pValues.push_back(pvFirst[i]);
    }
  }

  // 2. The fundamental of every seasonality (below), then forward
  // selection, the candidates left re-screened given the cycles kept so
  // far at every step, the strongest one fitted: a cycle already in the
  // model changes which others still show (with hourly data the daily
  // pattern hides the weekly harmonics from the first screening). par layout: the trend
  // parameters, one per seasonality with a cycle (increasing), then ma, ar
  // and the inputs'. Every parameter is estimated at each step (they are
  // few: a cycle of a seasonality already in the model adds none), from the
  // previous estimates; a seasonality's first cycle inserts its starting
  // value.
  auto withCycle = [&](const vec &prev, const std::vector<double> &cyc, double c) -> vec {
    if (prev.is_empty()) return vec();
    std::vector<double> next = cyc;
    next.push_back(c);
    const size_t before = cyc.empty() ? 0 : trigLayout(cyc, opts.harmonicsOf).present.size();
    const TrigLayout after = trigLayout(next, opts.harmonicsOf);
    if (after.present.size() == before) return prev;
    const size_t i = after.season.back();
    const arma::uword at =
        nT + (arma::uword)(std::find(after.present.begin(), after.present.end(), i) - after.present.begin());
    if (prev.n_elem < at) return vec();
    const vec seed = esInitialPar0Trig(type, after);
    vec head = prev.head(at), tail = prev.tail(prev.n_elem - at);
    return arma::join_cols(head, vec{seed(at)}, tail);
  };
  const double guard = 1.0 / (1.0 - 1e-3); // modelETSauto's guard for these types
  auto invertible = [&](const std::vector<double> &cyc, const vec &par) {
    ModelSpec spec =
        parseModel({withArmaErrors(buildReducedFormStringTrig(type, trigLayout(cyc, opts.harmonicsOf)), P, Q, false)});
    auto [numFlag, denFlag] = checkUnitRoots(spec.components[0], par, 1.0, guard);
    return !numFlag && !denFlag;
  };
  const InformationCriterion crit = opts.armaCriterion;
  std::vector<double> kept;
  vec keptPar;
  std::vector<size_t> pool(cand.size()); // indices into cand
  std::iota(pool.begin(), pool.end(), 0);

  // The fundamental of every seasonality first, fitted together (from the
  // default seeds) and always kept: the seasonalities are the user's
  // choice. Searched for, a long one could be lost altogether: an adaptive
  // level acts on the one-step innovations as a high-pass filter, which
  // hides a slow cycle (the weekly one of half-hourly data) from the
  // screening, and a forward search from such a level never finds the
  // model where the cycle takes over. If that fit fails, the search
  // starts from the non-seasonal type with this trend (its EML estimates
  // the seeds of the first fit), the first successful fit kept.
  {
    std::vector<size_t> fund;
    std::vector<double> cyc;
    for (size_t k = 0; k < cand.size(); ++k)
      if (cand[k] == sel.fundamentals[candSeason[k]]) {
        fund.push_back(k);
        cyc.push_back(cand[k]);
      }
    try {
      ModelETSOptions fo = selectionOpts(trigCode);
      fo.cycles = cyc;
      fo.method = "EML";
      ETSResult fit = modelETS(y, fo);
      const double score = criterionValue(fit, crit);
      if (std::isfinite(score) && invertible(cyc, fit.par)) {
        kept = cyc;
        keptPar = fit.par;
        for (size_t k : fund) {
          sel.tried.push_back(cand[k]);
          sel.triedPValues.push_back(pvFirst[k]);
          sel.accepted.push_back(true);
          sel.scores.push_back(score);
        }
        pool.erase(std::remove_if(pool.begin(), pool.end(),
                                  [&](size_t k) { return std::find(fund.begin(), fund.end(), k) != fund.end(); }),
                   pool.end());
      }
    } catch (...) {
    }
  }
  if (kept.empty()) {
    try {
      ModelETSOptions bo = selectionOpts(codeFor(trend, {}));
      bo.harmonicsOf.clear();
      bo.method = "EML";
      keptPar = modelETS(y, bo).par;
    } catch (...) {
      keptPar.reset();
    }
  }

  // Three failures in a row of a seasonality end the search of its
  // candidates only: the many strong harmonics of a short period must not
  // stop the search before a longer period's candidates are tried.
  std::vector<int> fails(sel.fundamentals.size(), 0);
  while (!pool.empty()) {
    std::vector<double> periods;
    for (size_t k : pool) periods.push_back(cand[k]);
    const std::vector<double> pv = screen(kept, periods);
    const size_t ib = (size_t)(std::min_element(pv.begin(), pv.end()) - pv.begin());
    if (!kept.empty() && !(pv[ib] < 0.05)) break;
    const size_t season = candSeason[pool[ib]];
    const double c = cand[pool[ib]];
    pool.erase(pool.begin() + (std::ptrdiff_t)ib);
    std::vector<double> cyc = kept;
    cyc.push_back(c);
    bool ok = false;
    double score = arma::datum::nan;
    ETSResult fit;
    try {
      ModelETSOptions fo = selectionOpts(trigCode);
      fo.cycles = cyc;
      fo.method = "EML";
      fo.par0 = withCycle(keptPar, kept, c);
      fit = modelETS(y, fo);
      score = criterionValue(fit, crit);
      ok = std::isfinite(score) && invertible(cyc, fit.par);
    } catch (...) {
      ok = false;
    }
    bool accept = false;
    if (ok && kept.empty()) {
      accept = true;
    } else if (ok) {
      // the model kept so far, on the new one's (shorter) sample, with its
      // parameters and its cycles' initial states counted
      try {
        ModelETSOptions ro = selectionOpts(trigCode);
        ro.cycles = kept;
        ro.method = "NONE";
        ro.par0 = keptPar;
        ro.exactCriteria = true;
        ro.infoCriterionRefN = (int)fit.infoN;
        ETSResult r = modelETS(y, ro);
        penalizeCriteria(r.AIC, r.AICc, r.SBC, r.HQC, r.infoN, (int)keptPar.n_elem + cycleStateCount(kept) + r.initialParams);
        accept = score < criterionValue(r, crit);
      } catch (...) {
        accept = false;
      }
    }
    sel.tried.push_back(c);
    sel.triedPValues.push_back(pv[ib]);
    sel.accepted.push_back(accept);
    sel.scores.push_back(score);
    if (accept) {
      kept = cyc;
      keptPar = fit.par;
      fails[season] = 0;
    } else if (!kept.empty() && ++fails[season] >= 3) {
      pool.erase(std::remove_if(pool.begin(), pool.end(), [&](size_t k) { return candSeason[k] == season; }),
                 pool.end());
    }
  }
  if (kept.empty()) throw std::runtime_error("modelETS: no fit of the cycle selection succeeded");

  // 4. The selected cycles by decreasing period, with every option, from
  // the last fit's estimates (the parameters don't depend on the order of
  // the cycles).
  std::vector<double> sorted = kept;
  std::stable_sort(sorted.begin(), sorted.end(), std::greater<double>());
  sel.selected = sorted;

  ModelETSOptions fo = opts;
  fo.cycles = sorted;
  if (!opts.armaAuto) fo.par0 = keptPar; // (automatic ARMA identification starts on its own)
  ETSResult res = modelETS(y, fo);
  res.cycleSelection = sel;   // (the selection is in cycleSelection, not in the table)
  return res;
}

} // namespace

AutoETSResult modelETSauto(const vec &y, const AutoETSOptions &opts) {
  // Same seasonalPeriods convention as modelETS() itself: sorted, no
  // repeats, so season<i> (when 2+ periods are used) belongs to the
  // i-th smallest one. Periods <= 1 carry no seasonality and are dropped,
  // so {1} (or {}) leaves only the non-seasonal types, as a scalar period
  // <= 1 did before seasonalPeriods became a vector.
  std::vector<int> seasonalPeriods;
  for (int s : opts.seasonalPeriods)
    if (s > 1) seasonalPeriods.push_back(s);
  std::sort(seasonalPeriods.begin(), seasonalPeriods.end());
  if (std::adjacent_find(seasonalPeriods.begin(), seasonalPeriods.end()) != seasonalPeriods.end())
    throw std::invalid_argument("modelETSauto: seasonalPeriods must not contain repeated periods");
  // Trigonometric seasonality (AutoETSOptions::harmonicsOf, the periods of
  // the seasonalities, with the cycles given in cycles or, cycles empty,
  // selected): NT/AT/DT instead of NA/AA/DA; seasonalPeriods (else the
  // longest period of harmonicsOf) only for Box-Cox.
  std::vector<double> cycles = opts.cycles; // with the selection, set once selected
  const bool trigMode = !opts.harmonicsOf.empty();
  if (opts.identMethod != "CML" && opts.identMethod != "EML")
    throw std::invalid_argument("modelETSauto: identMethod must be \"CML\" or \"EML\"");
  // Candidates fitted by exact ML and compared by the exact likelihood's
  // criteria: identMethod EML, and always in trigonometric mode.
  const bool exactCands = trigMode || opts.identMethod == "EML";
  const bool selectCyclesMode = trigMode && cycles.empty();
  if (!cycles.empty() && !trigMode)
    throw std::invalid_argument("modelETSauto: cycles need the periods of their seasonalities (harmonicsOf)");
  if (!cycles.empty()) trigLayout(cycles, opts.harmonicsOf); // validates them
  if (selectCyclesMode) harmonicCandidates(opts.harmonicsOf); // validates them
  std::vector<int> boxcoxPeriods = seasonalPeriods;
  if (trigMode && boxcoxPeriods.empty())
    boxcoxPeriods.push_back((int)std::lround(*std::max_element(opts.harmonicsOf.begin(), opts.harmonicsOf.end())));

  // Box-Cox, identical mechanism/convention to modelTFauto's own (see
  // autoarima.cpp) -- reused directly rather than reimplemented.
  vec yWork = y;
  bool boxcoxApplied = false;
  double lambda = 1.0;
  if (opts.boxcox != BoxCoxMode::None) {
    if (opts.boxcox == BoxCoxMode::Auto) {
      int period = boxcoxPeriods.empty()
                       ? 2
                       : *std::max_element(boxcoxPeriods.begin(), boxcoxPeriods.end());
      lambda = guerreroLambda(y, period, opts.boxcoxSearchLower, opts.boxcoxSearchUpper);
    } else if (opts.boxcox == BoxCoxMode::LogLevelTest) {
      // Gómez & Maravall's log/level test, exactly as modelTFauto uses it:
      // an airline model (0,1,1)(0,1,1)_s with mean -- (0,1,1) with mean
      // without seasonality -- fitted in levels and in logs, Jacobian-
      // corrected; every ES type is then fitted on the chosen scale.
      // logLevelTest() already generalizes to several seasonal periods
      // (autoarima.cpp), so seasonalPeriods is passed through unchanged.
      lambda = logLevelTest(y, boxcoxPeriods, opts.optimizer).preferLogs ? 0.0 : 1.0;
    } else {
      lambda = opts.boxcoxLambda;
    }
    yWork = boxcoxTransform(y, lambda);
    boxcoxApplied = true;
  }

  std::vector<ETSType> types = trigMode ? std::vector<ETSType>{ETSType::NN, ETSType::AN, ETSType::DN, ETSType::NT,
                                                               ETSType::AT, ETSType::DT}
                                        : applicableTypes(seasonalPeriods);
  // AutoETSOptions::dampedTrendOnLog: no undamped additive trend on logs.
  if (opts.dampedTrendOnLog && boxcoxApplied && lambda == 0.0)
    types.erase(std::remove_if(types.begin(), types.end(),
                               [](ETSType t) { return t == ETSType::AN || t == ETSType::AA || t == ETSType::AT; }),
                types.end());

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
  auto fitOneBy = [&](ETSType type, int refN, const vec &par, bool rescore, const char *fitMethod) -> AutoETSCandidate {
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
    if (isTrigEtsType(type)) {
      eopts.cycles = cycles;
      eopts.harmonicsOf = opts.harmonicsOf;
    }
    // By identMethod (CML by default), never opts.method (used only by the
    // final refit below) -- see the Pass 1/Pass 2 comment below for why
    // either likelihood gives a valid cross-type comparison on the common
    // sample.
    // (A trigonometric candidate whose conditional fit the guard below
    // rejects is refitted by exact ML, and in trigonometric mode every
    // candidate is fitted by exact ML: see fitOne.)
    eopts.method = rescore ? "NONE" : fitMethod;
    eopts.outlier = {0};
    eopts.optimizer = opts.optimizer;
    eopts.infoCriterionRefN = refN;
    eopts.exactCriteria = exactCands; // exact criteria (EML fits, and their re-scoring)
    eopts.bounds = opts.bounds;
    eopts.armaP = opts.armaP;
    eopts.armaQ = opts.armaQ;
    eopts.par0 = par; // empty => modelETS's own per-type default seeding
    eopts.components = false; // candidates are only scored
    eopts.report = false;     // (their own unit-root check is below)
    eopts.covariance = false; // standard errors never read
    eopts.estimateInitial = opts.estimateInitial;
    try {
      ETSResult res = modelETS(yWork, eopts);
      // (a trigonometric type's cycles' initial states counted too, as its
      // fits count them; and the estimated initial conditions, likewise)
      if (rescore)
        penalizeCriteria(res.AIC, res.AICc, res.SBC, res.HQC, res.infoN,
                         (int)par.n_elem + (isTrigEtsType(type) ? cycleStateCount(cycles) : 0) + res.initialParams);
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
      // A trigonometric type's MA has no seasonal lag structure (lag scale
      // 1), and roots on the circle are legitimate there: a cycle
      // parameter at 0 is a fixed harmonic (no box keeps the cycle
      // parameters off it, as the usual bounds keep a seasonal's), and the
      // exact fit's invertibility penalty leaves its estimates within ~1e-3
      // of the circle. Only roots clearly inside are rejected: |z| < 1 - 1e-3.
      const double threshold = isTrigEtsType(type) ? 1.0 / (1.0 - 1e-3) : 1.0 - 1e-6;
      bool reject;
      if (isTrigEtsType(type)) {
        // the roots of the expanded numerator are unreliable with many
        // clustered cycles (spurious moduli of 0.73 for roots within 1e-6 of
        // the circle); its factored form gives them accurately (the ARMA
        // errors' natural coefficients back to the callback's coordinates;
        // the AR part, DT's damping included, judged by the same threshold)
        const TrigLayout lay = trigLayout(cycles, opts.harmonicsOf);
        const arma::uword n0 = esSlotsTrig(type, lay).size();
        const int P = opts.armaP, Q = opts.armaQ;
        vec x = res.par;
        if (P + Q > 0 && x.n_elem >= n0 + (arma::uword)(P + Q))
          x.subvec(n0, n0 + P + Q - 1) = armaNaturalToCoords(res.par.subvec(n0, n0 + P + Q - 1), P, Q);
        FactoredNoise fn;
        reject = !trigFactoredNoise(type, lay, false, P, Q)(x, fn) || !(factoredMaxInverseRoot(fn) <= threshold);
        if (!reject) {
          arma::cx_vec arRoots;
          Poly a = fn.ar;
          if (a.n_elem > 1) arRoots = arma::roots(a);
          reject = arRoots.n_elem > 0 && !(arma::max(arma::abs(arRoots)) <= threshold);
        }
      } else {
        ModelSpec spec = parseModel(
            {withArmaErrors(naturalReducedFormFor(type, seasonalPeriods, cycles, opts.harmonicsOf), opts.armaP,
                            opts.armaQ, false)});
        auto [numFlag, denFlag] = checkUnitRoots(spec.components[0], res.par, lagScale, threshold);
        // A seasonal type fitted by exact ML (identMethod EML) keeps a
        // numerator on the circle: the exact likelihood estimates the
        // initial seasonal states, and with a stable seasonal pattern its
        // optimum is the seasonal parameter at its lower bound (a fixed
        // pattern), where the reduced-form MA tends to
        // (1 + B + ... + B^(m-1))(1 - (1 - level)B), with m - 1 roots on the
        // circle (|z|^m = 1 - 5e-7 at level 0.89, m = 24). That is the
        // estimate the final refit accepts, not the degenerate CML
        // configuration above; rejecting it left only NN/DN, and on logs a
        // damped trend extrapolating the hourly ramp (hourly demand: forecasts
        // and bounds exploding). Only the denominator (damping, ARMA errors'
        // AR) is checked for them.
        const bool exactSeasonal = std::string(fitMethod) == "EML" && isSeasonalEtsType(type);
        reject = (numFlag && !exactSeasonal) || denFlag;
      }
      // AA with its slope on the upper edge of the usual box (slope = level,
      // the slope taking each innovation in full): the trend then follows
      // every within-period ramp and, undamped, extrapolates it over the
      // horizon. Seen on smooth hourly profiles (m = 24, h = 48), where it
      // won the selection by far (AICc -7.33 against -6.40 for NA) and its
      // forecasts went from 15 to 594 in two days on a series between 14
      // and 29; its seasonal or damped alternatives compete instead. AN is
      // not affected (on short yearly series the same rule helped on some
      // collections and hurt on others).
      if (!reject && type == ETSType::AA && opts.bounds == ETSBounds::Usual && res.par.n_elem >= 2 &&
          res.par(0) > 0 && res.par(1) / res.par(0) >= 1.0 - 2.0 * kEsBoundEps)
        reject = true;
      if (reject) {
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
  // A trigonometric candidate whose conditional fit is rejected is refitted
  // by exact ML, and scored the same way (the criteria come from the
  // conditional residuals' variance for any method, and Pass 2 re-scores
  // on the common sample as for the others): the conditional likelihood
  // has no invertibility penalty and its trigonometric fits often end
  // non-invertible (MA roots 0.986-0.997 on airpas' six harmonics and
  // hourly demand), which left only NN/AN/DN; the exact one (with the
  // penalty weight 100) ends on or just off the circle. Where the
  // conditional fit is invertible it is kept, as for the other types
  // (NT{12,6} on airpas: AICc -4.63, against -1.99 at the exact fit).
  // In trigonometric mode every candidate is fitted by EML and scored by the
  // exact likelihood's criteria (AutoETSOptions::cycles): the conditional
  // criteria of the trigonometric fits on the invertibility boundary were
  // dominated by the zero-presample transients (hourly demand: DN won).
  // With identMethod EML every candidate is fitted by EML and scored by the
  // exact criteria likewise.
  auto fitOne = [&](ETSType type, int refN, const vec &par, bool rescore) -> AutoETSCandidate {
    if (exactCands) return fitOneBy(type, refN, par, rescore, "EML");
    AutoETSCandidate c = fitOneBy(type, refN, par, rescore, "CML");
    if (!rescore && !c.ok && isTrigEtsType(type)) c = fitOneBy(type, refN, par, rescore, "EML");
    return c;
  };
  // Re-scores the successful candidates on their common (minimum) sample.
  auto rescoreCommon = [&](std::vector<AutoETSCandidate> &cands) {
    double commonN = -1;
    for (auto &c : cands)
      if (c.ok && (commonN < 0 || c.infoN < commonN)) commonN = c.infoN;
    if (commonN <= 0) return;
    for (auto &c : cands) {
      if (!c.ok) continue;
      AutoETSCandidate rescored = fitOne(c.type, (int)commonN, c.par, true);
      if (rescored.ok) c = rescored;
      else c.ok = false;
    }
  };

  // Pass 1: fit every applicable type at its own native sample size (each
  // ES type implies a different differencing/presample-loss pattern, per
  // the reduced-form strings above -- so these scores
  // aren't yet comparable to each other).
  //
  // Both this pass and Pass 2 below fit by AutoETSOptions::identMethod, CML
  // by default (the exception, a trigonometric candidate whose CML fit is
  // rejected, is refitted by EML but still scored by the CML residuals'
  // criteria), never the per-call opts.method -- not just for speed, but
  // because either likelihood's terms make the cross-type comparison valid
  // on a common window, which opts.method's choice need not. A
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
  // The exact likelihood's terms (ModelTFOptions::exactCriteria) have the
  // same property: the differenced series' exact prediction error at t is
  // y_t's given all of y's past (unit Jacobian, the diffuse likelihood), so
  // on a common trailing window they compare the same random variables
  // too, without the conditional residuals' zero-presample transients;
  // identMethod EML and the trigonometric mode use them. Otherwise CML, as
  // modelTFauto's conditional search (its exact search is the counterpart
  // of identMethod EML). opts.method (default "EML") still governs only the
  // final refit of the winning type below, same as modelTFauto's own final
  // refit is EML regardless of how its search scored candidates.
  //
  // Pass 2 (rescoreCommon): put every successful candidate on a common
  // sample size (the minimum infoN actually achieved among them), then
  // re-rank by the now-common-N score -- exactly modelTFauto's own
  // common-sample-size step (see autoarima.cpp). No re-fit:
  // infoCriterionRefN doesn't change what is fitted, only which residuals
  // count toward the criteria, so each candidate is re-evaluated at its
  // pass-1 par (method "NONE") and given back its own parameter penalty
  // (penalizeCriteria) -- the same as modelTFauto's own pass.
  //
  // With harmonicsOf the cycles are selected first: NN/AN/DN are fitted and
  // compared, the cycles selected with the trigonometric type of the best
  // one's trend (modelETS with harmonicsOf), and then NT/AT/DT fitted with
  // them; all six compared as usual.
  std::vector<AutoETSCandidate> tried;
  CycleSelection selection;
  ETSType selType = ETSType::NT; // the type the cycles were selected with,
  vec selPar;                    // and its fit (the start of that candidate)
  if (selectCyclesMode) {
    // (NN/AN/DN in that order, without AN under AutoETSOptions::dampedTrendOnLog)
    for (ETSType t : types)
      if (!isTrigEtsType(t)) tried.push_back(fitOne(t, 0, vec(), false));
    std::vector<AutoETSCandidate> trends = tried;
    rescoreCommon(trends);
    const AutoETSCandidate *bestTrend = nullptr;
    for (auto &c : trends)
      if (c.ok && (!bestTrend || c.score < bestTrend->score)) bestTrend = &c;
    selType = trigTypeOf(bestTrend ? bestTrend->type : ETSType::NN);
    ModelETSOptions so;
    so.model = modelFor(codeFor(selType, seasonalPeriods));
    so.u = opts.u;
    so.harmonicsOf = opts.harmonicsOf;
    so.method = "EML";
    so.outlier = {0};
    so.optimizer = opts.optimizer;
    so.bounds = opts.bounds;
    so.armaP = opts.armaP;
    so.armaQ = opts.armaQ;
    so.armaCriterion = opts.infoCriterion;
    so.estimateInitial = opts.estimateInitial;
    so.components = false;
    so.report = false;
    so.covariance = false;
    ETSResult sres = modelETS(yWork, so);
    cycles = sres.cycles;
    selection = sres.cycleSelection;
    selPar = sres.par;
  }
  for (ETSType t : types)
    if (!selectCyclesMode || isTrigEtsType(t))
      tried.push_back(fitOne(t, 0, selectCyclesMode && t == selType ? selPar : vec(), false));
  rescoreCommon(tried);

  AutoETSResult result;
  result.tried = tried;
  result.boxcoxApplied = boxcoxApplied;
  result.boxcoxLambda = lambda;
  if (trigMode) result.cycles = cycles;
  result.cycleSelection = selection;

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
  if (isTrigEtsType(best->type)) {
    finalOpts.cycles = cycles;
    finalOpts.harmonicsOf = opts.harmonicsOf;
  }
  finalOpts.method = opts.method;
  finalOpts.outlier = {0};
  finalOpts.optimizer = opts.optimizer;
  finalOpts.bounds = opts.bounds;
  finalOpts.armaP = opts.armaP;
  finalOpts.armaQ = opts.armaQ;
  finalOpts.armaAuto = opts.armaAuto;
  finalOpts.identMethod = opts.identMethod;
  finalOpts.estimateInitial = opts.estimateInitial;
  finalOpts.forecastVarianceDf = opts.forecastVarianceDf;
  finalOpts.minAbsTStat = opts.minAbsTStat;
  finalOpts.armaCriterion = opts.infoCriterion;
  // the default largest order from the series' periods, also when the
  // selected type is not seasonal
  // (from the cycles, the shortest rounded down, in trigonometric mode)
  std::vector<int> armaPeriods = seasonalPeriods;
  if (trigMode) {
    armaPeriods.clear();
    for (double p : cycles) armaPeriods.push_back((int)std::floor(p));
  }
  finalOpts.armaMaxOrder = opts.armaMaxOrder >= 0 ? opts.armaMaxOrder : defaultArmaMaxOrder(armaPeriods);
  finalOpts.components = opts.components;
  finalOpts.nofs.empty = false;
  finalOpts.nofs.isCount = true;
  finalOpts.nofs.count = (double)opts.h;
  // (In trigonometric mode the candidates are EML fits, so with method EML
  // the final fit starts from the winner's estimates: the same likelihood,
  // and covpar comes from the observed Hessian now, so the objection above
  // no longer applies; long-cycle fits from the default seeds take seconds.)
  if (trigMode && !opts.armaAuto && opts.method == "EML") finalOpts.par0 = best->par;
  result.fit = modelETS(yWork, finalOpts);

  return result;
}

} // namespace tf
