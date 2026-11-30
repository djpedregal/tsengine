#include "modelspec.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace tf {

int Factor::maxPower() const {
  int m = 0;
  for (auto &t : terms) m = std::max(m, t.power);
  return m;
}

bool Factor::isNumeric() const {
  for (auto &t : terms)
    if (t.isParam) return false;
  return true;
}

Poly Factor::evaluate(const vec &x) const {
  Poly p(maxPower() + 1, arma::fill::zeros);
  for (auto &t : terms) {
    double val = t.exprFn ? t.exprFn(x) : (t.isParam ? t.coef * x(t.paramIndex) : t.coef);
    p(t.power) += val;
  }
  return p;
}

Poly Factor::derivative(const vec &x, int k) const {
  Poly p(maxPower() + 1, arma::fill::zeros);
  for (auto &t : terms) {
    if (t.exprFn) p(t.power) += t.dexprFn(x, k);
    else if (t.isParam && t.paramIndex == k) p(t.power) += t.coef;
  }
  return p;
}

namespace {
bool hasNonIntegerCoefficient(const Poly &p) {
  for (double v : p)
    if (v != std::round(v)) return true;
  return false;
}
} // namespace

// Numeric factors with non-integer coefficients (a trigonometric cycle's
// 1-2cos(l)B+B^2) are multiplied first, in double-double
// (convProductAccurate()): nearby cycles' factors cancel heavily, and
// their plain product's errors (up to ~1e-6 relative with long hourly
// cycles) changed the exact likelihood by hundreds. Integer factors
// multiply exactly either way, so those models keep the plain product.
Poly PolyExpr::evaluate(const vec &x) const {
  std::vector<Poly> vals;
  vals.reserve(factors.size());
  size_t nNumeric = 0;
  bool nonInteger = false;
  for (auto &f : factors) {
    vals.push_back(f.evaluate(x));
    if (f.isNumeric()) {
      ++nNumeric;
      nonInteger = nonInteger || hasNonIntegerCoefficient(vals.back());
    }
  }
  if (nNumeric < 2 || !nonInteger) {
    Poly p({1.0});
    for (auto &v : vals) p = arma::conv(p, v);
    return p;
  }
  std::vector<Poly> numeric;
  for (size_t i = 0; i < factors.size(); ++i)
    if (factors[i].isNumeric()) numeric.push_back(vals[i]);
  Poly p = convProductAccurate(numeric);
  for (size_t i = 0; i < factors.size(); ++i)
    if (!factors[i].isNumeric()) p = arma::conv(p, vals[i]);
  return p;
}

// Product rule: sum over the factors of (that factor's derivative) times
// (all the other factors).
Poly PolyExpr::derivative(const vec &x, int k) const {
  std::vector<Poly> vals;
  vals.reserve(factors.size());
  for (auto &f : factors) vals.push_back(f.evaluate(x));
  arma::uword len = 1;
  for (auto &v : vals) len += v.n_elem - 1;
  Poly total(len, arma::fill::zeros);
  for (size_t m = 0; m < factors.size(); ++m) {
    Poly dm = factors[m].derivative(x, k);
    if (!dm.is_zero()) {
      for (size_t l = 0; l < factors.size(); ++l)
        if (l != m) dm = arma::conv(dm, vals[l]);
      total += dm;
    }
  }
  return total;
}

namespace {

std::string stripSpaces(const std::string &s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s)
    if (c != ' ') out.push_back(c);
  return out;
}

// Splits at the first '/' found at parenthesis depth 0. Second element is
// empty when there is no such '/' (denominator defaults to 1).
std::pair<std::string, std::string> splitTopLevelDiv(const std::string &s) {
  int depth = 0;
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '(') depth++;
    else if (s[i] == ')') depth--;
    else if (s[i] == '/' && depth == 0) return {s.substr(0, i), s.substr(i + 1)};
  }
  return {s, ""};
}

// Throws if the parentheses in a model string don't balance -- otherwise an
// unclosed factor would be silently dropped by the splitting below.
void checkBalancedParens(const std::string &s) {
  int depth = 0;
  for (char c : s) {
    if (c == '(') depth++;
    else if (c == ')' && --depth < 0) break;
  }
  if (depth != 0)
    throw std::invalid_argument("modelTF: unbalanced parentheses in model string '" + s + "'");
}

// Returns the contents (without the enclosing parens) of every top-level
// "(...)" group in `s`. If `s` doesn't start with '(' at all, the whole
// string is a single implicit factor (an unparenthesized numerator or
// denominator is auto-wrapped this way). Text between top-level groups
// (e.g. the "*" in "(1+a*B)*(1-B)") throws rather than being dropped.
std::vector<std::string> splitTopLevelParenFactors(const std::string &s) {
  std::vector<std::string> factors;
  if (s.empty()) return factors;
  if (s[0] != '(') {
    factors.push_back(s);
    return factors;
  }
  int depth = 0;
  size_t start = 0;
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '(') {
      if (depth == 0) start = i + 1;
      depth++;
    } else if (s[i] == ')') {
      depth--;
      if (depth == 0) factors.push_back(s.substr(start, i - start));
    } else if (depth == 0) {
      throw std::invalid_argument("modelTF: unexpected '" + std::string(1, s[i]) + "' outside parentheses in '" + s +
                                  "' (each polynomial factor must be enclosed in parentheses)");
    }
  }
  return factors;
}

// Splits factor content into signed terms, e.g. "1-a1*B+a2*B2" ->
// [(+1,"1"), (-1,"a1*B"), (+1,"a2*B2")]. A sign right after '*', '/' or '^'
// is unary, part of the same term (e.g. "a*-b*B", "a^-1*B").
std::vector<std::pair<double, std::string>> splitSignedTerms(const std::string &s) {
  std::vector<std::pair<double, std::string>> terms;
  if (s.empty()) return terms;
  size_t termStart = 0;
  double curSign = 1.0;
  if (s[0] == '+' || s[0] == '-') {
    curSign = (s[0] == '-') ? -1.0 : 1.0;
    termStart = 1;
  }
  int depth = 0;
  for (size_t i = termStart; i <= s.size(); ++i) {
    bool atEnd = (i == s.size());
    if (!atEnd) {
      if (s[i] == '(') depth++;
      else if (s[i] == ')') depth--;
    }
    bool afterOp = (i > termStart && (s[i - 1] == '*' || s[i - 1] == '/' || s[i - 1] == '^'));
    bool isSplit = (!atEnd && depth == 0 && !afterOp && (s[i] == '+' || s[i] == '-'));
    if (atEnd || isSplit) {
      std::string term = s.substr(termStart, i - termStart);
      if (!term.empty()) terms.push_back({curSign, term});
      if (!atEnd) {
        curSign = (s[i] == '-') ? -1.0 : 1.0;
        termStart = i + 1;
      }
    }
  }
  return terms;
}

bool isDigitsOrDot(const std::string &s) {
  if (s.empty()) return false;
  for (char c : s)
    if (!std::isdigit((unsigned char)c) && c != '.') return false;
  return true;
}

bool isIdentChar(char c) {
  return std::isalnum((unsigned char)c) || c == '_';
}

// True for the plain single-token coefficients every pre-existing model
// string already uses (a bare parameter name or a numeric literal) --
// exactly the set parseTerm's original coefPart handling already covered.
// Anything else (containing '+','-','*','(' ) is a compound expression,
// routed through parseCoefExpr instead.
bool isBareIdentOrNumber(const std::string &s) {
  if (s.empty()) return false;
  for (char c : s)
    if (!isIdentChar(c) && c != '.') return false;
  return true;
}

using CoefFn = std::function<double(const vec &)>;
using CoefDerivFn = std::function<double(const vec &, int)>; // d/dx(k)

// A coefficient expression and its derivative with respect to each
// parameter (forward-mode differentiation, rule by rule).
struct CoefFnD {
  CoefFn f;
  CoefDerivFn d;
};

// The parser's closures hold their operands through shared pointers: held
// by value, every node's f and d would each copy both closures of every
// operand, doubling the size per level (a sum of n terms held 2^n copies of
// its leaves, so long expressions exhausted the memory).
using CoefPtr = std::shared_ptr<const CoefFnD>;
CoefPtr shareCoef(CoefFnD v) { return std::make_shared<const CoefFnD>(std::move(v)); }

// Functions available inside a coefficient expression. One argument:
// logistic(v) = 1/(1+exp(-v)) maps the real line onto (0,1), the usual
// building block for a range constraint (a+(b-a)*logistic(v) lies in
// (a,b)); exp(v) gives a positive coefficient. Two arguments: min, max.
const std::unordered_map<std::string, double (*)(double)> &unaryCoefFunctions() {
  static const std::unordered_map<std::string, double (*)(double)> fns = {
      {"exp", +[](double v) { return std::exp(v); }},
      {"log", +[](double v) { return std::log(v); }},
      {"log10", +[](double v) { return std::log10(v); }},
      {"sqrt", +[](double v) { return std::sqrt(v); }},
      {"abs", +[](double v) { return std::fabs(v); }},
      {"sin", +[](double v) { return std::sin(v); }},
      {"cos", +[](double v) { return std::cos(v); }},
      {"tan", +[](double v) { return std::tan(v); }},
      {"atan", +[](double v) { return std::atan(v); }},
      {"tanh", +[](double v) { return std::tanh(v); }},
      {"logistic", +[](double v) { return 1.0 / (1.0 + std::exp(-v)); }},
  };
  return fns;
}

// Their derivatives, same keys.
const std::unordered_map<std::string, double (*)(double)> &unaryCoefDerivatives() {
  static const std::unordered_map<std::string, double (*)(double)> fns = {
      {"exp", +[](double v) { return std::exp(v); }},
      {"log", +[](double v) { return 1.0 / v; }},
      {"log10", +[](double v) { return 1.0 / (v * std::log(10.0)); }},
      {"sqrt", +[](double v) { return 0.5 / std::sqrt(v); }},
      {"abs", +[](double v) { return (v > 0) ? 1.0 : (v < 0 ? -1.0 : 0.0); }},
      {"sin", +[](double v) { return std::cos(v); }},
      {"cos", +[](double v) { return -std::sin(v); }},
      {"tan", +[](double v) { double c = std::cos(v); return 1.0 / (c * c); }},
      {"atan", +[](double v) { return 1.0 / (1.0 + v * v); }},
      {"tanh", +[](double v) { double t = std::tanh(v); return 1.0 - t * t; }},
      {"logistic", +[](double v) { double s = 1.0 / (1.0 + std::exp(-v)); return s * (1.0 - s); }},
  };
  return fns;
}

const std::unordered_map<std::string, double (*)(double, double)> &binaryCoefFunctions() {
  static const std::unordered_map<std::string, double (*)(double, double)> fns = {
      {"min", +[](double a, double b) { return std::min(a, b); }},
      {"max", +[](double a, double b) { return std::max(a, b); }},
  };
  return fns;
}

// Small recursive-descent parser/evaluator for a coefficient expression
// over named parameters, e.g. "level+slope-1", "damp*(1-level)" (needed by
// modelETS's ARIMA reduced-form strings) or "exp(b)", "2*logistic(c)-1",
// "a/(1+b^2)" (any closed-form function of the parameters, e.g. to keep a
// coefficient positive or inside a range). Grammar:
//   expr    := term (('+'|'-') term)*
//   term    := unary (('*'|'/') unary)*
//   unary   := ('+'|'-') unary | power
//   power   := primary ('^' unary)?          (right-associative; -a^2 = -(a^2))
//   primary := NUMBER | IDENT | IDENT '(' expr (',' expr)* ')' | '(' expr ')'
// An IDENT followed by '(' is a function call (see unaryCoefFunctions()/
// binaryCoefFunctions()); any other IDENT is a parameter, resolved via the
// same getParamIndex callback parseTerm already uses (so parameter
// de-duplication/first-appearance ordering is unaffected). Anything that
// doesn't fit the grammar throws std::invalid_argument naming the
// expression, instead of being silently misread. Each rule returns a
// closure over the parameter vector `x` and one for its derivative with
// respect to x(k) (for the analytic gradient); values outside a function's
// domain (log of a negative, ...) evaluate to NaN, which the optimizer
// treats like any other invalid objective value.
class CoefExprParser {
 public:
  CoefExprParser(const std::string &s, const std::function<int(const std::string &)> &getParamIndex)
      : s_(s), getParamIndex_(getParamIndex) {}

  CoefFnD parse() {
    auto e = parseExpr();
    if (pos_ != s_.size()) fail(std::string("unexpected '") + s_[pos_] + "'");
    return e;
  }

  // True when the expression referenced at least one named parameter.
  bool usesParams() const { return usesParams_; }

 private:
  const std::string &s_;
  const std::function<int(const std::string &)> &getParamIndex_;
  size_t pos_ = 0;
  bool usesParams_ = false;

  char peek() const { return pos_ < s_.size() ? s_[pos_] : '\0'; }

  [[noreturn]] void fail(const std::string &what) const {
    throw std::invalid_argument("modelTF: invalid coefficient expression '" + s_ + "': " + what +
                                " at position " + std::to_string(pos_ + 1));
  }

  void expect(char c) {
    if (peek() != c) fail(std::string("expected '") + c + "'");
    pos_++;
  }

  CoefFnD parseExpr() {
    auto acc = parseTermExpr();
    while (peek() == '+' || peek() == '-') {
      bool neg = (peek() == '-');
      pos_++;
      CoefPtr rhs = shareCoef(parseTermExpr());
      CoefPtr lhs = shareCoef(acc);
      double sg = neg ? -1.0 : 1.0;
      acc = {[lhs, rhs, sg](const vec &x) { return lhs->f(x) + sg * rhs->f(x); },
             [lhs, rhs, sg](const vec &x, int k) { return lhs->d(x, k) + sg * rhs->d(x, k); }};
    }
    return acc;
  }

  CoefFnD parseTermExpr() {
    auto acc = parseUnary();
    while (peek() == '*' || peek() == '/') {
      bool div = (peek() == '/');
      pos_++;
      CoefPtr rhs = shareCoef(parseUnary());
      CoefPtr lhs = shareCoef(acc);
      if (div)
        acc = {[lhs, rhs](const vec &x) { return lhs->f(x) / rhs->f(x); },
               [lhs, rhs](const vec &x, int k) {
                 double r = rhs->f(x);
                 return (lhs->d(x, k) * r - lhs->f(x) * rhs->d(x, k)) / (r * r);
               }};
      else
        acc = {[lhs, rhs](const vec &x) { return lhs->f(x) * rhs->f(x); },
               [lhs, rhs](const vec &x, int k) { return lhs->d(x, k) * rhs->f(x) + lhs->f(x) * rhs->d(x, k); }};
    }
    return acc;
  }

  CoefFnD parseUnary() {
    if (peek() == '-' || peek() == '+') {
      bool neg = (peek() == '-');
      pos_++;
      CoefFnD g = parseUnary();
      if (!neg) return g;
      CoefPtr f = shareCoef(std::move(g));
      return {[f](const vec &x) { return -f->f(x); }, [f](const vec &x, int k) { return -f->d(x, k); }};
    }
    return parsePower();
  }

  CoefFnD parsePower() {
    CoefFnD b0 = parsePrimary();
    if (peek() != '^') return b0;
    pos_++;
    CoefPtr base = shareCoef(std::move(b0));
    CoefPtr ex = shareCoef(parseUnary());
    // d(b^e) = e*b^(e-1)*db + b^e*log(b)*de, each part only when its
    // derivative is non-zero (a constant exponent of a negative base stays
    // finite).
    return {[base, ex](const vec &x) { return std::pow(base->f(x), ex->f(x)); },
            [base, ex](const vec &x, int k) {
              double b = base->f(x), e = ex->f(x), db = base->d(x, k), de = ex->d(x, k), g = 0.0;
              if (db != 0.0) g += e * std::pow(b, e - 1.0) * db;
              if (de != 0.0) g += std::pow(b, e) * std::log(b) * de;
              return g;
            }};
  }

  CoefFnD parsePrimary() {
    if (peek() == '(') {
      pos_++;
      auto e = parseExpr();
      expect(')');
      return e;
    }
    char c = peek();
    if (std::isdigit((unsigned char)c) || c == '.') {
      size_t start = pos_;
      while (std::isdigit((unsigned char)peek()) || peek() == '.') pos_++;
      std::string tok = s_.substr(start, pos_ - start);
      size_t used = 0;
      double v = 0.0;
      try {
        v = std::stod(tok, &used);
      } catch (const std::exception &) {
        used = 0;
      }
      if (used != tok.size()) {
        pos_ = start;
        fail("malformed number '" + tok + "'");
      }
      return {[v](const vec &) { return v; }, [](const vec &, int) { return 0.0; }};
    }
    if (std::isalpha((unsigned char)c) || c == '_') {
      size_t start = pos_;
      while (isIdentChar(peek()) || peek() == '.') pos_++;
      std::string name = s_.substr(start, pos_ - start);
      if (peek() == '(') return parseCall(name, start);
      if (name[0] == 'B' && std::all_of(name.begin() + 1, name.end(), [](char ch) { return std::isdigit((unsigned char)ch); })) {
        pos_ = start;
        fail("'" + name + "' is the backshift operator, which can only end a term (e.g. \"exp(b)*B2\")");
      }
      usesParams_ = true;
      int idx = getParamIndex_(name);
      return {[idx](const vec &x) { return x(idx); }, [idx](const vec &, int k) { return k == idx ? 1.0 : 0.0; }};
    }
    if (c == '\0') fail("unexpected end of expression");
    fail(std::string("unexpected '") + c + "'");
  }

  CoefFnD parseCall(const std::string &name, size_t namePos) {
    pos_++; // '('
    std::vector<CoefFnD> args;
    args.push_back(parseExpr());
    while (peek() == ',') {
      pos_++;
      args.push_back(parseExpr());
    }
    expect(')');
    auto &unary = unaryCoefFunctions();
    auto &binary = binaryCoefFunctions();
    auto u = unary.find(name);
    auto b = binary.find(name);
    size_t arity = (u != unary.end()) ? 1 : (b != binary.end()) ? 2 : 0;
    if (arity == 0) {
      std::string known;
      std::vector<std::string> names;
      for (auto &kv : unary) names.push_back(kv.first);
      for (auto &kv : binary) names.push_back(kv.first);
      std::sort(names.begin(), names.end());
      for (auto &nm : names) known += (known.empty() ? "" : ", ") + nm;
      pos_ = namePos;
      fail("unknown function '" + name + "' (available: " + known + ")");
    }
    if (args.size() != arity) {
      pos_ = namePos;
      fail("function '" + name + "' takes " + std::to_string(arity) + " argument(s), got " +
           std::to_string(args.size()));
    }
    if (arity == 1) {
      auto f = u->second;
      auto fp = unaryCoefDerivatives().at(name);
      CoefPtr a = shareCoef(args[0]);
      return {[f, a](const vec &x) { return f(a->f(x)); },
              [fp, a](const vec &x, int k) { return fp(a->f(x)) * a->d(x, k); }};
    }
    auto f = b->second;
    CoefPtr a0 = shareCoef(args[0]), a1 = shareCoef(args[1]);
    bool isMin = (name == "min");
    // min/max: the derivative of the argument that is selected
    return {[f, a0, a1](const vec &x) { return f(a0->f(x), a1->f(x)); },
            [a0, a1, isMin](const vec &x, int k) {
              bool first = isMin ? (a0->f(x) <= a1->f(x)) : (a0->f(x) >= a1->f(x));
              return first ? a0->d(x, k) : a1->d(x, k);
            }};
  }
};

// Builds a Term for a compound coefficient. One that references a named
// parameter gets an exprFn and isParam=true (so Factor::isNumeric(), which
// only inspects isParam, keeps working unchanged); a purely numeric one
// (e.g. "0.5*0.5" or "sqrt(2)") is folded into a plain constant, so a
// factor like "(1-(2-1)*B)" is still recognized as numeric -- and as a
// differencing operator where applicable.
Term parseCompoundCoefTerm(double sign, const std::string &coefPart, int power,
                           const std::function<int(const std::string &)> &getParamIndex) {
  Term t;
  t.power = power;
  CoefExprParser parser(coefPart, getParamIndex);
  auto inner = parser.parse();
  if (!parser.usesParams()) {
    t.isParam = false;
    t.coef = sign * inner.f(vec());
    return t;
  }
  t.isParam = true;
  CoefPtr in = shareCoef(std::move(inner));
  t.exprFn = [sign, in](const vec &x) { return sign * in->f(x); };
  t.dexprFn = [sign, in](const vec &x, int k) { return sign * in->d(x, k); };
  return t;
}

Term parseTerm(double sign, const std::string &termBody,
               const std::function<int(const std::string &)> &getParamIndex) {
  Term t;
  size_t bpos = std::string::npos;
  for (size_t i = 0; i < termBody.size(); ++i) {
    if (termBody[i] == 'B') {
      size_t j = i + 1;
      bool okSuffix = true;
      for (; j < termBody.size(); ++j) {
        if (!std::isdigit((unsigned char)termBody[j])) { okSuffix = false; break; }
      }
      if (okSuffix) { bpos = i; break; }
    }
  }
  std::string coefPart;
  if (bpos != std::string::npos) {
    coefPart = termBody.substr(0, bpos);
    if (!coefPart.empty() && coefPart.back() == '*') coefPart.pop_back();
    std::string powerDigits = termBody.substr(bpos + 1);
    t.power = powerDigits.empty() ? 1 : std::stoi(powerDigits);
  } else {
    coefPart = termBody;
    t.power = 0;
  }
  if (coefPart.empty()) {
    t.isParam = false;
    t.coef = sign * 1.0;
  } else if (isDigitsOrDot(coefPart)) {
    t.isParam = false;
    t.coef = sign * std::stod(coefPart);
  } else if (isBareIdentOrNumber(coefPart)) {
    // Bare single parameter name -- exactly what every pre-existing model
    // string's coefficient already looks like; unchanged fast path.
    t.isParam = true;
    t.paramIndex = getParamIndex(coefPart);
    t.coef = sign;
  } else {
    // A compound expression (sums/products of named parameters and
    // constants, e.g. modelETS's reduced-form strings) -- see
    // parseCompoundCoefTerm/CoefExprParser above.
    int power = t.power;
    t = parseCompoundCoefTerm(sign, coefPart, power, getParamIndex);
  }
  return t;
}

PolyExpr constantPolyExpr(double value) {
  PolyExpr e;
  Factor f;
  Term t;
  t.power = 0;
  t.isParam = false;
  t.coef = value;
  f.terms.push_back(t);
  e.factors.push_back(f);
  return e;
}

PolyExpr parsePolyExprString(const std::string &raw,
                             const std::function<int(const std::string &)> &getParamIndex) {
  if (raw.empty()) return constantPolyExpr(1.0);
  PolyExpr expr;
  for (auto &fc : splitTopLevelParenFactors(raw)) {
    Factor f;
    for (auto &st : splitSignedTerms(fc)) f.terms.push_back(parseTerm(st.first, st.second, getParamIndex));
    if (f.terms.empty()) {
      Term t;
      t.power = 0;
      t.isParam = false;
      t.coef = 0.0;
      f.terms.push_back(t);
    }
    expr.factors.push_back(f);
  }
  if (expr.factors.empty()) return constantPolyExpr(1.0);
  return expr;
}

// A real polynomial with constant term 1 and every root on the unit circle,
// e.g. the 1 - 2cos(2*pi/p)*B + B^2 of a trigonometric seasonal cycle of
// any (also non-integer) period p, or (1-B)^2 written as one factor. Such
// a polynomial is self-reciprocal, p_k = s*p_{n-k} with s = p_n = +-1
// (the roots come in pairs z, 1/conj(z)); that is checked first, to
// rounding, and rules out a stationary AR factor close to the unit circle,
// whose last coefficient has modulus below 1. Then the roots, with a loose
// tolerance (a double root's computed modulus is off by ~sqrt(eps)): a
// self-reciprocal polynomial with a root off the circle has its partner
// 1/conj(z) on the other side, so it is rejected unless that pair is
// within 1e-4 of the circle. A factor in B^g only (seasonal) is reduced to
// degree n/g first, as in anyRootModulusAbove().
bool allRootsOnUnitCircle(const Poly &pIn) {
  arma::uword n = pIn.n_elem;
  while (n > 1 && pIn(n - 1) == 0.0) --n;
  if (n < 2) return false;
  const Poly p = pIn.head(n);
  if (std::fabs(p(0) - 1.0) > 1e-9) return false;
  const double last = p(n - 1);
  if (std::fabs(std::fabs(last) - 1.0) > 1e-9) return false;
  const double s = last > 0 ? 1.0 : -1.0;
  for (arma::uword k = 0; k < n; ++k)
    if (std::fabs(p(k) - s * p(n - 1 - k)) > 1e-9 * std::max(1.0, std::fabs(p(k)))) return false;
  arma::uword g = 0;
  for (arma::uword j = 1; j < n; ++j)
    if (p(j) != 0.0) g = std::gcd(g, j);
  if (g == 0) return false;
  Poly q((n - 1) / g + 1);
  for (arma::uword i = 0; i < q.n_elem; ++i) q(i) = p(i * g);
  arma::cx_vec r;
  if (!arma::roots(r, q)) return false;
  for (auto &c : r)
    if (std::fabs(std::abs(c) - 1.0) > 1e-4) return false;
  return true;
}

// A numeric differencing operator: a polynomial with constant term 1 and
// every root on the unit circle -- such a factor can never be a stationary
// AR part, so it is differenced out like 1-B^k (CML filters the series by
// it, EML takes the stationary AR part as the denominator divided by it and
// differences the data, the forecasts integrate it back; see
// ModelSpec::diffOperator). Fast exact paths first: 1-B^k, and an integer
// polynomial that exactly divides some 1-B^N (a product of distinct
// cyclotomic polynomials, e.g. 1+B^2 or 1+B+...+B^6; N searched up to
// 12*degree+12, enough for any factor that divides 1-B^m for a seasonal
// period m). Anything else (non-integer coefficients, as a trigonometric
// cycle's, or repeated roots) goes through allRootsOnUnitCircle(). Until
// 2026-11-04 only the exact paths existed: a non-integer unit-root factor
// was taken as a non-stationary AR part, which broke EML.
bool isDifferenceFactor(const Poly &p) {
  if (p.n_elem < 2) return false;
  if (std::fabs(p(0) - 1.0) > 1e-9) return false;
  int negCount = 0;
  bool simple = true;
  for (arma::uword k = 1; k < p.n_elem; ++k) {
    if (std::fabs(p(k) + 1.0) < 1e-9) negCount++;
    else if (std::fabs(p(k)) > 1e-9) simple = false;
  }
  if (simple) return negCount == 1;

  std::vector<long long> c(p.n_elem);
  for (arma::uword k = 0; k < p.n_elem; ++k) {
    double r = std::round(p(k));
    if (std::fabs(p(k) - r) > 1e-9) return allRootsOnUnitCircle(p);
    c[k] = (long long)r;
  }
  while (c.size() > 1 && c.back() == 0) c.pop_back();
  size_t d = c.size() - 1;
  if (d == 0) return false;
  for (size_t N = d; N <= 12 * d + 12; ++N) {
    // exact division of 1-B^N by c (c[0] == 1), lowest power first
    std::vector<long long> q(N - d + 1, 0);
    bool exact = true;
    for (size_t k = 0; k <= N && exact; ++k) {
      long long v = (k == 0) ? 1 : (k == N ? -1 : 0);
      for (size_t j = 1; j <= d && j <= k; ++j)
        if (k - j < q.size()) v -= c[j] * q[k - j];
      if (k < q.size()) {
        if (std::llabs(v) > (1LL << 40)) exact = false; // runaway: not a divisor
        else q[k] = v;
      } else if (v != 0) {
        exact = false;
      }
    }
    if (exact) return true;
  }
  // not a divisor of any 1-B^N: still a differencing operator if it has
  // repeated unit roots, e.g. (1-B)^2 = 1-2B+B^2 written as one factor
  return allRootsOnUnitCircle(p);
}

bool anyFactorUnitRoot(const PolyExpr &expr, const vec &par, double lagScale, double threshold) {
  for (auto &f : expr.factors) {
    Poly p = f.evaluate(par);
    if (p.n_elem < 2) continue;
    // A literal difference factor (numeric [1,0,...,-1] shape) is exempt
    // from the unit-root warning -- a plain differencing operator is
    // *supposed* to sit on the unit circle, so flagging it would be
    // spurious.
    if (f.isNumeric() && isDifferenceFactor(p)) continue;
    if (anyRootModulusAbove(p, threshold, lagScale)) return true;
  }
  return false;
}

} // namespace

ModelSpec parseModel(const std::vector<std::string> &model) {
  ModelSpec spec;
  std::unordered_map<std::string, int> nameToIndex;
  auto getParamIndex = [&](const std::string &nm) -> int {
    auto it = nameToIndex.find(nm);
    if (it != nameToIndex.end()) return it->second;
    int idx = (int)spec.paramNames.size();
    spec.paramNames.push_back(nm);
    nameToIndex[nm] = idx;
    return idx;
  };

  for (auto &raw : model) {
    std::string s = stripSpaces(raw);
    checkBalancedParens(s);
    auto [numStr, denStr] = splitTopLevelDiv(s);
    ComponentSpec comp;
    comp.numerator = parsePolyExprString(numStr, getParamIndex);
    comp.denominator = denStr.empty() ? constantPolyExpr(1.0) : parsePolyExprString(denStr, getParamIndex);
    spec.components.push_back(std::move(comp));
  }

  // (in double-double, as PolyExpr::evaluate() multiplies numeric factors:
  // the same factors give the same bits, so deconv() by it is exact)
  std::vector<Poly> diffFactors;
  if (!spec.components.empty()) {
    for (auto &f : spec.components[0].denominator.factors) {
      if (!f.isNumeric()) continue;
      Poly p = f.evaluate(vec());
      if (isDifferenceFactor(p)) diffFactors.push_back(p);
    }
  }
  spec.diffOperator = convProductAccurate(diffFactors);
  return spec;
}

std::vector<std::pair<Poly, Poly>> evaluatePolys(const ModelSpec &spec, const vec &x) {
  std::vector<std::pair<Poly, Poly>> result;
  result.reserve(spec.components.size());
  for (auto &c : spec.components) result.push_back({c.numerator.evaluate(x), c.denominator.evaluate(x)});
  return result;
}

std::vector<std::pair<Poly, Poly>> evaluatePolyDerivatives(const ModelSpec &spec, const vec &x, int k) {
  std::vector<std::pair<Poly, Poly>> result;
  result.reserve(spec.components.size());
  for (auto &c : spec.components) result.push_back({c.numerator.derivative(x, k), c.denominator.derivative(x, k)});
  return result;
}

ArmaxForm poly2armax(const std::vector<std::pair<Poly, Poly>> &polysnum) {
  int N = (int)polysnum.size();
  const Poly &den0 = polysnum[0].second;
  auto sameAsDen0 = [&](const Poly &d) {
    return d.n_elem == den0.n_elem && arma::approx_equal(d, den0, "absdiff", 1e-12);
  };

  Poly A = den0;
  Poly conjpolys1({1.0});
  for (int i = 0; i < N; ++i) {
    const Poly &di = polysnum[i].second;
    if (!sameAsDen0(di)) {
      A = arma::conv(A, di);
      conjpolys1 = arma::conv(conjpolys1, di);
    }
  }

  std::vector<Poly> polys(N);
  for (int i = 0; i < N; ++i) {
    const Poly &di = polysnum[i].second;
    const Poly &ni = polysnum[i].first;
    if (sameAsDen0(di)) polys[i] = arma::conv(conjpolys1, ni);
    else polys[i] = arma::conv(den0, ni);
  }

  ArmaxForm out;
  out.A = A;
  out.C = polys[0];
  if (N > 1) {
    arma::uword maxOrder = 0;
    for (int i = 1; i < N; ++i) maxOrder = std::max(maxOrder, polys[i].n_elem);
    out.B.zeros(N - 1, maxOrder);
    for (int i = 1; i < N; ++i) out.B(i - 1, arma::span(0, polys[i].n_elem - 1)) = polys[i].t();
  }
  return out;
}

std::pair<bool, bool> checkUnitRoots(const ComponentSpec &comp, const vec &par, double lagScale,
                                     double threshold) {
  return {anyFactorUnitRoot(comp.numerator, par, lagScale, threshold),
          anyFactorUnitRoot(comp.denominator, par, lagScale, threshold)};
}

// Compares whole *factors* coefficient-by-coefficient (a numerator factor
// against a denominator factor of the exact same degree), not roots --
// root magnitude is a highly compressed (nth-root) function of a simple
// seasonal factor's own single coefficient, so a numerator factor like
// (1+a12*B12) and a denominator factor like (1-B12) can land with nearly
// identical root magnitudes (both near 1, by construction of any 1+c*B^s
// shape at moderate s) for a wide range of a12 values that are nowhere
// near the actual cancellation point (a12 = -1, where the two factors
// would be the identical polynomial) -- a root-distance check gives a
// false positive here; this direct comparison does not, since it's
// linear in the coefficients regardless of degree. Every factor this
// DSL/its codegen (ordersToModelStrings(), outlier terms, differencing
// operators) ever produces is its own separate parenthesized factor, so
// comparing factor-to-factor (not the fully convolved numerator against
// the fully convolved denominator) matches how a shared/cancelling term
// actually shows up in practice.
bool checkCancellation(const ComponentSpec &comp, const vec &par, double threshold) {
  for (auto &nf : comp.numerator.factors) {
    Poly pn = nf.evaluate(par);
    if (pn.n_elem < 2) continue;
    for (auto &df : comp.denominator.factors) {
      Poly pd = df.evaluate(par);
      if (pd.n_elem != pn.n_elem) continue; // only a same-degree factor can be a common factor
      if (arma::norm(pn - pd) < threshold) return true;
    }
  }
  return false;
}

} // namespace tf
