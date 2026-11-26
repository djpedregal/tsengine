# Internal helpers shared by model_tf() and model_tf_auto().

# The Rcpp glue returns the C++ field names (camelCase); the R objects use
# snake_case. Renames the elements of one list level (names not listed here
# are already snake_case or acronyms such as AIC/AICc).
glue_names <- c(infoN = "info_n", convergenceFlag = "convergence_flag",
                atBound = "at_bound", noiseOrders = "noise_orders",
                includeMean = "include_mean", boxcoxApplied = "boxcox_applied",
                boxcoxLambda = "boxcox_lambda", bestCode = "best_code",
                preferLogs = "prefer_logs", scoreLevels = "score_levels",
                scoreLog = "score_log", geometricMean = "geometric_mean",
                roundsRun = "rounds_run", criticalValuesUsed = "critical_values_used",
                unitRootsDifferenced = "unit_roots_differenced",
                armaIdentification = "arma_identification", maxOrder = "max_order",
                hrOrders = "hr_orders", scoreWhiteNoise = "score_white_noise",
                scoreArma = "score_arma", cycleSelection = "cycle_selection",
                pValues = "p_values", triedPValues = "tried_p_values",
                prunedFrom = "pruned_from")
snake_names <- function(x) {
  hit <- names(x) %in% names(glue_names)
  names(x)[hit] <- glue_names[names(x)[hit]]
  x
}

# Rcpp::wrap(arma::vec) returns an Nx1 matrix; drop to a plain vector for
# the fields users are meant to treat as 1-D (covpar/tfout/u stay 2-D).
# `res` is the raw list returned by tsengine_modelTF_cpp()/the "fit" element
# of tsengine_modelTFauto_cpp()'s result.
new_tsengine_fit <- function(res) {
  res <- snake_names(res)
  for (nm in c("residuals", "py", "stdpy", "par", "grad", "y0")) res[[nm]] <- as.vector(res[[nm]])
  class(res) <- "tsengine_fit"
  res
}

# Resolves one of model_tf_auto()'s per-seasonal-factor bound arguments
# (min_seasonal_p/max_seasonal_p/etc.) to what tsengine_modelTFauto_cpp()/
# tf::AutoArimaOptions expects: either an empty integer vector (meaning
# "every factor uses the C++-side default", the autoarima.h convention)
# or an integer vector of exactly length `n` (one bound per element of
# seasonal_periods). NULL (the R default) and a single recycled scalar are
# both convenience shorthands resolved here -- large numbers of seasonal
# factors are exactly the case a single shared bound stops being
# appropriate for (see model_tf_auto()'s docs), so this is where a caller
# opts into per-factor control without being forced into it for the
# common one-or-few-seasonalities case.
resolve_seasonal_bound <- function(x, n, name) {
  if (is.null(x)) return(integer(0))
  x <- as.integer(x)
  if (length(x) == 1L && n > 1L) x <- rep(x, n)
  if (length(x) != n) {
    stop(sprintf(
      "%s must have length 1 (recycled to every seasonal factor) or length(seasonal_periods) (%d), got %d",
      name, n, length(x)))
  }
  x
}

# Formats a noise_orders vector ([p d q P1 D1 Q1 ... s1 ...] -- see model_tf()'s `model` argument and autoarima.h) as
# "ARIMA(p,d,q)(P1,D1,Q1)[s1]...", for tsengine_auto's print method.
format_noise_orders <- function(orders) {
  orders <- as.integer(orders)
  label <- sprintf("ARIMA(%d,%d,%d)", orders[1], orders[2], orders[3])
  rest <- orders[-(1:3)]
  k <- length(rest) / 4L
  if (k > 0) {
    pdq <- matrix(rest[seq_len(3L * k)], nrow = 3L)
    periods <- rest[(3L * k + 1L):(4L * k)]
    for (i in seq_len(k)) {
      label <- paste0(label, sprintf("(%d,%d,%d)[%d]", pdq[1, i], pdq[2, i], pdq[3, i], periods[i]))
    }
  }
  label
}

# Replaces the "Model: ..." line of a report table by a short one: `label`
# (the noise model's orders, "ARIMA(0,1,1)(0,1,1)[12]", or the ES type,
# "AA[12]"), then " + inputs", " + constant" (or " + drift": `constant` is
# FALSE, TRUE/"constant" or "drift") and " + outliers" when the model has
# them. Outliers are read off the original line (components such as AO43,
# (LS29)/(1-B), (TC8)/(1-0.7*B), (IO5)(...)); they are rows of the parameter
# table, and the full model strings stay in fit$model.
set_model_line <- function(table, label, inputs = FALSE, constant = FALSE) {
  lines <- strsplit(table, "\n", fixed = TRUE)[[1]]
  i <- grep("^Model: ", lines)[1]
  if (is.na(i)) return(table)
  outliers <- grepl("(^Model: |, )\\(?(AO|IO|LS|TC)[0-9]+(\\)|,|$)", lines[i])
  if (isTRUE(constant)) constant <- "constant"
  lines[i] <- paste0("Model: ", label, if (inputs) " + inputs",
                     if (is.character(constant)) paste0(" + ", constant),
                     if (outliers) " + outliers")
  paste0(paste(lines, collapse = "\n"), if (endsWith(table, "\n")) "\n" else "")
}

# Short label of a noise model written as a model string: its SARIMA orders,
# "ARIMA(p,d,q)(P,D,Q)[s]...", read off its factors. A factor with
# parameters is MA in the numerator and AR in the denominator, (1-B^s) is a
# difference; a factor whose lags are all multiples of s > 1 is seasonal
# with period s when s is a known period (`seasonal_periods` or a seasonal
# difference) or at least 4. A factor with gaps shows its lags
# ("ARIMA([1,3],1,0)"). Strings without that shape are shown whole if
# short, as "custom model" otherwise.
noise_model_label <- function(model, seasonal_periods = integer(0)) {
  lbl <- tryCatch(sarima_label(model, seasonal_periods), error = function(e) NULL)
  if (!is.null(lbl)) lbl else if (nchar(model) <= 50L) model else "custom model"
}

sarima_label <- function(model, seasonal_periods) {
  sides <- model_sides(model)
  if (is.null(sides)) return(NULL)
  num <- sides$num; den <- sides$den
  if (any(!is.na(vapply(num, diff_of, integer(1))))) return(NULL)
  dd <- vapply(den, diff_of, integer(1))
  known <- unique(c(seasonal_periods[seasonal_periods > 1], dd[!is.na(dd) & dd > 1]))
  gcd <- function(a, b) if (b == 0) a else gcd(b, a %% b)
  # lag sets (in units of the period) by part ("ar"/"ma") and period
  parts <- list()
  add <- function(f, part) {
    L <- sort(unique(f$lags[f$lags > 0]))
    if (!length(L)) return()
    g <- Reduce(gcd, L)
    per <- if (g > 1 && (g %in% known || g >= 4)) g else 1L
    key <- paste(part, per)
    parts[[key]] <<- c(parts[[key]], list(L / per))
  }
  for (f in num) add(f, "ma")
  for (f in den[is.na(dd)]) add(f, "ar")
  order_of <- function(part, per) {
    sets <- parts[[paste(part, per)]]
    if (is.null(sets)) return("0")
    if (length(sets) > 1L) return(as.character(sum(vapply(sets, max, numeric(1)))))
    k <- sets[[1]]
    if (length(k) == max(k)) as.character(max(k)) else paste0("[", paste(k, collapse = ","), "]")
  }
  dcount <- function(per) as.character(sum(dd == per, na.rm = TRUE))
  pers <- sort(unique(c(as.integer(sub("^[a-z]+ ", "", names(parts))), dd[!is.na(dd)])))
  pers <- pers[pers > 1]
  paste0(sprintf("ARIMA(%s,%s,%s)", order_of("ar", 1L), dcount(1L), order_of("ma", 1L)),
         paste0(vapply(pers, function(p) sprintf("(%s,%s,%s)[%d]", order_of("ar", p), dcount(p),
                                                 order_of("ma", p), p), character(1)),
                collapse = ""))
}

# Numerator and denominator factors of a model string (see model_factors()),
# NULL when it is not "factors" or "factors/factors".
model_sides <- function(model) {
  s <- gsub("[[:space:]]", "", model)
  ch <- strsplit(s, "")[[1]]
  depth <- cumsum(ch == "(") - cumsum(ch == ")")
  if (!length(ch) || any(depth < 0) || depth[length(depth)] != 0) return(NULL)
  slash <- which(ch == "/" & depth == 0)
  if (length(slash) > 1L) return(NULL)
  sides <- if (length(slash)) c(substr(s, 1L, slash - 1L), substr(s, slash + 1L, nchar(s))) else c(s, "")
  num <- model_factors(sides[1]); den <- model_factors(sides[2])
  if (is.null(num) || is.null(den)) NULL else list(num = num, den = den)
}

# Period s of a difference factor (1-B^s), NA for any other factor.
diff_of <- function(f) {
  m <- regmatches(f$inner, regexec("^1-B([0-9]*)$", f$inner))[[1]]
  if (length(m)) (if (nzchar(m[2])) as.integer(m[2]) else 1L) else NA_integer_
}

# Number of differences (d + D1 + D2 + ...) of a noise model given as orders
# c(p, d, q, P1, D1, Q1, ..., s1, ...) or as a model string (its (1-B^s)
# factors in the denominator); NA when a string can't be read.
noise_differences <- function(noise) {
  if (is.numeric(noise)) {
    o <- as.integer(noise)
    k <- (length(o) - 3L) %/% 4L
    return(o[2] + sum(o[3L * seq_len(k) + 2L]))
  }
  sides <- tryCatch(model_sides(noise), error = function(e) NULL)
  if (is.null(sides)) return(NA_integer_)
  sum(!is.na(vapply(sides$den, diff_of, integer(1))))
}

# Internal: the C++ STL decomposition (stl.h; Cleveland et al. 1990) of y
# with one seasonal period. Windows/degrees/jumps as stats::stl(); NULL
# windows and jumps take their defaults (trend nextodd(ceiling(1.5 * period
# / (1 - 1.5 / s_window))), low-pass nextodd(period), jumps ceiling(window /
# 10)); inner/outer NULL: 2/0, or 1/15 when robust. y needs more than two
# periods and no missing values. Returns a list: seasonal, trend,
# remainder, weights (robustness weights; all 1 without outer passes).
stl_decompose <- function(y, period, s_window = 11, s_degree = 0, t_window = NULL, t_degree = 1,
                          l_window = NULL, l_degree = t_degree, s_jump = NULL, t_jump = NULL,
                          l_jump = NULL, robust = FALSE, inner = NULL, outer = NULL) {
  int_or <- function(x, default) if (is.null(x)) as.integer(default) else as.integer(x)
  tsengine_stl_cpp(as.numeric(y), as.integer(period), as.integer(s_window), as.integer(s_degree),
                   int_or(t_window, 0L), as.integer(t_degree), int_or(l_window, 0L), as.integer(l_degree),
                   int_or(s_jump, 0L), int_or(t_jump, 0L), int_or(l_jump, 0L), isTRUE(robust),
                   int_or(inner, 0L), int_or(outer, -1L))
}

# Internal: tf(seasonal_test = "seas")'s seasonal strength (C++
# tf::seasonalStrength()): max(0, min(1, 1 - Var(R)/Var(S + R))) of
# stl_decompose(y, period, s_window); 0 with at most two periods or a
# constant series; gaps filled linearly first. One seasonal difference when
# it exceeds 0.64.
seasonal_strength <- function(y, period, s_window = 11) {
  tsengine_seasonalStrength_cpp(as.numeric(y), as.integer(period), as.integer(s_window))
}

# tf(constant = TRUE): the regressor that puts a constant into the
# differenced model, for a model with k differences -- a column of ones (a
# mean) when k = 0, the time index (a drift: it differences to a constant)
# when k = 1 -- over the n observations and the `steps` forecast steps.
constant_regressor <- function(k, n, steps) {
  x <- if (k == 0L) rep(1, n + steps) else as.numeric(seq_len(n + steps))
  list(kind = if (k == 0L) "constant" else "drift", u = x[seq_len(n)], future = x[n + seq_len(steps)])
}

# Adds constant_regressor()'s column to the inputs `u`, the future inputs `h`
# (a count becomes a one-column matrix; NULL stays NULL) and the model (its
# own component: "(constant)"/"(drift)", or a static gain for a model given
# as orders).
add_constant_input <- function(cr, u, h, model) {
  u <- cbind(u, cr$u)
  if (!is.null(h)) h <- if (is.matrix(h)) cbind(h, cr$future) else matrix(cr$future, ncol = 1L)
  model <- if (is.list(model)) c(model, list(c(0L, 0L))) else c(model, paste0("(", cr$kind, ")"))
  list(u = u, h = h, model = model)
}

# Columns of u that are constant and nonzero (e.g. a column of ones).
constant_columns <- function(u) {
  if (is.null(u)) return(integer(0))
  which(apply(u, 2L, function(x) {
    x <- x[is.finite(x)]
    length(x) > 0L && x[1] != 0 && all(abs(x - x[1]) <= 1e-12 * abs(x[1]))
  }))
}

# Drops the input columns `cols` from u, from h when it is a matrix of future
# inputs, and their models from `models` (input j is models[[j + offset]]:
# offset 1 when models[1] is the noise model, 0 for input models only).
# Without inputs left, u is NULL and a future-inputs h becomes its count.
drop_inputs <- function(cols, u, h, models, offset) {
  u <- u[, -cols, drop = FALSE]
  if (is.matrix(h)) h <- h[, -cols, drop = FALSE]
  if (length(models) > offset) models <- models[-(cols + offset)]
  if (ncol(u) == 0L) {
    u <- NULL
    if (is.matrix(h)) h <- nrow(h)
  }
  list(u = u, h = h, models = models)
}

# The parenthesized factors of one side of a model string ("" or "1": none),
# each as list(inner = text, lags = the power of B of every term); NULL when
# the side is not a plain sequence of factors.
model_factors <- function(side) {
  if (side %in% c("", "1")) return(list())
  ch <- strsplit(side, "")[[1]]
  depth <- cumsum(ch == "(") - cumsum(ch == ")")
  ends <- which(ch == ")" & depth == 0)
  if (!length(ends) || ends[length(ends)] != length(ch)) return(NULL)
  starts <- c(1L, utils::head(ends, -1L) + 1L)
  if (any(ch[starts] != "(")) return(NULL)
  out <- lapply(seq_along(ends), function(j) {
    inner <- substr(side, starts[j] + 1L, ends[j] - 1L)
    lags <- factor_lags(inner)
    if (is.null(lags)) NULL else list(inner = inner, lags = lags)
  })
  if (any(vapply(out, is.null, logical(1)))) NULL else out
}

# Power of B of every term of a factor's inside ("1+a*B+b*B12" -> 0, 1, 12);
# terms are split at the top-level signs that are not unary.
factor_lags <- function(inner) {
  ch <- strsplit(inner, "")[[1]]
  if (!length(ch)) return(NULL)
  depth <- cumsum(ch == "(") - cumsum(ch == ")")
  prev <- c("", utils::head(ch, -1L))
  prev2 <- c("", "", utils::head(ch, -2L))
  cut <- which(ch %in% c("+", "-") & depth == 0 & seq_along(ch) > 1L &
               !prev %in% c("*", "/", "^", "(") &
               !(prev %in% c("e", "E") & grepl("[0-9.]", prev2)))
  terms <- substring(inner, c(1L, cut), c(cut - 1L, length(ch)))
  m <- regmatches(terms, regexec("^(.*\\*|[+-]?)B([0-9]*)$", terms))
  vapply(m, function(x) if (!length(x)) 0 else if (nzchar(x[3])) as.numeric(x[3]) else 1, numeric(1))
}

# Adds the Box-Cox lambda to the header of an estimation table, right after
# the "Model:" line (and its continuation lines).
add_boxcox_line <- function(table, lambda) {
  lines <- strsplit(table, "\n", fixed = TRUE)[[1]]
  i <- grep("^Model: ", lines)[1]
  if (is.na(i)) return(table)
  while (i < length(lines) && grepl("^ {7}\\S", lines[i + 1L])) i <- i + 1L
  lines <- append(lines, sprintf("Box-Cox lambda: %.4f", lambda), i)
  paste0(paste(lines, collapse = "\n"), if (endsWith(table, "\n")) "\n" else "")
}

# Short display label for an ES type code, letters-only with the period(s)
# in brackets ("AA[12]", "AA[24,168]"), consistent whether there is one
# seasonal period or several, instead of the single-period convention of
# appending the period's digits directly to the code ("AA12"). `code` is
# either bare letters ("AA") or letters with the period already appended
# ("AA12", `periods` then NULL/empty); a non-seasonal code ("NN"/"AN"/"DN")
# is returned unchanged. `code`/the digits-appended form stay the one used
# internally (model_ets()'s own `model` argument, ETSType parsing) -- this
# only affects what gets printed/shown in the "Model:" line. A
# trigonometric code ("NT"/"AT"/"DT") shows its cycle periods (`periods`) in
# braces, in the order given, integers without decimals and the rest with
# one: "AT{168,84,33.6}".
ets_display_label <- function(code, periods = NULL, arma = c(0L, 0L)) {
  code <- as.character(code)
  arma_part <- if (sum(arma) > 0) sprintf(" + ARMA(%d,%d)", arma[1], arma[2]) else ""
  letters2 <- substr(code, 1, 2)
  if (nchar(code) >= 2L && toupper(substr(letters2, 2, 2)) == "T") {
    p <- as.numeric(periods)
    whole <- abs(p - round(p)) <= 1e-9 * pmax(1, abs(p))
    cyc <- ifelse(whole, sprintf("%.0f", round(p)), sprintf("%.1f", p))
    return(paste0(letters2, "{", paste(cyc, collapse = ","), "}", arma_part))
  }
  if (nchar(code) < 2L || toupper(substr(letters2, 2, 2)) != "A") return(paste0(code, arma_part))
  if (is.null(periods) || length(periods) == 0L) {
    digits <- sub("^..", "", code)
    periods <- if (nzchar(digits)) as.integer(digits) else 12L
  }
  paste0(letters2, "[", paste(periods, collapse = ","), "]", arma_part)
}

# ets()'s `arma`: NULL (white-noise errors), the orders c(p, q) or "auto".
# Returns list(auto = , orders = c(p = , q = )) (orders 0, 0 for "auto").
resolve_arma <- function(arma) {
  if (is.null(arma)) arma <- c(0, 0)
  if (identical(arma, "auto")) return(list(auto = TRUE, orders = c(p = 0L, q = 0L)))
  if (!is.numeric(arma) || length(arma) != 2L || anyNA(arma) || any(arma < 0) ||
      any(arma != round(arma))) {
    stop("arma must be NULL, \"auto\" or c(p, q), two non-negative whole numbers")
  }
  list(auto = FALSE, orders = c(p = as.integer(arma[1]), q = as.integer(arma[2])))
}

# ets()'s `arma_max`: the largest p and q tried by arma = "auto". NULL:
# min(max(2, s - 4), 6), s the smallest seasonal period; 5 without
# seasonality (the C++ default, computed here because a non-seasonal code
# doesn't carry the series' period).
resolve_arma_max <- function(arma_max, seasonal_periods) {
  if (is.null(arma_max)) {
    per <- seasonal_periods[!is.na(seasonal_periods) & seasonal_periods > 1]
    if (!length(per)) return(5L)
    return(as.integer(min(max(2L, as.integer(min(per)) - 4L), 6L)))
  }
  if (!is.numeric(arma_max) || length(arma_max) != 1L || is.na(arma_max) || arma_max < 0 ||
      arma_max != round(arma_max)) {
    stop("arma_max must be NULL or a non-negative whole number")
  }
  as.integer(arma_max)
}

# Same Nx1-matrix -> plain vector cleanup as new_tsengine_fit(), for the
# result of tsengine_modelETS_cpp() / the "fit" element of
# tsengine_modelETSauto_cpp(). `comp` (decomposition, named columns, or NULL
# when not computed) and
# `covpar` stay matrices.
new_tsengine_ets <- function(res) {
  res <- snake_names(res)
  if (!is.null(res$arma_identification)) res$arma_identification <- snake_names(res$arma_identification)
  if (!is.null(res$cycle_selection)) res$cycle_selection <- snake_names(res$cycle_selection)
  res$cycles <- as.numeric(res$cycles)
  for (nm in c("residuals", "py", "stdpy", "par", "y0")) res[[nm]] <- as.vector(res[[nm]])
  # comp's column names come from C++ (level, slope, season1..K -- for a
  # trigonometric type the sums of each period's harmonics --, irregular,
  # inputs, as the model has them); no comp at all
  # when it wasn't computed (fast mode).
  if (length(res$comp) == 0L) res["comp"] <- list(NULL)
  class(res) <- "tsengine_ets"
  res
}

# tf()/ets()'s `outlier`: 1 to 7 elements, padded with the defaults. Its
# first element is FALSE/0 (no detection), TRUE (a critical value from the
# sample size; TRUE becomes 1 inside c(), so 1 means TRUE too) or the
# critical value itself. The automatic value keeps the probability of any
# false detection at `alpha`: the largest of k*n roughly standard normal
# statistics (k outlier types, n positions) is compared with
# qnorm(1 - alpha/(2*k*n)) (Bonferroni).
resolve_outlier <- function(outlier, n, alpha = 0.05) {
  if (is.null(outlier) || length(outlier) == 0L) outlier <- 0
  if (length(outlier) > 7L) stop("outlier must have 1 to 7 elements")
  v <- as.numeric(outlier)
  if (anyNA(v)) stop("outlier must not contain NA")
  if (v[1] < 0) stop("outlier[1] must be FALSE/0, TRUE or a positive critical value")
  defaults <- c(0, 1, 1, 1, 1, 0.7, 3)
  if (length(v) < 7L) v <- c(v, defaults[(length(v) + 1L):7L])
  if (v[1] == 1) {
    k <- max(1L, sum(v[2:5] != 0))
    v[1] <- stats::qnorm(1 - alpha / (2 * k * n))
  }
  v
}

# Resolves the R-facing forecast-horizon argument `h` (NULL = no forecast, a matrix of
# future input values, or a single horizon count) into the four pieces the
# Rcpp glue takes (tf::Nofs's three states + the optional matrix).
resolve_nofs <- function(h) {
  if (is.null(h)) {
    list(empty = TRUE, is_count = FALSE, count = 0, future = NULL)
  } else if (is.matrix(h)) {
    storage.mode(h) <- "double"
    list(empty = FALSE, is_count = FALSE, count = 0, future = h)
  } else {
    list(empty = FALSE, is_count = TRUE, count = as.numeric(h)[1], future = NULL)
  }
}
