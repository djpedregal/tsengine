# Internal helpers that turn the series tf()/ets() accept -- numeric
# vectors/matrices, ts, zoo/xts, data frames (tibble, tsibble, ...) with a
# date column -- into plain numbers plus what the dates tell us: the
# seasonal period and where the series starts.

# Classes recognized as a time index in a data-frame column.
date_classes <- c("Date", "POSIXt", "yearmon", "yearqtr",
                  "yearmonth", "yearquarter", "yearweek")

# Splits `x` into its numeric values (a matrix, one column per series) and
# its time index (NULL if it has none). `what` names the argument in error
# messages.
series_parts <- function(x, what) {
  index <- NULL
  freq <- NA_integer_
  kind <- "numeric"
  tsp <- NULL
  date_name <- NULL
  if (stats::is.ts(x)) {
    kind <- "ts"
    tsp <- stats::tsp(x)
    freq <- as.integer(round(stats::frequency(x)))
    index <- as.numeric(stats::time(x))
    values <- as.matrix(unclass(x))
    attr(values, "tsp") <- NULL
  } else if (inherits(x, "zoo")) {
    if (!requireNamespace("zoo", quietly = TRUE)) stop("package 'zoo' is needed to read a zoo/xts ", what)
    kind <- if (inherits(x, "xts")) "xts" else "zoo"
    index <- zoo::index(x)
    values <- as.matrix(zoo::coredata(x))
    if (is.numeric(index) && !is.null(attr(x, "frequency"))) freq <- as.integer(round(attr(x, "frequency")))
  } else if (is.data.frame(x)) {
    is_date <- vapply(x, function(col) inherits(col, date_classes), logical(1))
    if (sum(is_date) > 1L) stop(what, " has more than one date column")
    if (any(is_date)) {
      kind <- if (inherits(x, "tbl_ts")) "tsibble" else if (inherits(x, "tbl_df")) "tibble" else "data.frame"
      index <- x[[which(is_date)]]
      date_name <- names(x)[is_date]
    }
    rest <- x[!is_date]
    is_num <- vapply(rest, function(col) is.numeric(col) || is.logical(col), logical(1))
    if (!all(is_num)) {
      stop(what, " must hold only numeric columns besides its date column; non-numeric: ",
           paste(names(rest)[!is_num], collapse = ", "))
    }
    values <- as.matrix(as.data.frame(rest))
    if (ncol(values) > 0L) colnames(values) <- names(rest)
  } else {
    values <- as.matrix(x)
  }
  if (!is.numeric(values) && !is.logical(values)) stop(what, " must be numeric")
  storage.mode(values) <- "double"
  if (is.na(freq) && !is.null(index)) freq <- index_frequency(index)
  list(values = values, index = index, frequency = freq, kind = kind, tsp = tsp,
       date_name = date_name)
}

# The output series as a numeric vector, with its time index and frequency.
as_output_series <- function(y) {
  p <- series_parts(y, "y")
  if (is_plain_matrix(y) && nrow(p$values) == 1L) p$values <- t(p$values)   # a row vector
  if (ncol(p$values) != 1L) {
    stop(sprintf("y must be a single series, got %d numeric columns", ncol(p$values)))
  }
  p$value_name <- colnames(p$values)[1]
  if (is.null(p$value_name) || !nzchar(p$value_name)) p$value_name <- "value"
  p$values <- as.vector(p$values)
  p
}

# A plain numeric matrix (not a ts, zoo/xts or data frame, whose layout is
# never ambiguous): the only kind of input whose orientation is guessed.
is_plain_matrix <- function(x) {
  is.matrix(x) && !stats::is.ts(x) && !inherits(x, "zoo")
}

# The h time points that follow the index of y: the same class as the
# index, stepping by its natural unit (months, quarters, ..., the median
# spacing for sub-daily or irregular data, weekdays only for business-day
# data). Month-end dates stay on month ends.
future_index <- function(index, freq, h) {
  last <- index[length(index)]
  steps <- seq_len(h)
  if (inherits(index, c("yearmon", "yearmonth", "yearqtr", "yearquarter", "yearweek"))) {
    return(last + if (inherits(index, c("yearmon", "yearqtr"))) steps / freq else steps)
  }
  if (!inherits(index, c("Date", "POSIXt"))) {
    step <- if (length(index) > 1L) stats::median(diff(as.numeric(index))) else 1
    return(last + step * steps)
  }
  by <- switch(as.character(freq), "12" = "month", "4" = "quarter", "2" = "6 months",
               "1" = "year", "52" = "week", NA_character_)
  if (!is.na(by)) {
    if (inherits(index, "Date") && by != "week" && is_month_end(index)) {
      # step the first day after each period, then go back one day
      return(seq(last + 1L, by = by, length.out = h + 1L)[-1] - 1L)
    }
    return(seq(last, by = by, length.out = h + 1L)[-1])
  }
  if (identical(freq, 7L) || identical(freq, 5L)) {
    day_by <- if (inherits(index, "Date")) "day" else "DSTday"
    days <- seq(last, by = day_by, length.out = 3L * h + 10L)[-1]
    if (identical(freq, 5L)) days <- days[!as.POSIXlt(days)$wday %in% c(0L, 6L)]
    return(days[steps])
  }
  step <- stats::median(diff(index_seconds(index)))
  if (inherits(index, "Date")) last + round(step / 86400) * steps else last + step * steps
}

is_month_end <- function(d) {
  all(as.POSIXlt(d + 1L)$mday == 1L)
}

# The forecast components of a fit: vectors (py, stdpy, and on the
# transformed scale py_transformed, stdpy_transformed) and the interval
# matrices lower/upper (one column per level).
forecast_components <- c("py", "stdpy", "py_transformed", "stdpy_transformed", "lower", "upper")

# Gives the forecast components of a fit the dates that follow y's, in y's
# own type: ts, zoo or xts series, or a data frame (tibble, tsibble) with
# y's date column and a value column (one per level for lower/upper).
# Without dates they stay numeric.
date_forecasts <- function(fit, ys) {
  h <- length(fit$py)
  if (h == 0L || ys$kind == "numeric") return(fit)
  if (ys$kind == "ts") {
    start <- ys$tsp[2] + 1 / ys$tsp[3]
    wrap <- function(v) stats::ts(v, start = start, frequency = ys$tsp[3])
  } else {
    when <- future_index(ys$index, ys$frequency, h)
    wrap <- switch(ys$kind,
      zoo = function(v) zoo::zoo(v, when),
      xts = function(v) xts::xts(v, order.by = when),
      function(v) dated_frame(when, v, ys$kind, ys$date_name,
                              if (is.matrix(v)) colnames(v) else ys$value_name))
  }
  for (nm in intersect(forecast_components, names(fit))) {
    if (!is.null(fit[[nm]])) fit[[nm]] <- wrap(fit[[nm]])
  }
  fit
}

# A data frame (tibble, tsibble, by `kind`) with the date column `when`,
# named `date_name`, and the values `v` (a vector or a matrix), named
# `value_names`.
dated_frame <- function(when, v, kind, date_name, value_names) {
  df <- data.frame(when, v, check.names = FALSE)
  names(df) <- c(date_name, value_names)
  if (kind == "tsibble") df <- tsibble::as_tsibble(df, index = date_name)
  else if (kind == "tibble") df <- tibble::as_tibble(df)
  df
}

# What a fit keeps of y's dates (attribute "series" of a tf()/ets() fit), to
# date what is computed from the fit later (components()).
series_dates <- function(ys) ys[c("kind", "tsp", "index", "frequency", "date_name")]

# A matrix with one row per observation of y, in y's own type and with its
# dates (`series`, from series_dates()): a ts, zoo or xts matrix, or a data
# frame (tibble, tsibble) with y's date column first. Without dates (or
# `series` NULL) it stays a matrix.
date_matrix <- function(m, series) {
  if (is.null(series) || series$kind == "numeric") return(m)
  switch(series$kind,
    ts = stats::ts(m, start = series$tsp[1], frequency = series$tsp[3]),
    zoo = zoo::zoo(m, series$index),
    xts = xts::xts(m, order.by = series$index),
    dated_frame(series$index, m, series$kind, series$date_name, colnames(m)))
}

# A vector aligned with the end of y (one value for each of y's last
# length(v) observations), in y's own type and with those dates (`series`,
# from series_dates()): a ts, zoo or xts series, or a data frame (tibble,
# tsibble) with y's date column and a column `value_name`. Without dates (or
# `series` NULL) it stays a vector.
date_tail <- function(v, series, value_name) {
  if (is.null(series) || series$kind == "numeric" || length(v) == 0L) return(v)
  n <- length(series$index)
  if (series$kind != "ts" && length(v) > n) return(v)
  idx <- if (series$kind == "ts") NULL else series$index[(n - length(v) + 1):n]
  switch(series$kind,
    ts = stats::ts(v, end = series$tsp[2], frequency = series$tsp[3]),
    zoo = zoo::zoo(v, idx),
    xts = xts::xts(v, order.by = idx),
    dated_frame(idx, v, series$kind, series$date_name, value_name))
}

# The decomposition of an ets() fit on the original scale of y. `comp` is on
# the model's scale (its columns but the slope add up to boxcox(y, lambda)).
# With a Box-Cox transform (lambda not NA) the columns are taken back one
# after the other, in the order level, inputs (and outliers), seasonal
# components (or cycles), irregular: the level is the inverse transform of
# the level, and each further column the change of the inverse transform
# when it is added to those before it, the irregular being what is left of
# y. So the columns still add up to y, on its own scale; for the log, a
# seasonal column is exp(level + inputs) * (exp(season) - 1), the
# multiplicative seasonal effect in units of y. The slope, a state, is the
# level's expected change over one step, inv(level + slope) - inv(level).
comp_original_scale <- function(comp, y, lambda) {
  if (is.na(lambda) || !is.matrix(comp) || ncol(comp) == 0L) return(comp)
  inv <- function(w) boxcox_inv(w, lambda)
  nm <- colnames(comp)
  out <- comp
  lev <- comp[, "level"]
  out[, "level"] <- prev <- inv(lev)
  if ("slope" %in% nm) out[, "slope"] <- inv(lev + comp[, "slope"]) - prev
  seas <- grep("^(season|cycle)[0-9]+$", nm, value = TRUE)
  inputs <- setdiff(nm, c("level", "slope", "irregular", seas))
  acc <- lev
  for (k in c(inputs, seas)) {
    acc <- acc + comp[, k]
    cur <- inv(acc)
    out[, k] <- cur - prev
    prev <- cur
  }
  if ("irregular" %in% nm) out[, "irregular"] <- ifelse(is.na(comp[, "irregular"]), NA_real_, y - prev)
  out
}

# components()/comp of an ets() fit as returned: dated like y (see
# date_matrix()), on the model's scale (scale = "transformed", the scale
# of fit$comp) or on y's (scale = "original", see comp_original_scale()).
# Without a Box-Cox transform both are the same.
present_components <- function(comp, fit, scale = "transformed") {
  if (scale == "original") comp <- comp_original_scale(comp, as.numeric(fit$y), fit$boxcox_lambda)
  date_matrix(comp, attr(fit, "series"))
}

# The plain numeric matrix (named columns) of what date_matrix() returned:
# the date columns of a data frame dropped, ts/zoo/xts attributes removed.
undate_matrix <- function(x) {
  if (is.data.frame(x)) {
    is_date <- vapply(x, function(col) inherits(col, date_classes), logical(1))
    x <- as.matrix(as.data.frame(x)[!is_date])
  }
  nm <- colnames(x)
  m <- matrix(as.numeric(unclass(x)), nrow = NROW(x))
  colnames(m) <- nm
  m
}

# Plain numbers out of a forecast in any of the forms date_forecasts() gives:
# a vector for py/stdpy, a matrix (one column per level) for lower/upper.
forecast_values <- function(x) {
  if (is.data.frame(x)) {
    is_date <- vapply(x, function(col) inherits(col, date_classes), logical(1))
    x <- as.matrix(as.data.frame(x)[!is_date])
  }
  m <- matrix(as.numeric(unclass(x)), nrow = NROW(x))
  if (ncol(m) == 1L) as.vector(m) else m
}

# ---- Forecasts on the original scale and forecast intervals ----

# Interval levels as percentages, sorted; fractions (0.95) are accepted.
# NULL or empty means no intervals.
resolve_level <- function(level) {
  if (is.null(level) || length(level) == 0L) return(numeric(0))
  if (!is.numeric(level) || anyNA(level)) stop("level must be a numeric vector of interval levels, e.g. c(80, 95)")
  if (all(level > 0 & level < 1)) level <- 100 * level
  if (any(level <= 0 | level >= 100)) stop("level must be between 0 and 100 (or between 0 and 1)")
  sort(unique(level))
}

# Inverse Box-Cox that saturates outside its domain (lambda*w + 1 <= 0)
# instead of returning NaN: +Inf for lambda < 0 (beyond the asymptote, the
# upper side) and 0 for lambda > 0 (the lower limit of the original scale).
# Interval limits can fall there at long horizons.
boxcox_inv_limit <- function(w, lambda) {
  if (abs(lambda) < 1e-8) return(exp(w))
  base <- lambda * w + 1
  out <- rep(if (lambda < 0) Inf else 0, length(w))
  ok <- !is.na(base) & base > 0
  out[ok] <- base[ok]^(1 / lambda)
  out[is.na(w)] <- NA_real_
  out
}

# Adds the forecast intervals of a fit and, when a Box-Cox transform was
# applied (lambda not NA), takes the forecasts and y0 back to the original
# scale:
#   py     the median (inverse transform of the transformed-scale forecast),
#          or the mean when biasadj = TRUE (exact for the log; second-order
#          approximation otherwise);
#   stdpy  standard deviation on the original scale (exact for the log, the
#          lognormal one; delta method otherwise);
#   lower/upper  limits of the level% intervals, the inverse transform of the
#          transformed-scale normal quantiles (exact, asymmetric);
# keeping py_transformed/stdpy_transformed on the model's scale. Without a
# transform the intervals are py -/+ z * stdpy.
scale_forecasts <- function(fit, lambda, level, biasadj) {
  level <- resolve_level(level)
  bc <- !is.na(lambda)
  if (bc) fit$y0 <- boxcox_inv_limit(fit$y0, lambda)
  mu <- as.numeric(fit$py)
  sd <- as.numeric(fit$stdpy)
  if (length(mu) == 0L) return(fit)
  z <- stats::qnorm(0.5 + level / 200)
  lo <- mu - outer(sd, z)
  hi <- mu + outer(sd, z)
  if (bc) {
    fit$py_transformed <- mu
    fit$stdpy_transformed <- sd
    med <- boxcox_inv_limit(mu, lambda)
    if (abs(lambda) < 1e-8) {
      fit$py <- if (biasadj) exp(mu + sd^2 / 2) else med
      fit$stdpy <- sqrt((exp(sd^2) - 1) * exp(2 * mu + sd^2))
    } else {
      base <- lambda * mu + 1
      fit$py <- if (biasadj) med * (1 + sd^2 * (1 - lambda) / (2 * base^2)) else med
      fit$stdpy <- ifelse(base > 0, sd * base^(1 / lambda - 1), NaN)
    }
    lo[] <- boxcox_inv_limit(lo, lambda)
    hi[] <- boxcox_inv_limit(hi, lambda)
  }
  fit$level <- level
  if (length(level) > 0L) {
    colnames(lo) <- colnames(hi) <- paste0(format(level, trim = TRUE), "%")
    fit$lower <- lo
    fit$upper <- hi
  }
  fit
}

# Last step of tf()/ets(): the table's header (the short Model line, see
# set_model_line(); the Box-Cox lambda), original scale, intervals, then
# dates.
finish_fit <- function(fit, ys, lambda, level, biasadj, label, inputs = FALSE, constant = FALSE) {
  fit$y <- ys$values                 # the observed series, original scale, NA kept
  fit$boxcox_lambda <- lambda
  fit$table <- set_model_line(fit$table, label, inputs, constant)
  if (!is.na(lambda)) fit$table <- add_boxcox_line(fit$table, lambda)
  # y's dates, for the residuals below and what is computed from the fit
  # later (components())
  attr(fit, "series") <- series_dates(ys)
  # the decomposition, now or by components() later: model scale, dated
  if (inherits(fit, "tsengine_ets") && !is.null(fit$comp)) fit$comp <- present_components(fit$comp, fit)
  # the residuals, dated like the end of y (model scale)
  fit$residuals <- date_tail(as.numeric(fit$residuals), attr(fit, "series"), "residuals")
  date_forecasts(scale_forecasts(fit, lambda, level, biasadj), ys)
}

# Seasonal period implied by a time index: the number of observations per
# natural cycle (24 for hourly data, 7 for daily, 5 for business days, 52
# for weekly, 12 for monthly, 4 for quarterly, 1 for annual). NA when it
# cannot be told.
index_frequency <- function(index) {
  if (inherits(index, c("yearmon", "yearmonth"))) return(12L)
  if (inherits(index, c("yearqtr", "yearquarter"))) return(4L)
  if (inherits(index, "yearweek")) return(52L)
  if (!inherits(index, c("Date", "POSIXt")) || length(index) < 2L) return(NA_integer_)
  secs <- index_seconds(index)
  step <- stats::median(diff(sort(unique(secs[is.finite(secs)])))) / 86400
  if (!is.finite(step) || step <= 0) return(NA_integer_)
  if (step < 1 - 1e-8) return(as.integer(round(1 / step)))
  if (abs(step - 1) < 0.01) {
    weekday <- as.POSIXlt(index)$wday
    return(if (any(weekday %in% c(0L, 6L))) 7L else 5L)
  }
  if (abs(step - 7) < 0.5) return(52L)
  if (step >= 27 && step <= 32) return(12L)
  if (step >= 88 && step <= 93) return(4L)
  if (step >= 180 && step <= 185) return(2L)
  if (step >= 364 && step <= 367) return(1L)
  NA_integer_
}

index_seconds <- function(index) {
  if (inherits(index, "Date")) as.numeric(index) * 86400 else as.numeric(as.POSIXct(index))
}

# A comparable value for the first time point, tagged with its kind, so the
# starts of two series can be checked only when they are measured the same
# way: "year" (ts time, yearmon/yearqtr: decimal years) or "seconds"
# (Date/POSIXct). NULL when unknown.
index_start <- function(index) {
  if (is.null(index) || length(index) == 0L) return(NULL)
  if (inherits(index, c("Date", "POSIXt"))) return(list(kind = "seconds", value = index_seconds(index[1])))
  if (inherits(index, c("yearmon", "yearqtr")) || (is.numeric(index) && !is.object(index))) {
    return(list(kind = "year", value = as.numeric(index[1])))
  }
  NULL
}

# Default forecast horizon of tf()/ets(): the smallest seasonal period
# (rounded), or 6 without seasonality. It is h's default expression, so it
# is evaluated when h is first used, after seasonal_periods has been filled
# from y's dates.
default_horizon <- function(seasonal_periods) {
  p <- suppressWarnings(as.numeric(seasonal_periods))
  p <- p[is.finite(p) & p > 1]
  if (length(p) == 0L) 6L else as.integer(round(min(p)))
}

# Resolves the inputs and the forecast horizon from u and h. u may be any
# of the forms series_parts() reads, with or without dates; it must have at
# least as many rows as y, and rows beyond length(y) are the future values
# of the inputs, which become an h matrix (h is then their number, or the
# first h of them when a smaller count is given). Returns list(u, h).
resolve_inputs <- function(y, u, h, h_missing) {
  if (is.null(u)) return(list(u = NULL, h = h))
  n <- length(y$values)
  p <- series_parts(u, "u")
  values <- p$values
  # time runs along the longer side: a plain matrix with more columns than
  # rows holds one input per row
  if (is_plain_matrix(u) && ncol(values) > nrow(values)) values <- t(values)
  if (ncol(values) == 0L) stop("u has no numeric columns")
  if (nrow(values) < n) {
    stop(sprintf("u must have at least as many rows as y (%d), got %d", n, nrow(values)))
  }
  sy <- index_start(y$index)
  su <- index_start(p$index)
  if (!is.null(sy) && !is.null(su) && sy$kind == su$kind &&
      abs(sy$value - su$value) > 1e-6 * max(1, abs(sy$value))) {
    stop("u and y must start at the same date")
  }
  if (nrow(values) == n) return(list(u = values, h = h))

  future <- values[(n + 1):nrow(values), , drop = FALSE]
  values <- values[seq_len(n), , drop = FALSE]
  if (!h_missing && !is.null(h)) {
    if (is.matrix(h)) {
      stop("give the future values of the inputs either as extra rows of u or as an h matrix, not both")
    }
    hh <- as.numeric(h)[1]
    if (length(h) != 1L || !is.finite(hh) || hh < 1 || hh != round(hh)) {
      stop("h must be a single positive whole number")
    }
    if (hh > nrow(future)) {
      stop(sprintf("h (%d) is larger than the number of future rows of u (%d)", as.integer(hh), nrow(future)))
    }
    future <- future[seq_len(hh), , drop = FALSE]
  }
  if (anyNA(future)) stop("the future values of u (its rows beyond length(y)) must not contain NA")
  list(u = values, h = future)
}
