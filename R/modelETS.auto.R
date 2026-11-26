# Internal: automatic ES type selection, wrapping tf::modelETSauto
# (modelets.h): fits NN/AN/DN (plus NA/AA/DA when seasonal_periods has a
# period above 1), re-scores them on a common sample size and picks the best by
# info_criterion. With 2+ seasonal_periods, every NA/AA/DA candidate gets
# one additive seasonal component per period (same convention as
# model_ets()'s own seasonal_periods). u/input_models are fixed TF inputs
# included in every candidate (input_models = character(0) gives each
# input a static gain). arma = c(p, q) gives every candidate and the final
# fit ARMA errors of those (fixed) orders; arma_auto identifies them (up to
# arma_max, -1 for the default rule) on the selected type only, by
# info_criterion, its trailing AR/MA coefficients pruned below |t| =
# min_abs_tstat (see model_ets()). harmonics_of: the periods of the seasonalities of
# trigonometric seasonality, whose NT/AT/DT then replace NA/AA/DA among the
# candidates (NN/AN/DN still compete; seasonal_periods only sets the
# Box-Cox period; the candidates are then fitted by EML and compared by the
# exact likelihood's criteria), with the cycles given in cycles (harmonics
# of those periods) or, cycles NULL, selected among their harmonics (with
# the trigonometric type of the best of NN/AN/DN's trend). ident_method:
# how the candidates are fitted and compared, "CML" (conditional ML and
# criteria) or "EML" (exact ML and the exact likelihood's criteria), both
# on the common sample; always exact in trigonometric mode; also arma_auto's
# (see model_ets()). damped_trend_on_log: on the log scale (Box-Cox with
# lambda exactly 0) the undamped-trend types AN/AA/AT are left out of the
# candidates (see ?ets). estimate_initial: ets()'s cml_initial =
# "estimate", for every candidate and the final fit. forecast_variance_df:
# ets()'s forecast_variance = "df", the final fit's. method: the final fit only. ets() calls it
# when no ES type is given; the arguments are documented in ?ets. Returns a
# "tsengine_ets_auto" list: best_code, fit, tried, boxcox_applied,
# boxcox_lambda, seasonal_periods (the periods actually used: sorted, those
# <= 1 dropped), cycles (given or selected), cycle_selection (when
# selected). Not exported.
model_ets_auto <- function(y,
                           seasonal_periods = 12,
                           method = c("EML", "CML", "NONE"),
                           optimizer = c("trustregion", "armijo", "fletcher"),
                           info_criterion = c("AICc", "AIC", "SBC", "HQC"),
                           boxcox = c("none", "fixed", "auto", "loglevel"),
                           boxcox_lambda = 1.0,
                           boxcox_search_lower = -1.0,
                           boxcox_search_upper = 2.0,
                           h = 12,
                           u = NULL,
                           input_models = character(0),
                           bounds = c("usual", "none"),
                           components = TRUE,
                           arma = c(0L, 0L),
                           arma_auto = FALSE,
                           arma_max = -1L,
                           cycles = NULL,
                           harmonics_of = NULL,
                           min_abs_tstat = 1.5,
                           ident_method = c("CML", "EML"),
                           damped_trend_on_log = TRUE,
                           estimate_initial = FALSE,
                           forecast_variance_df = TRUE) {
  ident_method <- match.arg(ident_method)
  cycles <- if (is.null(cycles)) numeric(0) else as.numeric(cycles)
  harmonics_of <- if (is.null(harmonics_of)) numeric(0) else as.numeric(harmonics_of)
  method <- match.arg(method)
  bounds <- match.arg(bounds)
  optimizer <- match.arg(optimizer)
  info_criterion <- match.arg(info_criterion)
  boxcox <- match.arg(boxcox)
  y <- as.numeric(y)
  if (is.null(h)) h <- 12
  if (length(h) != 1L || !is.finite(h) || h < 1) stop("h must be a single number >= 1")
  if (!is.null(u)) {
    u <- as.matrix(u)
    storage.mode(u) <- "double"
  }
  seasonal_periods <- if (is.null(seasonal_periods)) integer(0) else as.integer(seasonal_periods)

  res <- tsengine_modelETSauto_cpp(
    y, seasonal_periods, method, optimizer, info_criterion,
    boxcox, as.numeric(boxcox_lambda),
    as.numeric(boxcox_search_lower), as.numeric(boxcox_search_upper),
    as.integer(h), u, as.character(input_models), bounds, isTRUE(components),
    as.integer(arma[1]), as.integer(arma[2]), isTRUE(arma_auto), as.integer(arma_max), cycles,
    harmonics_of, as.numeric(min_abs_tstat), ident_method, isTRUE(damped_trend_on_log),
    isTRUE(estimate_initial), isTRUE(forecast_variance_df))

  res <- snake_names(res)
  res$fit <- new_tsengine_ets(res$fit)
  res$arma <- res$fit$arma
  res$tried <- lapply(res$tried, function(cand) {
    cand <- snake_names(cand)
    cand$par <- as.vector(cand$par)
    cand
  })
  res$seasonal_periods <- sort(seasonal_periods[seasonal_periods > 1L])
  res$cycles <- as.numeric(res$cycles)
  if (!is.null(res$cycle_selection)) res$cycle_selection <- snake_names(res$cycle_selection)
  class(res) <- "tsengine_ets_auto"
  res
}
