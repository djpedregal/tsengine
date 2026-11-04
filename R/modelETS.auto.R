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
# info_criterion. ets() calls it when no ES type is given; the
# arguments are documented in ?ets. Returns a "tsengine_ets_auto" list:
# best_code, fit, tried, boxcox_applied, boxcox_lambda, seasonal_periods
# (the periods actually used: sorted, those <= 1 dropped). Not exported.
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
                           arma_max = -1L) {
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
    as.integer(arma[1]), as.integer(arma[2]), isTRUE(arma_auto), as.integer(arma_max))

  res <- snake_names(res)
  res$fit <- new_tsengine_ets(res$fit)
  res$arma <- res$fit$arma
  res$tried <- lapply(res$tried, function(cand) {
    cand <- snake_names(cand)
    cand$par <- as.vector(cand$par)
    cand
  })
  res$seasonal_periods <- sort(seasonal_periods[seasonal_periods > 1L])
  class(res) <- "tsengine_ets_auto"
  res
}
