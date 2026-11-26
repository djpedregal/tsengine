# Internal: automatic ARIMA/SARIMA noise-order identification (stepwise
# search after Hyndman & Khandakar 2008, generalized to several seasonal
# periods), wrapping tf::modelTFauto (autoarima.h). tf() calls it when no
# noise model is given; the arguments are documented in ?tf (u/num_orders/
# den_orders/input_models are built by tf() from its `model` argument).
# Returns a "tsengine_auto" list: noise_orders, include_mean, fit, tried,
# boxcox_applied, boxcox_lambda, unit_roots_differenced (TRUE when a
# near-unit AR root of the searched model was turned into a difference and
# the model refit; noise_orders/fit are then that model). seasonal_d: the
# seasonal differences decided by the caller, one per seasonal period,
# instead of seasonal_test; empty (the default): seasonal_test decides.
# seasonal_test, exact_search_max_n, exact_search_max_period: see tf().
# forecast_variance_df: tf()'s forecast_variance = "df", the final fit's. Not
# exported.
model_tf_auto <- function(y,
                          seasonal_periods = integer(0),
                          u = NULL,
                          num_orders = integer(0),
                          den_orders = integer(0),
                          input_models = character(0),
                          min_p = 0, max_p = 5, min_q = 0, max_q = 5,
                          min_seasonal_p = NULL, max_seasonal_p = NULL,
                          min_seasonal_q = NULL, max_seasonal_q = NULL,
                          min_d = 0, max_d = 2,
                          min_seasonal_d = NULL, max_seasonal_d = NULL,
                          seasonal_d = integer(0),
                          max_order = 5,
                          allow_mean = TRUE,
                          allow_drift = FALSE,
                          kpss_critical05 = 0.463,
                          seasonal_diff_threshold = 0.8,
                          boxcox = c("none", "fixed", "auto", "loglevel"),
                          boxcox_lambda = 1.0,
                          boxcox_search_lower = -1.0,
                          boxcox_search_upper = 2.0,
                          optimizer = c("trustregion", "armijo", "fletcher"),
                          info_criterion = c("AICc", "AIC", "SBC", "HQC"),
                          min_abs_tstat = 1.5,
                          h = 12,
                          identification_method = c("ML", "HR"),
                          method = c("EML", "CML"),
                          exact_search_max_n = 100,
                          exact_search_max_period = 12,
                          seasonal_test = c("seas", "ar"),
                          forecast_variance_df = TRUE) {
  # Inf = no limit
  limit_int <- function(x) if (is.infinite(x)) .Machine$integer.max else as.integer(x)
  seasonal_test <- match.arg(seasonal_test)
  boxcox <- match.arg(boxcox)
  identification_method <- match.arg(identification_method)
  optimizer <- match.arg(optimizer)
  method <- match.arg(method)
  info_criterion <- match.arg(info_criterion)
  y <- as.numeric(y)
  seasonal_periods <- as.integer(seasonal_periods)
  nSeason <- length(seasonal_periods)

  min_seasonal_p <- resolve_seasonal_bound(min_seasonal_p, nSeason, "min_seasonal_p")
  max_seasonal_p <- resolve_seasonal_bound(max_seasonal_p, nSeason, "max_seasonal_p")
  min_seasonal_q <- resolve_seasonal_bound(min_seasonal_q, nSeason, "min_seasonal_q")
  max_seasonal_q <- resolve_seasonal_bound(max_seasonal_q, nSeason, "max_seasonal_q")
  min_seasonal_d <- resolve_seasonal_bound(min_seasonal_d, nSeason, "min_seasonal_d")
  max_seasonal_d <- resolve_seasonal_bound(max_seasonal_d, nSeason, "max_seasonal_d")

  if (!is.null(u)) {
    u <- as.matrix(u)
    storage.mode(u) <- "double"
    num_orders <- as.integer(num_orders)
    den_orders <- as.integer(den_orders)
    if (length(num_orders) != ncol(u) || length(den_orders) != ncol(u)) {
      stop("num_orders and den_orders must each have length ncol(u)")
    }
    input_models <- as.character(input_models)
    if (length(input_models) == 0L) input_models <- rep("", ncol(u))
    if (length(input_models) != ncol(u)) {
      stop("input_models must have length ncol(u) (or be omitted)")
    }
  } else {
    num_orders <- integer(0)
    den_orders <- integer(0)
    input_models <- character(0)
  }

  res <- tsengine_modelTFauto_cpp(
    y, seasonal_periods, u, num_orders, den_orders, input_models,
    as.integer(min_p), as.integer(max_p), as.integer(min_q), as.integer(max_q),
    min_seasonal_p, max_seasonal_p,
    min_seasonal_q, max_seasonal_q,
    as.integer(min_d), as.integer(max_d),
    min_seasonal_d, max_seasonal_d,
    as.integer(seasonal_d),
    as.integer(max_order),
    isTRUE(allow_mean),
    isTRUE(allow_drift),
    as.numeric(kpss_critical05),
    as.numeric(seasonal_diff_threshold),
    boxcox,
    as.numeric(boxcox_lambda),
    as.numeric(boxcox_search_lower), as.numeric(boxcox_search_upper),
    optimizer, info_criterion, as.numeric(min_abs_tstat),
    if (is.null(h)) 0L else as.integer(h)[1], identification_method, method,
    limit_int(exact_search_max_n), limit_int(exact_search_max_period), seasonal_test,
    isTRUE(forecast_variance_df))

  res <- snake_names(res)
  res$noise_orders <- as.vector(res$noise_orders)
  res$fit <- new_tsengine_fit(res$fit)
  res$tried <- lapply(res$tried, function(cand) {
    cand <- snake_names(cand)
    cand$noise_orders <- as.vector(cand$noise_orders)
    cand$par <- as.vector(cand$par)
    cand
  })
  class(res) <- "tsengine_auto"
  res
}
