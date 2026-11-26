# Internal: the genuine Gomez (1998) / Gomez-Maravall (2001) automatic
# ARIMA identification procedure (sec 7.3 of their chapter), wrapping
# tf::modelTFautoGM (autoarima.h) -- independent of model_tf_auto()'s own
# Hyndman & Khandakar stepwise search (see autoarima.h's own
# AutoArimaGMOptions doc comment for exactly how the two differ). tf()
# calls this when identification = "GM" and no noise model is given; the
# arguments are documented in ?tf (u/num_orders/den_orders/input_models are
# built by tf() from its `model` argument, same convention as
# model_tf_auto()).
# Returns a "tsengine_auto" list: noise_orders, include_mean, fit, tried,
# boxcox_applied, boxcox_lambda, unit_roots_differenced -- same shape as model_tf_auto()'s own
# result (AutoArimaCandidate's score/aicc both hold the candidate's own
# BIC_{p,q} here, not an AIC-family value). forecast_variance_df: tf()'s
# forecast_variance = "df", the final fit's. Not exported.
model_tf_auto_gm <- function(y,
                             seasonal_periods = integer(0),
                             u = NULL,
                             num_orders = integer(0),
                             den_orders = integer(0),
                             input_models = character(0),
                             mr = 3, ms = 1, # mr/ms bound the search; step 1's fixed ARMA(3,0) can still
                                            # win via the parsimony step -- see ?tf's own mr/ms doc
                             gomez_unit_root_threshold = 0.97,
                             gomez_invertibility_threshold = 0.88,
                             gomez_cancellation_threshold = 0.15,
                             gomez_mean_t_critical = 1.96,
                             gomez_max_step2_iterations = 3,
                             boxcox = c("loglevel", "none", "fixed", "auto"),
                             boxcox_lambda = 1.0,
                             boxcox_search_lower = -1.0,
                             boxcox_search_upper = 2.0,
                             allow_mean = TRUE,
                             hr_bias_correct = TRUE,
                             optimizer = c("trustregion", "armijo", "fletcher"),
                             parsimony_threshold = 0.02,
                             h = 12,
                             method = c("EML", "CML"),
                             forecast_variance_df = TRUE) {
  boxcox <- match.arg(boxcox)
  optimizer <- match.arg(optimizer)
  method <- match.arg(method)
  y <- as.numeric(y)
  seasonal_periods <- as.integer(seasonal_periods)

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
    if (any(den_orders > 0L)) {
      stop("model_tf_auto_gm: den_orders > 0 (a dynamic/rational input) isn't supported -- ",
           "use num_orders only, or model_tf_auto() (identification = \"HK\")")
    }
    if (any(nzchar(input_models))) {
      stop("model_tf_auto_gm: input_models (hand-written DSL strings) aren't supported -- ",
           "use num_orders/den_orders, or model_tf_auto() (identification = \"HK\")")
    }
  } else {
    num_orders <- integer(0)
    den_orders <- integer(0)
    input_models <- character(0)
  }

  res <- tsengine_modelTFautoGM_cpp(
    y, seasonal_periods, u, num_orders, den_orders, input_models,
    as.integer(mr), as.integer(ms),
    as.numeric(gomez_unit_root_threshold),
    as.numeric(gomez_invertibility_threshold),
    as.numeric(gomez_cancellation_threshold),
    as.numeric(gomez_mean_t_critical),
    as.integer(gomez_max_step2_iterations),
    boxcox,
    as.numeric(boxcox_lambda),
    as.numeric(boxcox_search_lower), as.numeric(boxcox_search_upper),
    isTRUE(allow_mean),
    isTRUE(hr_bias_correct),
    optimizer,
    as.numeric(parsimony_threshold),
    if (is.null(h)) 0L else as.integer(h)[1], method, isTRUE(forecast_variance_df))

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
