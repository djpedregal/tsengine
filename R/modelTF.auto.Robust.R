# Internal: Gomez & Maravall (2001) sec. 7.4.3-7.4.4's combined algorithm,
# wrapping tf::modelTFautoRobust (autoarima.h): robustify the series with a
# default airline model at a high outlier-detection critical value, identify
# a real ARIMA model from the robustified series (via identification = "HK"
# -- model_tf_auto()'s own Hyndman & Khandakar search -- or "GM" --
# model_tf_auto_gm()'s own genuine Gomez-Maravall search), then re-detect
# outliers for that identified model on the original series at a lower
# critical value, repeating the identify/re-detect cycle up to max_rounds
# times or until the identified model stops changing between rounds.
# tf() calls this instead of model_tf_auto()/model_tf_auto_gm() when outlier
# detection is requested in automatic mode and there is no fixed input
# (modelTFautoRobust() doesn't support fixed transfer-function inputs at
# all, see autoarima.h's own file comment on scope).
#
# Unlike model_tf_auto()/model_tf_auto_gm(), this has no boxcox argument of
# its own -- Box-Cox must be applied by the caller before calling this (same
# convention model_tf()'s own h/method/outlier-only interface already
# follows), since it must be resolved once up front, not re-decided every
# round against whichever series a given round happens to be working from.
#
# Returns a "tsengine_auto_robust" list: fit (the final round's fit, WITH
# its own detected outliers), identification (the last-run round's own
# noise_orders/include_mean/unit_roots_differenced/tried, empty if max_rounds == 1),
# rounds_run, critical_values_used, converged. exact_search_max_n,
# exact_search_max_period: the HK rounds' likelihood, as in model_tf_auto()
# (default 0: conditional). forecast_variance_df: tf()'s forecast_variance =
# "df", the returned fit's. Not exported.
model_tf_auto_robust <- function(y,
                                 seasonal_periods = integer(0),
                                 identification = c("GM", "HK"),
                                 min_p = 0, max_p = 5, min_q = 0, max_q = 5,
                                 min_seasonal_p = NULL, max_seasonal_p = NULL,
                                 min_seasonal_q = NULL, max_seasonal_q = NULL,
                                 min_d = 0, max_d = 2,
                                 min_seasonal_d = NULL, max_seasonal_d = NULL,
                                 max_order = 5,
                                 kpss_critical05 = 0.463,
                                 seasonal_diff_threshold = 0.8,
                                 info_criterion = c("AICc", "AIC", "SBC", "HQC"),
                                 min_abs_tstat = 1.5,
                                 mr = 3, ms = 1,
                                 gomez_unit_root_threshold = 0.97,
                                 gomez_invertibility_threshold = 0.88,
                                 gomez_cancellation_threshold = 0.15,
                                 gomez_mean_t_critical = 1.96,
                                 gomez_max_step2_iterations = 3,
                                 hr_bias_correct = TRUE,
                                 parsimony_threshold = 0.02,
                                 allow_mean = TRUE,
                                 optimizer = c("trustregion", "armijo", "fletcher"),
                                 critical_value = 4.0,
                                 max_rounds = 2,
                                 tc_coef = 0.7,
                                 outlier_max_iterations = 3,
                                 h = 12,
                                 identification_method = c("ML", "HR"),
                                 method = c("EML", "CML"),
                                 exact_search_max_n = 0,
                                 exact_search_max_period = 12,
                                 forecast_variance_df = TRUE) {
  limit_int <- function(x) if (is.infinite(x)) .Machine$integer.max else as.integer(x)
  identification <- match.arg(identification)
  identification_method <- match.arg(identification_method)
  info_criterion <- match.arg(info_criterion)
  optimizer <- match.arg(optimizer)
  method <- match.arg(method)
  y <- as.numeric(y)
  seasonal_periods <- as.integer(seasonal_periods)
  nSeason <- length(seasonal_periods)

  min_seasonal_p <- resolve_seasonal_bound(min_seasonal_p, nSeason, "min_seasonal_p")
  max_seasonal_p <- resolve_seasonal_bound(max_seasonal_p, nSeason, "max_seasonal_p")
  min_seasonal_q <- resolve_seasonal_bound(min_seasonal_q, nSeason, "min_seasonal_q")
  max_seasonal_q <- resolve_seasonal_bound(max_seasonal_q, nSeason, "max_seasonal_q")
  min_seasonal_d <- resolve_seasonal_bound(min_seasonal_d, nSeason, "min_seasonal_d")
  max_seasonal_d <- resolve_seasonal_bound(max_seasonal_d, nSeason, "max_seasonal_d")

  res <- tsengine_modelTFautoRobust_cpp(
    y, seasonal_periods, identification,
    as.integer(min_p), as.integer(max_p), as.integer(min_q), as.integer(max_q),
    min_seasonal_p, max_seasonal_p, min_seasonal_q, max_seasonal_q,
    as.integer(min_d), as.integer(max_d), min_seasonal_d, max_seasonal_d,
    as.integer(max_order),
    as.numeric(kpss_critical05), as.numeric(seasonal_diff_threshold),
    info_criterion, as.numeric(min_abs_tstat),
    as.integer(mr), as.integer(ms),
    as.numeric(gomez_unit_root_threshold), as.numeric(gomez_invertibility_threshold),
    as.numeric(gomez_cancellation_threshold), as.numeric(gomez_mean_t_critical),
    as.integer(gomez_max_step2_iterations), isTRUE(hr_bias_correct), as.numeric(parsimony_threshold),
    isTRUE(allow_mean), optimizer,
    as.numeric(critical_value), as.integer(max_rounds), as.numeric(tc_coef),
    as.integer(outlier_max_iterations), if (is.null(h)) 0L else as.integer(h)[1],
    identification_method, method,
    limit_int(exact_search_max_n), limit_int(exact_search_max_period),
    isTRUE(forecast_variance_df))

  res <- snake_names(res)
  res$fit <- new_tsengine_fit(res$fit)
  res$identification <- snake_names(res$identification)
  res$identification$noise_orders <- as.vector(res$identification$noise_orders)
  res$identification$tried <- lapply(res$identification$tried, function(cand) {
    cand <- snake_names(cand)
    cand$noise_orders <- as.vector(cand$noise_orders)
    cand$par <- as.vector(cand$par)
    cand
  })
  class(res) <- "tsengine_auto_robust"
  res
}
