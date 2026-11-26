# Internal: Exponential Smoothing with a given ES type (and optional TF
# inputs), wrapping tf::modelETS (modelets.h). The user-facing entry point
# is ets(), which calls this directly when a model is given (and to refit an
# automatically selected type); see ?ets for the documentation of every
# argument (arma = c(p, q): ARMA errors of those orders; arma_auto: orders
# identified, up to arma_max, -1 for the default rule, by arma_criterion,
# then the trailing AR or MA coefficient of the fit dropped (that order one
# less, refitted once) when its |t| is below min_abs_tstat (0: never);
# harmonics_of: the periods of the seasonalities of a trigonometric type,
# "NT"/"AT"/"DT", one smoothing parameter each (required for these types);
# cycles: its cycle periods, each a harmonic of one of them (NULL: selected
# among those harmonics); exact_criteria: criteria from the exact
# likelihood also for "CML"/"NONE"; ident_method: how arma_auto's
# identification fits are estimated and compared, see ets()'s
# method_ident; estimate_initial: ets()'s cml_initial = "estimate";
# forecast_variance_df: ets()'s forecast_variance = "df").
# Returns a "tsengine_ets" object. Not exported.
model_ets <- function(y, u = NULL,
                      model = "AA12",
                      h = 12,
                      method = c("EML", "CML", "NONE"),
                      outlier = 0,
                      par0 = NULL,
                      optimizer = c("trustregion", "armijo", "fletcher"),
                      info_criterion_ref_n = 0L,
                      bounds = c("usual", "none"),
                      seasonal_periods = NULL,
                      components = TRUE,
                      arma = c(0L, 0L),
                      arma_auto = FALSE,
                      arma_max = -1L,
                      arma_criterion = c("AICc", "AIC", "SBC", "HQC"),
                      cycles = NULL,
                      harmonics_of = NULL,
                      exact_criteria = FALSE,
                      min_abs_tstat = 1.5,
                      ident_method = c("CML", "EML"),
                      estimate_initial = FALSE,
                      forecast_variance_df = TRUE) {
  arma_criterion <- match.arg(arma_criterion)
  ident_method <- match.arg(ident_method)
  cycles <- if (is.null(cycles)) numeric(0) else as.numeric(cycles)
  harmonics_of <- if (is.null(harmonics_of)) numeric(0) else as.numeric(harmonics_of)
  method <- match.arg(method)
  optimizer <- match.arg(optimizer)
  bounds <- match.arg(bounds)
  y <- as.numeric(y)
  outlier <- as.numeric(outlier)
  model <- as.character(model)
  seasonal_periods <- if (is.null(seasonal_periods)) integer(0) else as.integer(seasonal_periods)

  if (!is.null(u)) {
    u <- as.matrix(u)
    storage.mode(u) <- "double"
  }
  if (!is.null(par0)) par0 <- as.numeric(par0)

  if (is.null(h)) h <- 12
  nf <- resolve_nofs(h)

  res <- tsengine_modelETS_cpp(y, u, model,
                               nf$empty, nf$is_count, nf$count, nf$future,
                               method, outlier, par0, optimizer,
                               as.integer(info_criterion_ref_n), bounds, seasonal_periods,
                               isTRUE(components), as.integer(arma[1]), as.integer(arma[2]),
                               isTRUE(arma_auto), as.integer(arma_max), arma_criterion, cycles,
                               harmonics_of, isTRUE(exact_criteria), as.numeric(min_abs_tstat),
                               ident_method, isTRUE(estimate_initial), isTRUE(forecast_variance_df))
  new_tsengine_ets(res)
}
