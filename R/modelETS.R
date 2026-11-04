# Internal: Exponential Smoothing with a given ES type (and optional TF
# inputs), wrapping tf::modelETS (modelets.h). The user-facing entry point
# is ets(), which calls this directly when a model is given (and to refit an
# automatically selected type); see ?ets for the documentation of every
# argument (arma = c(p, q): ARMA errors of those orders; arma_auto: orders
# identified, up to arma_max, -1 for the default rule, by arma_criterion).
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
                      arma_criterion = c("AICc", "AIC", "SBC", "HQC")) {
  arma_criterion <- match.arg(arma_criterion)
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
                               isTRUE(arma_auto), as.integer(arma_max), arma_criterion)
  new_tsengine_ets(res)
}
