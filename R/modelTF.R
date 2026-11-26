# Internal: estimates a transfer-function / ARIMA model with a given model
# specification. The user-facing entry point is tf(), which calls this
# directly when a model is given (and to refit an automatically identified
# one); see ?tf for the documentation of every argument. Not exported.
# `analytic_gradient` (internal only): exact gradient of the conditional
# objective instead of finite differences (tf::ModelTFOptions::analyticGradient).
# `estimate_initial`: tf()'s cml_initial = "estimate"
# (tf::ModelTFOptions::estimateInitial).
# `forecast_variance_df`: tf()'s forecast_variance = "df"
# (tf::ModelTFOptions::forecastVarianceDf).
model_tf <- function(y, u = NULL,
                     model = "(1+p1*B)(1+p2*B12)/(1-B)(1-B12)",
                     h = 12,
                     method = c("EML", "CML", "NONE"),
                     outlier = 0,
                     par0 = NULL,
                     optimizer = c("trustregion", "armijo", "fletcher"),
                     info_criterion_ref_n = 0L,
                     lower = NULL, upper = NULL,
                     analytic_gradient = TRUE,
                     estimate_initial = FALSE,
                     forecast_variance_df = TRUE) {
  method <- match.arg(method)
  optimizer <- match.arg(optimizer)
  y <- as.numeric(y)
  outlier <- as.numeric(outlier)

  if (is.list(model)) {
    model_is_orders <- TRUE
    model_orders <- lapply(model, as.integer)
    model_strings <- character(0)
  } else {
    model_is_orders <- FALSE
    model_orders <- list()
    model_strings <- as.character(model)
  }

  if (!is.null(u)) {
    u <- as.matrix(u)
    storage.mode(u) <- "double"
  }
  if (!is.null(par0)) par0 <- as.numeric(par0)
  # keep the names (matched against the model's parameters in C++)
  if (!is.null(lower)) storage.mode(lower) <- "double"
  if (!is.null(upper)) storage.mode(upper) <- "double"

  nf <- resolve_nofs(h)

  res <- tsengine_modelTF_cpp(y, u, model_is_orders, model_strings, model_orders,
                              nf$empty, nf$is_count, nf$count, nf$future,
                              method, outlier, par0, optimizer, as.integer(info_criterion_ref_n),
                              lower, upper, isTRUE(analytic_gradient), isTRUE(estimate_initial),
                              isTRUE(forecast_variance_df))
  new_tsengine_fit(res)
}

# Internal: the conditional objective and its analytic gradient at `par`
# (tf::auxTFgradCML), for testing; NA in `y` are missing values.
cml_gradient <- function(y, model, par, u = NULL) {
  if (!is.null(u)) {
    u <- as.matrix(u)
    storage.mode(u) <- "double"
  }
  res <- tsengine_cmlGradient_cpp(as.numeric(y), u, as.character(model), as.numeric(par))
  res$grad <- as.vector(res$grad)
  res
}

# Internal: the exact-ML objective and its analytic gradient at `par`
# (tf::auxTFgradEML), for testing; NA in `y` are missing values.
eml_gradient <- function(y, model, par, u = NULL) {
  if (!is.null(u)) {
    u <- as.matrix(u)
    storage.mode(u) <- "double"
  }
  res <- tsengine_emlGradient_cpp(as.numeric(y), u, as.character(model), as.numeric(par))
  res$grad <- as.vector(res$grad)
  res
}

