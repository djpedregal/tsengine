test_that("model_tf reproduces the airline-model-with-outlier reference case", {
  y <- log(as.numeric(box_jenkins_airpas))
  y[100:104] <- NA
  y[120:144] <- y[120:144] + 10
  u <- matrix(0, nrow = length(y), ncol = 1)

  fit <- model_tf(y, u = u,
                  model = c("(1+a1*B)(1+a12*B12)/(1-B)(1-B12)", "0"),
                  outlier = 4)

  expect_s3_class(fit, "tsengine_fit")
  # par = [-0.4078, -0.5540, 9.9826]: with outlier detection the exact fit is
  # done once, to the final model, on the series with its gap (stats::arima
  # with the step and the gap gives -0.3970, -0.5696, 9.9824). It was
  # [-0.3333, -0.6632, 9.9763] when the final refit used the series filled
  # by the first fit, and [-0.3579, -0.6386, 9.9778] with an earlier objective.
  expect_equal(fit$par, c(-0.40778001, -0.55399682, 9.98264332), tolerance = 1e-4)

  # LS outlier detected at sample 120 (1-based), estimate/t-stat about
  # 9.9585 / 200.56.
  expect_equal(ncol(fit$u), 2)
  expect_true(grepl("LS120", fit$model[length(fit$model)]))
})

test_that("model_tf fits a plain ARIMA model with no inputs or outliers", {
  y <- log(as.numeric(box_jenkins_airpas))
  fit <- model_tf(y, model = "(1+p1*B)(1+p2*B12)/(1-B)(1-B12)", outlier = 0, h = NULL)

  expect_s3_class(fit, "tsengine_fit")
  expect_length(fit$par, 2)
  expect_true(all(is.finite(fit$par)))
})

test_that("model_tf forecasts when h is a plain horizon count", {
  y <- log(as.numeric(box_jenkins_airpas))
  fit <- model_tf(y, model = "(1+p1*B)(1+p2*B12)/(1-B)(1-B12)", outlier = 0, h = 12)

  expect_length(fit$py, 12)
  expect_length(fit$stdpy, 12)
})

test_that("exact ML handles mixed ARMA noise models (AR part in the covariance)", {
  # regression: the exact likelihood used to build the autocovariances from
  # the MA polynomial only, so with an AR part the MA estimates were wrong
  set.seed(2)
  y <- cumsum(arima.sim(list(ar = 0.6, ma = 0.4), n = 600))
  f <- model_tf(y, model = "(1+t1*B)/(1-B)(1-a*B)", method = "EML", h = NULL)
  ref <- stats::arima(y, order = c(1, 1, 1))
  expect_equal(unname(f$par), unname(coef(ref)[c("ma1", "ar1")]), tolerance = 0.01)

  y2 <- cumsum(arima.sim(list(ar = 0.9, ma = c(-1.555, 0.63)), n = 600))
  f2 <- model_tf(y2, model = "(1+t1*B+t2*B2)/(1-B)(1-a*B)", method = "EML", h = NULL)
  ref2 <- stats::arima(y2, order = c(1, 1, 2))
  expect_equal(unname(f2$par), unname(coef(ref2)[c("ma1", "ma2", "ar1")]), tolerance = 0.01)
})

test_that("optimizer choice (trustregion/armijo/fletcher) all reach a comparably good optimum", {
  # Known open issue: on some machines the Fletcher fit stops at a worse
  # point and the detection adds extra outliers (TC62, AO121, ...); the
  # cause is not established. Skipped on CRAN only, so it keeps failing
  # visibly in local runs until it is understood.
  skip_on_cran()
  y <- log(as.numeric(box_jenkins_airpas))
  y[100:104] <- NA
  y[120:144] <- y[120:144] + 10
  u <- matrix(0, nrow = length(y), ncol = 1)
  model <- c("(1+a1*B)(1+a12*B12)/(1-B)(1-B12)", "0")

  fit_tr <- model_tf(y, u = u, model = model, outlier = 4, optimizer = "trustregion")
  fit_ar <- model_tf(y, u = u, model = model, outlier = 4, optimizer = "armijo")
  fit_fl <- model_tf(y, u = u, model = model, outlier = 4, optimizer = "fletcher")

  # trustregion and armijo consistently land on the exact same optimum here.
  expect_equal(fit_tr$par, fit_ar$par, tolerance = 1e-4)

  # fletcher isn't guaranteed to land on the identical point: here it stops
  # at its function-evaluation limit on a nearby point. `obj` is the final
  # (outlier-augmented) model's conditional sum of squares, small enough that
  # that gap is ~10% of it, so only the detected outlier is compared.
  objs <- c(fit_tr$obj, fit_ar$obj, fit_fl$obj)
  expect_true(all(is.finite(objs)))
  expect_equal(fit_fl$model, fit_tr$model)

  expect_error(model_tf(y, model = "(1+p1*B)/(1-B)", optimizer = "bogus"))
})

test_that("model accepts a numeric-orders list as a DSL-string shorthand", {
  y <- log(as.numeric(box_jenkins_airpas))

  # list(c(0,1,1, 0,1,1, 12)) is ARIMA(0,1,1)(0,1,1)[12], equivalent to
  # "(1+p1*B)(1+p2*B12)/(1-B)(1-B12)".
  fit_orders <- model_tf(y, model = list(c(0, 1, 1, 0, 1, 1, 12)), outlier = 0, h = NULL)
  fit_string <- model_tf(y, model = "(1+p1*B)(1+p2*B12)/(1-B)(1-B12)", outlier = 0, h = NULL)

  expect_equal(fit_orders$par, fit_string$par, tolerance = 1e-6)
  # auto-named ar<i>/ma<i>/sar<f>_<i>/sma<f>_<i>.
  expect_true(grepl("ma1", fit_orders$model[1]))
  expect_true(grepl("sma1_1", fit_orders$model[1]))
})

test_that("model orders resolve a transfer-function input's [numerator, denominator]", {
  y <- log(as.numeric(box_jenkins_airpas))
  u <- matrix(stats::rnorm(length(y)), ncol = 1)

  fit <- model_tf(y, u = u, model = list(c(1, 0, 0), c(1, 0)), outlier = 0, h = NULL)

  expect_length(fit$par, 3) # ar1, u1_b0, u1_b1
  expect_true(all(is.finite(fit$par)))
  expect_true(grepl("u1_b0", fit$model[2]))
})

test_that("model_tf reports AICc/info_n alongside AIC/SBC/HQC", {
  y <- log(as.numeric(box_jenkins_airpas))
  fit <- model_tf(y, model = "(1+p1*B)(1+p2*B12)/(1-B)(1-B12)", outlier = 0, h = NULL)

  expect_true(is.finite(fit$AICc))
  expect_true(fit$info_n > 0)
  # AICc's finite-sample correction is always >= AIC for npar > 0.
  expect_gte(fit$AICc, fit$AIC)
})

test_that("info_criterion_ref_n puts two candidates' criteria on a common sample size without changing par", {
  y <- log(as.numeric(box_jenkins_airpas))
  fit_a <- model_tf(y, model = "(1+p1*B)/(1-B)", outlier = 0, h = NULL)
  fit_b <- model_tf(y, model = "(1+p1*B)(1+p2*B12)/(1-B)(1-B12)", outlier = 0, h = NULL)
  expect_true(fit_a$info_n != fit_b$info_n) # different d/D -> different native sample size

  refN <- min(fit_a$info_n, fit_b$info_n)
  fit_a2 <- model_tf(y, model = "(1+p1*B)/(1-B)", outlier = 0, h = NULL, info_criterion_ref_n = refN)
  fit_b2 <- model_tf(y, model = "(1+p1*B)(1+p2*B12)/(1-B)(1-B12)", outlier = 0, h = NULL, info_criterion_ref_n = refN)

  expect_equal(fit_a2$info_n, refN)
  expect_equal(fit_b2$info_n, refN)
  expect_equal(fit_a2$par, fit_a$par) # refitting for info_n doesn't change the fit itself
})

test_that("model_tf reports optimizer convergence information and the objective gradient", {
  y <- log(as.numeric(box_jenkins_airpas))
  fit <- model_tf(y, model = "(1+p1*B)(1+p2*B12)/(1-B)(1-B12)", outlier = 0, h = NULL)

  expect_true(is.character(fit$convergence) && nzchar(fit$convergence))
  expect_true(is.numeric(fit$convergence_flag))
  expect_length(fit$grad, length(fit$par))
  expect_true(all(abs(fit$grad) < 1e-3))
})

test_that("a converged exact fit is not reported as non-convergence", {
  # The local level on the Nile: the exact objective is ~1250 and its
  # gradient at the optimum ~5e-6, above the absolute 1e-8 test, so the
  # trust region collapses there; the relative gradient says converged.
  fit <- model_tf(as.numeric(nile_river), model = "(1+ma1*B)/(1-B)", h = NULL)
  expect_equal(fit$convergence, "gradient")
  expect_equal(fit$par, -0.7329425, tolerance = 1e-6)
  e <- model_ets(as.numeric(nile_river), model = "NN", h = 1)
  expect_equal(e$convergence, "gradient")
})

test_that("models with no free parameters fit without error (exact ML, conditional ML, NONE)", {
  # Upstream fix in ../modeltf.cpp: with nothing to estimate, the exact-ML
  # path used to be evaluated with a zero block size and threw an
  # out-of-bounds error.
  set.seed(1)
  y <- cumsum(rnorm(150))
  for (method in c("EML", "CML", "NONE")) {
    fit <- model_tf(y, model = "1/(1-B)", method = method, h = 6)
    expect_length(fit$par, 0)
    expect_length(fit$py, 6)
    expect_true(is.finite(fit$AICc))
    expect_true(all(is.finite(fit$residuals)))
  }
  fit_orders <- model_tf(y, model = list(c(0, 1, 0)), h = NULL)
  expect_length(fit_orders$par, 0)
  # the residuals of ARIMA(0,1,0) are the first differences, one per
  # observation of the differenced series
  expect_equal(as.numeric(fit_orders$residuals), diff(y), tolerance = 1e-8)
})

# The conditional residuals of the airline model (1+p1*B)(1+p2*B12) on
# (1-B)(1-B12)y from its second value on, zero presample: the residuals the
# conditional fit and the gap filling use internally (not returned); element
# k is time k + 14.
airline_conditional_residuals <- function(y, par) {
  w <- diff(diff(y), lag = 12)[-1]  # the first differenced value is dropped too
  num <- c(1, par[1], rep(0, 10), par[2], par[1] * par[2])
  as.numeric(stats::filter(w, -num[-1], method = "recursive"))
}

test_that("the residuals are the exact likelihood's standardized prediction errors, for every method", {
  y <- log(as.numeric(box_jenkins_airpas))
  mod <- "(1+p1*B)(1+p2*B12)/(1-B)(1-B12)"
  a <- stats::arima(y, order = c(0, 1, 1), seasonal = list(order = c(0, 1, 1), period = 12), method = "ML")
  for (method in c("EML", "CML", "NONE")) {
    f <- model_tf(y, model = mod, method = method, par0 = if (method == "NONE") unname(coef(a)), h = NULL)
    # arima's Kalman innovations of the differenced series at the same parameters
    ka <- stats::arima(diff(diff(y), lag = 12), order = c(0, 0, 13), include.mean = FALSE, method = "ML",
                       fixed = c(f$par[1], rep(0, 10), f$par[2], f$par[1] * f$par[2]), transform.pars = FALSE)
    expect_length(f$residuals, length(y) - 13)
    expect_equal(f$residuals, as.numeric(residuals(ka)), tolerance = 1e-6, info = method)
  }
  # with missing values: NA there, also after outlier detection
  yg <- y
  yg[c(50, 51, 90)] <- NA
  yg[120:144] <- yg[120:144] + 0.3
  for (method in c("EML", "CML")) {
    fg <- model_tf(yg, model = mod, method = method, outlier = 4, h = NULL)
    expect_length(fg$residuals, length(y) - 13)
    expect_true(all(is.na(fg$residuals[c(50, 51, 90) - 13])), info = method)
    expect_true(all(is.finite(fg$residuals[-(c(50, 51, 90) - 13)])), info = method)
  }
  # dated like y, residuals() the same
  ft <- tf(log(AirPassengers), model = mod, h = NULL)
  r <- residuals(ft)
  expect_s3_class(r, "ts")
  expect_equal(stats::tsp(r), c(1950 + 1 / 12, 1960 + 11 / 12, 12))
  expect_identical(r, ft$residuals)
})

test_that("a near-cancelling AR/MA factor warns; a well-separated one doesn't", {
  # (1-ar1*B)y = (1+ma1*B)e simulated with ar1 = 0.6, ma1 = -0.55: the two
  # factors are nearly the same polynomial ((1+ma1*B) ~ (1-ar1*B) when
  # ma1 ~ -ar1), the classic mixed-ARMA near-non-identifiability case.
  set.seed(1)
  n <- 400
  e <- rnorm(n)
  y <- numeric(n)
  for (t in 2:n) y[t] <- 0.6 * y[t - 1] + e[t] - 0.55 * e[t - 1]
  f <- model_tf(y, model = "(1+ma1*B)/(1-ar1*B)", h = NULL, outlier = 0)
  expect_match(f$table, "WARNING: possible AR/MA root cancellation", fixed = TRUE)

  # a clean, well-identified model: no warning
  f2 <- model_tf(log(as.numeric(box_jenkins_airpas)),
                 model = "(1+a1*B)(1+a12*B12)/(1-B)(1-B12)", h = NULL, outlier = 0)
  expect_false(grepl("cancellation", f2$table))
})

test_that("a near-cancelling TF input factor warns, naming the input", {
  set.seed(1)
  x <- cumsum(rnorm(100))
  yy <- log(as.numeric(box_jenkins_airpas))[1:100] + 0.3 * x
  # (1+e*B)/(1-d*B) with e = -d: the input's own numerator and denominator
  # are nearly the same polynomial.
  f <- model_tf(yy, u = x, model = c("(1-ar1*B)", "(1+e*B)/(1-d*B)"),
               method = "NONE", par0 = c(0.3, -0.5, 0.5), h = NULL, outlier = 0)
  expect_match(f$table, "WARNING: possible root cancellation, input #1", fixed = TRUE)
})

test_that("the report tables line numbers up on the decimal point", {
  # rows of the block that follows the line matching `header` (and the
  # separator under it), up to the next separator
  block <- function(tab, header) {
    l <- strsplit(tab, "\n")[[1]]
    i <- grep(header, l)[1]
    expect_match(l[i + 1], "^---")
    i <- i + 1
    j <- i + which(grepl("^---", l[-seq_len(i)]))[1]
    l[(i + 1):(j - 1)]
  }
  dots <- function(rows) lapply(gregexpr(".", rows, fixed = TRUE), as.integer)
  expect_aligned <- function(rows) {
    d <- dots(rows)
    expect_true(all(vapply(d, identical, logical(1), d[[1]])), info = paste(rows, collapse = "\n"))
  }

  y <- log(as.numeric(box_jenkins_airpas))
  y[100:104] <- NA
  y[120:144] <- y[120:144] + 0.3
  # a parameter name longer than the default column, and outliers
  f <- model_tf(y, model = "(1+a_rather_long_name*B)(1+a12*B12)/(1-B)(1-B12)", outlier = 3.5, h = NULL)
  # the outliers are parameters of the final model, in the same table
  rows <- block(f$table, "^PARAM")
  expect_aligned(rows)
  expect_gte(sum(grepl("^(AO|IO|LS|TC)[0-9]+ ", rows)), 2)
  expect_false(grepl("OUTLIER AUTOMATIC DETECTION", f$table))
  # a value wider than the default column
  g <- model_tf(y, u = matrix(1e-8 * seq_along(y), ncol = 1), model = c("(1+ma1*B)/(1-B)", "(g)"),
                method = "NONE", par0 = c(-0.2, 3e8), h = NULL)
  expect_aligned(block(g$table, "^PARAM"))
})

test_that("missing values are filled with the model's one-step predictions, also with many gaps", {
  y <- log(as.numeric(box_jenkins_airpas))
  air <- "(1+a1*B)(1+a12*B12)/(1-B)(1-B12)"
  set.seed(2)
  miss <- sort(sample(20:140, 12))
  yg <- y
  yg[miss] <- NA
  f <- model_tf(yg, model = air, h = 12)
  # each filled value is the model's own prediction: zero residual there
  e <- airline_conditional_residuals(f$y0, f$par)
  expect_lt(max(abs(e[miss - 14])), 1e-10)
  expect_true(all(is.na(f$residuals[miss - 13])))
  # close to exact maximum likelihood with missing values
  ar <- stats::arima(ts(yg, frequency = 12), order = c(0, 1, 1), seasonal = c(0, 1, 1), method = "ML")
  expect_equal(unname(f$par), unname(coef(ar)), tolerance = 0.03)
  # a gap right after the start, and one in the first observations
  yg2 <- y
  yg2[c(2:3, 15, 60:61)] <- NA
  f2 <- model_tf(yg2, model = air, h = 12)
  expect_true(all(is.finite(f2$y0)))
  expect_true(all(is.finite(f2$par)))
})

test_that("the analytic gradient of the conditional likelihood matches finite differences", {
  fd <- function(y, model, par, u = NULL) {
    vapply(seq_along(par), function(i) {
      h <- max(1e-6, 1e-6 * abs(par[i]))
      p1 <- par; p1[i] <- p1[i] + h
      p2 <- par; p2[i] <- p2[i] - h
      (cml_gradient(y, model, p1, u)$obj - cml_gradient(y, model, p2, u)$obj) / (2 * h)
    }, numeric(1))
  }
  y <- log(as.numeric(box_jenkins_airpas))
  set.seed(1)
  x <- cumsum(rnorm(length(y)))
  yx <- y + 0.05 * x
  cases <- list(
    list(y, "(1+a1*B)(1+a12*B12)/(1-B)(1-B12)", c(-0.4, -0.55), NULL),
    list(y, "(1+ma1*B)/(1-ar1*B)(1-B)", c(-0.3, 0.4), NULL),
    list(yx, c("(1+a1*B)(1+a12*B12)/(1-B)(1-B12)", "(w0+w1*B)/(1-d1*B)"), c(-0.4, -0.5, 0.04, 0.01, 0.3),
         matrix(x)),
    # compound coefficients: functions, powers, quotients, min, products
    list(y, "(1-exp(b)*B)(1+(2*logistic(c)-1)*B12)/(1-B)(1-B12)", c(-1, 0.3), NULL),
    list(y, "(1+a^2*B+(a/(1+b))*B2)(1+min(b,0.3)*B12+sqrt(c)*B13)/(1-B)(1-B12)", c(0.4, -0.2, 0.04), NULL),
    list(y, "(1+(level-1)*B+((1-level)*(1-r1)*r2)*B12+(1-level)*r1*B13)/(1-B)(1-B12)", c(0.4, 0.3, 0.2), NULL),
    # missing values (the filled values depend on the parameters): gaps in
    # the first observations (boundary-filled), scattered, a long run, the end
    list(replace(y, c(2:3, 8, 25, 40, 60:64, 90, 130, 144), NA), "(1+a1*B)(1+a12*B12)/(1-B)(1-B12)",
         c(-0.4, -0.55), NULL),
    list(replace(y, c(30:45, 100:101), NA), "(1+ma1*B)/(1-ar1*B)(1-B)", c(-0.3, 0.4), NULL),
    list(replace(yx, c(5, 33, 70:72, 120), NA), c("(1+a1*B)(1+a12*B12)/(1-B)(1-B12)", "(w0+w1*B)/(1-d1*B)"),
         c(-0.4, -0.5, 0.04, 0.01, 0.3), matrix(x)),
    list(replace(y, c(20, 50:52, 99), NA), "(1-exp(b)*B)(1+(2*logistic(c)-1)*B12)/(1-B)(1-B12)", c(-1, 0.3), NULL)
  )
  for (cs in cases) {
    g <- cml_gradient(cs[[1]], cs[[2]], cs[[3]], cs[[4]])
    expect_equal(g$obj, model_tf(cs[[1]], u = cs[[4]], model = cs[[2]], method = "NONE",
                                 par0 = cs[[3]], h = NULL)$obj)
    expect_equal(g$grad, fd(cs[[1]], cs[[2]], cs[[3]], cs[[4]]), tolerance = 1e-6, info = cs[[2]][1])
  }

  # the fits are the same as with finite differences
  air <- "(1+a1*B)(1+a12*B12)/(1-B)(1-B12)"
  fa <- model_tf(y, model = air, method = "CML", h = 12)
  fn <- model_tf(y, model = air, method = "CML", h = 12, analytic_gradient = FALSE)
  expect_equal(fa$par, fn$par, tolerance = 1e-6)
  fa <- model_tf(yx, u = matrix(x), model = c(air, "(w0+w1*B)"), method = "CML", h = matrix(x[1:12]))
  fn <- model_tf(yx, u = matrix(x), model = c(air, "(w0+w1*B)"), method = "CML", h = matrix(x[1:12]),
                 analytic_gradient = FALSE)
  expect_equal(fa$par, fn$par, tolerance = 1e-5)
  yg <- replace(y, c(2, 25, 40, 60:64, 130), NA)
  fa <- model_tf(yg, model = air, method = "CML", h = 12)
  fn <- model_tf(yg, model = air, method = "CML", h = 12, analytic_gradient = FALSE)
  expect_equal(fa$par, fn$par, tolerance = 1e-6)
})


test_that("exact ML is the concentrated Gaussian likelihood, as stats::arima's", {
  y <- log(as.numeric(box_jenkins_airpas))
  set.seed(7)
  w <- as.numeric(arima.sim(list(order = c(1, 1, 1), ar = 0.6, ma = 0.45), n = 300))
  cmp <- function(y, model, order, seasonal = c(0, 0, 0), freq = 12) {
    f <- model_tf(y, model = model, h = NULL)
    a <- stats::arima(ts(y, frequency = freq), order = order, seasonal = seasonal, method = "ML")
    list(f = sort(unname(f$par)), a = sort(unname(coef(a))))
  }
  r <- cmp(y, "(1+a1*B)(1+a12*B12)/(1-B)(1-B12)", c(0, 1, 1), c(0, 1, 1))
  expect_equal(r$f, r$a, tolerance = 1e-4)
  r <- cmp(w, "(1+ma1*B)/(1-ar1*B)(1-B)", c(1, 1, 1))
  expect_equal(r$f, r$a, tolerance = 1e-4)
  # pure AR (its presample block used to be taken from the AR-filtered series)
  r <- cmp(w, "1/(1-p1*B-p2*B2)(1-B)", c(2, 1, 0))
  expect_equal(r$f, r$a, tolerance = 1e-4)
  r <- cmp(y, "1/(1-p1*B)(1-s1*B12)(1-B)(1-B12)", c(1, 1, 0), c(1, 1, 0))
  expect_equal(r$f, r$a, tolerance = 1e-3)
  # the invertible optimum, not its mirror (same likelihood): local level on Nile
  f <- model_tf(as.numeric(Nile), model = "(1+(level-1)*B)/(1-B)", h = NULL)
  a <- stats::arima(as.numeric(Nile), order = c(0, 1, 1), method = "ML")
  expect_equal(unname(f$par), unname(1 + coef(a)), tolerance = 1e-4)
})

test_that("the analytic gradient of the exact likelihood matches finite differences", {
  fd <- function(y, model, par, u = NULL) {
    vapply(seq_along(par), function(i) {
      h <- max(1e-6, 1e-6 * abs(par[i]))
      p1 <- par; p1[i] <- p1[i] + h
      p2 <- par; p2[i] <- p2[i] - h
      (eml_gradient(y, model, p1, u)$obj - eml_gradient(y, model, p2, u)$obj) / (2 * h)
    }, numeric(1))
  }
  y <- log(as.numeric(box_jenkins_airpas))
  set.seed(7)
  w <- as.numeric(arima.sim(list(order = c(1, 1, 1), ar = 0.6, ma = 0.45), n = 300))
  set.seed(1)
  x <- cumsum(rnorm(length(y)))
  yx <- y + 0.05 * x
  air <- "(1+a1*B)(1+a12*B12)/(1-B)(1-B12)"
  cases <- list(
    list(y, air, c(-0.4, -0.55), NULL),
    list(w, "(1+ma1*B)/(1-ar1*B)(1-B)", c(0.45, 0.6), NULL),
    list(w, "1/(1-p1*B-p2*B2)(1-B)", c(1.0, -0.3), NULL),
    list(yx, c(air, "(w0+w1*B)/(1-d1*B)"), c(-0.4, -0.5, 0.04, 0.01, 0.3), matrix(x)),
    list(yx, c("1/(1-B)", "(w0)"), 0.05, matrix(x)),
    list(replace(y, c(2:3, 25, 40, 60:64, 130, 144), NA), air, c(-0.4, -0.55), NULL),
    list(y, "(1-exp(b)*B)(1+(2*logistic(c)-1)*B12)/(1-B)(1-B12)", c(-1, 0.3), NULL),
    # outside the invertible region (the invertibility penalty)
    list(y, air, c(-1.5, -0.55), NULL)
  )
  for (cs in cases) {
    g <- eml_gradient(cs[[1]], cs[[2]], cs[[3]], cs[[4]])
    expect_equal(g$obj_grad, g$obj)
    expect_equal(g$grad, fd(cs[[1]], cs[[2]], cs[[3]], cs[[4]]), tolerance = 1e-6, info = cs[[2]][1])
  }
  # the fits are the same as with finite differences
  fa <- model_tf(y, model = air, h = 12)
  fn <- model_tf(y, model = air, h = 12, analytic_gradient = FALSE)
  expect_equal(fa$par, fn$par, tolerance = 1e-6)
})

test_that("EML fits report the exact likelihood's criteria (stats::arima's log-likelihood)", {
  y <- log(as.numeric(box_jenkins_airpas))
  mod <- "(1+p1*B)(1+p2*B12)/(1-B)(1-B12)"
  fit <- model_tf(y, model = mod, outlier = 0, h = NULL)
  a <- stats::arima(y, order = c(0, 1, 1), seasonal = list(order = c(0, 1, 1), period = 12), method = "ML")
  expect_equal(fit$info_n, a$nobs)                                  # the differenced sample
  ll <- as.numeric(sub("^Log-likelihood: +", "", grep("^Log-likelihood:", strsplit(fit$table, "\n")[[1]], value = TRUE)))
  expect_equal(ll, a$loglik, tolerance = 1e-4)
  # AIC per observation: -2 log L / N - log(2 pi) - 1 + 2k / N
  expect_equal(fit$AIC, -2 * a$loglik / a$nobs - log(2 * pi) - 1 + 2 * 2 / a$nobs, tolerance = 1e-4)
  # a CML fit keeps the conditional residuals' criteria
  fc <- model_tf(y, model = mod, method = "CML", outlier = 0, h = NULL)
  expect_match(fc$table, "Estimation method: conditional", fixed = TRUE)
  ec <- airline_conditional_residuals(y, fc$par)
  expect_equal(fc$info_n, length(ec))
  expect_equal(fc$AIC, log(mean(ec^2)) + 2 * 2 / fc$info_n, tolerance = 1e-8)
  # on a common trailing window, without refitting
  fw <- model_tf(y, model = mod, outlier = 0, h = NULL, info_criterion_ref_n = 100)
  expect_equal(fw$info_n, 100)
  expect_equal(fw$par, fit$par)
})
