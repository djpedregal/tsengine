# The exact fit's innovation variance: the mean square of its residuals (the
# exact likelihood's standardized prediction errors); the table's "Residual
# Variance" is the same number, printed to 6 decimals.
residual_variance <- function(fit) mean(as.numeric(fit$residuals)^2, na.rm = TRUE)

test_that("exact fits forecast with the exact innovation variance", {
  # The one-step forecast variance is the innovation variance the exact fit
  # reports, not the conditional residuals' (zero presample): with MA roots
  # near the unit circle those keep their start for the whole sample.
  # (forecast_variance = "ml": without the degrees-of-freedom correction.)
  set.seed(11)
  n <- 80
  y <- 5 + cumsum(0.02 + rnorm(n, sd = 0.03)) + rnorm(n, sd = 0.5)
  f <- ets(y, model = "DN", boxcox = "none", method = "EML", h = 6, forecast_variance = "ml")
  expect_equal(f$stdpy[1]^2, residual_variance(f), tolerance = 1e-5)
  ft <- tf(y, model = list(c(0, 1, 1)), boxcox = "none", method = "EML", h = 6, forecast_variance = "ml")
  expect_equal(ft$stdpy[1]^2, residual_variance(ft), tolerance = 1e-5)
  ya <- log(box_jenkins_airpas)
  fa <- tf(ya, model = "(1+a1*B)(1+a12*B12)/(1-B)(1-B12)", boxcox = "none", method = "EML", h = 12,
           forecast_variance = "ml")
  expect_equal(fa$stdpy[1]^2, residual_variance(fa), tolerance = 1e-5)
  # the same model fitted by conditional ML keeps the conditional residuals' variance
  fc <- ets(y, model = "DN", boxcox = "none", method = "CML", h = 6)
  expect_true(is.finite(fc$stdpy[1]) && fc$stdpy[1] > 0)
})

test_that("forecast_variance = \"df\" (the default) corrects the variance for the estimated parameters", {
  # sigma^2 * M / (M - k): M the exact decomposition's innovations (the
  # residuals), k the estimated parameters. Point forecasts don't change.
  set.seed(11)
  n <- 80
  y <- 5 + cumsum(0.02 + rnorm(n, sd = 0.03)) + rnorm(n, sd = 0.5)
  df_ratio <- function(fit, k) {
    M <- sum(is.finite(as.numeric(fit$residuals)))
    M / (M - k)
  }
  cases <- list(
    list(fit = function(v) ets(y, model = "DN", boxcox = "none", method = "EML", h = 6, forecast_variance = v), k = 3),
    list(fit = function(v) ets(y, model = "AN", boxcox = "none", method = "EML", h = 6, forecast_variance = v), k = 2),
    list(fit = function(v) tf(y, model = list(c(0, 1, 1)), boxcox = "none", method = "EML", h = 6,
                              forecast_variance = v), k = 1),
    list(fit = function(v) tf(log(box_jenkins_airpas), model = "(1+a1*B)(1+a12*B12)/(1-B)(1-B12)",
                              boxcox = "none", method = "EML", h = 12, forecast_variance = v), k = 2))
  for (cs in cases) {
    fd <- cs$fit("df")
    fm <- cs$fit("ml")
    expect_equal(as.numeric(fd$py), as.numeric(fm$py))
    expect_equal(as.numeric(fd$stdpy^2 / fm$stdpy^2), rep(df_ratio(fd, cs$k), length(fd$py)), tolerance = 1e-10)
    expect_equal(fd$stdpy[1]^2, residual_variance(fd) * df_ratio(fd, cs$k), tolerance = 1e-5)
  }
  # the default is "df"
  expect_equal(ets(y, model = "AN", boxcox = "none", method = "EML", h = 6)$stdpy,
               ets(y, model = "AN", boxcox = "none", method = "EML", h = 6, forecast_variance = "df")$stdpy)
})

test_that("the degrees-of-freedom correction counts the initial states estimated by CML", {
  # CML with estimated initial conditions: the n residuals' centred variance
  # (n - 1) scaled by (n - 1) / (n - k), k = 2 smoothing parameters + 2
  # initial states for AN. Also through the automatic selection.
  set.seed(5)
  y <- ts(100 + cumsum(2 + rnorm(24, sd = 3)), start = 2000)
  fd <- ets(y, model = "AN", boxcox = "none", method = "CML", cml_initial = "estimate", h = 4)
  fm <- ets(y, model = "AN", boxcox = "none", method = "CML", cml_initial = "estimate", h = 4,
            forecast_variance = "ml")
  n <- length(y)
  expect_equal(as.numeric(fd$py), as.numeric(fm$py))
  expect_equal(as.numeric(fd$stdpy^2 / fm$stdpy^2), rep((n - 1) / (n - 4), 4), tolerance = 1e-10)
  ad <- ets(y, boxcox = "none", h = 4)
  am <- ets(y, boxcox = "none", h = 4, forecast_variance = "ml")
  expect_identical(ad$auto$best_code, am$auto$best_code)
  expect_equal(as.numeric(ad$py), as.numeric(am$py))
  expect_true(all(ad$stdpy > am$stdpy))
  # automatic ARIMA: the search's own final fit carries it too
  td <- tf(y, h = 4)
  tm <- tf(y, h = 4, forecast_variance = "ml")
  expect_equal(as.numeric(td$py), as.numeric(tm$py))
  expect_true(all(td$stdpy > tm$stdpy))
})

test_that("a damped trend near the unit-root boundary keeps narrow one-step intervals", {
  # Level and slope smoothing near 0 put the reduced form's MA roots close to
  # the unit circle; the forecast standard deviations used to be the
  # conditional residuals' (16 times too wide on a monthly series of 78
  # observations). The exact predictor's variance is the reported one.
  set.seed(3)
  n <- 78
  y <- 7 + 0.015 * seq_len(n) + rnorm(n, sd = 0.55)
  f <- ets(y, model = "DN", boxcox = "none", method = "EML", h = 18, forecast_variance = "ml")
  expect_lt(f$stdpy[1], 2 * sqrt(residual_variance(f)))
  expect_equal(f$stdpy[1]^2, residual_variance(f), tolerance = 1e-5)
})

test_that("the automatic selection rejects AA with its slope on the upper edge of the usual box", {
  # A smooth daily profile (hourly, m = 24): an undamped trend whose slope
  # smoothing equals the level's follows each within-day ramp. No accepted
  # AA candidate has slope/level on the upper edge (1 - 1e-4).
  set.seed(7)
  t <- seq_len(24 * 30)
  y <- 20 + 7 * sin(2 * pi * t / 24) + 2 * cos(2 * pi * t / 12) + as.numeric(arima.sim(list(ar = 0.95), length(t), sd = 0.1))
  y <- ts(y, frequency = 24)
  for (mi in c("CML", "EML")) {
    f <- ets(y, h = 48, boxcox = "none", method_ident = mi)
    for (cand in f$auto$tried) {
      if (identical(cand$code, "AA") && isTRUE(cand$ok))
        expect_lt(cand$par[2] / cand$par[1], 1 - 2e-4)
    }
    expect_true(all(is.finite(f$py)))
  }
})
