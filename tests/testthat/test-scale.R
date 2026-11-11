airline <- "(1+a1*B)(1+a12*B12)/(1-B)(1-B12)"
pax <- as.numeric(box_jenkins_airpas)

test_that("without Box-Cox the intervals are py -/+ z * stdpy", {
  f <- tf(log(pax), model = airline, h = 6, boxcox = "none")
  z <- qnorm(c(0.90, 0.975))
  expect_equal(f$level, c(80, 95))
  expect_equal(colnames(f$lower), c("80%", "95%"))
  expect_equal(unname(f$lower), cbind(f$py - z[1] * f$stdpy, f$py - z[2] * f$stdpy))
  expect_equal(unname(f$upper), cbind(f$py + z[1] * f$stdpy, f$py + z[2] * f$stdpy))
  expect_null(f$py_transformed)

  expect_equal(colnames(tf(log(pax), model = airline, h = 6, level = 0.9, boxcox = "none")$lower), "90%")
  expect_null(tf(log(pax), model = airline, h = 6, level = NULL, boxcox = "none")$lower)
  expect_null(tf(log(pax), model = airline, h = NULL, boxcox = "none")$lower)
  expect_error(tf(log(pax), model = airline, level = 120, boxcox = "none"), "between 0 and 100")
})

test_that("with the log, forecasts come back on the original scale", {
  ref <- tf(log(pax), model = airline, h = 6, boxcox = "none")
  f <- tf(pax, model = airline, boxcox = "fixed", boxcox_lambda = 0, h = 6)
  mu <- ref$py; s <- ref$stdpy
  expect_equal(f$par, ref$par)
  expect_equal(f$py_transformed, mu)
  expect_equal(f$stdpy_transformed, s)
  expect_equal(f$py, exp(mu))                                   # median
  expect_equal(f$stdpy, sqrt((exp(s^2) - 1) * exp(2 * mu + s^2)))  # lognormal
  expect_equal(unname(f$lower[, "95%"]), exp(mu - qnorm(0.975) * s))
  expect_equal(unname(f$upper[, "95%"]), exp(mu + qnorm(0.975) * s))
  expect_equal(f$y0, pax, tolerance = 1e-10)
  expect_equal(f$e, ref$e)                                      # the model stays transformed

  fb <- tf(pax, model = airline, boxcox = "fixed", boxcox_lambda = 0, h = 6, biasadj = TRUE)
  expect_equal(fb$py, exp(mu + s^2 / 2))
  expect_equal(fb$lower, f$lower)
})

test_that("a general lambda: median, bias-adjusted mean and asymmetric intervals", {
  lambda <- 0.5
  ref <- tf(boxcox(pax, lambda), model = airline, h = 6, boxcox = "none")
  mu <- ref$py; s <- ref$stdpy
  f <- tf(pax, model = airline, boxcox = "fixed", boxcox_lambda = lambda, h = 6)
  expect_equal(f$py, boxcox_inv(mu, lambda))
  expect_equal(f$stdpy, s * (lambda * mu + 1)^(1 / lambda - 1))
  fb <- tf(pax, model = airline, boxcox = "fixed", boxcox_lambda = lambda, h = 6, biasadj = TRUE)
  expect_equal(fb$py, f$py * (1 + s^2 * (1 - lambda) / (2 * (lambda * mu + 1)^2)))
  expect_true(all(f$lower[, 2] < f$lower[, 1] & f$lower[, 1] < f$py &
                  f$py < f$upper[, 1] & f$upper[, 1] < f$upper[, 2]))
  # asymmetric around the median on the original scale
  expect_true(all(f$upper[, 2] - f$py > f$py - f$lower[, 2]))
})

test_that("the inverse transform saturates outside its domain", {
  expect_equal(boxcox_inv_limit(c(1, 10), -0.5), c(boxcox_inv(1, -0.5), Inf))
  expect_equal(boxcox_inv_limit(c(-10, 2), 0.5), c(0, boxcox_inv(2, 0.5)))
  expect_equal(boxcox_inv_limit(c(NA, 0), 0), c(NA, 1))
})

test_that("ets and the automatic modes give original-scale forecasts too", {
  ref <- ets(log(pax), model = "AA", h = 6, boxcox = "none")
  f <- ets(pax, model = "AA", boxcox = "fixed", boxcox_lambda = 0, h = 6)
  expect_equal(f$py, exp(ref$py))
  expect_equal(f$py_transformed, ref$py)
  expect_equal(f$y0, pax, tolerance = 1e-10)

  fa <- tf(pax, seasonal_periods = 12, boxcox = "fixed", boxcox_lambda = 0, h = 6)
  expect_equal(fa$py, exp(fa$py_transformed))
  expect_true(all(fa$lower[, "95%"] < fa$py & fa$py < fa$upper[, "95%"]))
})

test_that("intervals are dated like y", {
  f <- tf(ts(pax, start = c(1949, 1), frequency = 12), model = airline,
          boxcox = "fixed", boxcox_lambda = 0, h = 3)
  expect_true(stats::is.ts(f$lower) && stats::is.ts(f$py_transformed))
  expect_equal(stats::tsp(f$lower), c(1961, 1961 + 2 / 12, 12))
  expect_equal(colnames(f$lower), c("80%", "95%"))

  months <- seq(as.Date("1949-01-01"), by = "month", length.out = length(pax))
  f <- ets(data.frame(month = months, pax = pax), model = "AA", boxcox = "fixed",
           boxcox_lambda = 0, h = 3)
  expect_named(f$lower, c("month", "80%", "95%"))
  expect_equal(f$lower$month, as.Date(c("1961-01-01", "1961-02-01", "1961-03-01")))
  expect_equal(forecast_values(f$upper)[, 2], forecast_values(f$py) *
                 exp(qnorm(0.975) * forecast_values(f$stdpy_transformed)))
})

test_that("the decomposition is on the original scale, adds up to y and is dated like y", {
  # log: taken back one column after the other (level, inputs, seasonal, irregular)
  x <- sin(seq_along(pax) / 7)
  ly <- log(pax) + 0.05 * x
  yy <- exp(ly)
  yy[c(30, 31)] <- NA
  ux <- c(x, rep(0, 6))
  ref <- ets(log(yy), u = ux, model = c("AA", "(w0)"), boxcox = "none", fast = FALSE)
  f <- ets(yy, u = ux, model = c("AA", "(w0)"), boxcox = "fixed", boxcox_lambda = 0, fast = FALSE)
  w <- ref$comp
  expect_identical(colnames(f$comp), colnames(w))
  li <- w[, "level"] + w[, "input1"]
  expect_equal(f$comp[, "level"], exp(w[, "level"]), tolerance = 1e-8)
  expect_equal(f$comp[, "slope"], exp(w[, "level"] + w[, "slope"]) - exp(w[, "level"]), tolerance = 1e-8)
  expect_equal(f$comp[, "input1"], exp(li) - exp(w[, "level"]), tolerance = 1e-8)
  expect_equal(f$comp[, "season1"], exp(li) * (exp(w[, "season1"]) - 1), tolerance = 1e-8)
  obs <- !is.na(yy)
  expect_equal(which(is.na(f$comp[, "irregular"])), which(!obs))
  expect_equal(unname(rowSums(f$comp[obs, colnames(f$comp) != "slope"])), yy[obs], tolerance = 1e-10)
  # components() of the fast fit is the same
  expect_identical(components(ets(yy, u = ux, model = c("AA", "(w0)"), boxcox = "fixed",
                                  boxcox_lambda = 0)), f$comp)
  # another lambda: still adds up to y
  g <- ets(pax, model = "AA", boxcox = "fixed", boxcox_lambda = 0.3, h = 6, fast = FALSE)
  expect_equal(unname(rowSums(g$comp[, colnames(g$comp) != "slope"])), pax, tolerance = 1e-8)
  gw <- ets(boxcox(pax, 0.3), model = "AA", h = 6, boxcox = "none", fast = FALSE)$comp
  expect_equal(g$comp[, "level"], boxcox_inv(gw[, "level"], 0.3), tolerance = 1e-8)

  # dated like y, in y's own type
  yts <- ts(pax, start = c(1949, 1), frequency = 12)
  ft <- ets(yts, model = "AA", boxcox = "fixed", boxcox_lambda = 0, h = 3)
  ct <- components(ft)
  expect_true(stats::is.ts(ct))
  expect_equal(stats::tsp(ct), stats::tsp(yts))
  expect_identical(colnames(ct), c("level", "slope", "season1", "irregular"))
  expect_equal(unname(rowSums(ct[, -2])), pax, tolerance = 1e-10)
  expect_identical(ets(yts, model = "AA", boxcox = "fixed", boxcox_lambda = 0, h = 3, fast = FALSE)$comp, ct)

  months <- seq(as.Date("1949-01-01"), by = "month", length.out = length(pax))
  fd <- ets(data.frame(month = months, pax = pax), model = "AA", boxcox = "none", h = 3)
  cd <- components(fd)
  expect_true(is.data.frame(cd))
  expect_named(cd, c("month", "level", "slope", "season1", "irregular"))
  expect_equal(cd$month, months)
  expect_equal(unname(as.matrix(cd[-1])), unname(components(ets(pax, model = "AA", boxcox = "none", h = 3))))
  if (requireNamespace("zoo", quietly = TRUE)) {
    cz <- components(ets(zoo::zoo(pax, months), model = "AA", boxcox = "none", h = 3))
    expect_true(inherits(cz, "zoo"))
    expect_equal(zoo::index(cz), months)
  }
  # without dates, a plain matrix
  expect_true(is.matrix(components(ets(pax, model = "AA", boxcox = "none", h = 3))) &&
              !stats::is.ts(components(ets(pax, model = "AA", boxcox = "none", h = 3))))
})
