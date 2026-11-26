# The sum of squares of the innovations form with its initial state chosen by
# least squares: y_t = w'x_{t-1} + e_t, x_t = F x_{t-1} + g e_t, e affine in
# x_0 (a rank-deficient x_0, e.g. the level and a seasonal pattern that does
# not sum to zero, is handled by lm.fit's pivoting).
sse_initial_state <- function(y, Fm, g, w) {
  n <- length(y)
  k <- length(g)
  run <- function(x0, yy) {
    x <- x0
    e <- numeric(n)
    for (t in seq_len(n)) {
      e[t] <- yy[t] - sum(w * x)
      x <- Fm %*% x + g * e[t]
    }
    e
  }
  e0 <- run(rep(0, k), y)
  X <- sapply(seq_len(k), function(j) {
    x0 <- rep(0, k)
    x0[j] <- 1
    run(x0, rep(0, n))
  })
  sum(stats::lm.fit(X, -e0)$residuals^2)
}

# The conditional fit's sum of squares at given parameters: method "NONE"
# counts no parameter, so its AIC is log(SSE / N).
sse_none <- function(fit) exp(fit$AIC) * fit$info_n

seasonal_matrices <- function(m, a, b = NULL, g) {
  # states: level, [slope], s_t, s_{t-1}, ..., s_{t-m+1}
  trend <- !is.null(b)
  k <- 1 + trend + m
  Fm <- matrix(0, k, k)
  Fm[1, 1] <- 1
  if (trend) { Fm[1, 2] <- 1; Fm[2, 2] <- 1 }
  s0 <- 1 + trend
  Fm[s0 + 1, s0 + m] <- 1
  if (m > 1) for (j in 2:m) Fm[s0 + j, s0 + j - 1] <- 1
  w <- c(1, if (trend) 1, rep(0, m - 1), 1)
  gv <- c(a, if (trend) b, g, rep(0, m - 1))
  list(Fm = Fm, g = gv, w = w)
}

test_that("cml_initial = \"zero\" is the default and changes nothing", {
  y <- as.numeric(log(box_jenkins_airpas))
  f0 <- ets(y, model = "AN", method = "CML", boxcox = "none", h = 6)
  f1 <- ets(y, model = "AN", method = "CML", boxcox = "none", h = 6, cml_initial = "zero")
  expect_identical(f0$par, f1$par)
  expect_identical(as.numeric(f0$py), as.numeric(f1$py))
  t0 <- tf(y, model = "(1+a1*B)(1+a12*B12)/(1-B)(1-B12)", method = "CML", boxcox = "none", h = 6)
  t1 <- tf(y, model = "(1+a1*B)(1+a12*B12)/(1-B)(1-B12)", method = "CML", boxcox = "none", h = 6, cml_initial = "zero")
  expect_identical(t0$par, t1$par)
})

test_that("estimated initial conditions: the innovations form with its initial state by least squares", {
  set.seed(5)
  y <- 50 + cumsum(0.8 + rnorm(24))
  a <- 0.6; b <- 0.1; phi <- 0.9
  nn <- ets(y, model = "NN", method = "NONE", par0 = a, boxcox = "none", cml_initial = "estimate", h = 4)
  expect_equal(sse_none(nn), sse_initial_state(y, matrix(1), a, 1), tolerance = 1e-8)
  an <- ets(y, model = "AN", method = "NONE", par0 = c(a, b), boxcox = "none", cml_initial = "estimate", h = 4)
  expect_equal(sse_none(an), sse_initial_state(y, matrix(c(1, 0, 1, 1), 2), c(a, b), c(1, 1)), tolerance = 1e-8)
  dn <- ets(y, model = "DN", method = "NONE", par0 = c(a, b, phi), boxcox = "none", cml_initial = "estimate", h = 4)
  expect_equal(sse_none(dn), sse_initial_state(y, matrix(c(1, 0, phi, phi), 2), c(a, b), c(1, phi)), tolerance = 1e-8)
  # every observation is used (the zero start loses the differences' ones)
  expect_equal(an$info_n, length(y))
  an0 <- ets(y, model = "AN", method = "NONE", par0 = c(a, b), boxcox = "none", h = 4)
  expect_lt(an0$info_n, length(y))
  # seasonal types (m = 4)
  ys <- ts(y + rep(c(3, -1, -4, 2), 6), frequency = 4)
  gm <- 0.2
  na <- ets(ys, model = "NA", method = "NONE", par0 = c(a, gm), boxcox = "none", cml_initial = "estimate", h = 4)
  s <- seasonal_matrices(4, a, NULL, gm)
  expect_equal(sse_none(na), sse_initial_state(as.numeric(ys), s$Fm, s$g, s$w), tolerance = 1e-8)
  aa <- ets(ys, model = "AA", method = "NONE", par0 = c(a, b, gm), boxcox = "none", cml_initial = "estimate", h = 4)
  s <- seasonal_matrices(4, a, b, gm)
  expect_equal(sse_none(aa), sse_initial_state(as.numeric(ys), s$Fm, s$g, s$w), tolerance = 1e-8)
})

test_that("estimated initial conditions in tf(): an ARIMA(0,1,1) is simple exponential smoothing with its level estimated", {
  set.seed(9)
  y <- 20 + cumsum(rnorm(30))
  theta <- -0.4
  ft <- tf(y, model = "(1+a1*B)/(1-B)", method = "NONE", par0 = theta, boxcox = "none", cml_initial = "estimate", h = 3)
  expect_equal(sse_none(ft), sse_initial_state(y, matrix(1), 1 + theta, 1), tolerance = 1e-8)
  expect_equal(ft$info_n, length(y))
  # estimated, its forecasts are finite and the estimate is in the invertible region here
  fe <- tf(y, model = "(1+a1*B)/(1-B)", method = "CML", boxcox = "none", cml_initial = "estimate", h = 3)
  expect_true(all(is.finite(fe$py)) && all(is.finite(fe$stdpy)))
})

test_that("automatic ES selection with estimated initial conditions", {
  y <- ts(as.numeric(log(box_jenkins_airpas))[1:60], frequency = 12)
  f <- ets(y, method_ident = "CML", method = "CML", boxcox = "none", cml_initial = "estimate", h = 12)
  expect_true(all(is.finite(f$py)))
  # the candidates are compared over the whole sample (no observations lost)
  ok <- Filter(function(z) isTRUE(z$ok), f$auto$tried)
  expect_true(length(ok) > 0)
  expect_true(all(vapply(ok, function(z) z$info_n, 0) == length(y)))
})

test_that("estimated initial conditions are not available with outlier detection", {
  y <- as.numeric(log(box_jenkins_airpas))
  expect_error(ets(y, model = "AN", boxcox = "none", outlier = 3.5, cml_initial = "estimate"), "outlier")
  expect_error(tf(y, model = "(1+a1*B)/(1-B)", boxcox = "none", outlier = 3.5, cml_initial = "estimate"), "outlier")
})

test_that("ets(): by default, estimated initial conditions for the CML selection of a yearly series only", {
  same <- function(a, b) identical(a$par, b$par) && identical(as.numeric(a$py), as.numeric(b$py))
  yy <- Nile                                              # yearly ts
  f <- ets(yy, boxcox = "none", h = 4)
  expect_true(same(f, ets(yy, boxcox = "none", h = 4, cml_initial = "estimate")))
  expect_false(same(f, ets(yy, boxcox = "none", h = 4, cml_initial = "zero")))
  # not with EML identification, a given model, outlier detection or no frequency
  expect_true(same(ets(yy, boxcox = "none", h = 4, method_ident = "EML"),
                   ets(yy, boxcox = "none", h = 4, method_ident = "EML", cml_initial = "zero")))
  expect_true(same(ets(yy, model = "AN", boxcox = "none", h = 4),
                   ets(yy, model = "AN", boxcox = "none", h = 4, cml_initial = "zero")))
  expect_true(same(ets(yy, boxcox = "none", h = 4, outlier = 3.5),
                   ets(yy, boxcox = "none", h = 4, outlier = 3.5, cml_initial = "zero")))
  yv <- as.numeric(Nile)
  expect_true(same(ets(yv, boxcox = "none", h = 4), ets(yv, boxcox = "none", h = 4, cml_initial = "zero")))
  # nor for a seasonal series
  ym <- log(box_jenkins_airpas)
  expect_true(same(ets(ym, boxcox = "none", h = 12), ets(ym, boxcox = "none", h = 12, cml_initial = "zero")))
})
