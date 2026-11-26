test_that("model_tf_auto identifies a seasonal model and returns a usable fit", {
  y <- log(as.numeric(box_jenkins_airpas))
  auto_fit <- model_tf_auto(y, seasonal_periods = 12,
                            max_p = 2, max_q = 2, max_seasonal_p = 1, max_seasonal_q = 1)

  expect_s3_class(auto_fit, "tsengine_auto")
  expect_s3_class(auto_fit$fit, "tsengine_fit")

  # noise_orders is [p d q P1 D1 Q1 s1]: length 7 for one seasonal factor.
  expect_length(auto_fit$noise_orders, 7)
  expect_equal(auto_fit$noise_orders[7], 12) # the fixed seasonal period is preserved

  expect_true(length(auto_fit$tried) > 0)
  expect_true(any(vapply(auto_fit$tried, `[[`, logical(1), "ok")))
  expect_true(all(is.finite(auto_fit$fit$par)))

  # Every successful candidate was rescored on the same common sample size.
  ok_n <- vapply(Filter(function(c) c$ok, auto_fit$tried), `[[`, numeric(1), "info_n")
  expect_true(length(unique(ok_n)) == 1)
})

test_that("model_tf_auto picks up non-seasonal differencing on a random walk", {
  set.seed(1)
  y <- cumsum(rnorm(150))
  auto_fit <- model_tf_auto(y, max_p = 2, max_q = 2)

  expect_length(auto_fit$noise_orders, 3) # no seasonal factors requested
  expect_equal(auto_fit$noise_orders[2], 1) # d == 1, as expected for a random walk
})

test_that("model_tf_auto includes a caller-fixed transfer-function input unchanged", {
  set.seed(2)
  y <- cumsum(rnorm(150))
  u <- matrix(rnorm(150), ncol = 1)
  auto_fit <- model_tf_auto(y, u = u, num_orders = 1L, den_orders = 0L, max_p = 1, max_q = 1)

  expect_true(any(grepl("u1_b0", auto_fit$fit$model)))
})

test_that("model_tf_auto's boxcox='auto' matches the documented reference lambda", {
  # Guerrero's method on the raw airline passengers series gives lambda ~ -0.29.
  auto_fit <- model_tf_auto(as.numeric(box_jenkins_airpas), seasonal_periods = 12, boxcox = "auto",
                            max_p = 1, max_q = 1, max_seasonal_p = 1, max_seasonal_q = 1)

  expect_true(auto_fit$boxcox_applied)
  expect_equal(auto_fit$boxcox_lambda, -0.29, tolerance = 0.05)
})

test_that("model_tf_auto rejects mismatched u/num_orders/den_orders lengths", {
  y <- log(as.numeric(box_jenkins_airpas))
  u <- matrix(stats::rnorm(2 * length(y)), ncol = 2)
  expect_error(model_tf_auto(y, u = u, num_orders = 1L, den_orders = 0L))
})

test_that("print.tsengine_auto runs without error", {
  y <- log(as.numeric(box_jenkins_airpas))
  auto_fit <- model_tf_auto(y, seasonal_periods = 12, max_p = 1, max_q = 1,
                            max_seasonal_p = 1, max_seasonal_q = 1)
  expect_output(print(auto_fit), "Automatic ARIMA identification")
})

test_that("seasonal min*/max* bounds default to NULL and behave like the old single-scalar API", {
  y <- log(as.numeric(box_jenkins_airpas))
  auto_fit <- model_tf_auto(y, seasonal_periods = 12, max_p = 2, max_q = 2)

  expect_length(auto_fit$noise_orders, 7)
  # default max_seasonal_p/max_seasonal_q is 2 per factor -- nothing in `tried`
  # should ever exceed that.
  p1 <- vapply(auto_fit$tried, function(c) c$noise_orders[4], numeric(1))
  q1 <- vapply(auto_fit$tried, function(c) c$noise_orders[6], numeric(1))
  expect_true(all(p1 <= 2))
  expect_true(all(q1 <= 2))
})

test_that("a scalar seasonal bound is recycled across every seasonal factor", {
  set.seed(2)
  y <- as.numeric(arima.sim(list(order = c(1, 0, 0), ar = 0.5), n = 400)) + 20
  auto_fit <- model_tf_auto(y, seasonal_periods = c(4, 8), max_p = 1, max_q = 1,
                            max_seasonal_p = 1, max_seasonal_q = 1)

  expect_length(auto_fit$noise_orders, 3 + 4 * 2)
  # layout: p d q P1 D1 Q1 P2 D2 Q2 s1 s2 -- P1/Q1 at 4/6, P2/Q2 at 7/9.
  p_all <- vapply(auto_fit$tried, function(c) c(c$noise_orders[4], c$noise_orders[7]), numeric(2))
  q_all <- vapply(auto_fit$tried, function(c) c(c$noise_orders[6], c$noise_orders[9]), numeric(2))
  expect_true(all(p_all <= 1))
  expect_true(all(q_all <= 1))
})

test_that("per-seasonal-factor vector bounds are enforced independently, not just on the winner", {
  set.seed(2)
  y <- as.numeric(arima.sim(list(order = c(1, 0, 0), ar = 0.5), n = 400)) + 20
  # factor 1 (period 4) gets a generous bound, factor 2 (period 8) gets none
  # at all (forced to P2 = Q2 = 0) -- this is exactly the "large number of
  # seasonalities with different appropriate bounds" case these per-factor
  # vectors exist for.
  auto_fit <- model_tf_auto(y, seasonal_periods = c(4, 8), max_p = 1, max_q = 1,
                            max_seasonal_p = c(2, 0), max_seasonal_q = c(2, 0))

  p2_all <- vapply(auto_fit$tried, function(c) c$noise_orders[7], numeric(1))
  q2_all <- vapply(auto_fit$tried, function(c) c$noise_orders[9], numeric(1))
  p1_all <- vapply(auto_fit$tried, function(c) c$noise_orders[4], numeric(1))

  expect_true(all(p2_all <= 0))
  expect_true(all(q2_all <= 0))
  expect_true(max(p1_all) > 0) # factor 1's own bound wasn't clamped to 0 too
})

test_that("seasonal bound vectors of the wrong length are rejected", {
  y <- log(as.numeric(box_jenkins_airpas))
  expect_error(
    model_tf_auto(y, seasonal_periods = c(4, 8), max_seasonal_p = c(1, 1, 1)),
    "length"
  )
  expect_error(
    model_tf_auto(y, seasonal_periods = c(4, 8), min_seasonal_d = c(0, 0, 0)),
    "length"
  )
})

test_that("standalone arima-helpers (boxcox/ndiffs/nsdiffs/kpss_statistic/guerrero_lambda) work", {
  y <- log(as.numeric(box_jenkins_airpas))

  expect_equal(boxcox(c(4, 9, 16), 0.5), c(2, 4, 6))
  expect_equal(boxcox_inv(boxcox(c(4, 9, 16), 0.5), 0.5), c(4, 9, 16), tolerance = 1e-8)
  expect_equal(boxcox(exp(1), 0), 1) # lambda == 0 is the log transform

  expect_true(is.finite(kpss_statistic(y)))
  expect_true(ndiffs(y) >= 1) # box_jenkins_airpas needs at least one difference
  expect_true(nsdiffs(y, 12) >= 1) # and seasonal differencing too

  # reference lambda for raw box_jenkins_airpas.
  expect_equal(guerrero_lambda(as.numeric(box_jenkins_airpas), 12), -0.29, tolerance = 0.05)
})

test_that("guerrero_lambda uses blocks of length period", {
  # Reference: blocks of length period over the last floor(n/period)*period
  # values, NAs skipped within a block.
  reference <- function(x, period) {
    nb <- floor(length(x) / period)
    m <- matrix(x[(length(x) - nb * period + 1):length(x)], period, nb)
    cv <- function(lam) {
      r <- apply(m, 2, sd, na.rm = TRUE) / colMeans(m, na.rm = TRUE)^(1 - lam)
      sd(r, na.rm = TRUE) / mean(r, na.rm = TRUE)
    }
    optimize(cv, c(-1, 2), tol = 1e-8)$minimum
  }
  ap <- as.numeric(box_jenkins_airpas)
  ap[20:22] <- NA
  cases <- list(list(as.numeric(Nile), 2), list(as.numeric(Nile)[-1], 2), list(ap, 12),
                list(as.numeric(box_jenkins_airpas)[-(1:5)], 12), list(as.numeric(UKgas), 4))
  for (k in cases)
    expect_equal(guerrero_lambda(k[[1]], k[[2]]), reference(k[[1]], k[[2]]), tolerance = 1e-4)
  # Nile: 50 blocks of 2 (it used to be 2 blocks of 50)
  expect_equal(guerrero_lambda(as.numeric(Nile), 2), 0.9989, tolerance = 1e-3)
  expect_equal(guerrero_lambda(as.numeric(box_jenkins_airpas)[1:24], 12), 1)   # n <= 2 * period
  expect_equal(guerrero_lambda(c(5, 7, 6), 2), 1)                    # fewer than two blocks
})

test_that("model_tf_auto finds the airline model on log(box_jenkins_airpas)", {
  # The classic airline model, with or without the significance pruning. (Before the common-sample-size
  # re-scoring counted each candidate's parameters, the search alone landed
  # on ARIMA(0,1,1)(0,1,2)_12 and only the pruning brought it back.)
  y <- log(as.numeric(box_jenkins_airpas))
  auto_fit <- model_tf_auto(y, seasonal_periods = 12)
  expect_equal(auto_fit$noise_orders, c(0, 1, 1, 0, 1, 1, 12))

  no_prune <- model_tf_auto(y, seasonal_periods = 12, min_abs_tstat = 0)
  expect_equal(no_prune$noise_orders, c(0, 1, 1, 0, 1, 1, 12))

  # the common-sample-size scores carry each candidate's parameter penalty:
  # the winner's equals the AICc of its own CML fit over that sample size
  ok <- Filter(function(c) c$ok, no_prune$tried)
  win <- ok[[which.min(vapply(ok, `[[`, 0, "score"))]]
  ref <- model_tf(y, model = list(win$noise_orders), method = "CML", h = NULL,
                  info_criterion_ref_n = win$info_n)
  expect_equal(win$aicc, ref$AICc, tolerance = 1e-4)

  # Hannan-Rissanen scoring (tf()'s fast-mode default) finds it too
  hr <- model_tf_auto(y, seasonal_periods = 12, identification_method = "HR")
  expect_equal(hr$noise_orders, c(0, 1, 1, 0, 1, 1, 12))
})

test_that("model_tf_auto info_criterion is validated and candidates report score", {
  y <- log(as.numeric(box_jenkins_airpas))
  auto_fit <- model_tf_auto(y, seasonal_periods = 12, max_p = 1, max_q = 1,
                            info_criterion = "SBC", min_abs_tstat = 0)
  expect_true(all(vapply(auto_fit$tried, function(c) is.numeric(c$score), logical(1))))
  expect_error(model_tf_auto(y, info_criterion = "bogus"))
})

test_that("model_tf_auto accepts hand-written model strings for fixed inputs", {
  set.seed(3)
  y <- cumsum(rnorm(150))
  u <- matrix(rnorm(150), ncol = 1)
  auto_fit <- model_tf_auto(y, u = u, num_orders = 0L, den_orders = 0L,
                            input_models = "(gain)/(1-decay*B)", max_p = 1, max_q = 1)
  expect_true(any(grepl("gain", auto_fit$fit$model)))
  expect_error(model_tf_auto(y, u = u, num_orders = 0L, den_orders = 0L,
                             input_models = c("a", "b")))
})

test_that("model_tf_auto's significance pruning can reduce a model to zero free parameters", {
  # Regression test for the zero-parameter fix in ../modeltf.cpp: pruning the
  # lone (insignificant) AR coefficient of a random-walk winner refits
  # ARIMA(0,1,0), which used to throw.
  set.seed(1)
  y <- cumsum(rnorm(150))
  auto_fit <- model_tf_auto(y, max_p = 2, max_q = 2) # default min_abs_tstat = 1.5
  expect_equal(auto_fit$noise_orders, c(0, 1, 0))
})

test_that("model_tf_auto's h sets the forecast horizon of the final fit", {
  y <- log(as.numeric(box_jenkins_airpas))
  a12 <- model_tf_auto(y, seasonal_periods = 12, max_p = 1, max_q = 1)
  expect_length(a12$fit$py, 12)
  a24 <- model_tf_auto(y, seasonal_periods = 12, max_p = 1, max_q = 1, h = 24)
  expect_length(a24$fit$py, 24)
  expect_equal(a24$fit$py[1:12], a12$fit$py, tolerance = 1e-8)
  a0 <- model_tf_auto(y, seasonal_periods = 12, max_p = 1, max_q = 1, h = NULL)
  expect_length(a0$fit$py, 0)
})

test_that("near-unit AR roots of the searched model become differences", {
  # log airpas 1949-1959 with a gap: the search ends in ARIMA(1,0,1)(0,1,1)
  # with AR 0.9975, converted to the airline model (no mean)
  y <- log(as.numeric(box_jenkins_airpas))[1:132]
  y[100:104] <- NA
  fit <- model_tf_auto(y, 12, h = 0, identification_method = "HR")
  expect_true(fit$unit_roots_differenced)
  expect_equal(fit$noise_orders, c(0, 1, 1, 0, 1, 1, 12))
  expect_false(fit$include_mean)
  # seasonal factor: (1,0,0)(2,0,0) with a near-unit seasonal AR root, when
  # the AR(s) heuristic leaves D = 0 (the seasonal-strength test, the
  # default, already takes D = 1 here: nothing to convert). Without a mean:
  # with one the search ends in (1,0,0)(1,0,0) + mean, no near-unit root, as
  # the ML search does (until HR's mean was fixed, every HR candidate with a
  # mean lost here, so the mean didn't matter)
  r <- model_tf_auto(as.numeric(USAccDeaths), 12, h = 0, identification_method = "HR", seasonal_test = "ar",
                     allow_mean = FALSE)
  expect_true(r$unit_roots_differenced)
  expect_equal(r$noise_orders, c(1, 0, 0, 1, 1, 0, 12))
  # nothing to convert
  expect_false(model_tf_auto(log(as.numeric(box_jenkins_airpas)), 12, h = 0)$unit_roots_differenced)
})
