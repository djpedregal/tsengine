test_that("model_tf_auto_gm identifies a seasonal model and returns a usable fit", {
  y <- log(as.numeric(box_jenkins_airpas))
  auto_fit <- model_tf_auto_gm(y, seasonal_periods = 12, boxcox = "none")

  expect_s3_class(auto_fit, "tsengine_auto")
  expect_s3_class(auto_fit$fit, "tsengine_fit")

  # noise_orders is [p d q P1 D1 Q1 s1]: length 7 for one seasonal factor.
  expect_length(auto_fit$noise_orders, 7)
  expect_equal(auto_fit$noise_orders[2], 1) # d == 1, non-seasonal differencing found
  expect_equal(auto_fit$noise_orders[5], 1) # D1 == 1, seasonal differencing found
  expect_equal(auto_fit$noise_orders[7], 12) # the fixed seasonal period is preserved

  expect_true(length(auto_fit$tried) > 0)
  expect_true(any(vapply(auto_fit$tried, `[[`, logical(1), "ok")))
  expect_true(all(is.finite(auto_fit$fit$par)))
  # score/aicc both hold the candidate's own BIC_{p,q} here (see ?tf)
  ok <- Filter(function(c) c$ok, auto_fit$tried)
  expect_equal(vapply(ok, `[[`, numeric(1), "score"), vapply(ok, `[[`, numeric(1), "aicc"))
})

test_that("model_tf_auto_gm picks up non-seasonal differencing on a random walk", {
  set.seed(1)
  y <- cumsum(rnorm(150))
  auto_fit <- model_tf_auto_gm(y, boxcox = "none")

  expect_length(auto_fit$noise_orders, 3) # no seasonal factors requested
  expect_equal(auto_fit$noise_orders[2], 1) # d == 1, as expected for a random walk
})

test_that("model_tf_auto_gm's default boxcox is loglevel, matching the documented reference lambda", {
  auto_fit <- model_tf_auto_gm(as.numeric(box_jenkins_airpas), seasonal_periods = 12)
  expect_true(auto_fit$boxcox_applied)
  expect_equal(auto_fit$boxcox_lambda, 0) # Gomez-Maravall's log-level test picks logs for this series
})

test_that("model_tf_auto_gm includes a caller-fixed transfer-function input unchanged", {
  set.seed(2)
  y <- cumsum(rnorm(150))
  u <- matrix(rnorm(150), ncol = 1)
  auto_fit <- model_tf_auto_gm(y, u = u, num_orders = 1L, den_orders = 0L, boxcox = "none")

  expect_true(any(grepl("u1_b0", auto_fit$fit$model)))
})

test_that("model_tf_auto_gm rejects what Hannan-Rissanen can't handle", {
  y <- log(as.numeric(box_jenkins_airpas))
  u <- matrix(rnorm(length(y)), ncol = 1)
  expect_error(
    model_tf_auto_gm(y, u = u, num_orders = 0L, den_orders = 1L, boxcox = "none"),
    "den_orders > 0"
  )
  expect_error(
    model_tf_auto_gm(y, u = u, num_orders = 0L, den_orders = 0L, input_models = "(w0)", boxcox = "none"),
    "input_models"
  )
})

test_that("model_tf_auto_gm rejects mismatched u/num_orders/den_orders lengths", {
  y <- log(as.numeric(box_jenkins_airpas))
  u <- matrix(stats::rnorm(2 * length(y)), ncol = 2)
  expect_error(model_tf_auto_gm(y, u = u, num_orders = 1L, den_orders = 0L))
})

test_that("mr/ms bound which orders the search explores", {
  # mr/ms bound steps 2/3's own regular/seasonal search ranges; step 1 always
  # evaluates its one fixed ARMA(3,0) candidate regardless of mr (see mr's own
  # doc comment in autoarima.h) -- so with mr = ms = 0, exactly two candidates
  # are ever tried: (3,0) from step 1 and (0,0) from steps 2/3, both with no
  # seasonal part. (The final *noise_orders* can still come out p = 3: the
  # parsimony postprocessing picks the smallest BIC among every candidate ever
  # tried, seasonal part permitting, and step 1's richer AR(3) candidate can
  # legitimately win that comparison -- not a bug, see mr's doc comment.)
  y <- log(as.numeric(box_jenkins_airpas))
  auto_fit <- model_tf_auto_gm(y, seasonal_periods = 12, boxcox = "none", mr = 0, ms = 0)
  ok <- Filter(function(c) c$ok, auto_fit$tried)
  expect_true(all(vapply(ok, function(c) c$noise_orders[1] <= 3, logical(1))))
  expect_true(all(vapply(ok, function(c) c$noise_orders[1] == 0 || c$noise_orders[1] == 3, logical(1))))
  expect_true(all(vapply(ok, function(c) c$noise_orders[3] == 0, logical(1)))) # q always 0 here
  expect_true(all(vapply(ok, function(c) c$noise_orders[4] == 0 && c$noise_orders[6] == 0, logical(1)))) # P1/Q1 always 0
})

test_that("a near-cancelling AR/MA pair is rejected, not just a near-unit-root one", {
  # (1-ar1*B)y = (1+ma1*B)e with ma1 = -ar1 is an exact common-root
  # cancellation in this codebase's own sign convention (see autoarima.cpp's
  # hrCancellationReject()): the series below is genuinely close to that,
  # so ARMA(1,1) should be excluded from the search even though neither
  # coefficient is anywhere near a unit root on its own.
  set.seed(1)
  n <- 400
  e <- rnorm(n)
  y <- numeric(n)
  ar1 <- 0.6
  ma1 <- -0.55
  for (t in 2:n) y[t] <- ar1 * y[t - 1] + e[t] + ma1 * e[t - 1]

  a <- model_tf_auto_gm(y, boxcox = "none", mr = 1, ms = 0)
  cand11 <- Filter(function(c) c$noise_orders[1] == 1 && c$noise_orders[3] == 1, a$tried)
  expect_length(cand11, 1)
  expect_false(cand11[[1]]$ok)
  # the simpler orders the search also tried are unaffected
  cand00 <- Filter(function(c) c$noise_orders[1] == 0 && c$noise_orders[3] == 0, a$tried)
  expect_true(cand00[[1]]$ok)
})

test_that("print.tsengine_auto runs without error on a GM result", {
  y <- log(as.numeric(box_jenkins_airpas))
  auto_fit <- model_tf_auto_gm(y, seasonal_periods = 12, boxcox = "none")
  expect_output(print(auto_fit), "Automatic ARIMA identification")
})
