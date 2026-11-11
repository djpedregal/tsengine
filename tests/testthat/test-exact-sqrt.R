# The square-root factorization of the exact ARMA likelihood (armaExactSqrt,
# the fallback of ModelTFOptions::squareRootExact) against Durbin-Levinson
# and stats::arima, and where Durbin-Levinson fails.

arma_exact <- function(w, num, ar, nfor = 0L) {
  r <- tsengine_armaExact_cpp(w, num, ar, as.integer(nfor))
  r$forecast_sqrt <- as.numeric(r$forecast_sqrt)
  r$forecast_levinson <- as.numeric(r$forecast_levinson)
  r
}

test_that("square-root exact likelihood = Durbin-Levinson = stats::arima (well conditioned)", {
  set.seed(5)
  cases <- list(list(ar = numeric(0), ma = c(0.4, -0.3, 0.2)),
                list(ar = 0.7, ma = numeric(0)),
                list(ar = c(0.5, -0.3), ma = c(0.4, 0.2)),
                list(ar = 0.9, ma = c(-0.5, 0.3, 0.1)),
                list(ar = c(0.3, 0.2, -0.1), ma = 0.6))
  for (cs in cases) {
    w <- as.numeric(stats::arima.sim(list(ar = cs$ar, ma = cs$ma), n = 300))
    num <- c(1, cs$ma)
    ar <- c(1, -cs$ar)
    r <- arma_exact(w, num, ar, 6)
    expect_equal(r$obj_sqrt, r$obj_levinson, tolerance = 1e-9)
    expect_equal(r$forecast_sqrt, r$forecast_levinson, tolerance = 1e-8)
    a <- stats::arima(w, order = c(length(cs$ar), 0, length(cs$ma)), include.mean = FALSE, method = "ML",
                      fixed = c(cs$ar, cs$ma), transform.pars = FALSE)
    M <- length(w)
    expect_equal(r$obj_sqrt, -2 * a$loglik - M * log(2 * pi), tolerance = 1e-7)
    expect_equal(r$S / M, a$sigma2, tolerance = 1e-7)
    expect_equal(r$forecast_sqrt, as.numeric(predict(a, n.ahead = 6)$pred), tolerance = 1e-6)
  }
})

# The reduced form of NT with cycles `cyc`: Theta = N prod D_j + sum_j
# Cnum_j T prod_{k != j} D_k, over T prod D_j (see modelets.cpp).
pmul <- function(a, b) {
  r <- numeric(length(a) + length(b) - 1)
  for (i in seq_along(a)) r[i:(i + length(b) - 1)] <- r[i:(i + length(b) - 1)] + a[i] * b
  r
}
padd <- function(a, b) {
  n <- max(length(a), length(b))
  c(a, rep(0, n - length(a))) + c(b, rep(0, n - length(b)))
}
nt_reduced_form <- function(level, cyc, g) {
  N <- c(1, level - 1); T <- c(1, -1)
  D <- lapply(cyc, function(p) c(1, -2 * cos(2 * pi / p), 1))
  C <- lapply(seq_along(cyc), function(j) {
    c0 <- cos(2 * pi / cyc[j]); s0 <- sin(2 * pi / cyc[j])
    c(0, g[[j]][1], s0 * g[[j]][2] - c0 * g[[j]][1])
  })
  num <- pmul(N, Reduce(pmul, D, 1))
  for (j in seq_along(D)) num <- padd(num, pmul(pmul(C[[j]], T), Reduce(pmul, D[-j], 1)))
  list(num = num, den = pmul(T, Reduce(pmul, D, 1)))
}

test_that("square-root exact likelihood where Durbin-Levinson breaks down", {
  # hourly demand, NT{168,84,24,12} at the default seed: the differenced
  # series' covariance has condition number ~1e21
  z <- log(electricity_Spain$demand[1:(24 * 7 * 8)])
  g <- list(c(0.0009, 0.01), c(0.0019, 0.0098), c(0.006, 0.008), c(0.0093, 0.0036))
  rf <- nt_reduced_form(0.5, c(168, 84, 24, 12), g)
  expect_gt(min(Mod(polyroot(rf$num))), 1)               # invertible, by 3.7e-4
  w <- as.numeric(stats::filter(z, rf$den, sides = 1, method = "convolution"))
  w <- w[!is.na(w)]
  r <- arma_exact(w, rf$num, 1)
  rr <- arma_exact(rev(w), rf$num, 1)                    # a stationary series' likelihood is time-reversible
  expect_true(is.finite(r$obj_sqrt))
  expect_lt(abs(r$obj_sqrt - rr$obj_sqrt), 1e-4)
  expect_true(!is.finite(r$obj_levinson) || abs(r$obj_levinson - r$obj_sqrt) > 1)
})

test_that("trigonometric fits switch to the square-root likelihood where needed", {
  z <- log(electricity_Spain$demand[1:(24 * 7 * 8)])
  # Durbin-Levinson alone ended at non-convergence, at a worse point
  f <- model_ets(z, model = "NT", cycles = c(168, 84), harmonics_of = 168, h = 24)
  expect_false(f$convergence %in% c("non-convergence", "max iterations", "max function evaluations"))
  expect_equal(f$par, c(0.63589, 37.44975), tolerance = 2e-3)   # level, season1 (gains 2*season1/168)
  expect_true(all(is.finite(f$py)) && all(is.finite(f$stdpy)))
  expect_lt(f$stdpy[1], 0.1)                             # exact innovation variance (log scale)
  # well-conditioned fits keep Durbin-Levinson's estimates (test-ets-trig.R)
})
