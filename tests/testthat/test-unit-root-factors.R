# A numeric factor of the noise denominator with every root on the unit
# circle is a differencing operator, also with non-integer coefficients (a
# trigonometric cycle's 1 - 2cos(2*pi/p)B + B^2, any period p) or repeated
# roots: CML, EML, forecasts and gaps work on the series differenced by it.

# "(1-2cos(2*pi/p)*B+B2)" with full precision, and in B^g
trig_factor <- function(p, g = 1L) {
  b <- function(k) if (k == 1L) "B" else paste0("B", k)
  sprintf("(1%+.17g*%s+%s)", -2 * cos(2 * pi / p), b(g), b(2L * g))
}
trig_coef <- function(p, g = 1L) {
  d <- numeric(2L * g + 1L)
  d[c(1L, g + 1L, 2L * g + 1L)] <- c(1, -2 * cos(2 * pi / p), 1)
  d
}
conv <- function(a, b) {
  out <- numeric(length(a) + length(b) - 1L)
  for (i in seq_along(a)) out[i + seq_along(b) - 1L] <- out[i + seq_along(b) - 1L] + a[i] * b
  out
}
# D(B) y over t = deg(D)+1..n
diff_by <- function(y, d) {
  k <- length(d) - 1L
  vapply((k + 1L):length(y), function(t) sum(d * y[t - 0:k]), 0)
}
# forecasts of y from forecasts of D(B) y
integrate_by <- function(y, d, pw) {
  k <- length(d) - 1L
  yy <- c(y, numeric(length(pw)))
  for (h in seq_along(pw)) {
    t <- length(y) + h
    yy[t] <- pw[h] - sum(d[-1] * yy[t - seq_len(k)])
  }
  yy[-seq_along(y)]
}

test_that("a trigonometric cycle is differenced out: EML/CML = stats::arima on the differenced series", {
  y <- log(as.numeric(box_jenkins_airpas))
  cases <- list(
    list(den = paste0("(1-B)", trig_factor(12)), d = conv(c(1, -1), trig_coef(12))),
    list(den = paste0("(1-B)", trig_factor(12), trig_factor(6)), d = conv(conv(c(1, -1), trig_coef(12)), trig_coef(6))),
    list(den = paste0("(1-B)", trig_factor(52.18)), d = conv(c(1, -1), trig_coef(52.18))),
    list(den = paste0("(1-B)", trig_factor(12, 12L)), d = conv(c(1, -1), trig_coef(12, 12L)))
  )
  for (cs in cases) {
    w <- diff_by(y, cs$d)
    f <- model_tf(y, model = paste0("(1+ma1*B)/", cs$den), method = "EML", h = 12)
    a <- stats::arima(w, order = c(0, 0, 1), include.mean = FALSE, method = "ML")
    expect_equal(unname(f$par), unname(coef(a)), tolerance = 1e-4, info = cs$den)
    # the exact forecasts are arima's forecasts of the differenced series, integrated
    pw <- predict(a, n.ahead = 12)$pred
    expect_equal(as.numeric(f$py), integrate_by(y, cs$d, as.numeric(pw)), tolerance = 1e-4, info = cs$den)
    # not taken for a non-stationary AR part
    expect_false(grepl("non-stationary", f$table), info = cs$den)
    # conditional: the same fit as on the series differenced by hand (CML
    # conditions differently from arima's CSS, one residual fewer, with
    # integer differences too)
    fc <- model_tf(y, model = paste0("(1+ma1*B)/", cs$den), method = "CML", h = NULL)
    fw <- model_tf(w, model = "(1+ma1*B)", method = "CML", h = NULL)
    expect_equal(fc$par, fw$par, tolerance = 1e-8, info = cs$den)
    expect_equal(fc$info_n, fw$info_n, info = cs$den)
    expect_equal(fc$AICc, fw$AICc, tolerance = 1e-8, info = cs$den)
  }
})

test_that("the same operator written as one factor or as a product gives the same fit, with gaps", {
  y <- log(as.numeric(box_jenkins_airpas))
  y[c(30, 70:72, 110)] <- NA
  d <- conv(c(1, -1), trig_coef(12))
  expanded <- paste0("(1", paste(sprintf("%+.17g*B%s", d[-1], c("", seq(2, length(d) - 1))), collapse = ""), ")")
  for (method in c("EML", "CML")) {
    f1 <- model_tf(y, model = paste0("(1+ma1*B)/(1-B)", trig_factor(12)), method = method, h = 12)
    f2 <- model_tf(y, model = paste0("(1+ma1*B)/", expanded), method = method, h = 12)
    expect_equal(f1$par, f2$par, tolerance = 1e-6, info = method)
    expect_equal(f1$py, f2$py, tolerance = 1e-6, info = method)
    expect_equal(f1$y0, f2$y0, tolerance = 1e-6, info = method)
    expect_true(all(is.finite(f1$y0)))
  }
  # repeated unit roots in one factor: (1-B)^2 as (1-2B+B2)
  z <- log(as.numeric(box_jenkins_airpas))
  g1 <- model_tf(z, model = "(1+ma1*B)/(1-2*B+B2)", h = 12)
  g2 <- model_tf(z, model = "(1+ma1*B)/(1-B)(1-B)", h = 12)
  expect_equal(g1$par, g2$par, tolerance = 1e-8)
  expect_equal(g1$py, g2$py, tolerance = 1e-8)
})

test_that("a stationary numeric AR factor near the unit circle is not differenced", {
  y <- log(as.numeric(box_jenkins_airpas))
  f <- model_tf(y, model = "(1+ma1*B)/(1-B)(1-1.9*B+0.95*B2)", h = NULL)
  # arima on the first differences with the AR part fixed
  a <- stats::arima(diff(y), order = c(2, 0, 1), include.mean = FALSE, method = "ML",
                    fixed = c(1.9, -0.95, NA), transform.pars = FALSE)
  # arima (transform.pars = FALSE) ends on the non-invertible mirror of the
  # MA optimum, which has the same likelihood
  ma <- unname(coef(a)["ma1"])
  expect_equal(unname(f$par), if (abs(ma) > 1) 1 / ma else ma, tolerance = 1e-4)
  # the same likelihood: the factor is the stationary AR part, not a difference
  a2 <- stats::arima(diff(y), order = c(2, 0, 1), include.mean = FALSE, method = "ML",
                     fixed = c(1.9, -0.95, f$par), transform.pars = FALSE)
  expect_equal(a2$loglik, a$loglik, tolerance = 1e-6)
})
