ref_stl <- function(y, period, ...) {
  f <- stats::stl(stats::ts(y, frequency = period), ...)
  list(seasonal = as.numeric(f$time.series[, "seasonal"]), trend = as.numeric(f$time.series[, "trend"]),
       remainder = as.numeric(f$time.series[, "remainder"]))
}

test_that("the C++ STL decomposition matches stats::stl without robustness passes", {
  y <- log(as.numeric(box_jenkins_airpas))
  set.seed(11)
  q <- cumsum(rnorm(41)) + 2 * sin(2 * pi * (1:41) / 4)       # quarterly (q[1:9]: just over two periods)
  w <- cumsum(rnorm(160)) + 5 * sin(2 * pi * (1:160) / 52)     # weekly
  cases <- list(list(y, 12, list(s.window = 11)), list(y, 12, list(s.window = 7, s.degree = 1)),
                list(y, 12, list(s.window = 11, t.window = 15, t.degree = 0)),
                list(y, 12, list(s.window = 13, s.jump = 1, t.jump = 1, l.jump = 1)),
                list(y, 12, list(s.window = 13, s.jump = 5, t.jump = 9, l.jump = 7)),
                list(y, 12, list(s.window = 8)), list(q, 4, list(s.window = 11)), list(q[1:9], 4, list(s.window = 11)),
                list(w, 52, list(s.window = 11)))
  for (cs in cases) {
    r <- do.call(ref_stl, c(list(cs[[1]], cs[[2]]), cs[[3]]))
    args <- cs[[3]]; names(args) <- gsub(".", "_", names(args), fixed = TRUE)
    s <- do.call(stl_decompose, c(list(cs[[1]], cs[[2]]), args))
    expect_equal(s$seasonal, r$seasonal, tolerance = 1e-10)
    expect_equal(s$trend, r$trend, tolerance = 1e-10)
    expect_equal(s$remainder, r$remainder, tolerance = 1e-10)
    expect_true(all(s$weights == 1))
  }
})

test_that("robustness passes downweight an outlier", {
  y <- log(as.numeric(box_jenkins_airpas)); y[70] <- y[70] + 1
  s <- stl_decompose(y, 12, s_window = 11, robust = TRUE)
  expect_lt(s$weights[70], 0.01)
  expect_equal(s$seasonal + s$trend + s$remainder, y, tolerance = 1e-12)
  # one outer pass, before the partial-sort differences, as stats::stl
  r <- stats::stl(stats::ts(y, frequency = 12), s.window = 11, inner = 1, outer = 1)
  expect_equal(stl_decompose(y, 12, s_window = 11, inner = 1, outer = 1)$weights, r$weights, tolerance = 1e-12)
})

test_that("seasonal strength is that of the STL decomposition, with its edge cases", {
  y <- log(as.numeric(box_jenkins_airpas))
  r <- ref_stl(y, 12, s.window = 11)
  expect_equal(seasonal_strength(y, 12), max(0, min(1, 1 - var(r$remainder) / var(r$remainder + r$seasonal))),
               tolerance = 1e-12)
  expect_equal(seasonal_strength(rep(3, 60), 12), 0)            # constant
  expect_equal(seasonal_strength(rnorm(24), 12), 0)             # two periods only
  g <- y; g[c(1, 40:42, 144)] <- NA                             # gaps filled linearly, constant at the ends
  ok <- which(!is.na(g)); gf <- stats::approx(ok, g[ok], seq_along(g), rule = 2)$y
  rg <- ref_stl(gf, 12, s.window = 11)
  expect_equal(seasonal_strength(g, 12), max(0, min(1, 1 - var(rg$remainder) / var(rg$remainder + rg$seasonal))),
               tolerance = 1e-12)
  expect_error(stl_decompose(y[1:24], 12), "more than two periods")
})

test_that("tf()'s seasonal test 'seas' differences when the seasonal strength exceeds 0.64", {
  y <- log(as.numeric(box_jenkins_airpas))
  a <- model_tf_auto(y, seasonal_periods = 12, seasonal_test = "seas", max_p = 2, max_q = 2)
  expect_equal(a$noise_orders[5], as.integer(seasonal_strength(y, 12) > 0.64))
  set.seed(5)
  n <- cumsum(rnorm(120)) / 10 + 0.05 * sin(2 * pi * (1:120) / 12)   # weak seasonality
  b <- model_tf_auto(n, seasonal_periods = 12, seasonal_test = "seas", max_p = 2, max_q = 2)
  expect_equal(b$noise_orders[5], as.integer(seasonal_strength(n, 12) > 0.64))
})
