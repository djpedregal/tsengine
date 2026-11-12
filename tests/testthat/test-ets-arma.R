# ets() with ARMA errors of fixed orders (arma = c(p, q)).

ar_roots_ok <- function(ar) length(ar) == 0L || all(Mod(polyroot(c(1, -ar))) > 1)
ma_roots_ok <- function(ma) length(ma) == 0L || all(Mod(polyroot(c(1, ma))) > 1)

test_that("arma = NULL and arma = c(0, 0) are the plain ES model", {
  y <- log(box_jenkins_airpas)
  f <- ets(y, model = "AA", boxcox = "none")
  f0 <- ets(y, model = "AA", boxcox = "none", arma = c(0, 0))
  expect_identical(f$par, f0$par)
  expect_identical(f$table, f0$table)
  expect_identical(f$arma, c(p = 0L, q = 0L))
})

test_that("NN with AR(1) errors and no bounds is ARIMA(1,1,1)", {
  y <- log(box_jenkins_airpas)
  f <- ets(y, model = "NN", arma = c(1, 0), bounds = "none", boxcox = "none")
  a <- stats::arima(as.numeric(y), order = c(1, 1, 1), method = "ML")
  # par = level, ar1; the reduced form's MA coefficient is level - 1
  expect_equal(f$par[2], unname(a$coef["ar1"]), tolerance = 1e-3)
  expect_equal(f$par[1] - 1, unname(a$coef["ma1"]), tolerance = 1e-3)
  expect_equal(sqrt(diag(f$covpar)), unname(sqrt(diag(a$var.coef)))[c(2, 1)], tolerance = 2e-2)
  m <- model_tf(as.numeric(y), model = "(1+ma1*B)/(1-B)(1-ar1*B)", h = 12)
  expect_equal(f$obj, m$obj, tolerance = 1e-8)
  expect_equal(f$AICc, m$AICc, tolerance = 1e-8)
  expect_equal(as.numeric(f$py), as.numeric(m$py), tolerance = 1e-6)
  expect_match(f$table, "Model: NN + ARMA(1,0)", fixed = TRUE)
  expect_match(f$table, "\nar1 ")
})

test_that("ARMA errors are stationary and invertible", {
  y <- log(box_jenkins_airpas)
  f <- ets(y, model = "AA", arma = c(2, 1), boxcox = "none")
  expect_length(f$par, 6)
  ma <- f$par[4]; ar <- f$par[5:6]
  expect_true(ar_roots_ok(ar))
  expect_true(ma_roots_ok(ma))
  expect_true(all(is.finite(f$covpar)))
  expect_match(f$table, "ARMA(2,1) errors: stationary and invertible", fixed = TRUE)
  expect_match(f$table, "Model: AA[12] + ARMA(2,1)", fixed = TRUE)

  # unrestricted, AR(1) on a twice-integrated series would end on the unit
  # root; here it ends on its bound, held there
  set.seed(7)
  z <- cumsum(cumsum(rnorm(200)))
  g <- ets(z, model = "NN", arma = c(1, 0), bounds = "none", boxcox = "none")
  expect_equal(g$par[2], 0.997)
  expect_identical(g$at_bound, "ar1")
  expect_true(is.nan(g$covpar[2, 2]))
  expect_match(g$table, "At bound (held fixed): ar1", fixed = TRUE)
  expect_true(all(is.finite(g$py)))

  # higher orders
  h <- ets(y, model = "NN", arma = c(5, 5), method = "CML", boxcox = "none")
  expect_length(h$par, 11)
  expect_true(ma_roots_ok(h$par[2:6]))
  expect_true(ar_roots_ok(h$par[7:11]))
})

test_that("method NONE at the estimates reproduces the fit", {
  y <- log(box_jenkins_airpas)
  f <- ets(y, model = "DA", arma = c(1, 1), boxcox = "none", method = "CML")
  g <- ets(y, model = "DA", arma = c(1, 1), boxcox = "none", method = "NONE", par0 = f$par)
  expect_equal(g$par, f$par, tolerance = 1e-10)
  expect_equal(g$obj, f$obj, tolerance = 1e-8)
})

test_that("automatic type selection with fixed ARMA errors", {
  y <- log(box_jenkins_airpas)
  f <- ets(y, arma = c(1, 0), boxcox = "none")
  n_es <- c(NN = 1, AN = 2, DN = 3, `NA` = 2, AA = 3, DA = 4)
  for (cand in f$auto$tried) {
    if (cand$ok) expect_length(cand$par, n_es[[cand$code]] + 1L)
  }
  expect_identical(f$arma, c(p = 1L, q = 0L))
  expect_match(f$table, "+ ARMA(1,0)", fixed = TRUE)
  expect_match(f$auto$label, "+ ARMA(1,0)", fixed = TRUE)
  expect_true(ar_roots_ok(f$par[length(f$par)]))
})

test_that("decomposition with ARMA errors; argument validation", {
  y <- log(box_jenkins_airpas)
  f <- ets(y, model = "AA", arma = c(1, 1), boxcox = "none", fast = FALSE)
  expect_true(is.matrix(f$comp))
  expect_identical(colnames(f$comp), c("level", "slope", "season1", "irregular"))
  expect_true(all(is.finite(f$comp)))
  # the components add up to the series (the slope is a state, not a part)
  expect_equal(unname(rowSums(f$comp[, -2])), as.numeric(y), tolerance = 1e-10)
  # the level moves by the slope: l_t = l_{t-1} + b_{t-1} + level * d_t,
  # b_t = b_{t-1} + slope * d_t, so the two increments are proportional
  dl <- diff(f$comp[, "level"]) - f$comp[-nrow(f$comp), "slope"]
  db <- diff(f$comp[, "slope"])
  expect_equal(db, dl * f$par[2] / f$par[1], tolerance = 1e-8)
  # components() of the fast fit, without refitting, is that comp
  g <- ets(y, model = "AA", arma = c(1, 1), boxcox = "none")
  expect_null(g$comp)
  expect_equal(components(g), f$comp, tolerance = 1e-10)
  # automatic orders, and two seasonal periods with gaps
  a <- ets(y, model = "AA", arma = "auto", boxcox = "none", fast = FALSE)
  expect_equal(components(ets(y, model = "AA", arma = "auto", boxcox = "none")), a$comp, tolerance = 1e-10)
  z <- log(electricity_Spain$demand[1:(24 * 7 * 6)])
  z[c(5, 100:110, 500)] <- NA
  e <- ets(z, model = "NA", seasonal_periods = c(24, 168), arma = c(2, 1), h = 24, boxcox = "none", fast = FALSE)
  expect_identical(colnames(e$comp), c("level", "season1", "season2", "irregular"))
  expect_equal(which(is.na(e$comp[, "irregular"])), which(is.na(z)))
  expect_equal(unname(rowSums(e$comp))[!is.na(z)], z[!is.na(z)], tolerance = 1e-10)
  expect_true(all(is.finite(e$comp[, 1:3])))
  expect_error(ets(y, model = "AA", arma = c(-1, 0)), "arma must be")
  expect_error(ets(y, model = "AA", arma = 1), "arma must be")
  expect_error(ets(y, model = "AA", arma = c(1.5, 0)), "arma must be")
  expect_error(ets(y, model = "AA", arma = "yes"), "arma must be")
})

test_that("arma = 'auto' identifies the orders by Hannan-Rissanen and checks them", {
  y <- log(box_jenkins_airpas)
  f <- ets(y, model = "AA", arma = "auto", boxcox = "none")
  id <- f$arma_identification
  expect_identical(id$max_order, 6L)               # min(max(2, 12 - 4), 6)
  expect_identical(f$arma, c(p = 1L, q = 0L))
  expect_identical(id$hr_orders, c(p = 1L, q = 0L))
  expect_true(id$kept)
  expect_lt(id$score_arma, id$score_white_noise)
  expect_false(any(grepl("ARMA identification", f$table, fixed = TRUE)))
  expect_match(f$table, "Model: AA[12] + ARMA(1,0)", fixed = TRUE)
  # the kept model is the fixed-order fit
  g <- ets(y, model = "AA", arma = c(1, 0), boxcox = "none")
  expect_equal(f$par, g$par, tolerance = 1e-4)
  expect_equal(f$AICc, g$AICc, tolerance = 1e-6)
  expect_true(ar_roots_ok(f$par[4]))
})

test_that("arma = 'auto': largest order from the smallest period, arma_max, white noise", {
  y <- log(box_jenkins_airpas)
  # a non-seasonal type on monthly data: still from the period 12
  expect_identical(ets(y, model = "NN", arma = "auto", boxcox = "none")$arma_identification$max_order, 6L)
  # no seasonality: 5
  f <- ets(as.numeric(y), model = "NN", arma = "auto", boxcox = "none")
  expect_identical(f$arma_identification$max_order, 5L)
  expect_identical(ets(y, model = "AA", arma = "auto", arma_max = 2, boxcox = "none")$arma_identification$max_order, 2L)
  # quarterly: max(2, 4 - 4)
  q <- ts(as.numeric(y)[seq(1, 144, by = 3)], frequency = 4)
  expect_identical(ets(q, model = "AA", arma = "auto", boxcox = "none")$arma_identification$max_order, 2L)
  # white noise: the plain fit
  set.seed(3)
  z <- cumsum(rnorm(150))
  w <- ets(z, model = "NN", arma = "auto", boxcox = "none")
  if (identical(w$arma_identification$hr_orders, c(p = 0L, q = 0L))) {
    expect_identical(w$arma, c(p = 0L, q = 0L))
    expect_true(is.nan(w$arma_identification$score_arma))
    expect_identical(w$arma_identification$max_order, 5L)
    expect_equal(w$par, ets(z, model = "NN", boxcox = "none")$par)
  }
  # the default rule across periods, and an explicit value above the cap
  expect_identical(vapply(c(4, 5, 6, 7, 8, 12, 24, 52, 365), function(s) resolve_arma_max(NULL, s), 1L),
                   c(2L, 2L, 2L, 3L, 4L, 6L, 6L, 6L, 6L))
  expect_identical(resolve_arma_max(NULL, c(24, 168)), 6L)
  expect_identical(resolve_arma_max(NULL, NULL), 5L)
  expect_identical(ets(y, model = "AA", arma = "auto", arma_max = 9, boxcox = "none")$arma_identification$max_order, 9L)
  expect_error(ets(y, model = "AA", arma = "auto", arma_max = -1), "arma_max must be")
  expect_error(ets(y, model = "AA", arma = "auto", par0 = c(0.5, 0.1, 0.1)), "par0 can't be given")
  expect_error(ets(y, model = "AA", arma = "auto", method = "NONE"), "needs an estimation method")
})

test_that("arma = 'auto' with automatic type selection and two seasonal periods", {
  y <- log(box_jenkins_airpas)
  f <- ets(y, arma = "auto", boxcox = "none")
  expect_identical(f$auto$best_code, "AA")
  n_es <- c(NN = 1, AN = 2, DN = 3, `NA` = 2, AA = 3, DA = 4)
  for (cand in f$auto$tried) {
    if (cand$ok) expect_length(cand$par, n_es[[cand$code]])   # candidates: white noise
  }
  expect_identical(f$arma_identification$max_order, 6L)
  expect_match(f$auto$label, paste0("+ ARMA(", f$arma[1], ",", f$arma[2], ")"), fixed = TRUE)
  # outlier detection: identification without outliers, then the refit
  g <- ets(y, arma = "auto", boxcox = "none", outlier = 3.5)
  expect_identical(g$arma, f$arma)

  z <- log(electricity_Spain$demand[1:(24 * 7 * 6)])
  e <- ets(z, model = "NA", seasonal_periods = c(24, 168), arma = "auto", h = 24, boxcox = "none")
  expect_identical(e$arma_identification$max_order, 6L)
  expect_gt(sum(e$arma), 0L)
  expect_lt(e$arma_identification$score_arma, e$arma_identification$score_white_noise)
  expect_length(e$py, 24)
})

test_that("arma = \"auto\" drops a trailing coefficient with |t| below min_abs_tstat", {
  y <- window(AirPassengers, end = c(1959, 12))
  f0 <- ets(y, model = "AA", boxcox = "loglevel", arma = "auto", min_abs_tstat = 0, h = NULL)
  f <- ets(y, model = "AA", boxcox = "loglevel", arma = "auto", h = NULL)
  # without pruning the identified AR(3)'s last coefficient is not significant
  expect_equal(unname(f0$arma), c(3L, 0L))
  expect_false(f0$arma_identification$pruned)
  i3 <- 3 + 3
  expect_lt(abs(f0$par[i3] / sqrt(f0$covpar[i3, i3])), 1.5)
  # pruned to AR(2), whose last coefficient is
  expect_equal(unname(f$arma), c(2L, 0L))
  expect_true(f$arma_identification$pruned)
  expect_equal(unname(f$arma_identification$pruned_from), c(3L, 0L))
  expect_gte(abs(f$par[5] / sqrt(f$covpar[5, 5])), 1.5)
})
