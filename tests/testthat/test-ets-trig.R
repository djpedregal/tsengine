# Trigonometric ES types (NT/AT/DT, model_ets(cycles = , harmonics_of = )):
# reduced form, estimation, validation.

# The gains (g_1, g_2) of each cycle: one parameter per seasonality (period
# m of `fundamentals`, sorted; each cycle a harmonic m/k above the next
# smaller period), g_1 = (2/m) gamma cos(2 pi/p), g_2 = -(2/m) gamma
# sin(2 pi/p), and g_1 = -gamma/m at p = 2.
trig_gains <- function(cycles, fundamentals, gamma) {
  f <- sort(fundamentals)
  s <- season_of(cycles, fundamentals)
  lapply(seq_along(cycles), function(j) {
    p <- cycles[j]; i <- s[j]; m <- f[i]
    if (p == 2) -gamma[i] / m else (2 * gamma[i] / m) * c(cos(2 * pi / p), -sin(2 * pi / p))
  })
}
# The seasonality each cycle belongs to: the rank of its fundamental period
# (sorted), of which it is a harmonic above the next shorter period.
season_of <- function(cycles, fundamentals) {
  f <- sort(fundamentals)
  vapply(cycles, function(p) {
    which(vapply(seq_along(f), function(i) {
      k <- f[i] / p
      abs(k - round(k)) < 1e-8 && p >= 2 && (i == 1 || p > f[i - 1])
    }, TRUE))[1]
  }, 1L)
}
# The state space from zero states: y_t = l + phi*b + sum_j s_j + d_t, each
# cycle j rotating (s, s*) at 2*pi/p_j and updated by its gains (one at
# period 2).
trig_state_space <- function(d, code, es, cycles, g, l0 = 0, b0 = 0, s0 = 0) {
  trend <- substr(code, 1, 1)
  alpha <- es[1]
  beta <- if (trend != "N") es[2] else 0
  phi <- if (trend == "D") es[3] else if (trend == "A") 1 else 0
  l <- l0; b <- if (trend != "N") b0 else 0
  S <- cbind(rep(s0, length(cycles)), 0)
  y <- numeric(length(d))
  for (t in seq_along(d)) {
    y[t] <- l + phi * b + sum(S[, 1]) + d[t]
    l <- l + phi * b + alpha * d[t]
    b <- phi * b + beta * d[t]
    for (j in seq_along(cycles)) {
      lam <- 2 * pi / cycles[j]
      S[j, ] <- c(cos(lam) * S[j, 1] + sin(lam) * S[j, 2] + g[[j]][1] * d[t],
                  -sin(lam) * S[j, 1] + cos(lam) * S[j, 2] + (if (length(g[[j]]) > 1) g[[j]][2] else 0) * d[t])
    }
  }
  y
}
# causal filter with zero presample
causal <- function(p, x) {
  vapply(seq_along(x), function(t) {
    k <- seq_len(min(t, length(p)))
    sum(p[k] * x[t - k + 1])
  }, 0)
}
model_line <- function(f) regmatches(f$table, regexpr("(?<=Model: ).*(?=\\n)", f$table, perl = TRUE))
# the number of initial states of the cycles (two each, one at period 2)
n_states <- function(cycles) sum(ifelse(cycles == 2, 1, 2))

test_that("the trigonometric reduced forms equal their state space", {
  set.seed(1)
  d <- rnorm(80)
  cases <- list(
    list(cyc = c(12, 6), fund = 12, gam = 0.3),
    list(cyc = 7.5, fund = 7.5, gam = 0.2),
    list(cyc = c(24, 12, 8, 2), fund = 24, gam = 0.4),
    list(cyc = c(4, 3), fund = c(4, 3), gam = c(-0.1, 0.2)),          # season1 is 3's
    list(cyc = 52.18, fund = 52.18, gam = 0.5),
    list(cyc = c(168, 12, 84, 24), fund = c(168, 24), gam = c(0.3, 0.6))  # season1 24's, season2 168's
  )
  for (code in c("NT", "AT", "DT")) {
    es <- switch(code, NT = 0.3, AT = c(0.3, 0.05), DT = c(0.3, 0.05, 0.85))
    for (cs in cases) {
      f <- model_ets(rnorm(80), model = code, cycles = cs$cyc, harmonics_of = cs$fund, method = "NONE",
                     par0 = c(es, cs$gam), bounds = "none", h = NULL)
      expect_false(grepl("0*season", f$table, fixed = TRUE))
      expect_match(f$table, paste0("\nseason", length(cs$gam), " "))
      # the table's parameters are par's, in par's order
      m <- model_tf(rnorm(80), model = model_line(f), method = "NONE", par0 = c(es, cs$gam), h = NULL)
      num <- as.numeric(m$polysnum[[1]]$num)
      den <- as.numeric(m$polysnum[[1]]$den)
      y <- trig_state_space(d, code, es, cs$cyc, trig_gains(cs$cyc, cs$fund, cs$gam))
      expect_lt(max(abs(causal(den, y) - causal(num, d))), 1e-10)
    }
  }
})

test_that("with every harmonic of its period, NT is the standard NA", {
  # NT{all harmonics of m} with (level, season1) is NA[m] with
  # (level - season1/m, season1): the same likelihood and forecasts
  y <- log(as.numeric(AirPassengers))
  h12 <- c(12, 6, 4, 3, 2.4, 2)
  fT <- model_ets(y, model = "NT", cycles = h12, harmonics_of = 12, method = "NONE", par0 = c(0.4 + 0.3 / 12, 0.3),
                  bounds = "none", h = 12)
  fA <- model_ets(y, model = "NA12", method = "NONE", par0 = c(0.4, 0.3), bounds = "none", h = 12)
  expect_equal(fT$obj, fA$obj, tolerance = 1e-12)
  expect_equal(fT$py, fA$py, tolerance = 1e-12)
  eT <- model_ets(y, model = "NT", cycles = h12, harmonics_of = 12, bounds = "none", h = 12)
  eA <- model_ets(y, model = "NA12", bounds = "none", h = 12)
  expect_equal(eT$obj, eA$obj, tolerance = 1e-8)
  expect_equal(eT$par, c(eA$par[1] + eA$par[2] / 12, eA$par[2]), tolerance = 1e-4)
  # the criteria count the cycles' 11 initial states too
  expect_equal(eT$AIC - eA$AIC, 2 * 11 / eA$info_n, tolerance = 1e-8)
})

test_that("exact ML recovers the parameters of simulated trigonometric series", {
  set.seed(11)
  cases <- list(
    list(code = "NT", es = 0.3, cyc = c(12, 6), fund = 12, gam = 0.4),
    list(code = "AT", es = c(0.3, 0.02), cyc = 12, fund = 12, gam = 0.5),
    list(code = "DT", es = c(0.4, 0.05, 0.9), cyc = c(7.5, 24), fund = c(7.5, 24), gam = c(0.3, 0.6)),
    # with the Nyquist cycle
    list(code = "NT", es = 0.2, cyc = c(24, 12, 2), fund = 24, gam = 0.5)
  )
  for (cs in cases) {
    g <- trig_gains(cs$cyc, cs$fund, cs$gam)
    y <- trig_state_space(rnorm(1000), cs$code, cs$es, cs$cyc, g, l0 = 10, b0 = 0.05, s0 = 2)
    f <- model_ets(y, model = cs$code, cycles = cs$cyc, harmonics_of = cs$fund, h = 24, bounds = "none")
    # within 3 standard errors (a single harmonic of 24 identifies its
    # seasonal parameter poorly: standard error 0.14 for DT's season2)
    expect_true(all(abs(f$par - c(cs$es, cs$gam)) < 3 * sqrt(diag(f$covpar))), label = cs$code)
    expect_length(f$py, 24)
    expect_true(all(is.finite(f$py)) && all(is.finite(f$stdpy)))
  }
})

test_that("a period-2 cycle: NT{2} is an MA(2) on (1-B^2)y", {
  set.seed(11)
  y <- trig_state_space(rnorm(1000), "NT", 0.2, 2, list(-0.04), l0 = 10, s0 = 2)
  f <- model_ets(y, model = "NT", cycles = 2, harmonics_of = 2, h = NULL, bounds = "none")
  a <- stats::arima(diff(y, lag = 2), order = c(0, 0, 2), include.mean = FALSE, method = "ML")
  # g_1 = -season1/2: theta1 = level + g_1, theta2 = level - g_1 - 1
  g1 <- -f$par[2] / 2
  expect_equal(c(f$par[1] + g1, f$par[1] - g1 - 1), unname(coef(a)), tolerance = 1e-4)
})

test_that("forecasts, bounds and ARMA errors with the trigonometric types", {
  y <- log(as.numeric(box_jenkins_airpas))
  harmonics <- c(12, 6, 4, 3, 2.4, 2)
  f <- model_ets(y, model = "NT", cycles = harmonics, harmonics_of = 12, h = 12)
  expect_length(f$par, 2)                                # level, season1
  expect_gt(f$par[1], 0); expect_lt(f$par[1], 1)        # usual bounds on the level
  expect_lt(f$AICc, -6)
  expect_true(all(is.finite(f$py)))
  expect_identical(colnames(f$comp), c("level", "season1", "irregular"))
  # ARMA errors: fixed and identified (the shortest cycle sets the largest order)
  fa <- model_ets(y, model = "NT", cycles = c(12, 6), harmonics_of = 12, arma = c(1, 0), h = 12)
  expect_length(fa$par, 1 + 1 + 1)
  expect_match(fa$table, "ARMA(1,0) errors", fixed = TRUE)
  fi <- model_ets(y, model = "AT", cycles = harmonics, harmonics_of = 12, arma_auto = TRUE, h = 12)
  expect_identical(fi$arma_identification$max_order, 2L)   # min(max(2, floor(2) - 4), 6)
})

test_that("trigonometric types: argument validation", {
  y <- log(as.numeric(box_jenkins_airpas))
  expect_error(model_ets(y, model = "AT", h = 12), "periods of their seasonalities")
  expect_error(model_ets(y, model = "AT", cycles = 12, h = 12), "periods of their seasonalities")
  expect_error(model_ets(y, model = "AT12", cycles = 12, harmonics_of = 12, h = 12), "no digits")
  expect_error(model_ets(y, model = "AA12", cycles = 12, h = 12), "only for the trigonometric")
  expect_error(model_ets(y, model = "AA12", harmonics_of = 12, h = 12), "only for the trigonometric")
  expect_error(model_ets(y, model = "AT", cycles = c(12, 1.5), harmonics_of = 12, h = 12), ">= 2")
  expect_error(model_ets(y, model = "AT", cycles = c(12, 12), harmonics_of = 12, h = 12), "repeated")
  expect_error(model_ets(y, model = "AT", cycles = 12, harmonics_of = c(12, 12), h = 12), "repeated")
  expect_error(model_ets(y, model = "AT", cycles = 12, harmonics_of = 12, seasonal_periods = c(12, 24), h = 12),
               "not seasonalPeriods")
  # every cycle a harmonic of one seasonal period, above the next smaller one
  expect_error(model_ets(y, model = "NT", cycles = 5, harmonics_of = 12, h = 12), "not a harmonic")
  expect_error(model_ets(y, model = "NT", cycles = 168 / 8, harmonics_of = c(168, 24), h = 12), "not a harmonic")
})

# ---- the public API: ets(model = "NT"/"AT"/"DT", harmonics = ) ----

harmonics12 <- c(12, 6, 4, 3, 2.4, 2)

test_that("ets() fits the trigonometric types as model_ets(cycles =) does", {
  y <- log(box_jenkins_airpas)
  for (code in c("NT", "AT", "DT")) {
    f <- ets(y, model = code, harmonics = harmonics12, boxcox = "none")
    m <- model_ets(as.numeric(y), model = code, cycles = harmonics12, harmonics_of = 12, h = 12)
    expect_equal(f$par, m$par, label = code)
    expect_equal(as.numeric(f$py), m$py, label = code)
    expect_identical(model_line(f), paste0(code, "{12,6,4,3,2.4,2}"))
    expect_identical(f$es_type, code)
    expect_identical(f$harmonics, harmonics12)
    expect_identical(f$seasonal_periods, 12)         # the series'
    expect_null(f$harmonic_selection)
    expect_null(f$comp)                              # fast = TRUE
    expect_s3_class(f$py, "ts")                      # dated like y
    expect_equal(stats::start(f$py), c(1961, 1))
  }
  # the order of the cycles doesn't change the model; a real period
  f <- ets(y, model = "NT", harmonics = c(6, 12), boxcox = "none")
  expect_equal(f$par, ets(y, model = "NT", harmonics = c(12, 6), boxcox = "none")$par, tolerance = 1e-6)
  expect_identical(model_line(f), "NT{6,12}")
  expect_identical(model_line(ets(y, model = "NT", harmonics = 52.18, seasonal_periods = 52.18, boxcox = "none")),
                   "NT{52.2}")
  expect_output(print(f), "Model: NT{6,12}", fixed = TRUE)
  # the table's season1 row in gain units, (2/m)*season1 (par keeps season1),
  # the same t-test; the other rows as the fit's
  lines <- strsplit(f$table, "\n")[[1]]
  row_of <- function(name) strsplit(trimws(grep(paste0("^", name, " "), lines, value = TRUE)), " +")[[1]]
  s1 <- unname(f$par[2]); se1 <- sqrt(f$covpar[2, 2])   # level, season1
  r <- row_of("season1")
  expect_lt(max(abs(as.numeric(r[2:4]) - c(2 / 12 * s1, 2 / 12 * se1, abs(s1 / se1)))), 1e-6)  # 6 decimals
  r <- row_of("level")
  expect_lt(abs(as.numeric(r[2]) - f$par[1]), 1e-6)
  expect_false(any(grepl("Cycle gains", lines)))
  # two seasonalities: one parameter each, season1 the shorter period's
  z <- log(electricity_Spain$demand[1:(24 * 7 * 4)])
  f2 <- ets(z, model = "NT", harmonics = c(168, 84, 24, 12), seasonal_periods = c(168, 24), h = 24, boxcox = "none")
  expect_length(f2$par, 3)
  expect_identical(f2$seasonal_periods, c(24, 168))
  expect_match(f2$table, "\nseason2 ")
})

test_that("trigonometric types: default method is EML, whatever the seasonal periods", {
  y <- log(box_jenkins_airpas)
  f <- ets(y, model = "NT", harmonics = c(12, 6, 4, 2), boxcox = "none", seasonal_periods = c(4, 12))
  expect_match(f$table, "Estimation method: exact", fixed = TRUE)
  expect_length(f$par, 3)                            # level, season1 (4: 4, 2), season2 (12: 12, 6)
  fc <- ets(y, model = "NT", harmonics = harmonics12, boxcox = "none", method = "CML")
  expect_match(fc$table, "Estimation method: conditional", fixed = TRUE)
  # method = "NONE" at the CML estimates gives the same (conditional) forecasts
  fn <- ets(y, model = "NT", harmonics = harmonics12, boxcox = "none", method = "NONE", par0 = fc$par)
  expect_equal(as.numeric(fn$py), as.numeric(fc$py), tolerance = 1e-8)
  # bounds = "none": the seasonal parameters are free either way
  fb <- ets(y, model = "NT", harmonics = harmonics12, boxcox = "none", bounds = "none")
  expect_true(all(is.finite(fb$par)))
})

test_that("trigonometric types with Box-Cox transforms", {
  y <- box_jenkins_airpas
  ly <- ets(log(y), model = "NT", harmonics = harmonics12, boxcox = "none")
  # fixed lambda 0 = the fit on logs, forecasts back on the original scale
  f0 <- ets(y, model = "NT", harmonics = harmonics12, boxcox = "fixed", boxcox_lambda = 0)
  expect_equal(f0$par, ly$par)
  expect_equal(as.numeric(f0$py), exp(as.numeric(ly$py)))
  expect_match(f0$table, "Box-Cox lambda: 0.0000", fixed = TRUE)
  # Guerrero: the seasonal period
  lam <- guerrero_lambda(as.numeric(y), 12)
  fa <- ets(y, model = "NT", harmonics = harmonics12)            # default boxcox = "auto"
  expect_equal(fa$boxcox_lambda, lam)
  fn <- ets(as.numeric(y), model = "NT", harmonics = harmonics12, seasonal_periods = 12)
  expect_equal(fn$boxcox_lambda, lam)
  expect_equal(fn$par, fa$par)
  # log/level test: logs for the airline data
  fl <- ets(y, model = "NT", harmonics = harmonics12, boxcox = "loglevel")
  expect_identical(fl$boxcox_lambda, 0)
  expect_equal(fl$par, ly$par)
})

test_that("trigonometric types with inputs", {
  y <- as.numeric(log(box_jenkins_airpas))
  x <- c(rep(0, 70), rep(1, 74))
  f <- ets(y + 0.3 * x, u = c(x, rep(1, 12)), model = c("NT", "(w0)"), harmonics = harmonics12,
           seasonal_periods = 12, boxcox = "none")
  expect_identical(model_line(f), "NT{12,6,4,3,2.4,2} + inputs")
  expect_lt(abs(f$par[length(f$par)] - 0.3), 0.1)
  # the same model as NA with the same input (without bounds, which differ:
  # NT's level is NA's plus season1/12)
  fn <- ets(y + 0.3 * x, u = c(x, rep(1, 12)), model = c("NT", "(w0)"), harmonics = harmonics12,
            seasonal_periods = 12, boxcox = "none", bounds = "none")
  fa <- ets(y + 0.3 * x, u = c(x, rep(1, 12)), model = c("NA", "(w0)"), seasonal_periods = 12, boxcox = "none",
            bounds = "none")
  expect_equal(fn$obj, fa$obj, tolerance = 1e-6)
  expect_equal(fn$par[3], fa$par[3], tolerance = 1e-3)
  expect_length(f$py, 12)                            # horizon = rows of future inputs
  expect_error(ets(y, u = x, model = "NT", harmonics = harmonics12, seasonal_periods = 12), "one element per column")
})

test_that("trigonometric types with outlier detection", {
  y <- as.numeric(log(box_jenkins_airpas))
  y[100:144] <- y[100:144] + 0.3
  f <- ets(y, model = "NT", harmonics = harmonics12, seasonal_periods = 12, outlier = 3.5, boxcox = "none")
  expect_identical(model_line(f), "NT{12,6,4,3,2.4,2} + outliers")
  shift <- regmatches(f$table, regexpr("(?<=\nLS100)\\s+[-0-9.]+", f$table, perl = TRUE))
  expect_equal(as.numeric(shift), 0.3, tolerance = 0.1)
  expect_identical(f$outlier[1], 3.5)
})

test_that("trigonometric types with ARMA errors", {
  y <- log(box_jenkins_airpas)
  f <- ets(y, model = "NT", harmonics = c(12, 6), arma = c(1, 0), boxcox = "none")
  expect_identical(model_line(f), "NT{12,6} + ARMA(1,0)")
  expect_identical(unname(f$arma), c(1L, 0L))
  expect_length(f$par, 1 + 1 + 1)
  m <- model_ets(as.numeric(y), model = "NT", cycles = c(12, 6), harmonics_of = 12, arma = c(1, 0), h = 12)
  expect_equal(f$par, m$par)
  # identified orders: the shortest cycle (2) sets the largest order, min(max(2, 2 - 4), 6)
  fa <- ets(y, model = "AT", harmonics = harmonics12, arma = "auto", boxcox = "none")
  expect_identical(fa$arma_identification$max_order, 2L)
  expect_identical(ets(y, model = "AT", harmonics = c(24, 12), seasonal_periods = 24, arma = "auto",
                       boxcox = "none")$arma_identification$max_order, 6L)
  expect_identical(ets(y, model = "AT", harmonics = c(24, 12), seasonal_periods = 24, arma = "auto", arma_max = 1,
                       boxcox = "none")$arma_identification$max_order, 1L)
})

test_that("trigonometric types with missing values", {
  y <- as.numeric(log(box_jenkins_airpas))
  gaps <- c(50:53, 100)
  yg <- y
  yg[gaps] <- NA
  f <- ets(yg, model = "NT", harmonics = harmonics12, seasonal_periods = 12, boxcox = "none")
  expect_true(all(is.finite(f$py)) && all(is.finite(f$stdpy)))
  expect_true(all(is.finite(f$y0[gaps])))
  # largest error 0.13 (log scale)
  expect_lt(max(abs(f$y0[gaps] - y[gaps])), 0.15)
  expect_true(all(is.na(f$y[gaps])))
  # the gaps filled as by the same model in its standard form (NA, no bounds)
  fn <- ets(yg, model = "NT", harmonics = harmonics12, seasonal_periods = 12, boxcox = "none", bounds = "none")
  fa <- ets(yg, model = "NA", seasonal_periods = 12, boxcox = "none", bounds = "none")
  expect_equal(fn$y0[gaps], fa$y0[gaps], tolerance = 1e-4)
})

test_that("trigonometric types: argument validation in ets()", {
  y <- log(box_jenkins_airpas)
  expect_error(ets(y, model = "AA", harmonics = 12), "only for trigonometric")
  expect_error(ets(y, model = "AA", harmonics = "auto"), "only for trigonometric")
  expect_error(ets(y, model = "AT12", harmonics = 12), "no digits")
  expect_error(ets(y, harmonics = c(12, 12)), "repeated")                # automatic selection too
  expect_error(ets(y, model = "AT", harmonics = c(12, 1.5)), "at least 2")
  expect_error(ets(y, model = "AT", harmonics = c(12, NA)), "at least 2")
  expect_error(ets(y, model = "AT", harmonics = "12"), "at least 2")
  expect_error(ets(y, model = "AT", harmonics = c(12, 12)), "repeated")
  # the cycles need the seasonal periods (none for a plain vector), and must
  # be harmonics of them
  expect_error(ets(as.numeric(y), model = "AT"), "give seasonal_periods")
  expect_error(ets(as.numeric(y), model = "AT", harmonics = c(12, 6)), "give seasonal_periods")
  expect_error(ets(as.numeric(y), harmonics = "auto"), "give seasonal_periods")
  expect_error(ets(y, model = "NT", harmonics = 5), "not a harmonic")
  expect_error(ets(y, model = "AT", seasonal_periods = c(12, 1.5)), "at least 2")
  expect_error(ets(y, model = "AT", seasonal_periods = c(12, 12)), "repeated")
  expect_error(ets(y, model = "AT", harmonics = "auto", par0 = c(0.5, 0.1)), "par0")
  # the other types keep harmonics empty
  expect_identical(ets(y, model = "AA", boxcox = "none")$harmonics, numeric(0))
  expect_null(ets(y, model = "AA", boxcox = "none")$harmonic_selection)
  # standard seasonality rounds a period that is not a whole number
  expect_warning(f <- ets(as.numeric(y), model = "AA", seasonal_periods = 12.2, boxcox = "none"),
                 "rounded to 12")
  expect_identical(f$seasonal_periods, 12L)
})

test_that("trigonometric fits stay invertible (strong invertibility penalty)", {
  z <- log(electricity_Spain$demand[1:(24 * 7 * 8)])
  f <- model_ets(z, model = "NT", cycles = 24, harmonics_of = 24, h = NULL)
  m <- model_tf(z, model = model_line(f), method = "NONE", par0 = f$par, h = NULL)
  r <- Mod(polyroot(as.numeric(m$polysnum[[1]]$num)))
  expect_gt(min(r), 1)
})

test_that("the trigonometric reduced form does not depend on the order of the cycles", {
  # Theta and the differencing operator multiply out every cycle's
  # 1-2cB+B^2; for nearby hourly frequencies the partial products have
  # coefficients orders of magnitude above the result's. Multiplied in
  # plain double, the exact likelihood at the same parameters changed with
  # the order of the cycles (by 186 in -2 log L for 21 hourly cycles); in
  # double-double the orders agree to rounding.
  z <- electricity_Spain$demand[1:2304] / 1000
  at_par <- function(cyc, par) {
    model_ets(z, model = "NT", cycles = cyc, harmonics_of = c(168, 24), method = "NONE", par0 = par,
              bounds = "none", components = FALSE, exact_criteria = TRUE, h = 1)$AICc
  }
  cyc1 <- c(168, 84, 56, 24 / (1:12))
  expect_equal(at_par(rev(cyc1), c(0.7, 0.5, 0.3)), at_par(cyc1, c(0.7, 0.5, 0.3)), tolerance = 1e-9)
  # every candidate of {168, 24}: 168/k, k = 1..6, and 24/k, k = 1..12; the
  # reduced forms agree to 1e-24 (at a point with an MA root inside the
  # circle, 0.9967, the exact likelihood itself is too ill-conditioned to
  # agree: 5e-3 in AICc)
  cyc2 <- c(24 / (1:12), 168 / (1:6))
  o <- order(cyc2, decreasing = TRUE)
  expect_equal(at_par(cyc2[o], c(0.7, 0.5, 0.3)), at_par(cyc2, c(0.7, 0.5, 0.3)), tolerance = 1e-7)
  polys <- function(cyc) {
    f <- model_ets(z, model = "NT", cycles = cyc, harmonics_of = c(168, 24), method = "NONE", par0 = c(0.4, 0.6, 0.2),
                   bounds = "none", components = FALSE, h = 1)
    m <- model_tf(z, model = model_line(f), method = "NONE", par0 = c(0.4, 0.6, 0.2), h = NULL)
    c(as.numeric(m$polysnum[[1]]$num), as.numeric(m$polysnum[[1]]$den))
  }
  expect_equal(polys(cyc2[o]), polys(cyc2), tolerance = 1e-12)
})

# ---- the decomposition ----

# Reference decomposition, by brute force: the innovations recursions of a
# trigonometric type in plain R (two rotating states per cycle, one at
# p = 2, s_{j,t-1} in the prediction; cycle j's component s_{j,t-1} +
# g_{j,1} d_t), the seed and the errors at the missing observations by dense
# least squares on columns built from unit impulses. With ARMA errors the
# least squares are on the innovations (see test-modelETS.R's reference).
# `seasons`: the cycles summed by seasonality (`fund`), columns season<i>.
ref_trig_decomposition <- function(y, code, es, cyc, g, fund, ar = numeric(0), ma = numeric(0)) {
  n <- length(y); obs <- !is.na(y)
  trend <- substr(code, 1, 1) != "N"
  alpha <- es[1]; beta <- if (trend) es[2] else 0
  phi <- if (substr(code, 1, 1) == "D") es[3] else if (trend) 1 else 0
  J <- length(cyc); nst <- ifelse(cyc == 2, 1, 2)
  np <- 1 + trend + sum(nst)
  run <- function(x0, emiss, data) {
    l <- x0[1]; b <- if (trend) x0[2] else 0
    i <- 1 + trend
    S <- matrix(0, J, 2)
    for (j in seq_len(J)) {
      S[j, 1] <- x0[i + 1]
      if (nst[j] == 2) S[j, 2] <- x0[i + 2]
      i <- i + nst[j]
    }
    e <- numeric(n); comp <- matrix(0, n, J); lev <- numeric(n); slo <- numeric(n)
    dh <- numeric(length(ar)); ah <- numeric(length(ma)); k <- 0
    for (t in seq_len(n)) {
      pred <- l + phi * b + sum(S[, 1])
      mem <- sum(ar * dh) + sum(ma * ah)
      if (obs[t]) {
        dt <- (if (data) y[t] else 0) - pred; et <- dt - mem; e[t] <- et
      } else {
        k <- k + 1; et <- emiss[k]; dt <- et + mem
      }
      l <- l + phi * b + alpha * dt
      if (trend) b <- phi * b + beta * dt
      for (j in seq_len(J)) {
        lam <- 2 * pi / cyc[j]
        comp[t, j] <- S[j, 1] + g[[j]][1] * dt
        if (nst[j] == 1) {
          S[j, 1] <- -S[j, 1] + g[[j]][1] * dt
        } else {
          S[j, ] <- c(cos(lam) * S[j, 1] + sin(lam) * S[j, 2] + g[[j]][1] * dt,
                      -sin(lam) * S[j, 1] + cos(lam) * S[j, 2] + g[[j]][2] * dt)
        }
      }
      if (length(ar)) dh <- c(dt, dh)[seq_along(ar)]
      if (length(ma)) ah <- c(et, ah)[seq_along(ma)]
      lev[t] <- l
      slo[t] <- b
    }
    list(e = e[obs], comp = comp, level = lev, slope = slo)
  }
  M <- sum(!obs)
  c0 <- run(numeric(np), numeric(M), TRUE)$e
  unit <- function(j, len) replace(numeric(len), j, 1)
  Z <- vapply(seq_len(np), function(j) run(unit(j, np), numeric(M), FALSE)$e, numeric(sum(obs)))
  W <- if (M > 0) vapply(seq_len(M), function(j) run(numeric(np), unit(j, M), FALSE)$e, numeric(sum(obs)))
  X <- rbind(cbind(Z, W), cbind(matrix(0, M, np), diag(1, M)))
  coef <- qr.coef(qr(X), -c(c0, numeric(M)))
  coef[is.na(coef)] <- 0
  r <- run(coef[seq_len(np)], coef[np + seq_len(M)], TRUE)
  s <- season_of(cyc, fund)
  idx <- sort(unique(s))
  seasons <- vapply(idx, function(i) rowSums(r$comp[, s == i, drop = FALSE]), numeric(n))
  colnames(seasons) <- paste0("season", idx)
  list(level = r$level, slope = if (trend) r$slope, cycles = r$comp, seasons = seasons,
       irregular = ifelse(obs, y - r$level - rowSums(r$comp), NA))
}

test_that("the trigonometric decomposition is the least-squares one over the seed and the missing errors", {
  y <- log(as.numeric(AirPassengers))
  yg <- y
  yg[c(1:2, 30, 60:64, 101, 140, 144)] <- NA
  cases <- list(
    list(code = "NT", es = 0.4, cyc = c(12, 6, 2.4, 2), fund = 12, gam = 0.3),
    list(code = "AT", es = c(0.4, 0.02), cyc = c(12, 6), fund = 12, gam = 0.4),
    list(code = "DT", es = c(0.4, 0.05, 0.9), cyc = c(7.5, 12), fund = c(7.5, 12), gam = c(0.2, 0.3))
  )
  armas <- list(list(ar = numeric(0), ma = numeric(0)), list(ar = c(0.5, -0.2), ma = 0.3))
  for (cs in cases) for (yy in list(y, yg)) for (am in armas) {
    # par: ES, seasonal, then ma, then ar
    f <- model_ets(yy, model = cs$code, cycles = cs$cyc, harmonics_of = cs$fund, method = "NONE",
                   par0 = c(cs$es, cs$gam, am$ma, am$ar), bounds = "none", h = NULL,
                   arma = c(length(am$ar), length(am$ma)))
    ref <- ref_trig_decomposition(yy, cs$code, cs$es, cs$cyc, trig_gains(cs$cyc, cs$fund, cs$gam), cs$fund,
                                  ar = am$ar, ma = am$ma)
    sn <- colnames(ref$seasons)
    lbl <- paste(cs$code, length(am$ar))
    trend <- cs$code != "NT"
    # one seasonal column per seasonality, the sum of its harmonics
    expect_identical(colnames(f$comp), c("level", if (trend) "slope", sn, "irregular"))
    expect_identical(sn, paste0("season", seq_along(cs$fund)))
    # every component is identified (no convention), so column by column
    expect_equal(unname(f$comp[, "level"]), ref$level, tolerance = 1e-8, label = lbl)
    if (trend) expect_equal(unname(f$comp[, "slope"]), ref$slope, tolerance = 1e-8, label = lbl)
    expect_equal(unname(f$comp[, sn, drop = FALSE]), unname(ref$seasons), tolerance = 1e-8, label = lbl)
    expect_equal(unname(f$comp[, "irregular"]), ref$irregular, tolerance = 1e-8, label = lbl)
    expect_equal(which(is.na(f$comp[, "irregular"])), which(is.na(yy)))
    # the components but the slope (a state) add up to the series where it is observed
    obs <- !is.na(yy)
    expect_equal(unname(rowSums(f$comp[obs, colnames(f$comp) != "slope"])), yy[obs], tolerance = 1e-10)
  }

  # many missing values (the conjugate-gradient path), with ARMA errors
  set.seed(5)
  n <- 300
  z <- 10 + sin(2 * pi * (1:n) / 4) + cos(2 * pi * (1:n) / 10) + cumsum(rnorm(n, sd = 0.1)) + rnorm(n, sd = 0.3)
  z[sample(n, 90)] <- NA
  z[1:3] <- NA
  gam <- c(0.3, 0.4)                                     # 4's (cycles 4, 2), 10's
  f <- model_ets(z, model = "DT", cycles = c(4, 10, 2), harmonics_of = c(10, 4), method = "NONE",
                 par0 = c(0.3, 0.02, 0.9, gam, 0.3, 0.5), bounds = "none", h = NULL, arma = c(1, 1))
  ref <- ref_trig_decomposition(z, "DT", c(0.3, 0.02, 0.9), c(4, 10, 2), trig_gains(c(4, 10, 2), c(4, 10), gam),
                                c(10, 4), ar = 0.5, ma = 0.3)
  expect_identical(colnames(f$comp), c("level", "slope", "season1", "season2", "irregular"))
  expect_equal(unname(f$comp[, "level"]), ref$level, tolerance = 1e-7)
  expect_equal(unname(f$comp[, "slope"]), ref$slope, tolerance = 1e-7)
  # season1 is 4's (cycles 4 and 2), season2 10's
  expect_equal(unname(f$comp[, "season1"]), ref$cycles[, 1] + ref$cycles[, 3], tolerance = 1e-7)
  expect_equal(unname(f$comp[, "season2"]), ref$cycles[, 2], tolerance = 1e-7)
  expect_equal(unname(f$comp[, "irregular"]), ref$irregular, tolerance = 1e-7)
})

test_that("trigonometric decomposition through ets() and components()", {
  y <- box_jenkins_airpas
  # Box-Cox: comp on the transformed scale, where it adds up to log(y); on
  # request taken back to the original scale, where it adds up to y
  f <- ets(y, model = "AT", harmonics = harmonics12, boxcox = "fixed", boxcox_lambda = 0, fast = FALSE)
  expect_identical(colnames(f$comp), c("level", "slope", "season1", "irregular"))
  expect_equal(unname(rowSums(f$comp[, -2])), as.numeric(log(y)), tolerance = 1e-10)
  fo <- components(f, scale = "original")
  expect_equal(unname(rowSums(fo[, -2])), as.numeric(y), tolerance = 1e-10)
  # a fast fit decomposed afterwards gives the same
  f0 <- ets(y, model = "AT", harmonics = harmonics12, boxcox = "fixed", boxcox_lambda = 0)
  expect_null(f0$comp)
  expect_equal(components(f0), f$comp)
  expect_equal(components(f0, scale = "original"), fo)
  # the six harmonics add up to a seasonal pattern with mean ~0 over a year
  # (on the log scale: level * (exp(seasonal) - 1) on the original one)
  expect_lt(abs(mean(f$comp[13:144, "season1"])), 0.02)
  seas <- log1p(fo[, "season1"] / fo[, "level"])
  expect_equal(seas, f$comp[, "season1"], tolerance = 1e-8)
  # inputs: their contribution is a column of its own, not in the cycles
  ly <- as.numeric(log(y))
  x <- c(rep(0, 70), rep(1, 74))
  fi <- ets(ly + 0.3 * x, u = c(x, rep(1, 12)), model = c("NT", "(w0)"), harmonics = harmonics12,
            seasonal_periods = 12, boxcox = "none", fast = FALSE)
  expect_identical(colnames(fi$comp), c("level", "season1", "irregular", "input1"))
  expect_equal(unname(fi$comp[, "input1"]), fi$par[length(fi$par)] * x, tolerance = 1e-8)
  expect_equal(unname(rowSums(fi$comp)), ly + 0.3 * x, tolerance = 1e-10)
  expect_equal(components(ets(ly + 0.3 * x, u = c(x, rep(1, 12)), model = c("NT", "(w0)"), harmonics = harmonics12,
                              seasonal_periods = 12, boxcox = "none")), fi$comp)
  # ARMA errors and gaps
  yg <- ly
  yg[c(50:53, 100)] <- NA
  fa <- ets(yg, model = "NT", harmonics = c(12, 6), seasonal_periods = 12, arma = c(1, 0), boxcox = "none",
            fast = FALSE)
  expect_true(all(is.na(fa$comp[c(50:53, 100), "irregular"])))
  expect_true(all(is.finite(fa$comp[, "level"])))
  expect_equal(components(ets(yg, model = "NT", harmonics = c(12, 6), seasonal_periods = 12, arma = c(1, 0),
                              boxcox = "none")), fa$comp)
})

# ---- automatic type selection with trigonometric seasonality ----

test_that("automatic selection with harmonics: NN/AN/DN against NT/AT/DT, by EML's exact criteria on the common sample", {
  y <- log(box_jenkins_airpas)
  f <- ets(y, harmonics = harmonics12, boxcox = "none")
  codes <- vapply(f$auto$tried, `[[`, "", "code")
  expect_identical(codes, c("NN", "AN", "DN", "NT", "AT", "DT"))
  expect_true(all(vapply(f$auto$tried, `[[`, TRUE, "ok")))
  infoN <- vapply(f$auto$tried, `[[`, 0, "info_n")
  expect_true(all(infoN == infoN[1]))                       # common sample size
  scores <- vapply(f$auto$tried, `[[`, 0, "score")
  expect_identical(codes[which.min(scores)], f$auto$best_code)
  expect_true(ets_is_trig(f$auto$best_code))
  expect_identical(f$auto$label, paste0(f$auto$best_code, "{12,6,4,3,2.4,2}"))
  expect_identical(model_line(f), f$auto$label)
  expect_identical(f$es_type, f$auto$best_code)
  expect_identical(f$harmonics, harmonics12)
  expect_identical(f$seasonal_periods, 12)
  expect_match(f$table, "Estimation method: exact", fixed = TRUE)   # the final fit, EML by default
  # the final fit is the given type's fit (from the winner's estimates
  # instead of the default seeds: the same optimum to the optimizer's
  # tolerance)
  g <- ets(y, model = f$auto$best_code, harmonics = harmonics12, boxcox = "none")
  expect_equal(f$AICc, g$AICc, tolerance = 1e-6)
  expect_equal(as.numeric(f$py), as.numeric(g$py), tolerance = 1e-4)
  # each candidate's score is its EML fit's exact criterion on the common
  # sample, the cycles' 11 initial states counted
  at <- f$auto$tried[[5]]
  r <- model_ets(as.numeric(y), model = "AT", cycles = harmonics12, harmonics_of = 12, method = "NONE", par0 = at$par,
                 exact_criteria = TRUE, info_criterion_ref_n = at$info_n)
  k <- length(at$par) + n_states(harmonics12); n <- at$info_n
  expect_equal(at$aicc, r$AIC + 2 * k / n + 2 * k * (k + 1) / (n * (n - k - 1)), tolerance = 1e-8)

  f2 <- ets(y, harmonics = c(12, 6), boxcox = "none")
  expect_true(ets_is_trig(f2$auto$best_code))
  expect_identical(f2$harmonics, c(12, 6))

  # without seasonality the non-seasonal types win
  set.seed(1)
  rw <- cumsum(rnorm(144, sd = 0.05)) + 5
  f3 <- ets(rw, harmonics = c(12, 6), seasonal_periods = 12, boxcox = "none")
  expect_identical(f3$auto$best_code, "NN")
  expect_identical(f3$harmonics, numeric(0))
  expect_identical(model_line(f3), "NN")
})

test_that("automatic selection with periods: Box-Cox, ARMA, outliers, inputs, decomposition", {
  y <- box_jenkins_airpas
  # Guerrero with the series' period
  fb <- ets(y, harmonics = harmonics12)
  expect_equal(fb$boxcox_lambda, guerrero_lambda(as.numeric(y), 12))
  expect_true(ets_is_trig(fb$auto$best_code))
  ly <- log(y)
  # ARMA identification on the winner, the largest order from the shortest cycle
  fa <- ets(ly, harmonics = harmonics12, arma = "auto", boxcox = "none")
  expect_true(ets_is_trig(fa$auto$best_code))
  expect_identical(fa$arma_identification$max_order, 2L)
  # outliers: the selected type refitted with detection
  yo <- as.numeric(ly)
  yo[100:144] <- yo[100:144] + 0.3
  fo <- ets(yo, harmonics = harmonics12, seasonal_periods = 12, outlier = 3.5, boxcox = "none")
  expect_identical(fo$es_type, fo$auto$best_code)
  expect_match(model_line(fo), "+ outliers", fixed = TRUE)
  # fixed inputs in every candidate
  x <- c(rep(0, 70), rep(1, 74))
  fi <- ets(as.numeric(ly) + 0.3 * x, u = c(x, rep(1, 12)), model = c(NA, "(w0)"), harmonics = harmonics12,
            seasonal_periods = 12, boxcox = "none")
  expect_true(ets_is_trig(fi$auto$best_code))
  expect_equal(fi$par[length(fi$par)], 0.3, tolerance = 0.1)
  # the decomposition of the winner
  fd <- ets(ly, harmonics = harmonics12, boxcox = "none", fast = FALSE)
  expect_identical(colnames(fd$comp), c("level", if (fd$es_type != "NT") "slope", "season1", "irregular"))
  expect_equal(components(ets(ly, harmonics = harmonics12, boxcox = "none")), fd$comp)
})

# ---- selected cycles: harmonics = "auto" ----

# The stopping rule of the cycle selection: three failures in a row of a
# seasonality end its search only, so none of its harmonics is tried after
# them (the other seasonalities' still are).
failures_end_season_only <- function(s) {
  season <- season_of(s$tried, s$fundamentals)
  run <- integer(length(s$fundamentals))
  for (i in seq_along(s$tried)) {
    if (run[season[i]] >= 3) return(FALSE)
    run[season[i]] <- if (s$accepted[i]) 0L else run[season[i]] + 1L
  }
  TRUE
}

test_that("the candidate cycles are the harmonics of each seasonal period above the next shorter one", {
  y <- log(box_jenkins_airpas)
  # 4: 4, 2; 12: 12, 6 (12/3 = 4 is not above 4)
  f <- ets(y, model = "NT", seasonal_periods = c(12, 4), boxcox = "none")
  s <- f$harmonic_selection
  expect_setequal(s$candidates, c(4, 2, 12, 6))
  expect_identical(s$fundamentals, c(4, 12))
  # every seasonal period's fundamental is in, fitted together first and kept
  expect_setequal(s$tried[1:2], c(4, 12))
  expect_true(all(s$accepted[1:2]))
  expect_identical(s$scores[1], s$scores[2])
  expect_true(all(c(12, 4) %in% f$harmonics))
  expect_true(failures_end_season_only(s))
  # a real period: 52.18/k, k = 1..26
  expect_equal(tsengine_harmonicCandidates_cpp(52.18), 52.18 / (1:26))
  expect_equal(tsengine_harmonicCandidates_cpp(c(168, 24)), c(24 / (1:12), 168 / (1:6)))
  expect_equal(tsengine_harmonicCandidates_cpp(c(168, 40)), c(40 / (1:20), 168 / (1:4)))
  expect_equal(tsengine_harmonicCandidates_cpp(c(365.25, 7)), c(7 / (1:3), 365.25 / (1:52)))
})

test_that("harmonics = \"auto\" screens, then adds cycles while the exact criterion improves", {
  y <- log(box_jenkins_airpas)
  f <- ets(y, model = "NT", boxcox = "none")                 # a trigonometric code: "auto" by default
  g <- ets(y, model = "NT", harmonics = "auto", boxcox = "none")
  expect_equal(f$par, g$par)
  s <- f$harmonic_selection
  expect_identical(names(s), c("fundamentals", "candidates", "p_values", "tried", "tried_p_values", "accepted", "scores", "selected"))
  expect_identical(s$fundamentals, 12)
  expect_false(is.unsorted(s$p_values))                      # candidates by first-screening p-value
  expect_setequal(s$candidates, 12 / (1:6))
  # the fundamental first, always kept; then the strongest of the rest
  expect_identical(s$tried[1], 12)
  expect_true(s$accepted[1])
  expect_identical(s$tried[2], setdiff(s$candidates, 12)[1])
  expect_true(all(s$tried_p_values[-1] < 0.05))              # only significant candidates tried
  expect_false(anyDuplicated(s$tried) > 0)
  expect_true(failures_end_season_only(s))
  # each kept cycle improved the criterion (on the larger model's sample)
  expect_identical(s$selected, sort(s$tried[s$accepted], decreasing = TRUE))
  expect_identical(f$harmonics, s$selected)                  # fitted by decreasing period
  expect_length(f$par, 2)                                    # one seasonal parameter, whatever the cycles
  expect_identical(model_line(f), ets_display_label("NT", s$selected))
  expect_false(grepl("Cycles selected", f$table, fixed = TRUE))   # the selection is not in the table
  # the final fit is the given cycles' fit (from the selection's estimates)
  h <- ets(y, model = "NT", harmonics = s$selected, boxcox = "none")
  expect_equal(f$par, h$par, tolerance = 1e-3)
  expect_equal(f$AICc, h$AICc, tolerance = 1e-6)
  expect_identical(f$seasonal_periods, 12)
})

test_that("harmonics = \"auto\" with missing values, ARMA errors, outliers and the decomposition", {
  y <- as.numeric(log(box_jenkins_airpas))
  yg <- y
  yg[c(50:53, 100)] <- NA
  f <- ets(yg, model = "AT", seasonal_periods = 12, boxcox = "none")
  expect_true(length(f$harmonics) >= 2)
  expect_true(all(is.finite(f$py)))
  expect_equal(components(f), ets(yg, model = "AT", seasonal_periods = 12, boxcox = "none", fast = FALSE)$comp)
  fa <- ets(y, model = "NT", seasonal_periods = 12, arma = "auto", boxcox = "none")
  expect_false(is.null(fa$arma_identification))
  expect_identical(fa$harmonics, fa$harmonic_selection$selected)
  yo <- y
  yo[100:144] <- yo[100:144] + 0.3
  fo <- ets(yo, model = "NT", seasonal_periods = 12, outlier = 3.5, boxcox = "none")
  expect_match(model_line(fo), "+ outliers", fixed = TRUE)
})

test_that("automatic selection with harmonics = \"auto\": trend first, then the cycles, then all six types", {
  y <- log(box_jenkins_airpas)
  f <- ets(y, harmonics = "auto", boxcox = "none")
  codes <- vapply(f$auto$tried, `[[`, "", "code")
  expect_identical(codes, c("NN", "AN", "DN", "NT", "AT", "DT"))
  infoN <- vapply(f$auto$tried, `[[`, 0, "info_n")
  expect_true(all(infoN == infoN[1]))                       # common sample size
  expect_true(ets_is_trig(f$auto$best_code))
  expect_identical(f$harmonics, f$harmonic_selection$selected)
  expect_identical(f$auto$label, ets_display_label(f$auto$best_code, f$harmonics))
  expect_match(f$table, "Estimation method: exact", fixed = TRUE)
})
