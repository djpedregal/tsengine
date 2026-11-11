# The exact likelihood of the trigonometric types NT/AT in factored form
# (factoredExact in the C++ core): the same values as Durbin-Levinson where
# that is reliable, and fits, criteria and forecasts with many clustered
# cycles, where the multiplied-out polynomials lose the likelihood.

harmonics12 <- c(12, 6, 4, 3, 2.4, 2)

# NT's reduced form multiplied out (fine for a few well-separated cycles):
# Theta = N prod D_j + sum_j C_j T prod_{k != j} D_k over T prod D_j, the
# gains (2/m) season (cos, -sin), -season/m at period 2
nt_expanded <- function(level, cyc, m, season) {
  pmul <- function(a, b) {
    r <- numeric(length(a) + length(b) - 1)
    for (i in seq_along(a)) r[i:(i + length(b) - 1)] <- r[i:(i + length(b) - 1)] + a[i] * b
    r
  }
  padd <- function(a, b) {
    n <- max(length(a), length(b))
    c(a, rep(0, n - length(a))) + c(b, rep(0, n - length(b)))
  }
  N <- c(1, level - 1); T <- c(1, -1)
  D <- lapply(cyc, function(p) if (p == 2) c(1, 1) else c(1, -2 * cos(2 * pi / p), 1))
  C <- lapply(seq_along(cyc), function(j) {
    p <- cyc[j]
    if (p == 2) return(c(0, -season[j] / m[j]))
    c0 <- cos(2 * pi / p); s0 <- sin(2 * pi / p)
    a1 <- 2 * c0 / m[j] * season[j]; a2 <- -2 * s0 / m[j] * season[j]
    c(0, a1, s0 * a2 - c0 * a1)
  })
  num <- pmul(N, Reduce(pmul, D, 1))
  for (j in seq_along(D)) num <- padd(num, pmul(pmul(C[[j]], T), Reduce(pmul, D[-j], 1)))
  list(num = num, den = pmul(T, Reduce(pmul, D, 1)))
}

test_that("factored likelihood = Durbin-Levinson's where that is reliable; NT with all harmonics = NA", {
  y <- as.numeric(log(box_jenkins_airpas))
  for (pt in list(c(0.6, 0.2), c(0.3, 0.5), c(0.9, 0.05))) {
    rf <- nt_expanded(pt[1], harmonics12, rep(12, 6), rep(pt[2], 6))
    d <- length(rf$den) - 1
    w <- as.numeric(stats::filter(y, rf$den, sides = 1, method = "convolution"))[(d + 1):length(y)]
    M <- length(w)
    dl <- tsengine_armaExact_cpp(w, rf$num, 1, 0L)$obj_levinson
    # the exact criterion over the whole sample (no parameters counted) is
    # log(S/M) + log det Gamma / M = (obj - M) / M
    sn <- model_ets(y, model = "NT", harmonics_of = 12, cycles = harmonics12, method = "NONE", par0 = pt, h = 1,
                    exact_criteria = TRUE)
    expect_equal(sn$AICc, (dl - M) / M, tolerance = 1e-9)
  }
  # NT(level, season1) with every harmonic of 12 is NA(level - season1/12,
  # season1): the same estimates and forecasts (the criteria differ by a
  # constant: NA's reduced form carries a common (1-B) and one term fewer)
  fa <- ets(y, model = "NA", seasonal_periods = 12, boxcox = "none", bounds = "none", h = 12)
  pn <- c(fa$par[1] + fa$par[2] / 12, fa$par[2])
  fn <- ets(y, model = "NT", seasonal_periods = 12, harmonics = harmonics12, boxcox = "none", bounds = "none", h = 12)
  expect_equal(fn$par, pn, tolerance = 1e-4)
  expect_equal(as.numeric(fn$py), as.numeric(fa$py), tolerance = 1e-5)
  # psi weights (the scale differs: NT's is the exact S/M, NA's the
  # conditional residuals' variance)
  expect_equal(as.numeric(fn$stdpy / fn$stdpy[1]), as.numeric(fa$stdpy / fa$stdpy[1]), tolerance = 1e-6)
})

test_that("clustered hourly cycles: fits converge, criteria on a window are continuous", {
  z <- log(electricity_Spain$demand[1:(24 * 7 * 6)])
  H <- c(168 / (1:3), 24 / (1:6))
  nn <- ets(z, model = "NN", boxcox = "none", h = 24)
  for (type in c("NT", "AT")) {
    f <- ets(z, model = type, seasonal_periods = c(168, 24), harmonics = H, boxcox = "none", h = 24)
    expect_false(f$convergence %in% c("non-convergence", "max iterations", "max function evaluations"))
    expect_lt(f$AICc, nn$AICc - 0.5)
    expect_true(all(is.finite(f$py)))
    expect_true(all(diff(as.numeric(f$stdpy)) > 0))
  }
  # criteria on the last 988, 985, 900 of the 989 terms (prefixes of 1 and 4
  # terms directly, of 89 factored), against a separate R implementation at
  # these parameters (2026-11-10: the factored method on the whole sample
  # and on the 89-term prefix as a separate sample; the 1- and 4-term
  # prefixes by their Toeplitz covariance, from Theta's coefficients by an
  # FFT of its values on the unit circle); the multiplied-out forms gave
  # values off by hundreds here
  par <- c(0.6042989, -0.0005024112, 11.40672)
  crit <- sapply(c(0, 988, 985, 900), function(n)
    model_ets(z, model = "NT", harmonics_of = c(24, 168), cycles = H, method = "NONE", par0 = par, h = 1,
              exact_criteria = TRUE, info_criterion_ref_n = n)$AICc)
  expect_equal(crit, c(-6.677905, -6.696807, -6.742589, -6.882035), tolerance = 1e-6)
})

test_that("automatic selection with clustered hourly cycles picks a trigonometric type", {
  z <- log(electricity_Spain$demand[1:(24 * 7 * 6)])
  a <- ets(z, seasonal_periods = c(168, 24), harmonics = c(168 / (1:3), 24 / (1:6)), boxcox = "none", h = 24)
  expect_true(a$es_type %in% c("NT", "AT"))
  scores <- sapply(a$auto$tried, function(t) t$score)
  names(scores) <- sapply(a$auto$tried, function(t) t$code)
  expect_lt(min(scores[c("NT", "AT")]), min(scores[c("NN", "AN", "DN")]) - 0.3)
})

# A trigonometric type's reduced form with ARMA(p, q) errors, multiplied
# out: (Theta * ma) / (unit-root part * stationary AR part), for the
# comparison with Durbin-Levinson (DT's (1 - damp B) is the AR part)
trig_expanded <- function(type, level, slope, damp, season, ma = numeric(0), ar = numeric(0),
                          cyc = harmonics12, m = rep(12, length(harmonics12))) {
  pmul <- function(a, b) {
    r <- numeric(length(a) + length(b) - 1)
    for (i in seq_along(a)) r[i:(i + length(b) - 1)] <- r[i:(i + length(b) - 1)] + a[i] * b
    r
  }
  padd <- function(a, b) {
    n <- max(length(a), length(b))
    c(a, rep(0, n - length(a))) + c(b, rep(0, n - length(b)))
  }
  if (type == "NT") { N <- c(1, level - 1); T <- c(1, -1); unitT <- T; arT <- 1 }
  if (type == "AT") { N <- c(1, level + slope - 2, 1 - level); T <- c(1, -2, 1); unitT <- T; arT <- 1 }
  if (type == "DT") {
    N <- c(1, level + slope * damp - 1 - damp, damp * (1 - level)); T <- c(1, -1 - damp, damp)
    unitT <- c(1, -1); arT <- c(1, -damp)
  }
  D <- lapply(cyc, function(p) if (p == 2) c(1, 1) else c(1, -2 * cos(2 * pi / p), 1))
  C <- lapply(seq_along(cyc), function(j) {
    p <- cyc[j]
    if (p == 2) return(c(0, -season[j] / m[j]))
    c0 <- cos(2 * pi / p); s0 <- sin(2 * pi / p)
    a1 <- 2 * c0 / m[j] * season[j]; a2 <- -2 * s0 / m[j] * season[j]
    c(0, a1, s0 * a2 - c0 * a1)
  })
  num <- pmul(N, Reduce(pmul, D, 1))
  for (j in seq_along(D)) num <- padd(num, pmul(pmul(C[[j]], T), Reduce(pmul, D[-j], 1)))
  list(num = pmul(num, c(1, ma)), unit = pmul(unitT, Reduce(pmul, D, 1)), ar = pmul(arT, c(1, -ar)))
}

test_that("factored likelihood with an AR part (DT, ARMA errors) = Durbin-Levinson's", {
  y <- as.numeric(log(box_jenkins_airpas))
  # the exact criterion on the last n terms by Durbin-Levinson: the whole
  # differenced series minus its first terms
  dl_crit <- function(r, n = 0) {
    d <- length(r$unit) - 1
    w <- as.numeric(stats::filter(y, r$unit, sides = 1))[(d + 1):length(y)]
    M <- length(w)
    tot <- function(ww) {
      x <- tsengine_armaExact_cpp(ww, r$num, r$ar, 0L)
      k <- length(ww)
      c(x$S, x$obj_levinson - k * log(x$S / k) - k)
    }
    f <- tot(w)
    if (n == 0) return(log(f[1] / M) + f[2] / M)
    h <- tot(w[1:(M - n)])
    log((f[1] - h[1]) / n) + (f[2] - h[2]) / n
  }
  cases <- list(
    list("DT", c(0.6, 0.05, 0.9, 0.2)),
    list("DT", c(0.6, 1e-4, 0.9, 0.2)),                      # MA root next to the AR root
    list("NT", c(0.6, 0.2), ar = 0.5, ma = 0.3),             # ARMA(1,1)
    list("AT", c(0.6, 0.01, 0.2), ar = -0.4),                # ARMA(1,0): MA padded
    list("DT", c(0.6, 0.05, 0.9, 0.2), ar = 0.5, ma = 0.3),  # ARMA(1,1) on DT: AR of degree 2
    list("NT", c(0.6, 0.2), ar = c(0.5, -0.3), ma = 0.3),    # real AR(2)
    list("NT", c(0.6, 0.2), ar = c(1.2, -0.5)))              # complex AR pair
  for (cs in cases) {
    type <- cs[[1]]; pr <- cs[[2]]
    ar <- if (is.null(cs$ar)) numeric(0) else cs$ar
    ma <- if (is.null(cs$ma)) numeric(0) else cs$ma
    lev <- pr[1]; sl <- if (type != "NT") pr[2] else 0; damp <- if (type == "DT") pr[3] else 1
    r <- trig_expanded(type, lev, sl, damp, rep(pr[length(pr)], 6), ma, ar)
    par <- c(pr, ma, ar) # natural: ES, ma, ar
    for (n in c(0, 120)) {
      f <- model_ets(y, model = type, harmonics_of = 12, cycles = harmonics12, method = "NONE", par0 = par, h = 1,
                     exact_criteria = TRUE, info_criterion_ref_n = n, arma = c(length(ar), length(ma)),
                     bounds = "none")$AICc
      expect_equal(f, dl_crit(r, n), tolerance = 1e-10)
    }
  }
})

test_that("clustered hourly cycles with an AR part: the likelihood is time-reversible and smooth", {
  # the AR part's stationary prior local to the cascade's last section; the
  # earlier conditional form (w_1..w_p given z) was irreversible by up to
  # 1e-5 here, its central differences changing sign with the step
  z <- log(electricity_Spain$demand[1:(24 * 7 * 6)])
  H <- c(168 / (1:3), 24 / (1:6))
  crit <- function(series, type, par, arma)
    model_ets(series, model = type, harmonics_of = c(24, 168), cycles = H, method = "NONE", par0 = par, h = 1,
              exact_criteria = TRUE, arma = arma, bounds = "none")$AICc
  cases <- list(list("DT", c(0.6, 0.01, 0.9, 0.3, 8), c(0, 0)),
                list("DT", c(0.6, 1e-4, 0.95, 0.3, 8), c(0, 0)),   # MA root next to the AR root
                list("NT", c(0.6, 0.3, 8, 0.3, 0.8), c(1, 1)),
                list("NT", c(0.6, 0.3, 8, 1.2, -0.4), c(2, 0)))    # complex AR pair
  for (cs in cases) {
    par <- cs[[2]]
    f <- crit(z, cs[[1]], par, cs[[3]])
    expect_equal(crit(rev(z), cs[[1]], par, cs[[3]]), f, tolerance = 1e-12)
    k <- length(par)
    dd <- sapply(c(1e-3, 1e-6), function(h) {
      pp <- par; pm <- par; pp[k] <- pp[k] + h; pm[k] <- pm[k] - h
      (crit(z, cs[[1]], pp, cs[[3]]) - crit(z, cs[[1]], pm, cs[[3]])) / (2 * h)
    })
    expect_equal(dd[2], dd[1], tolerance = 1e-4)
  }
})

test_that("clustered hourly cycles with an AR part: DT and ARMA errors fit and forecast", {
  z <- log(electricity_Spain$demand[1:(24 * 7 * 6)])
  H <- c(168 / (1:3), 24 / (1:6))
  nt <- ets(z, model = "NT", seasonal_periods = c(168, 24), harmonics = H, boxcox = "none", h = 24)
  f <- ets(z, model = "DT", seasonal_periods = c(168, 24), harmonics = H, boxcox = "none", h = 24)
  expect_true(all(is.finite(f$py)) && all(diff(as.numeric(f$stdpy)) > 0))
  expect_lt(f$AICc, nt$AICc + 0.02)
  for (arma in list(c(1, 1), c(0, 2))) {
    g <- ets(z, model = "NT", seasonal_periods = c(168, 24), harmonics = H, boxcox = "none", h = 24, arma = arma)
    expect_true(all(is.finite(g$py)) && all(diff(as.numeric(g$stdpy)) > 0))
    expect_lt(g$AICc, nt$AICc + 0.01)
  }
})
