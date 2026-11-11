test_that("model_ets AA12 reproduces the reference fit on log(AirPassengers)", {
  y <- log(as.numeric(AirPassengers))
  fit <- model_ets(y, model = "AA12", bounds = "none")

  expect_s3_class(fit, "tsengine_ets")
  # exact ML, restricted to the invertible region: par = [0.3633, -0.0006, 0.4987]
  # (the earlier objective, which was not the concentrated likelihood and
  # did not distinguish an MA from its non-invertible mirror, gave
  # [0.3563, -0.0053, 0.5024], a fit flagged non-invertible)
  expect_equal(fit$par, c(0.3633, -0.0006, 0.4987), tolerance = 2e-3)
  expect_equal(dim(fit$comp), c(length(y), 4))
  expect_equal(colnames(fit$comp), c("level", "slope", "season1", "irregular"))
  expect_length(fit$py, 12)
  expect_length(fit$stdpy, 12)
  expect_true(all(is.finite(fit$py)))
  expect_true(is.finite(fit$AICc))
  expect_equal(fit$info_n, 131)   # exact criteria: the differenced sample, 144 - 13
  expect_output(print(fit), "Exponential Smoothing")
})

test_that("model_ets handles the non-seasonal types and the horizon argument h", {
  y <- log(as.numeric(AirPassengers))
  for (code in c("NN", "AN", "DN")) {
    fit <- model_ets(y, model = code, h = 6)
    expect_s3_class(fit, "tsengine_ets")
    expect_true(all(is.finite(fit$par)))
    expect_length(fit$py, 6)
  }
  # h = NULL is replaced by 12 (the C++ core can't produce an empty horizon).
  fit_null <- model_ets(y, model = "NN", h = NULL)
  expect_length(fit_null$py, 12)
  expect_equal(fit_null$py, model_ets(y, model = "NN")$py)
})

test_that("model_ets keeps finite level/forecasts across an interior gap", {
  y <- log(as.numeric(AirPassengers))
  y[60:64] <- NA
  fit <- model_ets(y, model = "AA12")

  expect_true(all(is.finite(fit$comp[, "level"])))
  expect_true(all(is.finite(fit$py)))
})

# Reference decomposition, by brute force: the innovations recursions in
# plain R, and the seed and the errors at the missing observations by dense
# least squares on columns built from unit impulses (minimizing the sum of
# squares of every error, observed or not). Returns level + seasonals and
# the irregular, which do not depend on the identification convention.
# With ARMA errors (ar, ma) the states move with d_t = y_t - pred and the
# least squares are on the innovations e_t = d_t - sum(ar*d_{t-j}) -
# sum(ma*e_{t-j}); at a missing observation e_t is the unknown.
ref_decomposition <- function(y, alpha, beta, damp, gammas, periods, trend, ar = numeric(0), ma = numeric(0)) {
  n <- length(y)
  obs <- !is.na(y)
  phi <- if (trend) damp else 0
  K <- length(periods)
  np <- 1 + trend + sum(periods)
  run <- function(x0, emiss, data) {
    l <- x0[1]
    b <- if (trend) x0[2] else 0
    off <- 1 + trend + c(0, cumsum(periods))[seq_len(K)]
    s <- lapply(seq_len(K), function(i) x0[off[i] + seq_len(periods[i])])
    e <- numeric(n); tot <- numeric(n); slo <- numeric(n)
    dh <- numeric(length(ar)); ah <- numeric(length(ma))
    j <- 0
    for (t in seq_len(n)) {
      k <- (t - 1) %% periods + 1
      pred <- l + phi * b + sum(vapply(seq_len(K), function(i) s[[i]][k[i]], 0))
      mem <- sum(ar * dh) + sum(ma * ah)
      if (obs[t]) {
        dt <- (if (data) y[t] else 0) - pred
        et <- dt - mem
        e[t] <- et
      } else {
        j <- j + 1
        et <- emiss[j]
        dt <- et + mem
      }
      l <- l + phi * b + alpha * dt
      if (trend) b <- phi * b + beta * dt
      for (i in seq_len(K)) s[[i]][k[i]] <- s[[i]][k[i]] + gammas[i] * dt
      if (length(ar)) dh <- c(dt, dh)[seq_along(ar)]
      if (length(ma)) ah <- c(et, ah)[seq_along(ma)]
      tot[t] <- l + sum(vapply(seq_len(K), function(i) s[[i]][k[i]], 0))
      slo[t] <- b
    }
    list(e = e[obs], tot = tot, slope = slo)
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
  # (the slope is identified: the seed's free directions move constants and
  # shared patterns between the level and the seasonals only)
  list(total = r$tot, slope = r$slope, irregular = ifelse(obs, y - r$tot, NA))
}

test_that("the decomposition is the least-squares one over the seed and the missing errors", {
  y <- log(as.numeric(AirPassengers))
  yg <- y
  yg[c(1:2, 30, 60:64, 101, 140, 144)] <- NA
  cases <- list(
    list(code = "NN", par = 0.7, trend = FALSE, periods = integer(0)),
    list(code = "AN", par = c(0.5, 0.05), trend = TRUE, periods = integer(0)),
    list(code = "DN", par = c(0.5, 0.05, 0.9), trend = TRUE, periods = integer(0)),
    list(code = "NA12", par = c(0.4, 0.3), trend = FALSE, periods = 12L),
    list(code = "AA12", par = c(0.36, -0.005, 0.5), trend = TRUE, periods = 12L),
    list(code = "DA12", par = c(0.36, 0.02, 0.9, 0.5), trend = TRUE, periods = 12L)
  )
  for (cs in cases) {
    for (yy in list(y, yg)) {
      f <- model_ets(yy, model = cs$code, method = "NONE", par0 = cs$par, bounds = "none")
      damp <- if (substr(cs$code, 1, 1) == "D") cs$par[3] else 1
      gam <- if (length(cs$periods)) cs$par[length(cs$par)] else numeric(0)
      ref <- ref_decomposition(yy, cs$par[1], if (cs$trend) cs$par[2] else 0, damp, gam, cs$periods, cs$trend)
      expect_identical(colnames(f$comp), c("level", if (cs$trend) "slope", if (length(cs$periods)) "season1",
                                           "irregular"), info = cs$code)
      tot <- f$comp[, "level"] + if (length(cs$periods)) f$comp[, "season1"] else 0
      expect_equal(tot, ref$total, tolerance = 1e-6, info = cs$code)
      if (cs$trend) expect_equal(unname(f$comp[, "slope"]), ref$slope, tolerance = 1e-6, info = cs$code)
      expect_equal(unname(f$comp[, "irregular"]), ref$irregular, tolerance = 1e-6, info = cs$code)
      expect_equal(which(is.na(f$comp[, "irregular"])), which(is.na(yy)))
    }
  }

  # several periods, with many missing values (the conjugate-gradient path)
  set.seed(5)
  n <- 300
  z <- 10 + sin(2 * pi * (1:n) / 4) + cos(2 * pi * (1:n) / 10) + cumsum(rnorm(n, sd = 0.1)) + rnorm(n, sd = 0.3)
  z[sample(n, 90)] <- NA
  z[1:3] <- NA
  par <- c(0.3, 0.02, 0.9, 0.1, 0.15)
  f <- model_ets(z, model = "DA", seasonal_periods = c(4, 10), method = "NONE", par0 = par, bounds = "none")
  ref <- ref_decomposition(z, par[1], par[2], par[3], par[4:5], c(4L, 10L), TRUE)
  expect_equal(unname(rowSums(f$comp[, c("level", "season1", "season2")])), ref$total, tolerance = 1e-6)
  expect_equal(unname(f$comp[, "slope"]), ref$slope, tolerance = 1e-6)
  expect_equal(unname(f$comp[, "irregular"]), ref$irregular, tolerance = 1e-6)
})

test_that("with ARMA errors the decomposition is the least squares on the innovations", {
  y <- log(as.numeric(AirPassengers))
  yg <- y
  yg[c(1:2, 30, 60:64, 101, 140, 144)] <- NA
  # par: ES parameters, then ma1..maq, then ar1..arp
  cases <- list(
    list(code = "NN", es = 0.7, trend = FALSE, periods = integer(0), ar = 0.5, ma = numeric(0)),
    list(code = "AN", es = c(0.5, 0.05), trend = TRUE, periods = integer(0), ar = numeric(0), ma = c(0.4, -0.2)),
    list(code = "NA12", es = c(0.4, 0.3), trend = FALSE, periods = 12L, ar = c(0.5, 0.2), ma = 0.3),
    list(code = "AA12", es = c(0.36, -0.005, 0.5), trend = TRUE, periods = 12L, ar = 0.45, ma = numeric(0)),
    list(code = "DA12", es = c(0.36, 0.02, 0.9, 0.5), trend = TRUE, periods = 12L, ar = c(0.6, -0.1), ma = c(-0.3, 0.1))
  )
  for (cs in cases) {
    for (yy in list(y, yg)) {
      f <- model_ets(yy, model = cs$code, method = "NONE", par0 = c(cs$es, cs$ma, cs$ar), bounds = "none",
                     arma = c(length(cs$ar), length(cs$ma)))
      damp <- if (substr(cs$code, 1, 1) == "D") cs$es[3] else 1
      gam <- if (length(cs$periods)) cs$es[length(cs$es)] else numeric(0)
      ref <- ref_decomposition(yy, cs$es[1], if (cs$trend) cs$es[2] else 0, damp, gam, cs$periods, cs$trend,
                               ar = cs$ar, ma = cs$ma)
      expect_identical(colnames(f$comp), c("level", if (cs$trend) "slope", if (length(cs$periods)) "season1",
                                           "irregular"), info = cs$code)
      tot <- f$comp[, "level"] + if (length(cs$periods)) f$comp[, "season1"] else 0
      expect_equal(tot, ref$total, tolerance = 1e-6, info = cs$code)
      if (cs$trend) expect_equal(unname(f$comp[, "slope"]), ref$slope, tolerance = 1e-6, info = cs$code)
      expect_equal(unname(f$comp[, "irregular"]), ref$irregular, tolerance = 1e-6, info = cs$code)
      expect_equal(which(is.na(f$comp[, "irregular"])), which(is.na(yy)))
    }
  }

  # several periods, many missing values (the conjugate-gradient path)
  set.seed(5)
  n <- 300
  z <- 10 + sin(2 * pi * (1:n) / 4) + cos(2 * pi * (1:n) / 10) + cumsum(rnorm(n, sd = 0.1)) + rnorm(n, sd = 0.3)
  z[sample(n, 90)] <- NA
  z[1:3] <- NA
  par <- c(0.3, 0.02, 0.9, 0.1, 0.15)
  f <- model_ets(z, model = "DA", seasonal_periods = c(4, 10), method = "NONE", par0 = c(par, 0.3, 0.5, -0.2),
                 bounds = "none", arma = c(2, 1))
  ref <- ref_decomposition(z, par[1], par[2], par[3], par[4:5], c(4L, 10L), TRUE, ar = c(0.5, -0.2), ma = 0.3)
  expect_equal(unname(rowSums(f$comp[, c("level", "season1", "season2")])), ref$total, tolerance = 1e-6)
  expect_equal(unname(f$comp[, "slope"]), ref$slope, tolerance = 1e-6)
  expect_equal(unname(f$comp[, "irregular"]), ref$irregular, tolerance = 1e-6)

  # ARMA(0,0) is the white-noise decomposition, bitwise
  g0 <- model_ets(yg, model = "AA12", method = "NONE", par0 = c(0.36, -0.005, 0.5), bounds = "none")
  g1 <- model_ets(yg, model = "AA12", method = "NONE", par0 = c(0.36, -0.005, 0.5), bounds = "none", arma = c(0, 0))
  expect_identical(g0$comp, g1$comp)
})

test_that("the decomposition gives one seasonal column per period", {
  sim <- function(n, m, alpha, beta, gammas, seed) {
    set.seed(seed)
    l <- 10; b <- 0.1
    s <- lapply(m, function(mi) rnorm(mi, sd = 2))
    y <- numeric(n); L <- numeric(n); S <- matrix(0, n, length(m))
    for (t in seq_len(n)) {
      e <- rnorm(1)
      idx <- (t - 1) %% m + 1
      y[t] <- l + b + sum(mapply(function(sk, i) sk[i], s, idx)) + e
      l <- l + b + alpha * e
      b <- b + beta * e
      for (k in seq_along(m)) s[[k]][idx[k]] <- s[[k]][idx[k]] + gammas[k] * e
      L[t] <- l
      for (k in seq_along(m)) S[t, k] <- s[[k]][idx[k]]
    }
    list(y = y, L = L, S = S)
  }
  m <- c(7, 12)
  d <- sim(800, m, 0.3, 0.03, c(0.1, 0.1), seed = 7)
  # at the true parameters the decomposition tracks the true components
  f <- model_ets(d$y, model = "AA", seasonal_periods = m, method = "NONE",
                 par0 = c(0.3, 0.03, 0.1, 0.1), bounds = "none")
  expect_identical(colnames(f$comp), c("level", "slope", "season1", "season2", "irregular"))
  expect_true(all(is.finite(f$comp)))
  expect_equal(rowSums(f$comp[, -2]), d$y, tolerance = 1e-10)
  late <- -(1:100)
  expect_lt(max(abs(f$comp[late, "level"] + f$comp[late, "season1"] + f$comp[late, "season2"] -
                    d$L[late] - rowSums(d$S[late, ]))), 0.3)
  # coprime periods share only the constant, so each seasonal is identified
  # up to it
  for (k in 1:2) {
    expect_gt(cor(f$comp[late, paste0("season", k)], d$S[late, k]), 0.999)
  }
  expect_true(all(is.finite(f$py)))

  # a gap: smoothed states, NaN irregular only there
  yg <- d$y
  yg[300:310] <- NA
  fg <- model_ets(yg, model = "AA", seasonal_periods = m, method = "NONE",
                  par0 = c(0.3, 0.03, 0.1, 0.1), bounds = "none")
  expect_equal(which(is.na(fg$comp[, "irregular"])), 300:310)
  expect_true(all(is.finite(fg$comp[, 1:3])))

  # inputs go after the irregular
  u <- matrix(rnorm(800), ncol = 1)
  fu <- model_ets(d$y + 2 * u[, 1], u = u, model = c("NA", "(w0)"), seasonal_periods = m)
  expect_identical(colnames(fu$comp), c("level", "season1", "season2", "irregular", "input1"))
})

test_that("the forecasts are always the reduced form's", {
  reduced_py <- function(y, f) {
    line <- grep("^Model: ", strsplit(f$table, "\n")[[1]], value = TRUE)
    model_tf(y, model = sub("^Model: ", "", line), method = "NONE", par0 = f$par, h = 12)$py
  }
  y <- log(as.numeric(AirPassengers))
  for (code in c("NN", "AA12")) {
    par0 <- if (code == "NN") 0.7 else c(0.36, 0.01, 0.5)
    i <- model_ets(y, model = code, method = "NONE", par0 = par0, bounds = "none")
    expect_equal(i$py, reduced_py(y, i))
  }
  set.seed(3)
  z <- 10 + sin(2 * pi * (1:400) / 7) + cos(2 * pi * (1:400) / 12) + cumsum(rnorm(400, sd = 0.1))
  f <- model_ets(z, model = "AA", seasonal_periods = c(7, 12), method = "NONE",
                 par0 = c(0.3, 0.02, 0.1, 0.1), bounds = "none")
  expect_equal(f$py, reduced_py(z, f))
})

test_that("model_ets_auto selects among all six types on a common sample size", {
  y <- log(as.numeric(AirPassengers))
  a <- model_ets_auto(y, seasonal_periods = 12)

  expect_s3_class(a, "tsengine_ets_auto")
  expect_s3_class(a$fit, "tsengine_ets")
  expect_equal(vapply(a$tried, `[[`, character(1), "code"),
               c("NN", "AN", "DN", "NA12", "AA12", "DA12"))
  expect_equal(a$best_code, "AA12")

  ok_n <- vapply(Filter(function(c) c$ok, a$tried), `[[`, numeric(1), "info_n")
  expect_length(unique(ok_n), 1)
  expect_output(print(a), "Automatic Exponential Smoothing")
})

test_that("model_ets_auto skips the seasonal types when seasonal_periods <= 1", {
  y <- log(as.numeric(AirPassengers))
  a <- model_ets_auto(y, seasonal_periods = 1)
  expect_equal(vapply(a$tried, `[[`, character(1), "code"), c("NN", "AN", "DN"))
})

test_that("model_ets_auto supports Box-Cox and other information criteria", {
  a <- model_ets_auto(as.numeric(AirPassengers), seasonal_periods = 12,
                     boxcox = "auto", info_criterion = "SBC")
  expect_true(a$boxcox_applied)
  expect_equal(a$boxcox_lambda, -0.29, tolerance = 0.05)
  expect_error(model_ets_auto(as.numeric(AirPassengers), info_criterion = "bogus"))
})

test_that("model_ets_auto's h sets the forecast horizon of the final fit", {
  y <- log(as.numeric(AirPassengers))
  a24 <- model_ets_auto(y, seasonal_periods = 12, h = 24)
  expect_length(a24$fit$py, 24)
  expect_length(model_ets_auto(y, seasonal_periods = 12, h = NULL)$fit$py, 12)
  expect_error(model_ets_auto(y, h = 0), "h must be")
})

test_that("DA's reduced form at seasonal=0 reduces exactly to DN's", {
  # The B^(s+1) coefficient of DA's reduced form is
  # `1+damp*(1-slope-seasonal)-level-seasonal`, consistent with its own
  # state space. A correct DA model, with its seasonal smoothing
  # parameter set to 0, must be the *same* model as DN with a seasonal
  # differencing factor multiplied in -- i.e. DA's numerator polynomial
  # at seasonal=0 must equal DN's numerator convolved with (1, 0,...,0,
  # -1) (s-1 zeros). This is independent of the particular level/
  # slope/damp values used below.
  s <- 7
  da_str <- paste0(
    "(1+(level+slope*damp-damp-1)*B+(damp*(1-level))*B2+(seasonal-1)*B", s,
    "+(1+damp*(1-slope-seasonal)-level-seasonal)*B", s + 1,
    "+(damp*(level+seasonal-1))*B", s + 2, ")/(1-B)(1-damp*B)(1-B", s, ")"
  )
  dn_str <- "(1+(level+slope*damp-1-damp)*B+(damp*(1-level))*B2)/(1-B)(1-damp*B)"

  level <- 0.3; slope <- 0.05; damp <- 0.85
  y <- rnorm(60)
  f_da <- model_tf(y, model = da_str, method = "NONE", par0 = c(level, slope, damp, 0), h = NULL)
  f_dn <- model_tf(y, model = dn_str, method = "NONE", par0 = c(level, slope, damp), h = NULL)

  num_da <- as.numeric(f_da$polysnum[[1]]$num)
  num_dn <- as.numeric(f_dn$polysnum[[1]]$num)
  seasonal_diff <- c(1, rep(0, s - 1), -1)
  expected <- as.numeric(convolve(num_dn, rev(seasonal_diff), type = "open"))
  expect_equal(num_da, expected, tolerance = 1e-8)
})

test_that("NA's reduced form matches its own state space", {
  # NA's reduced form must agree with its own state space
  # (buildStateSpace(), used for the Kalman-filter decomposition pass);
  # it has no B^2 term:
  # Theta(B) = 1+(level-1)*B+(seasonal-1)*B^s+(1-level-seasonal)*B^(s+1).
  s <- 6
  na_str <- paste0("(1+(level-1)*B+(seasonal-1)*B", s,
                   "+(1-level-seasonal)*B", s + 1, ")/(1-B)(1-B", s, ")")
  level <- 0.25; seasonal <- 0.1
  y <- rnorm(40)
  f <- model_tf(y, model = na_str, method = "NONE", par0 = c(level, seasonal), h = NULL)
  num <- as.numeric(f$polysnum[[1]]$num)
  expected <- c(1, level - 1, rep(0, s - 2), seasonal - 1, 1 - level - seasonal)
  expect_equal(num, expected, tolerance = 1e-8)
})

test_that("NA with 2 seasonal periods: the generated reduced form matches its state-space derivation", {
  # NA's K-period reduced form (ModelETSOptions::seasonalPeriods) was
  # verified by building, from
  # scratch, the K-period state space this ES type implies and checking
  # it gives the identical ARMA transfer function for several period
  # combinations -- Theta(B) = H(B)*S1(B)*S2(B) +
  # season1*B^m1*R(B)*S2(B) + season2*B^m2*R(B)*S1(B), H(B)=1+
  # (level-1)*B, R(B)=1-B, Si(B)=1-B^mi. This reproduces that check
  # through the public API: extract the model string tf() actually
  # builds (from its printed table) and confirm model_tf's own evaluated
  # polynomial (polysnum) matches this formula computed independently in
  # R via plain polynomial convolution.
  m1 <- 3; m2 <- 5
  level <- 0.2; s1 <- 0.1; s2 <- 0.05
  y <- rnorm(40)
  f <- model_ets(y, model = "NA", method = "NONE", seasonal_periods = c(m1, m2),
                par0 = c(level, s1, s2), bounds = "none", h = NULL)
  model_line <- regmatches(f$table, regexpr("(?<=Model: ).*(?=\\n)", f$table, perl = TRUE))
  f2 <- model_tf(y, model = model_line, method = "NONE", par0 = c(level, s1, s2), h = NULL)
  num <- as.numeric(f2$polysnum[[1]]$num)

  conv <- function(a, b) as.numeric(convolve(a, rev(b), type = "open"))
  H <- c(1, level - 1)
  R <- c(1, -1)
  S1 <- c(1, rep(0, m1 - 1), -1)
  S2 <- c(1, rep(0, m2 - 1), -1)
  shift <- function(p, k) c(rep(0, k), p)
  expected <- conv(H, conv(S1, S2))
  expected <- expected + shift(conv(s1 * R, S2), m1)
  expected <- expected + shift(conv(s2 * R, S1), m2)
  # minimal form: Theta and (1-B)S1S2 share G = (1-B)^2 (the level's
  # (1-B) and the one common to S1 and S2), leaving lcm(S1, S2) =
  # (1-B^5)(1+B+B^2)
  expect_equal(conv(num, conv(R, R)), expected, tolerance = 1e-8)
  expect_match(model_line, "/(1-B5)(1+B+B2)", fixed = TRUE)
})

test_that("DA with 2 seasonal periods: the generated reduced form matches its state-space derivation", {
  # Same check as NA's above, for DA: Theta(B) = H(B)*S1(B)*S2(B) +
  # season1*R(B)*S2(B) + season2*R(B)*S1(B) (no B^mi shift here,
  # unlike NA -- verified independently), H(B) =
  # c*R(B)+level+damp*(slope-level)*B, c=1-level-season1-season2,
  # R(B)=(1-B)(1-damp*B).
  m1 <- 3; m2 <- 5
  level <- 0.2; slope <- 0.05; damp <- 0.8; s1 <- 0.1; s2 <- 0.05
  y <- rnorm(40)
  f <- model_ets(y, model = "DA", method = "NONE", seasonal_periods = c(m1, m2),
                par0 = c(level, slope, damp, s1, s2), bounds = "none", h = NULL)
  model_line <- regmatches(f$table, regexpr("(?<=Model: ).*(?=\\n)", f$table, perl = TRUE))
  f2 <- model_tf(y, model = model_line, method = "NONE", par0 = c(level, slope, damp, s1, s2), h = NULL)
  num <- as.numeric(f2$polysnum[[1]]$num)

  conv <- function(a, b) as.numeric(convolve(a, rev(b), type = "open"))
  padded_add <- function(...) {
    terms <- list(...)
    n <- max(vapply(terms, length, integer(1)))
    Reduce(`+`, lapply(terms, function(p) c(p, rep(0, n - length(p)))))
  }
  c0 <- 1 - level - s1 - s2
  R <- conv(c(1, -1), c(1, -damp))
  H <- c0 * R
  H[1] <- H[1] + level
  H[2] <- H[2] + damp * (slope - level)
  S1 <- c(1, rep(0, m1 - 1), -1)
  S2 <- c(1, rep(0, m2 - 1), -1)
  expected <- padded_add(conv(H, conv(S1, S2)), s1 * conv(R, S2), s2 * conv(R, S1))
  # minimal form: G = (1-B)^2, denominator (1-damp*B) lcm(S1, S2)
  expect_equal(conv(num, conv(c(1, -1), c(1, -1))), expected, tolerance = 1e-8)
  expect_match(model_line, "/(1-damp*B)(1-B5)(1+B+B2)", fixed = TRUE)
})

test_that("AA with 2 seasonal periods: the generated reduced form matches its state-space derivation", {
  # AA's K-period reduced form, derived the same way as
  # NA/DA's. Unlike those two, AA's raw state-space transfer function
  # and its minimal reduced form share a genuine common (1-B) factor
  # (the undamped-trend boundary quirk already present in the verified
  # K=1 string), so the "slope" contribution is a rational term
  # 1/(1-B) whose pole cancels against one Si(B) factor, leaving
  # slope*B*U1(B)*prod(Sj(B), j!=1), U1(B)=1+B+...+B^(m1-1) (using the
  # *first* period to absorb it -- verified algebraically this is the
  # same polynomial regardless of which period is picked):
  # Theta(B) = [1+(level-1)*B]*S1(B)*S2(B) + slope*B*U1(B)*S2(B)
  #            + season1*B^m1*R(B)*S2(B) + season2*B^m2*R(B)*S1(B).
  m1 <- 3; m2 <- 5
  level <- 0.2; slope <- 0.05; s1 <- 0.1; s2 <- 0.05
  y <- rnorm(40)
  f <- model_ets(y, model = "AA", method = "NONE", seasonal_periods = c(m1, m2),
                par0 = c(level, slope, s1, s2), bounds = "none", h = NULL)
  model_line <- regmatches(f$table, regexpr("(?<=Model: ).*(?=\\n)", f$table, perl = TRUE))
  f2 <- model_tf(y, model = model_line, method = "NONE", par0 = c(level, slope, s1, s2), h = NULL)
  num <- as.numeric(f2$polysnum[[1]]$num)

  conv <- function(a, b) as.numeric(convolve(a, rev(b), type = "open"))
  padded_add <- function(...) {
    terms <- list(...)
    n <- max(vapply(terms, length, integer(1)))
    Reduce(`+`, lapply(terms, function(p) c(p, rep(0, n - length(p)))))
  }
  shift <- function(p, k) c(rep(0, k), p)
  H <- c(1, level - 1)
  R <- c(1, -1)
  S1 <- c(1, rep(0, m1 - 1), -1)
  S2 <- c(1, rep(0, m2 - 1), -1)
  U1 <- rep(1, m1)
  expected <- padded_add(
    conv(H, conv(S1, S2)),
    shift(slope * conv(U1, S2), 1),
    shift(s1 * conv(R, S2), m1),
    shift(s2 * conv(R, S1), m2)
  )
  # minimal form: G = (1-B) (common to S1 and S2), denominator
  # (1-B) lcm(S1, S2)
  expect_equal(conv(num, R), expected, tolerance = 1e-8)
  expect_match(model_line, "/(1-B)(1-B5)(1+B+B2)", fixed = TRUE)
})

test_that("single-period NA and DA reduced forms are minimal (common (1-B) cancelled)", {
  conv <- function(a, b) as.numeric(convolve(a, rev(b), type = "open"))
  model_line_of <- function(f) regmatches(f$table, regexpr("(?<=Model: ).*(?=\\n)", f$table, perl = TRUE))
  s <- 6
  y <- rnorm(40)
  # NA: state-space Theta = 1+(level-1)B+(seasonal-1)B^s+(1-level-seasonal)B^(s+1)
  # over (1-B)(1-B^s)
  level <- 0.25; seasonal <- 0.1
  f <- model_ets(y, model = paste0("NA", s), method = "NONE", par0 = c(level, seasonal),
                 bounds = "none", h = NULL)
  ml <- model_line_of(f)
  expect_true(endsWith(ml, paste0(")/(1-B", s, ")")))
  num <- as.numeric(model_tf(y, model = ml, method = "NONE", par0 = c(level, seasonal),
                             h = NULL)$polysnum[[1]]$num)
  theta <- c(1, level - 1, rep(0, s - 2), seasonal - 1, 1 - level - seasonal)
  expect_equal(conv(num, c(1, -1)), theta, tolerance = 1e-8)

  # DA: state-space Theta over (1-B)(1-damp*B)(1-B^s)
  level <- 0.3; slope <- 0.05; damp <- 0.85; seasonal <- 0.1
  p <- c(level, slope, damp, seasonal)
  f <- model_ets(y, model = paste0("DA", s), method = "NONE", par0 = p, bounds = "none", h = NULL)
  ml <- model_line_of(f)
  expect_true(endsWith(ml, paste0(")/(1-damp*B)(1-B", s, ")")))
  num <- as.numeric(model_tf(y, model = ml, method = "NONE", par0 = p, h = NULL)$polysnum[[1]]$num)
  theta <- c(1, level + slope * damp - damp - 1, damp * (1 - level), rep(0, s - 3), seasonal - 1,
             1 + damp * (1 - slope - seasonal) - level - seasonal, damp * (level + seasonal - 1))
  expect_equal(conv(num, c(1, -1)), theta, tolerance = 1e-8)

  # neither is flagged non-invertible any more
  expect_false(grepl("non-invertible", f$table))
})

test_that("nested seasonal periods: the minimal denominator is the lcm", {
  # 1-B^2 divides 1-B^4: lcm(S1, S2) = 1-B^4, G = (1-B)^2(1+B) for NA
  y <- rnorm(40)
  p <- c(0.2, 0.1, 0.05)
  f <- model_ets(y, model = "NA", method = "NONE", seasonal_periods = c(2, 4), par0 = p,
                 bounds = "none", h = NULL)
  ml <- regmatches(f$table, regexpr("(?<=Model: ).*(?=\\n)", f$table, perl = TRUE))
  expect_true(endsWith(ml, ")/(1-B4)"))
  conv <- function(a, b) as.numeric(convolve(a, rev(b), type = "open"))
  num <- as.numeric(model_tf(y, model = ml, method = "NONE", par0 = p, h = NULL)$polysnum[[1]]$num)
  level <- p[1]; s1 <- p[2]; s2 <- p[3]
  S1 <- c(1, 0, -1); S2 <- c(1, 0, 0, 0, -1); R <- c(1, -1)
  pad <- function(v, n) c(v, rep(0, n - length(v)))
  theta <- conv(c(1, level - 1), conv(S1, S2))
  theta <- theta + pad(c(0, 0, s1 * conv(R, S2)), length(theta))
  theta <- theta + pad(c(0, 0, 0, 0, s2 * conv(R, S1)), length(theta))
  G <- conv(conv(R, R), c(1, 1))
  expect_equal(pad(conv(num, G), length(theta)), theta, tolerance = 1e-8)
})
