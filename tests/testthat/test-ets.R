test_that("only ets is exported; model_ets/model_ets_auto are internal", {
  # read NAMESPACE itself: under devtools::load_all() every function is exported
  ns <- readLines(system.file("NAMESPACE", package = "tsengine"))
  exports <- sub("^export\\((.*)\\)$", "\\1", grep("^export\\(", ns, value = TRUE))
  expect_true("ets" %in% exports)
  expect_false(any(c("model_ets", "model_ets_auto") %in% exports))
})

test_that("ets with a model is model_ets", {
  y <- log(box_jenkins_airpas)
  f <- ets(y, model = "AA", boxcox = "none")
  f0 <- model_ets(y, model = "AA12")
  expect_s3_class(f, "tsengine_ets")
  expect_equal(f$par, f0$par)
  # default bounds = "usual": slope held on its lower bound (the unrestricted
  # fit is checked in test-modelETS.R)
  expect_equal(f$par, c(0.3638, 0, 0.4986), tolerance = 2e-3)
  expect_equal(f$at_bound, "slope")
  expect_null(f$auto)
  expect_true(is.na(f$boxcox_lambda))
  # a seasonal code without digits takes the period of a ts
  f2 <- ets(ts(as.numeric(y), frequency = 12), model = "AA", boxcox = "none")
  expect_equal(f2$par, f$par)
  # codes are written and reported without the period's digits
  expect_identical(f$es_type, "AA")
  expect_identical(f$seasonal_periods, 12L)
  expect_match(f$table, "Model: AA[12]
", fixed = TRUE)
  expect_error(ets(y, model = "AA12"), "without digits")
  expect_error(ets(y, model = "NN1"), "without digits")
})

test_that("ets without a model selects the type like model_ets_auto", {
  y <- log(box_jenkins_airpas)
  f <- ets(y, seasonal_periods = 12, boxcox = "none")
  a <- model_ets_auto(y, seasonal_periods = 12)
  expect_equal(f$auto$best_code, "AA")                 # reported without the period
  expect_equal(a$best_code, "AA12")                    # (the internal code has it)
  expect_setequal(vapply(f$auto$tried, `[[`, "", "code"), c("NN", "AN", "DN", "NA", "AA", "DA"))
  expect_equal(f$es_type, "AA")
  expect_equal(f$par, a$fit$par)
  expect_length(f$auto$tried, 6)
  expect_length(f$py, 12)
  expect_output(print(f), "Automatic selection: AA\\[12\\]")
  expect_match(f$table, "Model: AA[12]\n", fixed = TRUE)
})

test_that("seasonal_periods: frequency(y) for a ts, no seasonality for a plain vector", {
  f <- ets(ts(as.numeric(log(box_jenkins_airpas)), frequency = 12), h = 6, boxcox = "none")
  expect_equal(f$auto$best_code, "AA")
  expect_length(f$py, 6)
  f2 <- ets(as.numeric(log(box_jenkins_airpas)), boxcox = "none")
  expect_length(f2$auto$tried, 3)
})

test_that("selected type is refitted with outlier detection", {
  y <- log(as.numeric(box_jenkins_airpas))
  y[100:144] <- y[100:144] + 0.3
  f <- ets(y, seasonal_periods = 12, outlier = 3.5, boxcox = "none")
  expect_equal(f$auto$best_code, "AA")
  expect_true(any(grepl("^LS100 ", strsplit(f$table, "\n")[[1]])))   # a parameter row
})

test_that("inputs in automatic mode: default gain, NA type with input string", {
  set.seed(1)
  x <- rnorm(144)
  y <- log(as.numeric(box_jenkins_airpas)) + 0.5 * x

  f <- ets(y, u = x, seasonal_periods = 12, fast = FALSE, boxcox = "none")
  expect_equal(f$auto$best_code, "AA")
  expect_equal(unname(f$par[4]), 0.5, tolerance = 0.05)   # the input's gain
  expect_equal(colnames(f$comp), c("level", "slope", "season1", "irregular", "input1"))

  f2 <- ets(y, u = x, model = c(NA, "(w0+w1*B)"), seasonal_periods = 12, h = matrix(0, 6, 1), boxcox = "none")
  expect_length(f2$par, 5)
  expect_match(f2$table, "Model: AA[12] + inputs\n", fixed = TRUE)
  expect_length(f2$py, 6)
  expect_true(all(is.finite(f2$py)))
})

test_that("Box-Cox works with a given type and in automatic mode", {
  f <- ets(as.numeric(box_jenkins_airpas), model = "AA", boxcox = "fixed", boxcox_lambda = 0)
  expect_equal(f$par, ets(log(box_jenkins_airpas), model = "AA", boxcox = "none")$par)
  expect_equal(f$boxcox_lambda, 0)

  f2 <- ets(as.numeric(box_jenkins_airpas), seasonal_periods = 12, boxcox = "auto")
  expect_equal(f2$boxcox_lambda, -0.29, tolerance = 0.02)
  expect_output(print(f2), "Box-Cox lambda")
})

test_that("Box-Cox's lambda is not estimated with fewer than two seasonal periods", {
  y <- as.numeric(box_jenkins_airpas)[1:23]
  for (bc in c("auto", "loglevel")) {
    f <- ets(y, seasonal_periods = 12, boxcox = bc, h = 6)
    expect_true(is.na(f$boxcox_lambda))
    expect_equal(f$py, ets(y, seasonal_periods = 12, boxcox = "none", h = 6)$py)
  }
  expect_true(is.na(ets(y, seasonal_periods = 12, h = 6)$boxcox_lambda))   # the default ("auto")
  f24 <- ets(as.numeric(box_jenkins_airpas)[1:24], seasonal_periods = 12, boxcox = "auto", h = 6)
  expect_false(is.na(f24$boxcox_lambda))
})

test_that("ets argument validation", {
  y <- log(box_jenkins_airpas)
  expect_error(ets(y, 12, boxcox = "none"), "u must have at least as many rows")
  expect_error(ets(y, par0 = 0.3, boxcox = "none"), "par0 requires an explicit model")
  expect_error(ets(y, method = "NONE", boxcox = "none"), "requires an explicit model")
  expect_error(ets(y, u = cbind(1:144, 1:144), model = c(NA, "(w)"), boxcox = "none"), "one element per column")
})

test_that("bounds = 'usual': a parameter on a bound is held there and the rest refitted", {
  y <- log(box_jenkins_airpas)
  f0 <- ets(y, model = "AA", bounds = "none", boxcox = "none")
  f <- ets(y, model = "AA", bounds = "usual", boxcox = "none")
  # unrestricted, slope is negative; restricted, it is held on its lower bound
  expect_lt(f0$par[2], 0)
  expect_equal(f$at_bound, "slope")
  expect_equal(unname(f$par[2]), unname(f$par[1]) * 1e-4, tolerance = 1e-6)
  expect_true(f$par[1] > 0 && f$par[1] < 1)
  expect_true(f$par[3] > 0 && f$par[3] < 1 - f$par[1])
  se <- sqrt(diag(f$covpar))
  expect_true(is.nan(se[2]))
  expect_true(all(is.finite(se[c(1, 3)])))
  expect_false(f$convergence %in% c("max iterations", "max function evaluations", "non-convergence"))
  expect_match(f$table, "Bounds: usual\n", fixed = TRUE)         # no list of restrictions
  expect_false(grepl("Bounds", f0$table))                         # only with "usual"
  expect_match(f$table, "at bound", fixed = TRUE)
  expect_match(f$table, "Model: AA[12]\n", fixed = TRUE)
  expect_true(all(is.finite(f$py)))
})

test_that("bounds = 'usual' with an interior optimum gives the unrestricted fit", {
  y <- as.numeric(Nile)
  f0 <- ets(y, model = "NN", bounds = "none", boxcox = "none")
  f <- ets(y, model = "NN", bounds = "usual", boxcox = "none")
  expect_length(f$at_bound, 0)
  expect_equal(f$par, f0$par, tolerance = 1e-5)
  expect_equal(f$covpar, f0$covpar, tolerance = 1e-3)
  expect_equal(f$AICc, f0$AICc, tolerance = 1e-8)
})

test_that("bounds = 'usual' keeps every candidate of the automatic selection in the region", {
  y <- log(box_jenkins_airpas)
  f <- ets(y, seasonal_periods = 12, bounds = "usual", boxcox = "none")
  for (cand in f$auto$tried) {
    if (!cand$ok) next
    p <- cand$par
    expect_true(all(p >= 0 & p <= 1), info = cand$code)
    if (substr(cand$code, 1, 1) %in% c("A", "D")) expect_lte(p[2], p[1], label = cand$code)
  }
  expect_error(ets(y, model = "NN", bounds = "box", boxcox = "none"), "should be one of")
})

test_that("boxcox = 'loglevel' picks logs or levels by the Gomez-Maravall test", {
  y <- as.numeric(box_jenkins_airpas)
  llt <- log_level_test(y, 12)
  expect_true(llt$prefer_logs)
  expect_equal(llt$lambda, 0)
  expect_lt(llt$score_log, llt$score_levels)
  # an additive series stays in levels
  expect_equal(log_level_test(100 * log(y), 12)$lambda, 1)

  # automatic selection: the type is then chosen on the log scale (with every
  # type, as on the logs given directly)
  f <- ets(y, seasonal_periods = 12, boxcox = "loglevel", damped_trend_on_log = FALSE)
  expect_equal(f$boxcox_lambda, 0)
  f0 <- ets(log(y), seasonal_periods = 12, boxcox = "none")
  expect_equal(f$auto$best_code, f0$auto$best_code)
  expect_equal(f$par, f0$par, tolerance = 1e-6)
  # by default no undamped trend on the log scale (AA above, DA here)
  fd <- ets(y, seasonal_periods = 12, boxcox = "loglevel")
  expect_equal(fd$boxcox_lambda, 0)
  expect_false(any(vapply(fd$auto$tried, function(c) c$code %in% c("AN", "AA"), logical(1))))
  expect_false(substr(fd$auto$best_code, 1, 1) == "A")
  # a series in levels keeps every type
  fl <- ets(100 * log(y), seasonal_periods = 12, boxcox = "loglevel")
  expect_true(any(vapply(fl$auto$tried, function(c) c$code %in% c("AN", "AA"), logical(1))))
  # a given type, and tf()
  expect_equal(ets(y, model = "AA", boxcox = "loglevel")$boxcox_lambda, 0)
  expect_equal(tf(y, model = "(1+a1*B)(1+a12*B12)/(1-B)(1-B12)", boxcox = "loglevel",
                  seasonal_periods = 12, h = NULL)$boxcox_lambda, 0)
  expect_error(log_level_test(c(1, -1, 2, 3)), "strictly positive")
})

test_that("seasonal_periods with several periods fits one seasonal component per period", {
  set.seed(1)
  m1 <- 4; m2 <- 10; n <- 200
  tt <- seq_len(n)
  y <- 10 + 0.02 * tt + sin(2 * pi * tt / m1) + 0.7 * cos(2 * pi * tt / m2) +
    cumsum(rnorm(n, sd = 0.05)) + rnorm(n, sd = 0.2)

  f <- ets(y, model = "AA", seasonal_periods = c(m1, m2), bounds = "none", h = 8, boxcox = "none",
           method = "EML")   # several periods default to CML; model_ets() below is EML
  expect_s3_class(f, "tsengine_ets")
  expect_length(f$par, 4)
  expect_true(all(is.finite(f$par)))
  expect_length(f$py, 8)
  expect_true(all(is.finite(f$py)))
  expect_true(grepl("season2", f$table))
  expect_null(f$auto)

  # same fit as the internal model_ets() with seasonal_periods
  f0 <- model_ets(y, model = "AA", seasonal_periods = c(m1, m2), bounds = "none", h = 8)
  expect_equal(f$par, f0$par, tolerance = 1e-8)

  # NA and DA too, with a ts and Box-Cox
  expect_length(ets(y, model = "NA", seasonal_periods = c(m1, m2), boxcox = "none")$par, 3)
  expect_length(ets(ts(y, frequency = m1), model = "DA", seasonal_periods = c(m1, m2),
                    boxcox = "fixed", boxcox_lambda = 0)$par, 5)

  # one-element vector: unchanged single-period behaviour
  expect_equal(ets(y, model = "AA", seasonal_periods = m1, boxcox = "none")$par,
               ets(ts(y, frequency = m1), model = "AA", boxcox = "none")$par, tolerance = 1e-8)

  # the periods are used in increasing order (season1 = smallest period),
  # whatever order they are given in, in ets() and in model_ets()
  expect_equal(ets(y, model = "AA", seasonal_periods = c(m2, m1), bounds = "none", h = 8, boxcox = "none",
                   method = "EML")$par,
               f$par, tolerance = 1e-8)
  expect_equal(model_ets(y, model = "AA", seasonal_periods = c(m2, m1), bounds = "none", h = 8)$par,
               f$par, tolerance = 1e-8)

  # limitations and argument checks
  expect_error(ets(y, model = "AN", seasonal_periods = c(m1, m2), boxcox = "none"), "seasonal type")
  expect_error(ets(y, model = "AA4", seasonal_periods = c(m1, m2), boxcox = "none"), "without digits")
  expect_error(ets(y, model = "AA", seasonal_periods = c(m1, 1), boxcox = "none"), "above 1")
  expect_error(ets(y, model = "AA", seasonal_periods = c(m1, m1), boxcox = "none"), "repeated")
  expect_error(model_ets(y, model = "AA", seasonal_periods = c(m1, m1)), "repeated")
})

test_that("automatic type selection works with several seasonal periods", {
  set.seed(1)
  m1 <- 4; m2 <- 10; n <- 200
  tt <- seq_len(n)
  y <- 10 + 0.02 * tt + sin(2 * pi * tt / m1) + 0.7 * cos(2 * pi * tt / m2) +
    cumsum(rnorm(n, sd = 0.05)) + rnorm(n, sd = 0.2)

  a <- model_ets_auto(y, seasonal_periods = c(m2, m1))
  expect_s3_class(a, "tsengine_ets_auto")
  expect_equal(a$seasonal_periods, c(m1, m2))
  expect_output(print(a), "Winning type: ")
  expect_setequal(vapply(a$tried, `[[`, "", "code"), c("NN", "AN", "DN", "NA", "AA", "DA"))
  # every successful candidate was put on the same common sample size
  ns <- vapply(a$tried, function(x) if (x$ok) x$info_n else NA_real_, numeric(1))
  expect_equal(ns[!is.na(ns)], rep(ns[!is.na(ns)][1], sum(!is.na(ns))))

  f <- ets(y, seasonal_periods = c(m1, m2), boxcox = "none")
  expect_s3_class(f, "tsengine_ets")
  expect_identical(f$auto$best_code, a$best_code)
  expect_true(all(is.finite(f$par)))

  best_is_seasonal <- toupper(substr(a$best_code, 2, 2)) == "A"
  if (best_is_seasonal) {
    expect_match(f$table, paste0("Model: ", a$best_code, "[", m1, ",", m2, "]"), fixed = TRUE)
    f2 <- ets(y, model = a$best_code, seasonal_periods = c(m1, m2), boxcox = "none")
    expect_equal(f$par, f2$par, tolerance = 1e-6)
  } else {
    expect_match(f$table, paste0("Model: ", a$best_code), fixed = TRUE)
    expect_equal(f$par, ets(y, model = a$best_code, boxcox = "none")$par, tolerance = 1e-6)
  }

  # outlier detection forces the (reuse = FALSE) refit path, still with the
  # multi-period seasonal_periods threaded through correctly
  f3 <- ets(y, seasonal_periods = c(m1, m2), outlier = 3.5, boxcox = "none")
  expect_s3_class(f3, "tsengine_ets")
  expect_true(all(is.finite(f3$par)))
})

# Additive ES with K seasonal components, innovations form.
sim_multi_ets <- function(n, m, alpha, beta, gammas, seed) {
  set.seed(seed)
  l <- 10; b <- 0.1
  s <- lapply(m, function(mi) rnorm(mi, sd = 2))
  y <- numeric(n)
  for (t in seq_len(n)) {
    e <- rnorm(1)
    idx <- (t - 1) %% m + 1
    y[t] <- l + b + sum(mapply(function(sk, i) sk[i], s, idx)) + e
    l <- l + b + alpha * e
    b <- b + beta * e
    for (k in seq_along(m)) s[[k]][idx[k]] <- s[[k]][idx[k]] + gammas[k] * e
  }
  y
}

# usual region with K seasonal parameters (as returned, natural scale)
in_usual_region <- function(par, has_slope, K) {
  level <- par[1]
  seas <- utils::tail(par, K)
  ok <- level > 0 && level < 1 && all(seas >= 0) && sum(seas) <= 1 - level + 1e-8
  if (has_slope) ok <- ok && par[2] >= 0 && par[2] <= level + 1e-8
  ok
}

test_that("bounds = 'usual' with several periods: interior optimum equals the unrestricted fit", {
  m <- c(4, 10)
  y <- sim_multi_ets(600, m, alpha = 0.3, beta = 0.05, gammas = c(0.15, 0.1), seed = 1)
  fn <- ets(y, model = "AA", seasonal_periods = m, bounds = "none", boxcox = "none", method = "EML")
  fu <- ets(y, model = "AA", seasonal_periods = m, boxcox = "none", method = "EML")   # "usual" is the default
  expect_equal(fu$par, fn$par, tolerance = 1e-3)
  expect_equal(fu$at_bound, character(0))
  expect_true(in_usual_region(fu$par, TRUE, 2))
  # natural-scale standard errors through the delta method agree with the
  # unrestricted fit's
  ratio <- sqrt(diag(fu$covpar)) / sqrt(diag(fn$covpar))
  expect_true(all(ratio > 0.75 & ratio < 1.33))
  expect_match(fu$table, "Bounds: usual\n", fixed = TRUE)
  expect_match(fu$table, "Model: AA[4,10]\n", fixed = TRUE)
  # the internal fit keeps the reduced form, in the natural parameters
  fi <- model_ets(y, model = "AA", seasonal_periods = m, method = "EML")
  expect_match(fi$table, "Model: (1+(level+slope-1)*B", fixed = TRUE)
  expect_match(fi$table, ")/(1-B)(1-B10)(1+B2)", fixed = TRUE)        # (1-B) lcm(S1, S2)
  expect_false(grepl("non-invertible", fu$table))                    # minimal reduced form

  # NA, and three periods
  yn <- sim_multi_ets(600, m, alpha = 0.3, beta = 0, gammas = c(0.15, 0.1), seed = 3)
  expect_equal(ets(yn, model = "NA", seasonal_periods = m, boxcox = "none")$par,
               ets(yn, model = "NA", seasonal_periods = m, bounds = "none", boxcox = "none")$par, tolerance = 1e-3)
  m3 <- c(3, 7, 12)
  y3 <- sim_multi_ets(800, m3, alpha = 0.3, beta = 0.03, gammas = c(0.1, 0.1, 0.1), seed = 5)
  f3 <- ets(y3, model = "AA", seasonal_periods = m3, boxcox = "none")
  expect_length(f3$par, 5)
  expect_equal(f3$par, ets(y3, model = "AA", seasonal_periods = m3, bounds = "none", boxcox = "none")$par,
               tolerance = 1e-3)
})

test_that("damped types recover simulated parameters (exact ML with the AR factor 1-damp*B)", {
  sim_damped <- function(n, m, alpha, beta, gammas, damp, seed) {
    set.seed(seed)
    l <- 10; b <- 0.1
    s <- lapply(m, function(mi) rnorm(mi, sd = 2))
    y <- numeric(n)
    for (t in seq_len(n)) {
      e <- rnorm(1)
      idx <- (t - 1) %% m + 1
      y[t] <- l + damp * b + sum(mapply(function(sk, i) sk[i], s, idx)) + e
      l <- l + damp * b + alpha * e
      b <- damp * b + beta * e
      for (k in seq_along(m)) s[[k]][idx[k]] <- s[[k]][idx[k]] + gammas[k] * e
    }
    y
  }
  # DN (no seasonality: one "period" of length 1 with gamma 0)
  y <- sim_damped(600, 1, 0.3, 0.05, 0, 0.9, seed = 2)
  f <- ets(y, model = "DN", boxcox = "none")
  expect_equal(f$par, c(0.32, 0.05, 0.94), tolerance = 0.03)
  # DA with two periods
  y <- sim_damped(600, c(4, 10), 0.3, 0.05, c(0.15, 0.1), 0.9, seed = 2)
  f <- ets(y, model = "DA", seasonal_periods = c(4, 10), boxcox = "none")
  expect_equal(f$par, c(0.3, 0.05, 0.9, 0.15, 0.1), tolerance = 0.15)
})

test_that("bounds = 'usual' with several periods keeps every fit in the usual region", {
  set.seed(1)
  m1 <- 4; m2 <- 10; n <- 200
  tt <- seq_len(n)
  y <- 10 + 0.02 * tt + sin(2 * pi * tt / m1) + 0.7 * cos(2 * pi * tt / m2) +
    cumsum(rnorm(n, sd = 0.05)) + rnorm(n, sd = 0.2)
  for (code in c("NA", "AA", "DA")) {
    f <- ets(y, model = code, seasonal_periods = c(m1, m2), boxcox = "none")
    expect_true(in_usual_region(f$par, code != "NA", 2), info = code)
    if (code == "DA") expect_true(f$par[3] >= 0.8 - 1e-8 && f$par[3] <= 0.98 + 1e-8)
    # parameters on a bound have no standard error; the rest do
    on <- names_on_bound <- f$at_bound
    pn <- c("level", if (code != "NA") "slope", if (code == "DA") "damp", "season1", "season2")
    se <- sqrt(diag(f$covpar))[seq_along(pn)]
    expect_true(all(is.nan(se[pn %in% on])), info = code)
    expect_true(all(is.finite(se[!pn %in% on])), info = code)
  }
})

test_that("fast mode (the default) skips the decomposition only", {
  y <- log(as.numeric(box_jenkins_airpas))
  f <- ets(y, model = "AA", boxcox = "none")
  expect_null(f$comp)
  g <- ets(y, model = "AA", boxcox = "none", fast = FALSE)
  expect_equal(dim(g$comp), c(length(y), 4L))
  expect_equal(f$py, g$py)
  expect_equal(f$par, g$par)
  expect_equal(f$table, g$table)
  # automatic selection: same winner and fit, comp only on request
  fa <- ets(y, seasonal_periods = 12, boxcox = "none")
  ga <- ets(y, seasonal_periods = 12, fast = FALSE, boxcox = "none")
  expect_null(fa$comp)
  expect_false(is.null(ga$comp))
  expect_identical(fa$auto$best_code, ga$auto$best_code)
  expect_equal(fa$py, ga$py)
})

test_that("type selection re-scores on the common sample size without re-fitting", {
  y <- log(as.numeric(box_jenkins_airpas))
  a <- model_ets_auto(y, seasonal_periods = 12)
  ok <- Filter(function(c) c$ok, a$tried)
  n <- ok[[1]]$info_n
  for (cand in ok) {
    # the criterion of a CML fit restricted to the same sample size, i.e.
    # with each candidate's own parameter penalty
    ref <- model_ets(y, model = cand$code, method = "CML", info_criterion_ref_n = n)
    expect_equal(cand$aicc, ref$AICc, tolerance = 1e-4, info = cand$code)
  }
})

test_that("method_ident: the type selection by CML (default) or EML; method the final fit", {
  y <- log(as.numeric(box_jenkins_airpas))
  a_cml <- model_ets_auto(y, seasonal_periods = 12)
  expect_equal(ets(y, seasonal_periods = 12, boxcox = "none")$par, a_cml$fit$par)
  expect_equal(ets(y, seasonal_periods = 12, boxcox = "none", method_ident = "CML")$par, a_cml$fit$par)
  a_eml <- model_ets_auto(y, seasonal_periods = 12, ident_method = "EML")
  f <- ets(y, seasonal_periods = 12, boxcox = "none", method_ident = "EML")
  expect_equal(f$par, a_eml$fit$par)
  # the candidates are the EML fits, re-scored on a common sample
  ok <- Filter(function(c) c$ok, a_eml$tried)
  expect_true(length(ok) >= 4L)
  expect_equal(length(unique(vapply(ok, `[[`, 0, "info_n"))), 1L)
  for (cand in ok) {
    ref <- model_ets(y, model = cand$code, method = "EML", components = FALSE, exact_criteria = TRUE)
    expect_equal(cand$par, as.numeric(ref$par), tolerance = 1e-5, info = cand$code)
  }
  # the selected type estimated by `method`, as if it had been given
  g <- ets(y, model = f$es_type, seasonal_periods = 12, boxcox = "none")
  expect_equal(f$par, g$par)
  fc <- ets(y, seasonal_periods = 12, boxcox = "none", method_ident = "EML", method = "CML")
  expect_equal(fc$es_type, f$es_type)
  expect_match(fc$table, "Estimation method: conditional", fixed = TRUE)
  expect_equal(fc$par, ets(y, model = f$es_type, seasonal_periods = 12, boxcox = "none", method = "CML")$par)
  expect_error(ets(y, seasonal_periods = 12, method_ident = "HR"))
})

test_that("method_ident: ARMA identification; trigonometric selection always exact", {
  y <- log(as.numeric(box_jenkins_airpas))
  # ARMA identification: CML (default) is the internal default
  d <- ets(y, model = "AA", seasonal_periods = 12, boxcox = "none", arma = "auto")
  m <- model_ets(y, model = "AA12", arma_auto = TRUE, components = FALSE)
  expect_equal(d$par, m$par)
  e <- ets(y, model = "AA", seasonal_periods = 12, boxcox = "none", arma = "auto", method_ident = "EML")
  expect_false(is.null(e$arma_identification))
  expect_true(is.finite(e$arma_identification$score_white_noise) || !e$arma_identification$kept)
  # with type selection the final fit's ARMA identification follows method_ident too
  ea <- ets(y, seasonal_periods = 12, boxcox = "none", arma = "auto", method_ident = "EML")
  expect_equal(ea$arma, ets(y, model = ea$es_type, seasonal_periods = 12, boxcox = "none",
                            arma = "auto", method_ident = "EML")$arma)
  # trigonometric seasonality: the type selection is exact whatever method_ident
  t1 <- ets(y, seasonal_periods = 12, harmonics = c(12, 6), boxcox = "none")
  t2 <- ets(y, seasonal_periods = 12, harmonics = c(12, 6), boxcox = "none", method_ident = "EML")
  expect_equal(t1$es_type, t2$es_type)
  expect_equal(t1$par, t2$par)
})

test_that("ets: requested Box-Cox on non-positive data errors, the default is skipped", {
  y <- log(as.numeric(box_jenkins_airpas)) - 6
  expect_error(ets(y, model = "AA", boxcox = "auto"), "needs positive data")
  expect_error(ets(y, model = "AA", boxcox = "loglevel"), "needs positive data")
  expect_error(ets(y, seasonal_periods = 12, boxcox = "fixed", boxcox_lambda = 0), "needs positive data")
  f <- ets(y, model = "AA")                          # default: HK -> auto, not applicable
  expect_true(is.na(f$boxcox_lambda))
  expect_equal(f$par, ets(y, model = "AA", boxcox = "none")$par)
  expect_true(is.na(with_gm(ets(y, model = "AA"))$boxcox_lambda))
})

test_that("ets: a given type needs one model per input; orientation of y and u", {
  y <- log(as.numeric(box_jenkins_airpas))
  set.seed(2)
  x <- cbind(rnorm(144), rnorm(144))
  expect_error(ets(y, u = x, model = "AA", boxcox = "none"), "(2), got 0", fixed = TRUE)
  expect_error(ets(y, model = c("AA", "(w)"), boxcox = "none"), "(0), got 1", fixed = TRUE)
  expect_equal(ets(matrix(y, 1), model = "AA", boxcox = "none")$par,
               ets(y, model = "AA", boxcox = "none")$par)
  m <- c("AA", "(w1)", "(w2)")
  expect_equal(ets(y, u = t(x), model = m, h = matrix(0, 12, 2), boxcox = "none")$par,
               ets(y, u = x, model = m, h = matrix(0, 12, 2), boxcox = "none")$par)
})

test_that("ets: the table header shows the Box-Cox lambda when a transform is applied", {
  y <- as.numeric(box_jenkins_airpas)
  f <- ets(y, model = "AA", boxcox = "fixed", boxcox_lambda = 0)
  expect_match(f$table, "\nModel: [^\n]*\nBox-Cox lambda: 0.0000\n")
  expect_false(grepl("Box-Cox", ets(log(y), model = "AA", boxcox = "none")$table))
  fa <- ets(y, seasonal_periods = 12)                   # default HK -> Guerrero
  expect_match(fa$table, sprintf("Box-Cox lambda: %.4f\n", fa$boxcox_lambda), fixed = TRUE)
})

test_that("components() of a fast fit is the comp of fast = FALSE, without refitting", {
  ap <- box_jenkins_airpas
  ap[c(20:22, 100)] <- NA
  set.seed(1)
  x <- rnorm(144)
  cases <- list(
    list(y = ap),                                                   # automatic, Guerrero, gaps
    list(y = box_jenkins_airpas, model = "DA", outlier = 3.2, boxcox = "loglevel"),
    list(y = log(as.numeric(box_jenkins_airpas)) + 0.5 * x, u = x, model = c("AA", "(w0+w1*B)"), boxcox = "none"),
    list(y = as.numeric(log(box_jenkins_airpas)), model = "AA", seasonal_periods = 4, boxcox = "none"),
    list(y = electricity_Spain$demand[1:1344], model = "NA", seasonal_periods = c(24, 168)),
    list(y = Nile, boxcox = "none", outlier = 3.2))
  for (a in cases) {
    f1 <- do.call(ets, a)
    f2 <- do.call(ets, c(a, fast = FALSE))
    expect_null(f1$comp)
    expect_identical(components(f1), f2$comp)
    expect_identical(components(f2), f2$comp)
  }
  expect_error(components(structure(list(), class = "tsengine_ets")), "ets()", fixed = TRUE)
})

test_that("ets() residuals: the reduced form's exact prediction errors, not padded, dated", {
  y <- log(AirPassengers)
  f <- ets(y, model = "AA", boxcox = "none", h = NULL)
  expect_null(f[["e"]])
  expect_length(f$residuals, length(y) - 13)       # (1-B)(1-B12)
  expect_true(all(is.finite(f$residuals)))
  r <- f$residuals
  expect_identical(residuals(f), r)
  expect_s3_class(r, "ts")
  expect_equal(stats::tsp(r)[2], stats::tsp(y)[2])
  # those of the reduced form fitted by tf() at the same parameters
  m <- model_ets(as.numeric(y), model = "AA12", method = "NONE", par0 = f$par, bounds = "none",
                 components = FALSE, h = 12)
  expect_equal(as.numeric(f$residuals), m$residuals, tolerance = 1e-8)
})
