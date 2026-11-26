airline <- "(1+a1*B)(1+a12*B12)/(1-B)(1-B12)"

test_that("only tf is exported; model_tf/model_tf_auto are internal", {
  # read NAMESPACE itself: under devtools::load_all() every function is exported
  ns <- readLines(system.file("NAMESPACE", package = "tsengine"))
  exports <- sub("^export\\((.*)\\)$", "\\1", grep("^export\\(", ns, value = TRUE))
  expect_true("tf" %in% exports)
  expect_false(any(c("model_tf", "model_tf_auto") %in% exports))
})

test_that("tf with a model is model_tf", {
  y <- log(box_jenkins_airpas)
  f <- tf(y, model = airline, boxcox = "none")
  f0 <- model_tf(y, model = airline)
  expect_s3_class(f, "tsengine_fit")
  expect_equal(f$par, f0$par)
  expect_equal(as.numeric(f$py), f0$py)
  expect_equal(stats::tsp(f$py), c(1961, 1961 + 11 / 12, 12))  # dated like y
  expect_null(f$auto)
  expect_true(is.na(f$boxcox_lambda))
  # numeric-orders form too
  f2 <- tf(y, model = list(c(0, 1, 1, 0, 1, 1, 12)), boxcox = "none")
  expect_equal(f2$par, f$par, tolerance = 1e-4, ignore_attr = TRUE)
})

test_that("automatic models with a constant or outlier terms forecast the whole horizon", {
  # Regression: the constant (and the outlier dummies of the robust
  # identification) are inputs, and a plain count horizon used to be read as
  # the next value of the first input -- one meaningless forecast.
  y <- as.numeric(nile_river)
  f <- with_gm(tf(y, h = 10)) # AR(1) + mean, the search's own fit
  expect_true(f$auto$include_mean)
  expect_length(f$py, 10)
  ar1 <- f$par[1]; mu <- f$par[2]
  expect_equal(as.numeric(f$py), mu + ar1^(1:10) * (y[100] - mu), tolerance = 1e-6)
  expect_length(tf(y, h = 10, max_d = 0)$py, 10)

  # robust, LS dummies as inputs: log box_jenkins_airpas with a 0.3 level shift at 80
  # (on Nile the robust identification ends in white noise + mean, with
  # which the 1899 shift is not detected)
  la <- log(as.numeric(box_jenkins_airpas))
  ys <- la + 0.3 * (seq_along(la) >= 80)
  o <- with_gm(tf(ts(ys[1:132], frequency = 12), h = 12, outlier = 3.5))
  expect_true(any(grepl("^\\(LS80\\)", o$model)))
  expect_length(o$py, 12)
  expect_true(all(abs(o$py - ys[133:144]) < 0.15))
})

test_that("tf without a model identifies it like model_tf_auto under identification = \"HK\"", {
  y <- log(box_jenkins_airpas)
  f <- tf(y, seasonal_periods = 12, boxcox = "none")
  a <- model_tf_auto(y, seasonal_periods = 12)
  expect_equal(f$auto$noise_orders, c(0, 1, 1, 0, 1, 1, 12))
  expect_equal(f$auto$noise_orders, a$noise_orders)
  expect_equal(f$par, a$fit$par)
  expect_length(f$py, 12)
  expect_true(length(f$auto$tried) > 1)
  expect_output(print(f), "Automatic identification: ARIMA\\(0,1,1\\)\\(0,1,1\\)\\[12\\]")
  expect_match(f$table, "Model: ARIMA(0,1,1)(0,1,1)[12]\n", fixed = TRUE)
})

test_that("tf() defaults to identification = \"HK\" and no Box-Cox; GM, loglevel/auto on request", {
  y <- as.numeric(box_jenkins_airpas)  # raw (not logged), so the Box-Cox decision has something to decide
  f <- tf(log(y), seasonal_periods = 12)
  expect_true(is.na(f$boxcox_lambda))
  expect_equal(f$par, tf(log(y), seasonal_periods = 12)$par)
  expect_equal(f$auto$noise_orders,
               model_tf_auto(log(y), seasonal_periods = 12, identification_method = "HR")$noise_orders)
  fgm <- with_gm(tf(log(y), seasonal_periods = 12))
  a <- model_tf_auto_gm(log(y), seasonal_periods = 12, boxcox = "none")
  expect_equal(fgm$auto$noise_orders, a$noise_orders)
  expect_equal(fgm$par, a$fit$par)
  expect_output(print(fgm), "Automatic identification: ARIMA")
  # the Box-Cox default doesn't depend on identification either
  expect_true(is.na(with_gm(tf(y, seasonal_periods = 12))$boxcox_lambda))

  fll <- with_gm(tf(y, seasonal_periods = 12, boxcox = "loglevel"))
  expect_equal(fll$boxcox_lambda, 0)  # Gomez-Maravall's log-level test picks logs
  expect_equal(fll$auto$noise_orders, a$noise_orders)
  fhk <- tf(y, seasonal_periods = 12, boxcox = "auto")
  expect_equal(fhk$boxcox_lambda, -0.29, tolerance = 0.02)  # Guerrero's method
})

test_that("seasonal_periods defaults to frequency(y) for ts input", {
  f <- tf(ts(log(as.numeric(box_jenkins_airpas)), frequency = 12), h = NULL, boxcox = "none")
  expect_equal(f$auto$noise_orders, c(0, 1, 1, 0, 1, 1, 12))
  expect_length(f$py, 0)
})

test_that("identified model is refitted with outlier detection and method", {
  y <- log(as.numeric(box_jenkins_airpas))
  y[100:144] <- y[100:144] + 0.3
  f <- tf(y, seasonal_periods = 12, outlier = 3.5, method = "CML", boxcox = "none")
  expect_true(any(grepl("^\\(LS", f$model)))
  expect_true(length(f$model) > 1)
})

test_that("outlier detection in automatic mode switches to the robust identification algorithm", {
  y <- log(as.numeric(box_jenkins_airpas))
  y[50] <- y[50] + 0.5
  y[100:144] <- y[100:144] + 0.3

  for (f in list(with_gm(tf(y, seasonal_periods = 12, outlier = 3.5, boxcox = "none")),
                 tf(y, seasonal_periods = 12, outlier = 3.5, boxcox = "none"))) {
    expect_true(any(grepl("^AO50", f$model)))
    expect_true(any(grepl("LS100", f$model)))
  }

  # no outliers requested: the plain, single-pass search still runs
  # (matches the already-established reference for GM's own identification)
  f_plain <- with_gm(tf(y, seasonal_periods = 12, boxcox = "none"))
  expect_equal(f_plain$auto$noise_orders, c(1, 1, 0, 0, 1, 1, 12))

  # outlier requested but with u present: modelTFautoRobust() doesn't support
  # fixed inputs at all, so this always falls back to the plain search
  # (identify once, then one outlier-detection refit), for either engine
  set.seed(5)
  x <- cumsum(rnorm(length(y)))
  f_u <- tf(y + 0.5 * x, u = x, seasonal_periods = 12, outlier = 3.5,
           boxcox = "none")
  expect_true(any(grepl("u1_b0", f_u$model)))
})

test_that("inputs in automatic mode: default gain, NA noise with string or orders", {
  # identification = "HK": GM's differencing/mean decision (gomezDifferencing())
  # doesn't account for a fixed input's own effect (an inherent property of the
  # book's own procedure, see autoarima.h), so it isn't guaranteed to recover a
  # known mean/gain on a synthetic series like this the way HK's stepwise
  # search does (which decides the mean jointly with the input via full ML);
  # a hand-written input DSL string (f2 below) needs identification = "HK"
  # regardless -- GM's search is always Hannan-Rissanen-based, which never
  # supports FixedInput::model (same restriction as HK's own
  # identificationMethod = HannanRissanen).
  set.seed(1)
  n <- 200
  z <- rnorm(n)
  yy <- 10 + 2 * z + as.numeric(arima.sim(list(ar = 0.5), n))

  f <- tf(yy, u = z, h = matrix(c(0, 1, -1), 3, 1), boxcox = "none")
  expect_true(f$auto$include_mean)
  expect_equal(f$model[2], "(u1_b0)")
  expect_equal(unname(f$par[length(f$par) - 1]), 2, tolerance = 0.1)   # gain
  expect_length(f$py, 3)
  expect_true(all(is.finite(f$py)))

  f2 <- tf(yy, u = z, model = c(NA, "(w0+w1*B)"), h = 3, boxcox = "none")
  expect_equal(f2$model[2], "(w0+w1*B)")
  expect_match(f2$table, "Model: ARIMA\\([0-9,]+\\) \\+ inputs \\+ constant\n")

  f3 <- tf(yy, u = z, model = list(NA, c(1, 0)), h = 3, boxcox = "none")
  expect_equal(f3$model[2], "(u1_b0+u1_b1*B1)")
})

test_that("Box-Cox works with a given model and in automatic mode", {
  f <- tf(as.numeric(box_jenkins_airpas), model = airline, boxcox = "fixed", boxcox_lambda = 0)
  expect_equal(f$par, tf(log(box_jenkins_airpas), model = airline, boxcox = "none")$par)
  expect_equal(f$boxcox_lambda, 0)

  fa <- tf(as.numeric(box_jenkins_airpas), model = airline, boxcox = "auto", seasonal_periods = 12)
  expect_equal(fa$boxcox_lambda, -0.29, tolerance = 0.02)

  f2 <- tf(as.numeric(box_jenkins_airpas), seasonal_periods = 12, boxcox = "fixed", boxcox_lambda = 0)
  expect_equal(f2$auto$noise_orders, c(0, 1, 1, 0, 1, 1, 12))
  expect_output(print(f2), "Box-Cox lambda")
})

test_that("tf argument validation", {
  y <- log(box_jenkins_airpas)
  expect_error(tf(y, 12), "u must have at least as many rows")
  expect_error(tf(y, par0 = 0.1), "par0 requires an explicit model")
  expect_error(tf(y, method = "NONE"), "requires an explicit model")
  expect_error(tf(y, u = cbind(1:144, 1:144), model = c(NA, "(w)")), "one element per column")
})

test_that("coefficients can be functions of parameters (constraints)", {
  y <- log(as.numeric(box_jenkins_airpas))
  f0 <- tf(y, model = airline, h = NULL)
  a1 <- f0$par[1]  # negative on this series
  # positivity via exp(), a (-1, 1) range via logistic(): same fit, reparametrized
  fe <- tf(y, model = "(1-exp(b1)*B)(1+a12*B12)/(1-B)(1-B12)", h = NULL)
  expect_equal(-exp(fe$par[1]), a1, tolerance = 1e-4, ignore_attr = TRUE)
  expect_equal(fe$obj, f0$obj, tolerance = 1e-6)
  fl <- tf(y, model = "(1+(2*logistic(c1)-1)*B)(1+a12*B12)/(1-B)(1-B12)", h = NULL)
  expect_equal(2 * plogis(fl$par[1]) - 1, a1, tolerance = 1e-4, ignore_attr = TRUE)
  # division, powers and unary minus after an operator
  fd <- tf(y, model = "(1+a1^1*B)(1+a12/1*B12)/(1-B)(1-B12)", h = NULL)
  expect_equal(fd$par, f0$par, tolerance = 1e-6, ignore_attr = TRUE)
  fm <- tf(y, model = "(1+-1*m1*B)(1+a12*B12)/(1-B)(1-B12)", h = NULL)
  expect_equal(fm$par[1], -a1, tolerance = 1e-4, ignore_attr = TRUE)
  # a purely numeric expression is a constant: still a differencing operator
  fc <- tf(y, model = "(1+a1*B)(1+a12*B12)/(1-(3-2)*B)(1-2^0*B12)", h = NULL)
  expect_equal(fc$par, f0$par, tolerance = 1e-6, ignore_attr = TRUE)
  # a sum constraint: the third MA coefficient is tied to the first two
  fs <- tf(y, model = "(1+a*B+b*B2+(a+b)*B3)/(1-B)(1-B12)", h = NULL)
  expect_length(fs$par, 2)
})

test_that("malformed model strings are errors, not silently misread", {
  y <- log(as.numeric(box_jenkins_airpas))
  expect_error(tf(y, model = "(1+a*B+exp(b)*B2/(1-B)", h = NULL), "unbalanced parentheses")
  expect_error(tf(y, model = "(1+foo(a)*B)/(1-B)", h = NULL), "unknown function 'foo'")
  expect_error(tf(y, model = "(1+exp(a,b)*B)/(1-B)", h = NULL), "takes 1 argument")
  expect_error(tf(y, model = "(1+a*B)*(1-B)", h = NULL), "outside parentheses")
  expect_error(tf(y, model = "(1+(a+)*B)/(1-B)", h = NULL), "invalid coefficient expression")
  expect_error(tf(y, model = "(1+B^0*B12)/(1-B)", h = NULL), "backshift operator")
})

test_that("an IO outlier works with a noise numerator not in parentheses", {
  set.seed(1)
  e <- rnorm(200)
  e[120] <- 12
  z <- cumsum(stats::filter(e, 0.6, "recursive"))
  f <- tf(z, model = "1/(1-ar1*B)(1-B)", outlier = c(3, 0, 1, 0, 0), h = NULL, boxcox = "none")
  expect_equal(f$model[2], "(IO120)(1)/(1-ar1*B)(1-B)")
  expect_equal(unname(f$par), c(0.6, 12), tolerance = 0.05)
})

test_that("lower/upper: a parameter on a bound is held there and the rest refitted", {
  y <- log(as.numeric(box_jenkins_airpas))
  f0 <- tf(y, model = airline, h = NULL, boxcox = "none")
  expect_lt(f0$par[1], -0.3)  # a1 is about -0.40
  f <- tf(y, model = airline, h = NULL, lower = c(a1 = -0.3), boxcox = "none")
  expect_equal(f$at_bound, "a1")
  expect_equal(unname(f$par[1]), -0.3)
  se <- sqrt(diag(f$covpar))
  expect_true(is.nan(se[1]))
  expect_true(is.finite(se[2]))
  expect_match(f$table, "at bound", fixed = TRUE)
  expect_false(f$convergence %in% c("max iterations", "max function evaluations", "non-convergence"))
  # same by position, NA = unbounded
  fp <- tf(y, model = airline, h = NULL, lower = c(-0.3, NA), boxcox = "none")
  expect_equal(fp$par, f$par)
  # an inactive bound changes nothing
  fi <- tf(y, model = airline, h = NULL, lower = c(a1 = -0.9), upper = c(a12 = 0.5), boxcox = "none")
  expect_length(fi$at_bound, 0)
  expect_equal(fi$par, f0$par, tolerance = 1e-6)
  expect_error(tf(y, model = airline, lower = c(b1 = 0), boxcox = "none"), "unknown parameter 'b1'")
  expect_error(tf(y, model = airline, lower = c(0, 0, 0), boxcox = "none"), "has 3 elements")
})

test_that("method = 'NONE' estimates nothing: par stays at par0", {
  y <- log(as.numeric(box_jenkins_airpas))
  p <- c(-0.4, -0.6)
  f <- tf(y, model = airline, method = "NONE", par0 = p, h = 6, boxcox = "none")
  expect_equal(unname(f$par), p)
  expect_match(f$table, "No estimation", fixed = TRUE)
  expect_length(f$py, 6)
  f2 <- tf(y, model = airline, method = "NONE", par0 = c(-0.2, -0.2), h = 6, boxcox = "none")
  expect_false(isTRUE(all.equal(f$obj, f2$obj)))
})

test_that("method_ident chooses the HK search's scoring (HR by default); method the final fit", {
  y <- log(as.numeric(box_jenkins_airpas))
  f_hr <- tf(y, seasonal_periods = 12, boxcox = "none")
  f_cml <- tf(y, seasonal_periods = 12, boxcox = "none", method_ident = "CML")
  f_eml <- tf(y, seasonal_periods = 12, boxcox = "none", method_ident = "EML")
  expect_equal(f_hr$auto$noise_orders,
               model_tf_auto(y, seasonal_periods = 12, identification_method = "HR")$noise_orders)
  expect_equal(f_cml$auto$noise_orders,
               model_tf_auto(y, seasonal_periods = 12, exact_search_max_n = 0)$noise_orders)
  a_eml <- model_tf_auto(y, seasonal_periods = 12, exact_search_max_n = Inf, exact_search_max_period = Inf)
  expect_equal(f_eml$auto$noise_orders, a_eml$noise_orders)
  expect_equal(f_eml$par, a_eml$fit$par)
  # fast is ignored
  expect_equal(tf(y, seasonal_periods = 12, boxcox = "none", fast = FALSE)$par, f_hr$par)
  # the final estimation follows `method` whatever the search
  for (mi in c("HR", "CML", "EML")) {
    f <- tf(y, seasonal_periods = 12, boxcox = "none", method = "CML", method_ident = mi)
    expect_match(f$table, "Estimation method: conditional", fixed = TRUE)
    f <- tf(y, seasonal_periods = 12, boxcox = "none", method_ident = mi)
    expect_false(grepl("Estimation method: conditional", f$table, fixed = TRUE))
  }
  expect_error(tf(y, seasonal_periods = 12, method_ident = "ML"))
  # a rational input: the default falls back to CML (Hannan-Rissanen can't
  # take it), an explicit "HR" is an error
  set.seed(1)
  x <- rnorm(length(y))
  yx <- y + 0.3 * as.numeric(stats::filter(x, 0.5, "recursive"))
  fx <- tf(yx, u = x, model = list(NA, c(0, 1)), boxcox = "none", h = NULL)
  expect_s3_class(fx, "tsengine_fit")
  expect_equal(fx$par, tf(yx, u = x, model = list(NA, c(0, 1)), boxcox = "none", h = NULL,
                          method_ident = "CML")$par)
  expect_error(tf(yx, u = x, model = list(NA, c(0, 1)), boxcox = "none", h = NULL, method_ident = "HR"),
               "method_ident")
  expect_error(tf(yx, u = x, model = c(NA, "(w0)"), boxcox = "none", h = NULL, method_ident = "HR"),
               "method_ident")
  # a static gain is fine with HR
  expect_s3_class(tf(yx, u = x, boxcox = "none", h = NULL, method_ident = "HR"), "tsengine_fit")
})

test_that("conditional forecasts of a short series: fewer residuals than MA lags, zero steps", {
  # 37 monthly observations, (1,0,0)(1,1,0)[12]: 12 conditional residuals for
  # the 12 lags of the seasonal difference's MA in the forecast recursion
  y <- log(as.numeric(box_jenkins_airpas))[1:37]
  m <- "1/(1-ar1*B1)(1-sar1_1*B12)(1-B12)"
  drift <- matrix(seq_along(y))
  f <- model_tf(y, u = drift, model = c(m, "(u1_b0)"), method = "CML", h = matrix(37 + 1:6))
  expect_length(f$py, 6)
  expect_true(all(is.finite(f$py)))
  expect_length(model_tf(y, model = m, method = "CML", h = 0)$py, 0)
  expect_length(model_tf(y, model = m, method = "CML", h = 6)$py, 6)
  # the identification's internal refits by CML after an exact search
  expect_s3_class(tf(y, seasonal_periods = 12, method_ident = "EML", method = "CML"), "tsengine_fit")
})

test_that("method_ident applies to the outlier-robust identification rounds", {
  y <- log(as.numeric(box_jenkins_airpas))
  y[60] <- y[60] + 0.3
  for (mi in c("HR", "CML", "EML")) {
    f <- tf(y, seasonal_periods = 12, outlier = 3.5, method_ident = mi)
    expect_s3_class(f, "tsengine_fit")
    expect_length(f$auto$noise_orders, 7L)
  }
  r_cml <- model_tf_auto_robust(y, seasonal_periods = 12, identification = "HK", critical_value = 3.5,
                                identification_method = "ML", h = 12)
  expect_equal(tf(y, seasonal_periods = 12, outlier = 3.5, method_ident = "CML")$auto$noise_orders,
               r_cml$identification$noise_orders)
})

test_that("Box-Cox on data that can't take it is an error", {
  y <- log(as.numeric(box_jenkins_airpas))
  mod <- "(1+a*B)/(1-B)"
  expect_error(tf(y - 6, model = mod, boxcox = "loglevel"), "needs positive data")
  expect_error(tf(y - 6, model = mod, boxcox = "auto"), "negative")
  expect_error(tf(y - 6, model = mod, boxcox = "fixed", boxcox_lambda = 0), "needs positive data")
  expect_error(tf(c(0, y), model = mod, boxcox = "auto"), "zero")
  expect_error(tf(y - 6, boxcox = "loglevel"), "needs positive data")      # automatic mode too
  # a fixed lambda of 1 is only a shift; zeros are fine for a lambda above 0
  expect_s3_class(tf(y - 6, model = mod, boxcox = "fixed", boxcox_lambda = 1, h = NULL), "tsengine_fit")
  expect_s3_class(tf(c(0, y), model = mod, boxcox = "fixed", boxcox_lambda = 0.5, h = NULL), "tsengine_fit")
})

test_that("a row-vector y and a u with time along its columns are reoriented", {
  y <- log(as.numeric(box_jenkins_airpas))
  mod <- "(1+a*B)/(1-B)"
  expect_equal(tf(matrix(y, 1), model = mod, h = 3)$par, tf(y, model = mod, h = 3)$par)
  set.seed(1)
  x <- cbind(rnorm(144), rnorm(144))
  m <- c(mod, "(w1)", "(w2)")
  a <- tf(y, u = x, model = m, h = matrix(0, 3, 2))
  b <- tf(y, u = t(x), model = m, h = matrix(0, 3, 2))
  expect_equal(b$par, a$par)
  expect_equal(tf(y, u = t(rbind(x, 0)), model = m)$py, tf(y, u = rbind(x, 0), model = m)$py)
})

test_that("the number of input models must match the number of inputs", {
  y <- log(as.numeric(box_jenkins_airpas))
  x <- cbind(rnorm(144), rnorm(144))
  expect_error(tf(y, u = x, model = "(1+a*B)/(1-B)"), "(2), got 0", fixed = TRUE)
  expect_error(tf(y, model = c("(1+a*B)/(1-B)", "(w)")), "(0), got 1", fixed = TRUE)
  expect_error(tf(y, u = x, model = c(NA, "(w1)")), "(2), got 1", fixed = TRUE)
  expect_error(tf(y, u = x, model = list(c(0, 1, 1), c(0, 0))), "(2), got 1", fixed = TRUE)
})

test_that("the table's Model line shows the model's orders", {
  y <- log(as.numeric(box_jenkins_airpas))
  m <- "(1-ma1*B-ma2*B2-ma3*B3)(1-sma1*B12-sma2*B24)/(1-ar1*B-ar2*B2-ar3*B3-ar4*B4-ar5*B5)(1-B)(1-B12)"
  f <- tf(y, model = m, h = NULL)
  expect_match(f$table, "Model: ARIMA(5,1,3)(0,1,2)[12]\n", fixed = TRUE)
  expect_equal(f$model[1], m)                                          # the model itself is whole
  expect_match(tf(y, model = list(c(0, 1, 1, 0, 1, 1, 12)), h = NULL)$table,
               "Model: ARIMA(0,1,1)(0,1,1)[12]\n", fixed = TRUE)
  lbl <- function(s, p = integer(0)) noise_model_label(s, p)
  expect_equal(lbl("(1+a*B)(1+b*B12)/(1-B)(1-B12)"), "ARIMA(0,1,1)(0,1,1)[12]")
  expect_equal(lbl("1/(1-ar1*B)(1-B)"), "ARIMA(1,1,0)")
  expect_equal(lbl("(1+a*B+b*B3)/(1-B)"), "ARIMA(0,1,[1,3])")                # gaps
  expect_equal(lbl("(1+a*B)/(1-p*B)(1-q*B)"), "ARIMA(2,0,1)")                 # factors add up
  expect_equal(lbl("(1+(2*logistic(c)-1)*B)/(1-exp(b)*B4)", 4), "ARIMA(0,0,1)(1,0,0)[4]")
  expect_equal(lbl("(1+a*B2)", 2), "ARIMA(0,0,0)(0,0,1)[2]")                 # a known period
  expect_equal(lbl("(1+a*B2)"), "ARIMA(0,0,[2])")
  expect_equal(lbl("(1+a*B)/(1-B)(1-B)(1-B24)(1-B168)"), "ARIMA(0,2,1)(0,1,0)[24](0,1,0)[168]")
  expect_equal(lbl("(1+a*B)/(1-B)"), "ARIMA(0,1,1)")
  expect_equal(lbl("(1+a*B)*(1-B)"), "(1+a*B)*(1-B)")                         # not plain: whole
  # inputs, a constant and outliers are only mentioned
  x <- cumsum(rnorm(144))
  fu <- tf(y + 0.5 * x, u = x, model = c("(1+a*B)(1+b*B12)/(1-B)(1-B12)", "(w0+w1*B)"), h = NULL)
  expect_match(fu$table, "Model: ARIMA(0,1,1)(0,1,1)[12] + inputs\n", fixed = TRUE)
})

test_that("the table header shows the Box-Cox lambda when a transform is applied", {
  y <- as.numeric(box_jenkins_airpas)
  mod <- "(1+a*B)(1+b*B12)/(1-B)(1-B12)"
  f <- tf(y, model = mod, boxcox = "fixed", boxcox_lambda = 0, h = NULL)
  expect_match(f$table, "\nModel: [^\n]*\nBox-Cox lambda: 0.0000\n")
  expect_equal(sum(grepl("Box-Cox lambda", capture.output(print(f)), fixed = TRUE)), 1)  # once
  expect_false(grepl("Box-Cox", tf(log(y), model = mod, h = NULL)$table))
  fa <- tf(y, seasonal_periods = 12, boxcox = "auto", h = NULL)        # automatic mode
  expect_match(fa$table, sprintf("Box-Cox lambda: %.4f\n", fa$boxcox_lambda), fixed = TRUE)
  fl <- strsplit(tf(y, model = mod, boxcox = "fixed", boxcox_lambda = 0, h = NULL)$table, "\n")[[1]]
  i <- grep("^Box-Cox lambda", fl)
  expect_match(fl[i - 1], "^Model: ")
  expect_match(fl[i + 1], "^Estimation method")
})

test_that("the table describes the final model, outliers included as parameters", {
  m <- tf(Nile, outlier = 3.5, model = "(1+a1*B)/(1-B)")
  lines <- strsplit(m$table, "\n")[[1]]
  expect_false(grepl("OUTLIER AUTOMATIC DETECTION", m$table))
  expect_match(m$table, "Model: ARIMA(0,1,1) + outliers\n", fixed = TRUE)     # not each outlier
  expect_equal(m$model[2], "(LS29)/(1-B)")                                       # (all in fit$model)
  row <- strsplit(grep("^LS29 ", lines, value = TRUE), " +")[[1]]
  expect_equal(as.numeric(row[2]), m$par[2], tolerance = 1e-5)
  a1 <- strsplit(grep("^a1 ", lines, value = TRUE), " +")[[1]]
  expect_equal(as.numeric(a1[2]), m$par[1], tolerance = 1e-5)   # the final estimate
  aic <- as.numeric(sub("^AIC: +", "", grep("^AIC:", lines, value = TRUE)))
  expect_equal(aic, m$AIC, tolerance = 1e-5)
  # missing values are still reported
  y <- as.numeric(Nile); y[c(10, 60)] <- NA
  expect_match(tf(y, outlier = 3.5, model = "(1+a1*B)/(1-B)")$table, "Missing values: 2\n", fixed = TRUE)
})

test_that("exact ML forecasts are the exact (finite-sample) predictions", {
  # stats::arima's Kalman predictions at the same parameters
  m <- tf(Nile, outlier = 3.5, model = "(1+a1*B)/(1-B)", h = 12)
  step <- as.numeric(time(Nile) >= 1899)
  ar <- stats::arima(Nile, order = c(0, 1, 1), xreg = step, fixed = m$par, transform.pars = FALSE)
  expect_equal(as.numeric(m$py), as.numeric(predict(ar, n.ahead = 12, newxreg = rep(1, 12))$pred),
               tolerance = 1e-5)
  expect_equal(as.numeric(m$py[1]), mean(Nile[29:100]), tolerance = 1e-4)  # MA cancels: the level

  y <- log(as.numeric(box_jenkins_airpas))
  f <- tf(y, model = "(1+a*B)(1+b*B12)/(1-B)(1-B12)", h = 12)
  a2 <- stats::arima(y, order = c(0, 1, 1), seasonal = list(order = c(0, 1, 1), period = 12),
                     fixed = f$par, transform.pars = FALSE)
  expect_equal(as.numeric(f$py), as.numeric(predict(a2, n.ahead = 12)$pred), tolerance = 1e-6)
})

test_that("automatically detected outliers appear as '+ outliers' in the Model line", {
  y <- as.numeric(Nile)
  # log box_jenkins_airpas with a level shift of 0.3 from sample 80 (the robust
  # identification on Nile settles on white noise + mean, with which the
  # 1899 shift is not detected).
  la <- log(as.numeric(box_jenkins_airpas))
  ys <- ts(la + 0.3 * (seq_along(la) >= 80), frequency = 12)
  ro <- with_gm(tf(ys, outlier = 3.5, h = 3))      # robust: outliers as inputs too
  line <- grep("^Model: ", strsplit(ro$table, "\n")[[1]], value = TRUE)
  expect_match(line, " [+] outliers$")
  expect_false(grepl("LS[0-9]", line))
  expect_true(any(grepl("^LS[0-9]+ ", strsplit(ro$table, "\n")[[1]])))  # rows of the table
  e <- ets(y, model = "NN", outlier = 3.5, boxcox = "none")
  expect_match(e$table, "Model: [^\n]* [+] outliers\n")
  # no outliers, no suffix
  expect_false(grepl("outliers", tf(y, model = "(1+a1*B)/(1-B)", outlier = 10)$table))
})

test_that("several seasonal periods are estimated by CML unless EML is asked for", {
  set.seed(3)
  n <- 400
  y <- 10 + sin(2 * pi * (1:n) / 4) + cos(2 * pi * (1:n) / 10) + cumsum(rnorm(n, sd = 0.1)) + rnorm(n, sd = 0.3)
  mod <- "(1+a*B)(1+b*B4)(1+c*B10)/(1-B)(1-B4)(1-B10)"
  method_of <- function(f) sub("^Estimation method: ", "", grep("^Estimation method:", strsplit(f$table, "\n")[[1]], value = TRUE))
  expect_equal(method_of(tf(y, model = mod, seasonal_periods = c(4, 10), h = NULL)), "conditional")
  expect_equal(method_of(tf(y, model = mod, seasonal_periods = c(4, 10), method = "EML", h = NULL)), "exact")
  expect_equal(method_of(tf(y, model = list(c(0, 1, 1, 0, 1, 1, 0, 1, 1, 4, 10)), h = NULL)), "conditional")
  expect_equal(method_of(tf(y, model = mod, h = NULL)), "exact")              # periods not given
  expect_equal(method_of(tf(y, model = mod, seasonal_periods = 4, h = NULL)), "exact")
  expect_equal(method_of(tf(y, seasonal_periods = c(4, 10), max_p = 1, max_q = 1, h = NULL)), "conditional")
  # ets: the same rule
  expect_equal(method_of(ets(y, model = "AA", seasonal_periods = c(4, 10), boxcox = "none")), "conditional")
  expect_equal(method_of(ets(y, model = "AA", seasonal_periods = c(4, 10), boxcox = "none",
                             method = "EML")), "exact")
  expect_equal(method_of(ets(y, seasonal_periods = c(4, 10), boxcox = "none")), "conditional")
  expect_equal(method_of(ets(y, model = "AA", seasonal_periods = 4, boxcox = "none")), "exact")
})

test_that("automatic mode: the search's final fit uses the chosen method and is reused", {
  y <- log(as.numeric(box_jenkins_airpas))
  f <- tf(y, seasonal_periods = 12, method = "CML")
  expect_match(f$table, "Estimation method: conditional", fixed = TRUE)
  a <- model_tf_auto(y, seasonal_periods = 12, identification_method = "HR", method = "CML")
  expect_equal(f$par, a$fit$par)                       # the search's own (CML) fit
  expect_match(a$fit$table, "Estimation method: conditional", fixed = TRUE)
  g <- model_tf_auto_gm(y, seasonal_periods = 12, boxcox = "none", method = "CML")
  expect_match(g$fit$table, "Estimation method: conditional", fixed = TRUE)
  expect_equal(with_gm(tf(y, seasonal_periods = 12, method = "CML"))$par, g$fit$par)
})

test_that("outlier = TRUE takes the threshold from the sample size", {
  n <- 100
  expect_equal(resolve_outlier(TRUE, n), c(qnorm(1 - 0.05 / (2 * 4 * n)), 1, 1, 1, 1, 0.7, 3))
  expect_equal(resolve_outlier(c(TRUE, 1, 0, 1, 0), n)[1], qnorm(1 - 0.05 / (2 * 2 * n)))
  expect_equal(resolve_outlier(FALSE, n), c(0, 1, 1, 1, 1, 0.7, 3))
  expect_equal(resolve_outlier(3.5, n), c(3.5, 1, 1, 1, 1, 0.7, 3))
  expect_error(resolve_outlier(-1, n))
  expect_error(resolve_outlier(rep(1, 8), n))
  y <- as.numeric(nile_river)
  cv <- qnorm(1 - 0.05 / (2 * 4 * length(y)))
  f <- tf(y, model = "(1+a1*B)/(1-B)", outlier = TRUE, h = 5)
  expect_equal(f$outlier[1], cv)
  expect_equal(f$par, tf(y, model = "(1+a1*B)/(1-B)", outlier = cv, h = 5)$par)
  expect_equal(tf(y, model = "(1+a1*B)/(1-B)", h = 5)$outlier[1], 0)
  e <- ets(y, model = "NN", outlier = TRUE, boxcox = "none")
  expect_equal(e$outlier[1], cv)
  expect_equal(e$par, ets(y, model = "NN", outlier = cv, boxcox = "none")$par)
})

test_that("constant = TRUE adds a mean (no differences) or a drift (one difference)", {
  # a mean: the AR(1) + intercept of stats::arima
  f <- tf(Nile, model = "1/(1-a*B)", constant = TRUE, h = 5)
  expect_match(f$table, "Model: ARIMA(1,0,0) + constant\n", fixed = TRUE)
  expect_equal(f$model[2], "(constant)")
  ref <- stats::arima(Nile, order = c(1, 0, 0))
  expect_equal(unname(f$par), unname(coef(ref)[c("ar1", "intercept")]), tolerance = 1e-3)
  expect_equal(as.numeric(f$py), as.numeric(predict(ref, n.ahead = 5)$pred), tolerance = 1e-3)
  expect_equal(unname(tf(Nile, model = list(c(1, 0, 0)), constant = TRUE, h = 5)$par), unname(f$par),
               tolerance = 1e-4)
  # a drift: ARIMA(0,1,1) with a linear trend
  set.seed(7)
  n <- 150
  y <- cumsum(0.5 + arima.sim(list(ma = 0.4), n))
  g <- tf(y, model = "(1+a*B)/(1-B)", constant = TRUE, h = 6)
  expect_match(g$table, "Model: ARIMA(0,1,1) + drift\n", fixed = TRUE)
  ref <- stats::arima(y, order = c(0, 1, 1), xreg = seq_len(n))
  expect_equal(unname(g$par[2]), unname(coef(ref)[2]), tolerance = 1e-3)
  expect_equal(as.numeric(g$py), as.numeric(predict(ref, n.ahead = 6, newxreg = n + 1:6)$pred),
               tolerance = 1e-3)
  # errors
  expect_error(tf(y, model = "(1+a*B)/(1-B)(1-B)", constant = TRUE), "at most one difference")
  expect_error(tf(y, model = "(1+a*B)/(1-B)", constant = "yes"), "NULL, TRUE or FALSE")
})

test_that("constant in automatic mode: TRUE forces it, FALSE forbids it", {
  y <- as.numeric(Nile)
  expect_true(with_gm(tf(y, h = 3))$auto$include_mean)      # AR(1) + mean
  f0 <- with_gm(tf(y, constant = FALSE, h = 3))
  expect_false(f0$auto$include_mean)
  expect_false(grepl("constant", f0$table))
  set.seed(7)
  z <- cumsum(0.5 + arima.sim(list(ma = 0.4), 150))
  # the search without its own drift: constant = TRUE adds one
  f1 <- tf(z, constant = TRUE, allow_drift = FALSE, h = 4)
  expect_equal(f1$auto$noise_orders[2], 1)
  expect_false(f1$auto$include_mean)
  expect_match(f1$table, "Model: ARIMA\\([0-9,]+\\) [+] drift\n")
  expect_equal(f1$model[length(f1$model)], "(drift)")
  expect_true(all(diff(as.numeric(f1$py)) > 0))
  # by default (allow_drift = TRUE) the search keeps the drift itself
  f2 <- tf(z, h = 4)
  expect_true(f2$auto$include_mean)
  expect_match(f2$table, "Model: ARIMA\\([0-9,]+\\) [+] drift\n")
  expect_true(all(diff(as.numeric(f2$py)) > 0))
})

test_that("with inputs a count horizon holds them at their last value", {
  y <- log(as.numeric(box_jenkins_airpas))
  x <- seq_along(y) %% 7
  f <- tf(y + 0.1 * x, u = x, model = c("(1+a*B)(1+b*B12)/(1-B)(1-B12)", "(w)"), h = 5)
  expect_length(f$py, 5)
  g <- tf(y + 0.1 * x, u = x, model = c("(1+a*B)(1+b*B12)/(1-B)(1-B12)", "(w)"),
          h = matrix(x[length(x)], 5, 1))
  expect_equal(as.numeric(f$py), as.numeric(g$py))
})

test_that("the Gomez-Maravall identification is reached through options", {
  y <- log(as.numeric(box_jenkins_airpas))
  expect_false("identification" %in% names(formals(tf)))
  expect_false("identification" %in% names(formals(ets)))
  g <- model_tf_auto_gm(y, seasonal_periods = 12, boxcox = "none", mr = 2)
  f <- with_gm(tf(y, seasonal_periods = 12, h = NULL), gm = list(mr = 2))
  expect_equal(f$auto$noise_orders, g$noise_orders)
  expect_equal(f$par, g$fit$par)
  expect_error(with_gm(tf(y, seasonal_periods = 12), gm = list(mrr = 2)), "unknown tsengine.gm")
  old <- options(tsengine.identification = "XX"); on.exit(options(old))
  expect_error(tf(y, seasonal_periods = 12), "must be \"HK\" or \"GM\"")
})

test_that("a constant input is the constant, dropped when duplicated or differenced", {
  y <- as.numeric(Nile)
  one <- rep(1, length(y))
  ref <- tf(y, model = "1/(1-a*B)", constant = TRUE, h = 5)
  # no differences: kept as the constant ...
  f <- tf(y, u = one, model = c("1/(1-a*B)", "(c)"), h = 5)
  expect_match(f$table, "Model: ARIMA(1,0,0) + constant\n", fixed = TRUE)
  expect_equal(unname(f$par), unname(ref$par), tolerance = 1e-4)
  # ... or dropped when constant = TRUE adds its own
  g <- tf(y, u = one, model = c("1/(1-a*B)", "(c)"), constant = TRUE, h = 5)
  expect_equal(g$model, ref$model)
  expect_equal(g$par, ref$par)
  # differenced: dropped, with any other input and its future values kept
  z <- log(as.numeric(box_jenkins_airpas))
  x <- seq_along(z) %% 5
  m <- "(1+a*B)(1+b*B12)/(1-B)(1-B12)"
  fx <- tf(z + 0.1 * x, u = cbind(x, 1), model = c(m, "(w)", "(c)"), h = matrix(c(1:4, 1, 1, 1, 1), 4))
  rx <- tf(z + 0.1 * x, u = x, model = c(m, "(w)"), h = matrix(1:4, 4))
  expect_equal(fx$par, rx$par)
  expect_equal(fx$py, rx$py)
  expect_match(fx$table, "Model: ARIMA(0,1,1)(0,1,1)[12] + inputs\n", fixed = TRUE)
  f1 <- tf(z, u = rep(1, length(z)), model = c(m, "(c)"), h = 3)
  expect_equal(f1$par, tf(z, model = m, h = 3)$par)
  expect_length(f1$u, 0)
  # also with dynamics
  fd <- tf(z, u = rep(1, length(z)), model = c(m, "(w0+w1*B)/(1-d*B)"), h = 3)
  expect_equal(fd$par, tf(z, model = m, h = 3)$par)
  gd <- tf(y, u = one, model = c("1/(1-a*B)", "(w0+w1*B)"), constant = TRUE, h = 5)
  expect_equal(gd$par, ref$par)
  # automatic mode: out of the search, a constant if the model is not differenced
  expect_equal(tf(y, u = one, h = 5)$par, tf(y, h = 5)$par)                # ARIMA(0,1,2): dropped
  set.seed(3)
  s <- 10 + as.numeric(arima.sim(list(ar = 0.6), 200))
  fs <- tf(s, u = rep(1, 200), h = 5)
  expect_equal(fs$auto$noise_orders[2], 0)
  expect_match(fs$table, "Model: ARIMA\\([0-9,]+\\) [+] constant\n")
  expect_false(grepl("inputs", fs$table))
})

test_that("ets drops a constant input", {
  y <- log(as.numeric(box_jenkins_airpas))
  one <- rep(1, length(y))
  ref <- ets(y, model = "AA", boxcox = "none")
  f <- ets(y, u = one, model = c("AA", "(c)"), boxcox = "none")
  expect_equal(f$par, ref$par)
  expect_match(f$table, "Model: AA[12]\n", fixed = TRUE)
  expect_equal(ets(y, u = one, boxcox = "none")$par, ets(y, boxcox = "none")$par)
})
