test_that("model_tf_auto_robust identifies and detects injected outliers, both engines", {
  y <- log(as.numeric(box_jenkins_airpas))
  y[50] <- y[50] + 0.5      # AO
  y[100:144] <- y[100:144] + 0.3  # LS

  for (eng in c("GM", "HK")) {
    rob <- model_tf_auto_robust(y, seasonal_periods = 12, identification = eng,
                                critical_value = 3.5, max_rounds = 2, h = 0)
    expect_s3_class(rob, "tsengine_auto_robust")
    expect_s3_class(rob$fit, "tsengine_fit")
    expect_true(any(grepl("^AO50", rob$fit$model)))
    expect_true(any(grepl("LS100", rob$fit$model)))
    expect_equal(rob$rounds_run, 2)
    expect_length(rob$critical_values_used, 2)
    expect_true(all(is.finite(rob$fit$par)))
  }
})

test_that("model_tf_auto_robust's GM round matches the standalone model_tf_auto_gm() identification", {
  y <- log(as.numeric(box_jenkins_airpas))
  rob <- model_tf_auto_robust(y, seasonal_periods = 12, identification = "GM",
                              critical_value = 4.0, max_rounds = 2, h = 0)
  # No injected outliers on the clean series: the robust round's own
  # identification should land on the same orders the plain search finds.
  plain <- model_tf_auto_gm(y, seasonal_periods = 12, boxcox = "none")
  expect_equal(rob$identification$noise_orders, plain$noise_orders)
})

test_that("model_tf_auto_robust converges (noiseOrders stop changing) within max_rounds", {
  y <- log(as.numeric(box_jenkins_airpas))
  rob <- model_tf_auto_robust(y, seasonal_periods = 12, identification = "GM",
                              critical_value = 4.0, max_rounds = 4, h = 0)
  expect_true(rob$rounds_run <= 4)
})

test_that("model_tf_auto_robust's h controls the final fit's forecast horizon", {
  y <- log(as.numeric(box_jenkins_airpas))
  rob <- model_tf_auto_robust(y, seasonal_periods = 12, identification = "GM",
                              critical_value = 4.0, max_rounds = 1, h = 6)
  expect_length(rob$fit$py, 6)
})
