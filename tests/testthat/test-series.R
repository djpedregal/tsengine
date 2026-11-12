airline <- "(1+a1*B)(1+a12*B12)/(1-B)(1-B12)"
ly <- log(as.numeric(box_jenkins_airpas))
months <- seq(as.Date("1949-01-01"), by = "month", length.out = length(ly))

test_that("the seasonal period is inferred from the spacing of the dates", {
  day <- as.Date("2024-01-01")
  expect_equal(index_frequency(months), 12L)
  expect_equal(index_frequency(seq(day, by = "quarter", length.out = 12)), 4L)
  expect_equal(index_frequency(seq(day, by = "week", length.out = 20)), 52L)
  expect_equal(index_frequency(seq(day, by = "year", length.out = 10)), 1L)
  expect_equal(index_frequency(seq(day, by = "day", length.out = 30)), 7L)
  days <- seq(day, by = "day", length.out = 60)
  expect_equal(index_frequency(days[!as.POSIXlt(days)$wday %in% c(0, 6)]), 5L)
  hours <- seq(as.POSIXct("2024-01-01", tz = "UTC"), by = "hour", length.out = 100)
  expect_equal(index_frequency(hours), 24L)
  expect_true(is.na(index_frequency(c(1, 2, 3))))
})

test_that("y with dates (ts, zoo, xts, data frame, tibble, tsibble) fits like a numeric y", {
  ref <- ets(ly, model = "AA", bounds = "none", boxcox = "none")
  check <- function(y) {
    f <- ets(y, model = "AA", bounds = "none", boxcox = "none")
    expect_equal(f$par, ref$par, tolerance = 1e-8)
    expect_equal(forecast_values(f$py), ref$py, tolerance = 1e-8)
  }
  check(ts(ly, start = c(1949, 1), frequency = 12))
  check(data.frame(date = months, value = ly))
  skip_if_not_installed("zoo")
  check(zoo::zoo(ly, months))
  check(zoo::zoo(ly, zoo::as.yearmon(months)))
  skip_if_not_installed("xts")
  check(xts::xts(ly, months))
  skip_if_not_installed("tibble")
  check(tibble::tibble(date = months, value = ly))
  skip_if_not_installed("tsibble")
  check(tsibble::tsibble(month = tsibble::yearmonth(months), value = ly, index = month))
})

test_that("the default horizon is the smallest seasonal period, or 6 without seasonality", {
  expect_identical(default_horizon(NULL), 6L)
  expect_identical(default_horizon(integer(0)), 6L)
  expect_identical(default_horizon(1L), 6L)
  expect_identical(default_horizon(c(168, 24)), 24L)
  expect_identical(default_horizon(52.18), 52L)
  # tf: from seasonal_periods or y's dates
  expect_length(tf(ts(ly, frequency = 12), model = airline)$py, 12)
  expect_equal(NROW(tf(data.frame(date = months, value = ly), model = airline)$py), 12)
  expect_length(tf(ly, model = airline, seasonal_periods = 12)$py, 12)
  expect_length(tf(as.numeric(Nile), model = "(1+a1*B)/(1-B)")$py, 6)
  expect_length(tf(Nile, model = "(1+a1*B)/(1-B)")$py, 6)            # annual ts
  expect_length(tf(Nile, model = "(1+a1*B)/(1-B)", h = 3)$py, 3)
  # ets: also the period of a seasonal type given without periods (12)
  expect_length(ets(ly, model = "AA", boxcox = "none")$py, 12)
  expect_length(ets(ly, model = "NN", boxcox = "none")$py, 6)
  expect_length(ets(ly, model = "AA", seasonal_periods = 4, boxcox = "none")$py, 4)
  expect_length(ets(ly, model = "NA", seasonal_periods = c(12, 4), boxcox = "none")$py, 4)
  expect_length(ets(Nile, boxcox = "none")$py, 6)
  # future inputs still set the horizon
  expect_length(ets(ly, u = c(rnorm(144), rnorm(3)), model = c("NN", "(w0)"), boxcox = "none")$py, 3)
})

test_that("tf takes the seasonal period from y's dates in automatic mode", {
  f1 <- tf(data.frame(date = months, value = ly))
  f2 <- tf(ly, seasonal_periods = 12)
  expect_equal(f1$auto$noise_orders, f2$auto$noise_orders)
  expect_equal(f1$par, f2$par)
})

test_that("a data frame y must hold exactly one numeric series", {
  expect_error(tf(data.frame(date = months, a = ly, b = ly), model = airline), "single series")
  expect_error(tf(data.frame(date = months, a = as.character(ly)), model = airline), "numeric columns")
})

test_that("extra rows of u are the future inputs and set the horizon", {
  set.seed(3)
  n <- length(ly)
  x <- cumsum(rnorm(n + 6))
  y <- ly + 0.05 * x[seq_len(n)]
  model <- c(airline, "(w0)")

  ref <- tf(y, u = x[seq_len(n)], model = model, h = matrix(x[n + 1:6]))
  f <- tf(y, u = x, model = model)
  expect_length(f$py, 6)
  expect_equal(f$py, ref$py)
  expect_equal(f$par, ref$par)

  # a smaller h uses the first h future rows
  f3 <- tf(y, u = x, model = model, h = 3)
  expect_equal(f3$py, ref$py[1:3])
  expect_error(tf(y, u = x, model = model, h = 7), "larger than the number of future rows")
  expect_error(tf(y, u = x, model = model, h = matrix(x[n + 1:6])), "not both")
  expect_error(tf(y, u = x[1:(n - 1)], model = model), "at least as many rows")
  xna <- x; xna[n + 2] <- NA
  expect_error(tf(y, u = xna, model = model), "must not contain NA")

  # same with ets, and with u given as a data frame with dates
  fe <- ets(y, u = x, model = c("AA", "(w0)"), boxcox = "none")
  expect_length(fe$py, 6)
  fd <- ets(data.frame(date = months, y = y),
            u = data.frame(date = seq(months[1], by = "month", length.out = n + 6), x = x),
            model = c("AA", "(w0)"), boxcox = "none")
  expect_equal(forecast_values(fd$py), fe$py, tolerance = 1e-8)
})

test_that("extra rows of u feed the automatic modes too", {
  set.seed(4)
  n <- length(ly)
  x <- cumsum(rnorm(n + 4))
  y <- ly + 0.05 * x[seq_len(n)]
  f <- tf(ts(y, frequency = 12), u = x)
  expect_length(f$py, 4)
  expect_true(all(is.finite(f$py)))
  fe <- ets(ts(y, frequency = 12), u = x, boxcox = "none")
  expect_length(fe$py, 4)
  expect_true(all(is.finite(fe$py)))
})

test_that("u and y with dates must start at the same date", {
  n <- length(ly)
  x <- rnorm(n)
  later <- seq(as.Date("1949-02-01"), by = "month", length.out = n)
  expect_error(tf(data.frame(date = months, y = ly), u = data.frame(date = later, x = x),
                  model = c(airline, "(w0)")), "same date")
  expect_error(tf(ts(ly, start = c(1949, 1), frequency = 12), u = ts(x, start = c(1949, 2), frequency = 12),
                  model = c(airline, "(w0)")), "same date")
})

test_that("future dates follow the index in its own units", {
  d <- function(x) as.Date(x)
  expect_equal(future_index(months, 12L, 3), d(c("1961-01-01", "1961-02-01", "1961-03-01")))
  ends <- seq(d("2023-02-01"), by = "month", length.out = 12) - 1
  expect_equal(future_index(ends, 12L, 3), d(c("2024-01-31", "2024-02-29", "2024-03-31")))
  qends <- seq(d("2023-04-01"), by = "quarter", length.out = 4) - 1
  expect_equal(future_index(qends, 4L, 2), d(c("2024-03-31", "2024-06-30")))
  bdays <- d(c("2024-01-03", "2024-01-04", "2024-01-05"))
  expect_equal(future_index(bdays, 5L, 3), d(c("2024-01-08", "2024-01-09", "2024-01-10")))
  expect_equal(future_index(d(c("2024-01-06", "2024-01-07")), 7L, 2), d(c("2024-01-08", "2024-01-09")))
  hours <- seq(as.POSIXct("2024-01-01", tz = "UTC"), by = "hour", length.out = 5)
  expect_equal(future_index(hours, 24L, 2), hours[5] + c(3600, 7200))
  skip_if_not_installed("zoo")
  ym <- zoo::as.yearmon(months)
  expect_equal(future_index(ym, 12L, 2), zoo::as.yearmon(c("1961-01", "1961-02")))
})

test_that("forecasts carry the dates that follow y, in y's own type", {
  f <- tf(ly, model = airline, h = 3)
  expect_true(is.numeric(f$py) && is.null(attributes(f$py)))

  f <- tf(ts(ly, start = c(1949, 1), frequency = 12), model = airline, h = 3)
  expect_true(stats::is.ts(f$py) && stats::is.ts(f$stdpy))
  expect_equal(stats::tsp(f$py), c(1961, 1961 + 2 / 12, 12))

  f <- ets(data.frame(month = months, pax = ly), model = "AA", h = 3, boxcox = "none")
  expect_s3_class(f$py, "data.frame")
  expect_named(f$py, c("month", "pax"))
  expect_equal(f$py$month, as.Date(c("1961-01-01", "1961-02-01", "1961-03-01")))
  expect_named(f$stdpy, c("month", "pax"))

  skip_if_not_installed("zoo")
  f <- tf(zoo::zoo(ly, zoo::as.yearmon(months)), model = airline, h = 2)
  expect_s3_class(f$py, "zoo")
  expect_equal(zoo::index(f$py), zoo::as.yearmon(c("1961-01", "1961-02")))
  skip_if_not_installed("xts")
  f <- tf(xts::xts(ly, months), model = airline, h = 2)
  expect_s3_class(f$py, "xts")
  expect_equal(format(zoo::index(f$py)), c("1961-01-01", "1961-02-01"))
  skip_if_not_installed("tibble")
  f <- tf(tibble::tibble(date = months, value = ly), model = airline, h = 2)
  expect_s3_class(f$py, "tbl_df")
  skip_if_not_installed("tsibble")
  f <- ets(tsibble::tsibble(month = tsibble::yearmonth(months), value = ly, index = month), h = 2, boxcox = "none")
  expect_s3_class(f$py, "tbl_ts")
  expect_equal(f$py$month, tsibble::yearmonth(c("1961 Jan", "1961 Feb")))
})

test_that("plot works with dated forecasts", {
  f <- ets(data.frame(date = months, value = ly), model = "AA", h = 6, boxcox = "none")
  grDevices::pdf(NULL)
  on.exit(grDevices::dev.off())
  expect_silent(plot(f))
  expect_silent(plot(tf(ts(ly, frequency = 12), model = airline, h = 6)))
})

test_that("the residuals of a fit to a dated data frame are a data frame with its dates", {
  dates <- seq(as.Date("1949-01-01"), by = "month", length.out = 144)
  df <- data.frame(date = dates, pax = log(as.numeric(AirPassengers)))
  f <- tf(df, model = "(1+p1*B)(1+p2*B12)/(1-B)(1-B12)", h = NULL)
  r <- f$residuals
  expect_true(is.data.frame(r))
  expect_identical(names(r), c("date", "residuals"))
  expect_equal(r$date, dates[14:144])
  expect_identical(residuals(f), r)
})
