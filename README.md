# tsengine <img src="man/figures/logo.png" align="right" width="140" alt="tsengine logo" />

**tsengine** fits Box-Jenkins ARIMA models, multi-input transfer-function
models and Exponential Smoothing in R. It estimates them by conditional or
exact maximum likelihood, detects outliers, and identifies the model
automatically when none is given. The estimation engine is written in C++
(on top of Armadillo) and includes its own quasi-Newton / trust-region
optimizer.

## Features

- **ARIMA and transfer-function models** (`tf()`). Models are written as
  ratios of polynomials in the backshift operator, e.g.
  `"(1+a1*B)(1+a12*B12)/(1-B)(1-B12)"`, or given by their orders.
  Coefficients can be expressions of parameters, which imposes constraints
  by reparametrization.
- **Automatic identification**: stepwise ARIMA search
  (Hyndman & Khandakar, 2008), generalized to any number of seasonal
  periods. Combined with outlier detection, it switches to an outlier-robust
  identification (Gómez & Maravall, 2001). The search can be scored by
  Hannan-Rissanen regressions, conditional or exact maximum likelihood
  (`method_ident`), independently of how the final model is estimated
  (`method`).
- **Outlier detection**: additive (AO), innovative (IO), level-shift (LS)
  and transitory-change (TC) outliers.
- **Exponential Smoothing** (`ets()`): simple, Holt and damped trend, with
  no, additive or trigonometric seasonality. Supports several seasonal
  periods, ARMA errors, inputs and outliers. The type is selected
  automatically, and `components()` decomposes the series into level,
  slope, seasonal and irregular components, on the model's scale or back
  on the original one.
- **Exact likelihood and forecasts** that agree with `stats::arima`.
  Missing values are handled inside the likelihood.
- **Box-Cox transforms** (fixed, Guerrero's method, or a log/level test),
  with forecasts and intervals returned on the original scale.
- **Any kind of series**: plain vectors, `ts`, `zoo`/`xts`, and data frames,
  tibbles or tsibbles with a date column. Forecasts come back in the same
  type, with future dates.

## Installation

The package is not yet on CRAN. Install the development version from
GitHub (it compiles C++ code, so on Windows you need
[Rtools](https://cran.r-project.org/bin/windows/Rtools/)):

```r
# install.packages("remotes")
remotes::install_github("djpedregal/tsengine")
```

## Examples

```r
library(tsengine)

# Automatic ARIMA identification, on logs or levels as the data suggest;
# forecasts of the next 12 months, back on the original scale
fit <- tf(box_jenkins_airpas, boxcox = "loglevel", h = 12)
fit                   # estimation table: ARIMA(0,1,1)(0,1,1)[12] on logs
fit$py                # forecasts
plot(fit)

# The same airline model, written by hand
fit2 <- tf(log(box_jenkins_airpas),
           model = "(1+a1*B)(1+a12*B12)/(1-B)(1-B12)")

# Outlier detection on an IMA(1,1): the Nile's
# 1899 level shift is found (LS29)
fit3 <- tf(nile_river, model = "(1+ma1*B)/(1-B)",
           outlier = 3.2)

# Exponential Smoothing, type selected automatically, then decomposed
fit4 <- ets(box_jenkins_airpas)
head(components(fit4, scale = "original"))

# Hourly data with daily and weekly seasonality
demand <- electricity_Spain$demand / 1000
fit5 <- ets(demand, model = "AA", seasonal_periods = c(24, 168), h = 24)
```

Three vignettes work through complete examples: the Nile river (outliers),
airline passengers (missing values, forecast comparison) and hourly
electricity demand and prices (several seasonal periods):

```r
remotes::install_github("djpedregal/tsengine", build_vignettes = TRUE)
browseVignettes("tsengine")
```

## References

- Pedregal, D. J. (2022). Automatic identification and forecasting of
  structural unobserved components models with UComp. *Journal of
  Statistical Software*, 103(9), 1-33.
  <https://doi.org/10.18637/jss.v103.i09>
- Gómez, V. and Maravall, A. (2001). Automatic modeling methods for
  univariate series. In D. Peña, G. C. Tiao and R. S. Tsay (eds.),
  *A Course in Time Series Analysis*. Wiley.
- Hyndman, R. J. and Khandakar, Y. (2008). *Journal of Statistical
  Software*, 27(3).

## License

GPL (>= 3). Author and maintainer: Diego J. Pedregal.
