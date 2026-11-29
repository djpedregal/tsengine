#' Box-Cox transform and its inverse
#'
#' Vectorized wrappers around \code{autoarima.h}'s \code{boxcox()}/
#' \code{boxcox_inv()}: \eqn{(y^\lambda - 1)/\lambda} for \eqn{\lambda \neq
#' 0}, \eqn{\log(y)} for \eqn{\lambda = 0} (the usual continuity-at-0
#' convention), and its algebraic inverse. \code{\link{tf}} uses
#' these internally when its own \code{boxcox} argument is not
#' \code{"none"}; exposed standalone to transform new data consistently or
#' back-transform a fit's residuals/forecasts (no bias-adjustment is
#' applied -- back-transforming a \emph{forecast mean} through a nonlinear
#' function is itself biased, and that correction, if wanted, is the
#' caller's responsibility).
#'
#' @note This name also exists in the \pkg{MASS} package, for an unrelated
#'   purpose (a diagnostic plot for a fitted linear model's own lambda). If
#'   both packages are attached, whichever was loaded last wins; use
#'   \code{tsengine::boxcox()} to disambiguate.
#'
#' @param y,w Numeric vector. \code{y} must be strictly positive for
#'   \code{boxcox()}; \code{boxcox_inv()} returns \code{NaN} for a \code{w}
#'   that would invert to a non-positive value.
#' @param lambda The Box-Cox parameter.
#'
#' @return A numeric vector the same length as \code{y}/\code{w}.
#'
#' @examples
#' w <- boxcox(AirPassengers, lambda = 0)            # log(AirPassengers)
#' all.equal(boxcox_inv(w, lambda = 0), as.numeric(AirPassengers))
#' head(boxcox(AirPassengers, lambda = 0.5))
#'
#' @export
boxcox <- function(y, lambda) {
  as.vector(tsengine_boxcox_cpp(as.numeric(y), as.numeric(lambda)))
}

#' @rdname boxcox
#' @export
boxcox_inv <- function(w, lambda) {
  as.vector(tsengine_boxcoxInv_cpp(as.numeric(w), as.numeric(lambda)))
}

#' Guerrero's automatic Box-Cox lambda selection
#'
#' Splits the last \code{floor(n/period)*period} observations of \code{y}
#' (the first \code{n} mod \code{period} are dropped) into non-overlapping
#' blocks of length \code{period} and picks the lambda in
#' \code{[lower, upper]} minimizing the coefficient of variation, across
#' blocks, of (block std dev / block mean\eqn{^{1-\lambda}}) -- i.e. the
#' lambda that most stabilizes variance across the mean level (Guerrero
#' 1993). Missing values are skipped within each block. Special cases:
#' \code{1} is returned when there are fewer than two blocks
#' or, for a seasonal period, \code{n <= 2*period}; \code{lower} is raised
#' to \code{0} when \code{y} has values \eqn{\le 0}. A non-seasonal series
#' uses blocks of 2 (\code{period = 2}): 50 blocks for 100 annual
#' values. \code{\link{tf}} calls this internally when its
#' \code{boxcox} argument is \code{"auto"}, passing the largest of its own
#' \code{seasonal_periods} as \code{period} when there's more than one (a
#' documented extension -- Guerrero's method is defined for a single
#' period).
#'
#' @param y Numeric vector, strictly positive.
#' @param period Block length for the search; normally the series'
#'   seasonal period (or \code{2} for non-seasonal data). Values below 2
#'   are taken as 2.
#' @param lower,upper Search range. Defaults \code{-1}/\code{2}.
#'
#' @return A single number, the estimated lambda.
#' @examples
#' guerrero_lambda(AirPassengers, period = 12)
#' @export
guerrero_lambda <- function(y, period, lower = -1.0, upper = 2.0) {
  tsengine_guerreroLambda_cpp(as.numeric(y), as.integer(period)[1], as.numeric(lower), as.numeric(upper))
}

#' Log/level test (Gómez-Maravall)
#'
#' Decides between levels (Box-Cox \eqn{\lambda = 1}) and logs
#' (\eqn{\lambda = 0}) as in Gómez & Maravall (2001, sec. 7.3.1): an airline
#' model \eqn{(0,1,1)(0,1,1)_s} with mean -- one seasonal MA factor per
#' element of \code{seasonal_periods}, or \eqn{(0,1,1)} with mean without
#' seasonality -- is fitted by exact maximum likelihood to \code{y} and to
#' \code{log(y)}, and the residual sums of squares are compared, the log one
#' multiplied by the squared geometric mean of \code{y} (the Jacobian of the
#' log transform) so that both are on the same scale. This is what
#' \code{boxcox = "loglevel"} uses in \code{\link{tf}} and \code{\link{ets}}.
#'
#' @param y Numeric vector, strictly positive (\code{NA}s allowed).
#' @param seasonal_periods Integer vector of seasonal periods (empty for
#'   none).
#' @param optimizer See \code{\link{tf}}.
#'
#' @return A list: \code{prefer_logs} (logical), \code{score_levels} and
#'   \code{score_log} (the compared sums of squares, the latter already
#'   Jacobian-corrected), \code{geometric_mean}, and \code{lambda} (0 or 1).
#' @examples
#' log_level_test(AirPassengers, seasonal_periods = 12)$lambda   # logs
#' @export
log_level_test <- function(y, seasonal_periods = integer(0),
                         optimizer = c("trustregion", "armijo", "fletcher")) {
  optimizer <- match.arg(optimizer)
  r <- snake_names(tsengine_logLevelTest_cpp(as.numeric(y), as.integer(seasonal_periods), optimizer))
  r$lambda <- if (r$prefer_logs) 0 else 1
  r
}

#' KPSS level-stationarity test statistic
#'
#' Kwiatkowski, Phillips, Schmidt & Shin (1992) test statistic for the
#' null of level stationarity. \code{\link{ndiffs}} (and, internally,
#' \code{\link{tf}}'s own non-seasonal differencing decision)
#' compares this against a critical value; exposed standalone for direct
#' use/testing.
#'
#' @param x Numeric vector, at least 2 finite observations.
#' @return A single number, the KPSS statistic.
#' @examples
#' kpss_statistic(Nile)          # above the 5 percent critical value, 0.463
#' kpss_statistic(diff(Nile))
#' @export
kpss_statistic <- function(x) {
  tsengine_kpssStatistic_cpp(as.numeric(x))
}

#' Non-seasonal / seasonal differencing order selection
#'
#' \code{ndiffs()} repeats the KPSS test (\code{\link{kpss_statistic}}),
#' differencing while the null of stationarity is rejected at the 5\%
#' level (or unconditionally while \code{d < min_d}), up to \code{max_d}
#' times. \code{nsdiffs()} is the seasonal-differencing heuristic
#' \code{\link{tf}} uses at a given period \code{s}: regresses
#' \eqn{y_t} on \eqn{y_{t-s}} and differences while the fitted
#' coefficient's magnitude stays at or above \code{threshold} (or
#' unconditionally while \code{D < min_d}), up to \code{max_d} times -- a
#' documented, explicit heuristic used because the published seasonal unit
#' -root tests (Canova-Hansen, OCSB) have no critical values for arbitrary
#' or multiple seasonal periods; see \code{\link{tf}}'s Details.
#' Both are what \code{tf()} calls internally for its own
#' \code{d}/seasonal \code{D} decisions; exposed standalone for direct use.
#'
#' @param y Numeric vector. May contain \code{NA}s (linearly filled
#'   internally for this heuristic only -- see \code{\link{tf}}'s
#'   Details for why the actual model fit doesn't use this same fill).
#' @param s Seasonal period (\code{nsdiffs()} only).
#' @param min_d,max_d Bounds on the returned order. Defaults \code{0}/\code{2}
#'   for \code{ndiffs()}, \code{0}/\code{1} for \code{nsdiffs()} -- matching
#'   \code{\link{tf}}'s own \code{min_d}/\code{max_d} and
#'   \code{min_seasonal_d}/\code{max_seasonal_d} defaults.
#' @param critical_value05 KPSS 5\% critical value (\code{ndiffs()} only;
#'   KPSS 1992, Table 1).
#' @param threshold AR(s)-coefficient magnitude threshold (\code{nsdiffs()}
#'   only).
#'
#' @return A single integer, the selected differencing order.
#'
#' @examples
#' y <- log(AirPassengers)
#' nsdiffs(y, s = 12)
#' ndiffs(diff(y, lag = 12))
#'
#' @export
ndiffs <- function(y, min_d = 0, max_d = 2, critical_value05 = 0.463) {
  tsengine_ndiffs_cpp(as.numeric(y), as.integer(min_d)[1], as.integer(max_d)[1], as.numeric(critical_value05)[1])
}

#' @rdname ndiffs
#' @export
nsdiffs <- function(y, s, min_d = 0, max_d = 1, threshold = 0.8) {
  tsengine_nsdiffs_cpp(as.numeric(y), as.integer(s)[1], as.integer(min_d)[1], as.integer(max_d)[1], as.numeric(threshold)[1])
}
