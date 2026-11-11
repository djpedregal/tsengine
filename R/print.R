#' Print a fitted transfer-function model
#'
#' Prints the estimation report (whose header shows the Box-Cox lambda when
#' a transform was applied); for automatically identified models it is
#' preceded by the identified orders.
#'
#' @param x A \code{"tsengine_fit"} object, as returned by \code{\link{tf}}.
#' @param ... Ignored.
#' @export
print.tsengine_fit <- function(x, ...) {
  print_fit_header(x)
  cat(x$table, "\n")
  invisible(x)
}

# Identification line printed above the table of a tsengine_fit (tf()) or
# tsengine_ets (ets()) by print()/summary(). Prints nothing for a fit with a
# given model. (The Box-Cox lambda is in the table's own header.)
print_fit_header <- function(x) {
  if (!is.null(x$auto)) {
    nok <- sum(vapply(x$auto$tried, `[[`, logical(1), "ok"))
    if (!is.null(x$auto$best_code)) {
      lbl <- if (!is.null(x$auto$label)) x$auto$label else x$auto$best_code
      cat("Automatic selection: ", lbl,
          sprintf("  (%d types tried, %d successful)\n", length(x$auto$tried), nok), sep = "")
    } else {
      cat("Automatic identification: ", format_noise_orders(x$auto$noise_orders),
          if (isTRUE(x$auto$include_mean)) " + constant" else "",
          sprintf("  (%d candidates tried, %d successful)\n", length(x$auto$tried), nok), sep = "")
    }
    cat("\n")
  }
}

#' Summarize a fitted transfer-function model
#'
#' @param object A \code{"tsengine_fit"} object, as returned by \code{\link{tf}}.
#' @param ... Ignored.
#' @export
summary.tsengine_fit <- function(object, ...) {
  print_fit_header(object)
  cat(object$table, "\n")
  cat(sprintf("AIC = %.4f   AICc = %.4f   SBC = %.4f   HQC = %.4f   obj = %.4f   (N = %g)\n",
              object$AIC, object$AICc, object$SBC, object$HQC, object$obj, object$info_n))
  invisible(object)
}

# Print method for the internal model_tf_auto() result (class "tsengine_auto").
#' @export
#' @noRd
print.tsengine_auto <- function(x, ...) {
  nok <- sum(vapply(x$tried, `[[`, logical(1), "ok"))
  cat("Automatic ARIMA identification (model_tf_auto)\n")
  cat("Winning model: ", format_noise_orders(x$noise_orders),
      if (x$include_mean) " + constant" else "", "\n", sep = "")
  if (isTRUE(x$boxcox_applied)) {
    cat(sprintf("Box-Cox lambda: %.4f\n", x$boxcox_lambda))
  }
  cat(sprintf("Candidates tried: %d (successful: %d)\n", length(x$tried), nok))
  cat("\n")
  print(x$fit)
  invisible(x)
}

#' Plot forecasts from a fitted transfer-function model
#'
#' Plots the observed series together with the forecasts \code{py} and their
#' forecast intervals (\code{lower}/\code{upper}, one pair of dashed lines
#' per level; the widest is the lightest). When the fit filled missing
#' values or corrected outliers, the interpolated / outlier-adjusted series
#' \code{y0} is drawn too, in grey. With a Box-Cox transform everything is on
#' the original scale.
#'
#' @param x A \code{"tsengine_fit"} object, as returned by \code{\link{tf}}.
#' @param ... Passed on to the underlying \code{plot()} call.
#' @export
plot.tsengine_fit <- function(x, ...) {
  y0 <- as.numeric(x$y0)
  obs <- if (is.null(x$y)) y0 else as.numeric(x$y)
  py <- forecast_values(x$py)
  if (length(py) == 0) {
    stop("no forecasts available in this fit (call tf() with h != NULL)")
  }
  n <- length(obs)
  h <- length(py)
  idx <- seq_len(n + h)
  lo <- if (is.null(x$lower)) matrix(numeric(0), h, 0) else as.matrix(forecast_values(x$lower))
  hi <- if (is.null(x$upper)) matrix(numeric(0), h, 0) else as.matrix(forecast_values(x$upper))
  # y0 differs from the data where values were filled or outliers corrected
  adjusted <- length(y0) == n &&
    any(is.na(obs) | abs(y0 - obs) > 1e-8 * max(1, abs(obs), na.rm = TRUE), na.rm = TRUE)

  args <- list(...)
  if (!"ylim" %in% names(args)) {
    args$ylim <- range(obs, py, lo, hi, if (adjusted) y0, finite = TRUE)
  }
  do.call(graphics::plot, c(list(idx, c(obs, rep(NA, h)), type = "l", xlab = "t", ylab = "y"), args))
  if (adjusted) graphics::lines(seq_len(n), y0, col = "grey55", lty = 2)
  fut <- (n + 1):(n + h)
  shades <- grDevices::gray.colors(max(ncol(lo), 1L), start = 0.3, end = 0.7)
  for (j in seq_len(ncol(lo))) {
    graphics::lines(fut, lo[, j], col = shades[j], lty = 2)
    graphics::lines(fut, hi[, j], col = shades[j], lty = 2)
  }
  graphics::lines(c(n, fut), c(obs[n], py), col = "blue")
  if (adjusted) {
    graphics::legend("topleft", c("observed", "interpolated / outlier-adjusted", "forecast"),
                     col = c("black", "grey55", "blue"), lty = c(1, 2, 1), bty = "n", cex = 0.8)
  }
  invisible(x)
}

#' Print / summarize / plot an Exponential Smoothing fit
#'
#' \code{print} shows the estimation report (preceded, for automatically
#' selected types, by the selected type; its header shows the Box-Cox lambda
#' when a transform was applied); \code{summary} adds the information criteria;
#' \code{plot} draws the series with its forecasts and an approximate 95\%
#' interval (same as for \code{"tsengine_fit"}).
#'
#' @param x,object A \code{"tsengine_ets"} object, as returned by
#'   \code{\link{ets}}.
#' @param ... Ignored by \code{print}/\code{summary}; passed to
#'   \code{plot()} by \code{plot}.
#' @name tsengine_ets-methods
NULL

#' @rdname tsengine_ets-methods
#' @export
print.tsengine_ets <- function(x, ...) {
  print_fit_header(x)
  cat(x$table, "\n")
  invisible(x)
}

#' @rdname tsengine_ets-methods
#' @export
summary.tsengine_ets <- function(object, ...) {
  print_fit_header(object)
  cat(object$table, "\n")
  cat(sprintf("AIC = %.4f   AICc = %.4f   SBC = %.4f   HQC = %.4f   obj = %.4f   (N = %g)\n",
              object$AIC, object$AICc, object$SBC, object$HQC, object$obj, object$info_n))
  invisible(object)
}

#' @rdname tsengine_ets-methods
#' @export
plot.tsengine_ets <- function(x, ...) plot.tsengine_fit(x, ...)

# Print method for the internal model_ets_auto() result (class "tsengine_ets_auto").
#' @export
#' @noRd
print.tsengine_ets_auto <- function(x, ...) {
  nok <- sum(vapply(x$tried, `[[`, logical(1), "ok"))
  cat("Automatic Exponential Smoothing selection (model_ets_auto)\n")
  periods <- if (ets_is_trig(x$best_code)) x$cycles else x$seasonal_periods
  label <- ets_display_label(x$best_code, periods, if (is.null(x$arma)) c(0L, 0L) else x$arma)
  cat("Winning type: ", label, "\n", sep = "")
  if (isTRUE(x$boxcox_applied)) cat(sprintf("Box-Cox lambda: %.4f\n", x$boxcox_lambda))
  cat(sprintf("Types tried: %d (successful: %d)\n", length(x$tried), nok))
  cat("\n")
  print(x$fit)
  invisible(x)
}
