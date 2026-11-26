#' Exponential Smoothing, with automatic type selection
#'
#' Exponential Smoothing (simple, Holt and damped-trend, each with or
#' without an additive or a trigonometric seasonal component), optionally with transfer-function
#' inputs and automatic outlier detection. The model is estimated by
#' reusing the \code{\link{tf}} machinery: the ES model is translated into
#' its equivalent ARIMA reduced form and fitted as a transfer-function model
#' (so the smoothing parameters \code{level}/\code{slope}/\code{damp}/
#' \code{season1}, \code{season2}, ... are the free parameters of that model),
#' whose forecasts are the forecasts of the ES model. The series can then be
#' decomposed into level, slope, seasonal and irregular components (see
#' \code{\link{components}}).
#'
#' When \code{model} is given, that ES type is estimated. When \code{model}
#' is \code{NULL} (the default) -- or its first element is \code{NA} -- the
#' ES type is selected automatically first, and the selected type is then
#' estimated exactly as if it had been given (so \code{method},
#' \code{outlier} and \code{h} apply to it as usual). The selection is
#' estimated by \code{method_ident}, not by \code{method}.
#'
#' @param y The series: a numeric vector or a series with dates, as in
#'   \code{\link{tf}} (\code{ts}, \code{zoo}/\code{xts}, or a data frame with
#'   one date column and one numeric column; a one-row matrix is taken as a
#'   column). May contain \code{NA}s. The
#'   dates set the seasonal period (see \code{seasonal_periods}) and the
#'   dates of the forecasts (see \code{py} in Value).
#' @param u Optional transfer-function inputs, one column per input, with or
#'   without dates, in any of the forms \code{\link{tf}} accepts. \code{u}
#'   must have at least as many rows as \code{y} (matched by position; when
#'   both have dates they must start at the same date); rows beyond
#'   \code{length(y)} are the future values of the inputs, used for the
#'   forecasts (see \code{h}). A plain matrix with more columns than rows is
#'   taken to hold one input per row and is transposed. \code{NULL} (the
#'   default) fits a pure ES model. A constant column (e.g. of ones) is
#'   dropped, whatever its model: the ES reduced forms are differenced, which
#'   would annihilate it, and the level already carries the mean. Inputs are part of the
#'   reduced-form estimation but never enter the decomposition itself (their
#'   contribution is subtracted first and reported as extra columns of
#'   \code{comp}).
#' @param model \code{NULL} (the default) selects the ES type automatically
#'   (see Details). Otherwise a character vector whose first element is the
#'   ES type code: first letter \code{"N"} (no trend), \code{"A"}
#'   (additive/Holt trend) or \code{"D"} (damped trend); second letter
#'   \code{"N"} (no seasonal component) or \code{"A"} (additive seasonal):
#'   \code{"NN"} (simple exponential smoothing), \code{"AN"} (Holt),
#'   \code{"DN"}, \code{"NA"}, \code{"AA"}, \code{"DA"}. The code has no
#'   digits: a seasonal type takes its period(s) from
#'   \code{seasonal_periods} (or the dates of \code{y}), and 12 if neither
#'   is available (\code{model = "AA12"} is an error). Second letter
#'   \code{"T"}: trigonometric seasonality, \code{"NT"}, \code{"AT"},
#'   \code{"DT"}, with the cycles given or selected by \code{harmonics}: the
#'   seasonal component is a sum of cycles, harmonics of
#'   \code{seasonal_periods}, as in the TBATS models of De Livera, Hyndman &
#'   Snyder (2011), with one smoothing parameter per seasonal period. A standard type with
#'   \code{harmonics} given is an error. Further elements are the transfer functions of
#'   the columns of \code{u}, in the model-string syntax of \code{\link{tf}}
#'   (e.g. \code{"(w0+w1*B)"}). To select the type automatically while
#'   fixing the inputs' dynamics, set the first element to \code{NA}, e.g.
#'   \code{model = c(NA, "(w0+w1*B)")}; in automatic mode the input models
#'   may also be left out (every input then enters as a static gain). A given
#'   ES type needs exactly one model per column of \code{u} (an error
#'   otherwise).
#' @param h Forecast horizon, a positive number of steps. \code{NULL} (the
#'   default): the smallest seasonal period (of \code{seasonal_periods}, or
#'   of \code{y}'s dates when it is not given, rounded; e.g. 12 for monthly
#'   data, 24 for hourly data; 12 for a seasonal type without either), or 6
#'   without seasonality. When \code{u} has rows beyond
#'   \code{length(y)}, those rows
#'   are the future inputs and the horizon is their number (a smaller
#'   \code{h} uses only the first \code{h} of them; a larger one is an
#'   error). When \code{u} has exactly \code{length(y)} rows, the future
#'   inputs may be given here as a matrix, one row per step and one column
#'   per input. Exponential Smoothing always produces forecasts.
#' @param method \code{"EML"} (exact maximum likelihood), \code{"CML"}
#'   (conditional) or \code{"NONE"} (no estimation, use \code{par0}; requires
#'   an explicit \code{model}). When not given, \code{"EML"}, except with
#'   several seasonal periods (see \code{seasonal_periods}), where it is
#'   \code{"CML"}; pass \code{method = "EML"} to estimate those by exact
#'   maximum likelihood. The trigonometric types default to \code{"EML"}
#'   always. In automatic mode \code{method} estimates only the selected
#'   model; the selection itself is estimated by \code{method_ident}.
#' @param method_ident How the identification is estimated: the automatic
#'   selection of the type (every candidate) and, with \code{arma = "auto"},
#'   the identification of the ARMA orders (the white-noise fit whose
#'   residuals Hannan-Rissanen reads, and its comparison with the ARMA
#'   fit). \code{"CML"} (the default): conditional maximum likelihood, the
#'   candidates compared by the criteria of their conditional residuals;
#'   \code{"EML"}: exact maximum likelihood, the candidates compared by the
#'   criteria of the exact likelihood (slower). Either way the candidates
#'   are compared on a common sample size, and the model identified is then
#'   estimated by \code{method}. A candidate whose reduced form is
#'   non-invertible is left out, except, with \code{"EML"}, a seasonal type
#'   whose seasonal parameter ends on its lower bound (a fixed seasonal
#'   pattern, which the exact likelihood estimates). With \code{bounds =
#'   "usual"}, \code{"AA"} is also left out when its \code{slope} ends on its
#'   upper bound (\code{slope = level}): its trend would follow every ramp
#'   within the seasonal period. With trigonometric seasonality the
#'   selection of the type and of the cycles is always by exact maximum
#'   likelihood (the conditional criteria can't rank these types);
#'   \code{method_ident} then applies to the ARMA identification only.
#' @param cml_initial How the conditional likelihood starts (\code{method} or
#'   \code{method_ident} \code{"CML"}, and the conditional stage of
#'   \code{"EML"}). \code{"zero"}: the values before the sample are zero and
#'   the first observations are lost to the differences; with the
#'   parameters near the unit-root boundary (a nearly fixed trend or
#'   seasonal pattern) that start lasts the whole sample. \code{"estimate"}:
#'   they are estimated by least squares, concentrated out (for an ES type,
#'   its initial states: level, slope, seasonal), over the whole sample, and
#'   counted as parameters by the criteria; not with outlier detection.
#'   \code{NULL} (the default): \code{"estimate"} for the automatic selection
#'   (\code{model = NULL}) identified by \code{"CML"} of a yearly series
#'   (\code{y} with frequency 1 -- a \code{ts} or yearly dates -- and no
#'   seasonal periods), without outlier detection; \code{"zero"} otherwise
#'   (a plain vector has no frequency). On short yearly series the zero
#'   start favours reactive slopes, which extrapolate poorly.
#' @param forecast_variance The innovation variance behind the forecast
#'   standard deviations and intervals, as in \code{\link{tf}}: \code{"df"}
#'   (the default) with the degrees-of-freedom correction
#'   \eqn{\sigma^2 n/(n - k)}, \eqn{k} the estimated parameters (those at a
#'   bound included) plus the initial states estimated with
#'   \code{cml_initial = "estimate"} in a conditional fit;
#'   \code{"ml"} without it. Only the forecast variance changes.
#' @param outlier Automatic outlier detection vector, same as in
#'   \code{\link{tf}} (\code{0}, the default, disables it; \code{TRUE}
#'   computes the threshold from the sample size).
#' @param par0 Optional initial values for the parameters (\code{level},
#'   then \code{slope}/\code{damp}/\code{season1}, \code{season2}, ... as
#'   applicable, also for a trigonometric type --, then
#'   \code{ma1}, ..., \code{ar1}, ... with \code{arma}, then the input
#'   parameters). ARMA values outside the stationary/invertible region are
#'   moved just inside it. \code{NULL} (the default) uses a per-type starting
#'   point, needed because the reduced-form likelihood has more than one
#'   local optimum. Requires an explicit \code{model}.
#' @param optimizer,level,biasadj See \code{\link{tf}}.
#' @param fast Fast mode (the default): only the model and its forecasts,
#'   without the decomposition (\code{comp} is \code{NULL}); \code{FALSE}
#'   also computes \code{comp}. Automatic type
#'   selection never decomposes the candidates either way; the final
#'   estimation of the selected type is always by \code{method}. A fast fit
#'   can be decomposed afterwards by \code{\link{components}}, without
#'   fitting it again.
#' @param seasonal_periods The fundamental seasonal periods, for both kinds
#'   of seasonality. Standard seasonality (\code{harmonics = NULL}): used by
#'   the automatic selection (the seasonal types are tried only when it is
#'   above 1) and by the seasonal types; whole numbers
#'   (others are rounded, with a warning). A vector of two or more periods
#'   (e.g. \code{c(24, 168)}) fits one additive seasonal component per
#'   period, each with its own smoothing parameter (\code{season1},
#'   \code{season2}, ..., for the periods in increasing order). Trigonometric
#'   seasonality: real numbers of at least 2 (e.g. \code{c(168, 24)} or
#'   \code{52.18}), one smoothing parameter each, whose harmonics are the
#'   cycles (given in \code{harmonics} or selected among them); required for
#'   these types. \code{NULL} (the default)
#'   takes the period from \code{y}'s dates when it has them
#'   (\code{frequency(y)} for a \code{ts}, otherwise inferred from the
#'   spacing of the dates, as in \code{\link{tf}}), and 1 (no seasonality)
#'   for a plain numeric vector. Several periods must always be given
#'   explicitly.
#' @param harmonics The kind of seasonality. \code{NULL} (the default):
#'   standard seasonality (types \code{"NA"}, \code{"AA"}, \code{"DA"}),
#'   except for a trigonometric type code, which then means \code{"auto"}.
#'   \code{"auto"}: trigonometric seasonality (types \code{"NT"},
#'   \code{"AT"}, \code{"DT"}), with the cycles selected among the harmonics
#'   of \code{seasonal_periods}. A numeric vector of distinct real numbers,
#'   each at least 2 (e.g. \code{c(168, 84)}): trigonometric seasonality with
#'   these cycles, each a harmonic of one of \code{seasonal_periods}. With
#'   automatic selection (\code{model = NULL} or its first element
#'   \code{NA}) anything but \code{NULL} makes the seasonal candidates the
#'   trigonometric types, all fitted by exact maximum likelihood and
#'   compared by the criteria of the exact likelihood.
#' @param boxcox Box-Cox transform of \code{y} (never of \code{u}), applied
#'   before anything else: \code{"none"}, \code{"fixed"}
#'   (\code{boxcox_lambda} as given; \code{0} is the log), \code{"auto"}
#'   (Guerrero's method, with block length the seasonal period, or 2 without
#'   seasonality) or \code{"loglevel"} (logs or levels, \eqn{\lambda = 0} or
#'   1, chosen by the Gómez-Maravall test on an airline model with the
#'   seasonal period, as in \code{\link{tf}}; see \code{\link{log_level_test}};
#'   the ES type is then selected on that scale). With trigonometric
#'   seasonality the period is \code{seasonal_periods} (or the series' own),
#'   rounded. With \code{"auto"} or \code{"loglevel"}, a series with fewer
#'   than \eqn{2m} observations (\eqn{m} the largest seasonal period, or 1
#'   without seasonality) is too short to estimate lambda and is not
#'   transformed (\code{boxcox_lambda} \code{NA}). \code{NULL} (the default)
#'   is \code{"auto"}; pass \code{boxcox = "none"} for no transform. Every transform but \code{"none"} and a fixed
#'   \code{boxcox_lambda} of 1 needs positive data (zeros are allowed only
#'   for a fixed lambda above 0): requesting one for other data is an error,
#'   while the default is simply not applied. The forecasts (\code{py}, \code{stdpy}, \code{lower},
#'   \code{upper}) and \code{y0} are returned on the original scale; the
#'   model itself (\code{par}, \code{covpar}, \code{residuals}, \code{tfout},
#'   the table, the information criteria) and the decomposition
#'   (\code{comp}, and \code{\link{components}} by default) stay on the
#'   transformed scale (\code{components(fit, scale = "original")} takes the
#'   decomposition back).
#' @param boxcox_lambda Lambda for \code{boxcox = "fixed"}.
#' @param boxcox_search_lower,boxcox_search_upper Search interval for
#'   \code{boxcox = "auto"}. Defaults \code{-1}/\code{2}.
#' @param info_criterion Criterion for the automatic selection of the type,
#'   of the cycles (\code{harmonics = "auto"}) and of the ARMA orders
#'   (\code{arma = "auto"}): \code{"AICc"} (the default), \code{"AIC"},
#'   \code{"SBC"} or \code{"HQC"}. The criteria are per observation; those
#'   of a fit by \code{"EML"} come from the exact likelihood, those of a fit
#'   by \code{"CML"} from the conditional residuals (see \code{\link{tf}}).
#' @param bounds Parameter restrictions. \code{"usual"} (the default): the
#'   usual region \eqn{0 < level < 1}, \eqn{0 < slope < level},
#'   \eqn{0 < season1 < 1 - level}, \eqn{0.8 \le damp \le 0.98} (bounds
#'   kept \code{1e-4} inside the open intervals). The optimizer works on
#'   \code{level}, \code{slope/level}, \code{season1/(1-level)} and
#'   \code{damp}, each within a box; a parameter that ends on its bound is
#'   held fixed there and the others re-estimated, so that the remaining
#'   estimates, convergence report and standard errors are those of the
#'   constrained optimum. Results (\code{par}, \code{covpar}, the table)
#'   are on the natural scale; parameters on a bound are listed in
#'   \code{at_bound} and have no standard error (\code{NaN} in
#'   \code{covpar}) but still count as estimated in the information
#'   criteria. Applies to the automatic selection too. \code{"none"}: the
#'   reduced form is estimated unrestricted (the fit can then be
#'   non-invertible, e.g. a negative \code{slope}). With several seasonal
#'   periods the seasonal condition is joint, \eqn{season_i > 0} and
#'   \eqn{season_1 + \dots + season_K < 1 - level}. The seasonal
#'   parameters of the trigonometric types are free either way.
#' @param arma ARMA errors: \code{NULL} (the default) or \code{c(0, 0)} for
#'   white-noise errors, \code{c(p, q)} for ARMA(p, q) errors, \code{"auto"}
#'   to identify the orders (Hannan-Rissanen on the residuals of the
#'   white-noise fit, kept only if better by \code{info_criterion}); always
#'   stationary and invertible. With automatic type selection, given orders
#'   apply to every candidate, while \code{"auto"} identifies them for the
#'   selected type only.
#' @param arma_max With \code{arma = "auto"}, the largest p and q tried.
#'   \code{NULL} (the default): \eqn{\min(\max(2, s - 4), 6)}, \eqn{s} the
#'   smallest seasonal period, or 5 without seasonality; for a trigonometric
#'   type \eqn{s} is the shortest cycle (of \code{harmonics} or selected),
#'   rounded down. A value
#'   given here is used as it is (also above 6).
#' @param min_abs_tstat With \code{arma = "auto"}: the trailing AR and MA
#'   coefficients of the identified model with \eqn{|t|} below this value are
#'   dropped and the model refitted once; 0
#'   keeps the identified orders. The outcome is in
#'   \code{arma_identification} (\code{pruned}, and \code{pruned_from}, the
#'   orders before).
#' @param damped_trend_on_log Automatic type selection on the log scale
#'   (a Box-Cox \eqn{\lambda} of exactly 0, given or selected): \code{TRUE}
#'   (the default) leaves the types with an undamped trend (\code{"AN"},
#'   \code{"AA"} and the trigonometric \code{"AT"}) out of the candidates,
#'   since an additive trend on the logs is an exponential trend on the
#'   original scale; the damped types still compete. \code{FALSE}: every
#'   type. A given \code{model} is never affected.
#'
#' @return An object of class \code{"tsengine_ets"}, a list with components:
#'   \describe{
#'     \item{residuals}{The residuals of the ARIMA reduced form, as in
#'       \code{\link{tf}}: the exact likelihood's standardized one-step
#'       prediction errors, one per observation of the differenced series,
#'       aligned with the end of \code{y} and dated like it. See
#'       \code{\link{residuals}}.}
#'     \item{py, stdpy}{Forecasts and their standard deviations, those of
#'       the ARIMA reduced form. On the original scale of \code{y}, and dated
#'       like \code{y}, exactly as in \code{\link{tf}}.}
#'     \item{lower, upper, level, py_transformed, stdpy_transformed}{Forecast
#'       intervals, their levels and, with a Box-Cox transform, the
#'       forecasts on the transformed scale; see \code{\link{tf}}.}
#'     \item{comp}{\code{NULL} with \code{fast = TRUE} (the default; see
#'       \code{\link{components}}). Otherwise a matrix with one row per
#'       observation and the columns the model has: \code{level},
#'       \code{slope} (types with a trend), \code{season1}, \code{season2},
#'       ... (seasonal types, one per period, smallest period first; for
#'       the trigonometric types the sum of that period's harmonics),
#'       \code{irregular}, plus one
#'       column per transfer-function input and outlier (see
#'       \code{\link{components}}). On the model's (transformed) scale, as
#'       \code{components(fit)} by default, and dated like \code{y}, in its
#'       own type.
#'       The irregular is \code{NA} at missing observations.}
#'     \item{tfout}{The contribution of each input and outlier, one column
#'       each, on the scale of the model.}
#'     \item{es_type, seasonal_periods, harmonics}{The ES type code fitted
#'       (two letters, e.g. \code{"AA"}), its seasonal periods (none for a
#'       non-seasonal type; sorted, for a trigonometric one) and the periods of its cycles
#'       (none but for a trigonometric type; the selected ones with
#'       \code{harmonics = "auto"}).}
#'     \item{harmonic_selection}{Only with \code{harmonics = "auto"}: a list
#'       with \code{fundamentals} (the seasonal periods), \code{candidates}
#'       (every harmonic, by increasing p-value in the first screening,
#'       without any cycle), \code{p_values} (those p-values),
#'       \code{tried} (the candidates fitted, in order: first the
#'       fundamentals, fitted together and always kept), \code{tried_p_values}
#'       (the p-value of each when it was tried), \code{accepted}
#'       (whether each was kept), \code{scores} (\code{info_criterion} of
#'       each fit tried, on its own sample) and \code{selected} (the cycles
#'       kept, by decreasing period).}
#'     \item{arma}{The ARMA orders of the errors, \code{c(p = , q = )}
#'       (\code{0, 0} for white noise).}
#'     \item{arma_identification}{Only with \code{arma = "auto"}: a list with
#'       \code{max_order} (the largest p and q tried), \code{hr_orders} (the
#'       Hannan-Rissanen choice), \code{score_white_noise} and
#'       \code{score_arma} (\code{info_criterion} of the white-noise and the
#'       joint ARMA fit on a common sample size, \code{NaN} when the choice
#'       was white noise), \code{kept} (whether the ARMA errors were
#'       kept), \code{pruned} (whether \code{min_abs_tstat} reduced an
#'       order) and \code{pruned_from} (the orders before that).}
#'     \item{par, covpar}{Parameters and their covariance matrix.}
#'     \item{y}{The observed series, as a numeric vector on its original
#'       scale (missing values kept).}
#'     \item{y0}{\code{y} with missing values interpolated and the effects of
#'       the detected outliers removed, on the original scale.}
#'     \item{AIC, AICc, SBC, HQC, obj, info_n}{Information criteria, the
#'       optimized objective and the sample size the criteria were computed
#'       over.}
#'     \item{convergence_flag, convergence}{Optimizer stop code and its text
#'       label.}
#'     \item{at_bound}{The names of the parameters held on a bound
#'       (\code{character(0)} if none): with \code{bounds = "usual"}, and with
#'       \code{arma} (a partial autocorrelation on its bound, \eqn{\pm 0.997}).}
#'     \item{table}{Human-readable estimation report.}
#'     \item{boxcox_lambda}{Box-Cox lambda applied to \code{y}, \code{NA} if
#'       none.}
#'     \item{outlier}{The 7-element \code{outlier} vector used, with the
#'       threshold computed when \code{outlier[1]} was \code{TRUE}.}
#'     \item{auto}{\code{NULL} when \code{model} was given; otherwise the
#'       automatic selection: \code{best_code} (the selected type code, e.g.
#'       \code{"AA"}) and
#'       \code{tried}, one list per type (\code{code}, \code{aicc},
#'       \code{score} -- the value of \code{info_criterion} --, \code{info_n},
#'       \code{ok}, \code{par}).}
#'   }
#'
#' @seealso \code{\link{tf}} for ARIMA / transfer-function models.
#'
#' @examples
#' \donttest{
#' y <- log(AirPassengers)
#'
#' # A given type: additive trend and seasonal
#' fit <- ets(y, model = "AA")
#' fit
#'
#' # Automatic type selection (period taken from frequency(y))
#' fit2 <- ets(y)
#' fit2$auto$best_code
#'
#' # Automatic selection, then outlier detection on the selected type
#' fit3 <- ets(y, outlier = 3.5)
#'
#' # Two seasonal periods (hourly data with daily and weekly cycles)
#' z <- electricity_Spain$demand[1:(24 * 7 * 8)]
#' fit4 <- ets(log(z), model = "AA", seasonal_periods = c(24, 168), h = 24)
#' fit4$par
#'
#' # Automatic type selection with two seasonal periods
#' fit5 <- ets(log(z), seasonal_periods = c(24, 168), h = 24)
#' fit5$auto$best_code
#'
#' # ARMA(1,1) errors, stationary and invertible
#' fit6 <- ets(y, model = "AA", arma = c(1, 1))
#' fit6
#'
#' # ARMA orders identified (up to 6), with the type selected too
#' fit7 <- ets(y, arma = "auto")
#' fit7$arma
#' fit7$arma_identification
#'
#' # Trigonometric seasonality: the six harmonics of the monthly pattern
#' fit8 <- ets(y, model = "AT", harmonics = c(12, 6, 4, 3, 2.4, 2))
#' fit8
#'
#' # Only the first two harmonics, with ARMA(1,0) errors
#' fit9 <- ets(y, model = "NT", harmonics = c(12, 6), arma = c(1, 0))
#'
#' # Harmonics of the yearly period selected, the type selected too
#' fit10 <- ets(y, harmonics = "auto")
#' fit10$harmonics
#' fit10$harmonic_selection$tried
#' }
#'
#' @export
ets <- function(y, u = NULL, model = NULL, h = NULL,
                method = c("EML", "CML", "NONE"),
                method_ident = c("CML", "EML"),
                cml_initial = NULL,
                forecast_variance = c("df", "ml"),
                outlier = 0,
                par0 = NULL,
                optimizer = c("trustregion", "armijo", "fletcher"),
                seasonal_periods = NULL,
                harmonics = NULL,
                boxcox = NULL,
                boxcox_lambda = 1.0,
                boxcox_search_lower = -1.0,
                boxcox_search_upper = 2.0,
                info_criterion = c("AICc", "AIC", "SBC", "HQC"),
                bounds = c("usual", "none"),
                arma = NULL,
                arma_max = NULL,
                min_abs_tstat = 1.5,
                damped_trend_on_log = TRUE,
                level = c(80, 95), biasadj = FALSE,
                fast = TRUE) {
  method_default <- missing(method)
  method <- match.arg(method)
  method_ident <- match.arg(method_ident)
  if (!is.null(cml_initial)) cml_initial <- match.arg(cml_initial, c("zero", "estimate"))
  forecast_variance <- match.arg(forecast_variance)
  variance_df <- identical(forecast_variance, "df")
  optimizer <- match.arg(optimizer)
  bounds <- match.arg(bounds)
  boxcox_default <- is.null(boxcox)
  boxcox <- default_boxcox(boxcox, identification_option())
  info_criterion <- match.arg(info_criterion)
  arma_spec <- resolve_arma(arma)
  arma_auto <- arma_spec$auto
  arma <- arma_spec$orders
  decompose <- !isTRUE(fast)
  if (arma_auto) {
    if (!is.null(par0)) stop("par0 can't be given with arma = \"auto\"")
    if (method == "NONE") stop("arma = \"auto\" needs an estimation method (\"EML\" or \"CML\")")
  }

  ys <- as_output_series(y)
  if (is.null(seasonal_periods) && !is.na(ys$frequency) && ys$frequency > 1) {
    seasonal_periods <- ys$frequency
  }
  if (!is.null(seasonal_periods)) {
    if (!is.numeric(seasonal_periods) || length(seasonal_periods) == 0L || anyNA(seasonal_periods)) {
      stop("seasonal_periods must be NULL or a numeric vector of seasonal periods")
    }
  }

  # The kind of seasonality: standard (harmonics NULL) or trigonometric
  # (harmonics "auto" or the cycle periods; a trigonometric type code given
  # without harmonics has them selected).
  identify <- is.null(model) || noise_is_missing(model[[1]])
  trig_code <- !identify && ets_is_trig(model[[1]])
  harm <- resolve_harmonics(harmonics)
  if (!identify && !trig_code && harm$trig) {
    stop("harmonics is only for trigonometric seasonality: the types \"NT\", \"AT\", \"DT\", or model = NULL")
  }
  if (trig_code && !harm$trig) harm <- list(trig = TRUE, auto = TRUE, cycles = NULL)
  trig <- harm$trig
  if (trig) {
    if (!is.null(seasonal_periods)) {
      if (any(!is.finite(seasonal_periods)) || any(seasonal_periods < 2)) {
        stop("with trigonometric seasonality every seasonal period must be a number of at least 2")
      }
      if (anyDuplicated(seasonal_periods)) stop("seasonal_periods must not contain repeated periods")
      seasonal_periods <- sort(as.numeric(seasonal_periods))   # season1 = the shortest
    } else {
      stop("trigonometric seasonality needs the seasonal periods, one smoothing parameter each: give seasonal_periods (or a series with a frequency)")
    }
    # Exact ML by default whatever the number of cycles: the conditional
    # likelihood is biased for these types (MA roots near the unit circle).
    if (method_default) method <- "EML"
  } else if (!is.null(seasonal_periods)) {
    if (any(abs(seasonal_periods - round(seasonal_periods)) > 1e-8)) {
      warning(sprintf("standard seasonality needs whole periods: %s rounded to %s (harmonics gives trigonometric seasonality with the exact periods)",
                      paste(format(seasonal_periods), collapse = ", "),
                      paste(round(seasonal_periods), collapse = ", ")), call. = FALSE)
    }
    seasonal_periods <- as.integer(round(seasonal_periods))
  }
  multi <- !trig && length(seasonal_periods) > 1L
  if (multi) {
    if (any(seasonal_periods <= 1L)) stop("with several seasonal periods every period must be above 1")
    if (anyDuplicated(seasonal_periods)) stop("seasonal_periods must not contain repeated periods")
    seasonal_periods <- sort(seasonal_periods)
    # several seasonal periods: conditional ML unless a method was chosen
    if (method_default) method <- "CML"
  }
  io <- resolve_inputs(ys, u, h, missing(h))
  y <- ys$values
  u <- io$u
  h <- io$h
  # default horizon: the smallest seasonal period, also the one a standard
  # seasonal code fits without seasonal_periods (12), or 6
  if (is.null(h)) {
    h <- default_horizon(if (is.null(seasonal_periods) && !identify && !trig_code &&
                             identical(ets_code_period(as.character(model[[1]])), 12L)) 12L
                         else seasonal_periods)
  }
  nu <- if (is.null(u)) 0L else ncol(u)
  outlier <- resolve_outlier(outlier, length(y))
  # cml_initial = NULL: estimated initial conditions for the automatic
  # selection identified by CML of a yearly series (frequency 1, no
  # seasonality), the zero start otherwise (and always with outlier
  # detection, which the estimated start doesn't support).
  if (is.null(cml_initial)) {
    yearly <- !is.na(ys$frequency) && ys$frequency == 1 && !trig &&
      (is.null(seasonal_periods) || all(seasonal_periods <= 1))
    cml_initial <- if (identify && method_ident == "CML" && yearly && outlier[1] == 0) "estimate" else "zero"
  }
  estimate_initial <- identical(cml_initial, "estimate")
  # An explicitly requested Box-Cox transform needs suitable data; the
  # default one is simply skipped when the data can't take it.
  # Too short a series to estimate lambda (fewer than two seasonal periods,
  # the largest one, or 1 without seasonality): no transform
  if (boxcox %in% c("auto", "loglevel") &&
      sum(!is.na(y)) < 2 * (if (length(seasonal_periods)) max(round(seasonal_periods)) else 1)) {
    boxcox <- "none"
  }
  if (boxcox_default && boxcox_needs_positive(y, boxcox, boxcox_lambda)) boxcox <- "none"
  check_boxcox_data(y, boxcox, boxcox_lambda)
  if (!is.null(model) && !is.character(model) && !all(is.na(model))) {
    stop("model must be a character vector (ES type code, then one model string per input)")
  }

  # Box-Cox's period with trigonometric seasonality (Guerrero's block
  # length, the log/level test's airline model): the seasonal periods,
  # rounded
  bc_periods <- if (trig) as.integer(round(seasonal_periods))
  # arma = "auto"'s largest order with trigonometric seasonality: from the
  # cycles (the shortest, rounded down); with selected cycles the C++
  # default rule on the cycles selected (-1), unless given
  arma_max_trig <- if (!arma_auto || !trig) -1L
                   else if (harm$auto && is.null(arma_max)) -1L
                   else resolve_arma_max(arma_max, if (harm$auto) NULL else floor(harm$cycles))
  input_models <- if (is.null(model)) character(0) else as.character(model[-1])
  # Without input models the inputs enter as static gains, but only in
  # automatic mode; a given ES type needs one model per input.
  if ((length(input_models) > 0L || !identify) && length(input_models) != nu) {
    stop(sprintf("model must have one element per column of u after the ES type (%d), got %d",
                 nu, length(input_models)))
  }
  # A constant input (e.g. a column of ones) is dropped, whatever its model:
  # every ES reduced form is differenced, which annihilates it (the level
  # already carries the mean).
  ones <- constant_columns(u)
  if (length(ones)) {
    if (!is.null(par0)) stop("par0 can't be given with a constant input, which is dropped; remove that input")
    d <- drop_inputs(ones, u, h, input_models, 0L)
    u <- d$u; h <- d$h; input_models <- d$models
    nu <- if (is.null(u)) 0L else ncol(u)
  }

  if (trig_code) {
    code <- as.character(model[[1]])
    if (nchar(code) > 2L) {
      stop(sprintf("a trigonometric type code has no digits (\"%s\"); its cycles come from harmonics",
                   substr(code, 1, 2)))
    }
    if (harm$auto && !is.null(par0)) stop("par0 can't be given with harmonics = \"auto\"")
    lambda <- resolve_boxcox_lambda(y, boxcox, boxcox_lambda, bc_periods,
                                    boxcox_search_lower, boxcox_search_upper, optimizer)
    yw <- if (is.na(lambda)) y else boxcox(y, lambda)
    fit <- model_ets(yw, u = u, model = c(code, input_models), h = h, method = method,
                    outlier = outlier, par0 = par0, optimizer = optimizer, bounds = bounds,
                    components = decompose, arma = arma, arma_auto = arma_auto,
                    arma_max = arma_max_trig, arma_criterion = info_criterion,
                    min_abs_tstat = min_abs_tstat,
                    cycles = harm$cycles, harmonics_of = seasonal_periods,
                    ident_method = method_ident, estimate_initial = estimate_initial,
                    forecast_variance_df = variance_df)
    fit <- ets_set_harmonics(fit, fit$cycle_selection)
    fit$auto <- NULL
    fit$outlier <- outlier
    fit$es_type <- code
    fit$seasonal_periods <- seasonal_periods
    label <- ets_display_label(code, fit$harmonics, fit$arma)
    return(finish_fit(fit, ys, lambda, level, biasadj, label, inputs = nu > 0L))
  }

  if (!identify) {
    code <- as.character(model[[1]])
    if (nchar(code) > 2L) {
      stop(sprintf("give the type code without digits (\"%s\"); the seasonal period comes from seasonal_periods (or the series' dates)",
                   substr(code, 1, 2)))
    }
    if (multi) {
      if (nchar(code) < 2L || toupper(substr(code, 2, 2)) != "A") {
        stop("several seasonal periods need a seasonal type (\"NA\", \"AA\" or \"DA\")")
      }
      internal_code <- code
      period <- seasonal_periods
    } else {
      # the period travels to the C++ core in the code ("AA" -> "AA12")
      internal_code <- ets_complete_code(code, seasonal_periods)
      period <- if (!is.null(seasonal_periods)) seasonal_periods else ets_code_period(internal_code)
      period <- if (!is.na(period) && period > 1) period else integer(0)
    }
    lambda <- resolve_boxcox_lambda(y, boxcox, boxcox_lambda, period,
                                    boxcox_search_lower, boxcox_search_upper, optimizer)
    yw <- if (is.na(lambda)) y else boxcox(y, lambda)
    fit <- model_ets(yw, u = u, model = c(internal_code, input_models), h = h, method = method,
                    outlier = outlier, par0 = par0, optimizer = optimizer, bounds = bounds,
                    seasonal_periods = if (multi) seasonal_periods else NULL,
                    components = decompose, arma = arma, arma_auto = arma_auto,
                    arma_max = if (arma_auto) resolve_arma_max(arma_max, period) else -1L,
                    arma_criterion = info_criterion, min_abs_tstat = min_abs_tstat,
                    ident_method = method_ident, estimate_initial = estimate_initial,
                    forecast_variance_df = variance_df)
    fit <- ets_set_harmonics(fit, NULL)
    fit$auto <- NULL
    fit$outlier <- outlier
    fit$es_type <- code
    fit$seasonal_periods <- ets_fit_periods(code, if (multi) seasonal_periods else ets_code_period(internal_code))
    label <- ets_display_label(internal_code, if (multi) seasonal_periods else NULL, fit$arma)
    return(finish_fit(fit, ys, lambda, level, biasadj, label, inputs = nu > 0L))
  }

  # ---- automatic selection of the ES type ----
  if (method == "NONE") stop("method = \"NONE\" requires an explicit model")
  if (!is.null(par0)) stop("par0 requires an explicit model")
  if (is.null(seasonal_periods)) seasonal_periods <- 1L
  arma_max <- if (!arma_auto) -1L else if (trig) arma_max_trig else resolve_arma_max(arma_max, seasonal_periods)

  # The final fit can be taken straight from the selection when it is
  # exactly what model_ets() would be asked for (no outliers, a horizon
  # count); otherwise the selected type is refitted below.
  reuse <- outlier[1] == 0 && !is.matrix(h)

  # (trigonometric seasonality: seasonal_periods only sets Box-Cox's period
  # there; the cycles are harmonics' or selected among the harmonics of the
  # seasonal periods)
  a <- model_ets_auto(y, seasonal_periods = if (trig) bc_periods else seasonal_periods, method = method,
                     optimizer = optimizer, info_criterion = info_criterion,
                     boxcox = boxcox, boxcox_lambda = boxcox_lambda,
                     boxcox_search_lower = boxcox_search_lower,
                     boxcox_search_upper = boxcox_search_upper,
                     h = if (reuse) h else 12, u = u, input_models = input_models,
                     bounds = bounds, components = decompose && reuse, arma = arma,
                     arma_auto = arma_auto, arma_max = arma_max, min_abs_tstat = min_abs_tstat,
                     cycles = if (trig && !harm$auto) harm$cycles,
                     harmonics_of = if (trig) seasonal_periods,
                     ident_method = method_ident, damped_trend_on_log = damped_trend_on_log,
                     estimate_initial = estimate_initial, forecast_variance_df = variance_df)
  lambda <- if (isTRUE(a$boxcox_applied)) a$boxcox_lambda else NA_real_
  best_is_trig <- ets_is_trig(a$best_code)
  # Only NA/AA/DA (second letter "A") carry a seasonal component at all --
  # with several periods the winning type can still be NN/AN/DN (no
  # seasonality found useful), and that code must not be passed a
  # multi-period seasonal_periods (model_ets()'s C++ backend only knows how
  # to build a several-period reduced form for the three seasonal types).
  best_is_seasonal <- nchar(a$best_code) >= 2L && toupper(substr(a$best_code, 2, 2)) == "A"

  if (reuse) {
    fit <- a$fit
  } else {
    yw <- if (is.na(lambda)) y else boxcox(y, lambda)
    if (nu > 0L && length(input_models) == 0L) input_models <- paste0("(u", seq_len(nu), "_b0)")
    fit <- model_ets(yw, u = u, model = c(a$best_code, input_models), h = h, method = method,
                    outlier = outlier, optimizer = optimizer, bounds = bounds,
                    seasonal_periods = if (multi && best_is_seasonal) seasonal_periods else NULL,
                    components = decompose, arma = arma, arma_auto = arma_auto,
                    arma_max = arma_max, arma_criterion = info_criterion,
                    min_abs_tstat = min_abs_tstat,
                    cycles = if (best_is_trig) a$cycles,
                    harmonics_of = if (best_is_trig) seasonal_periods,
                    ident_method = method_ident, estimate_initial = estimate_initial,
                    forecast_variance_df = variance_df)
  }
  fit <- ets_set_harmonics(fit, a$cycle_selection)
  label <- ets_display_label(a$best_code,
                             if (best_is_trig) fit$harmonics else if (multi && best_is_seasonal) seasonal_periods,
                             fit$arma)
  # the codes are reported without the period's digits ("AA", not "AA12")
  tried <- lapply(a$tried, function(t) { t$code <- ets_bare_code(t$code); t })
  fit$auto <- list(best_code = ets_bare_code(a$best_code), label = label, tried = tried)
  fit$outlier <- outlier
  fit$es_type <- ets_bare_code(a$best_code)
  fit$seasonal_periods <- if (best_is_trig) {
    seasonal_periods
  } else {
    ets_fit_periods(a$best_code, if (multi) seasonal_periods else ets_code_period(a$best_code))
  }
  finish_fit(fit, ys, lambda, level, biasadj, label, inputs = nu > 0L)
}

# Whether an ES type code is trigonometric (second letter "T": NT/AT/DT).
ets_is_trig <- function(code) {
  code <- as.character(code)
  nchar(code) >= 2L && toupper(substr(code, 2, 2)) == "T"
}

# ets()'s `harmonics`: NULL (standard seasonality), "auto" (trigonometric,
# cycles selected) or the cycle periods (real, each at least 2, distinct,
# kept in the order given). Returns list(trig = , auto = , cycles = ).
resolve_harmonics <- function(harmonics) {
  if (is.null(harmonics)) return(list(trig = FALSE, auto = FALSE, cycles = NULL))
  if (identical(harmonics, "auto")) return(list(trig = TRUE, auto = TRUE, cycles = NULL))
  if (!is.numeric(harmonics) || length(harmonics) == 0L || any(!is.finite(harmonics)) || any(harmonics < 2)) {
    stop("harmonics must be NULL, \"auto\" or a numeric vector of cycle periods, each at least 2")
  }
  if (anyDuplicated(harmonics)) stop("harmonics must not contain repeated periods")
  list(trig = TRUE, auto = FALSE, cycles = as.numeric(harmonics))
}

# Moves the glue's `cycles` (the cycles fitted) to `harmonics`, and the
# cycle selection, if any, to `harmonic_selection`.
ets_set_harmonics <- function(fit, selection) {
  fit$harmonics <- if (is.null(fit$cycles)) numeric(0) else as.numeric(fit$cycles)
  fit$cycles <- NULL
  fit$cycle_selection <- NULL
  if (!is.null(selection)) {
    selection <- selection[c("fundamentals", "candidates", "p_values", "tried", "tried_p_values", "accepted", "scores", "selected")]
    selection[] <- lapply(selection, as.vector)
  }
  fit["harmonic_selection"] <- list(selection)
  fit
}

# The seasonal periods of a fitted ES type: `periods` for a seasonal code,
# none for a non-seasonal one.
ets_fit_periods <- function(code, periods) {
  if (nchar(code) < 2L || toupper(substr(code, 2, 2)) != "A") return(integer(0))
  as.integer(periods[!is.na(periods)])
}

#' Components of an Exponential Smoothing fit
#'
#' The decomposition of a model fitted by \code{\link{ets}} into level,
#' slope, seasonal and irregular components, plus the contribution of each input
#' and outlier, computed from the fit itself: nothing is identified or
#' estimated again. For a fit made with \code{fast = TRUE} (the default),
#' which has no \code{comp}, it is exactly what \code{fast = FALSE} would
#' have returned as \code{comp}; for a fit made with \code{fast = FALSE} it
#' is that \code{comp}. So a model can be selected and forecast quickly,
#' and decomposed afterwards only if wanted. The components come from the
#' recursions of the model itself (one error drives every component), with
#' the initial state and the errors at missing observations estimated by
#' least squares.
#'
#' @param object A fit returned by \code{\link{ets}}.
#' @param scale The scale of the components when the fit has a Box-Cox
#'   transform: \code{"transformed"} (the default), the scale the model was
#'   fitted on, where the components add up to the transformed series and,
#'   if the transform did its job, the irregular is homoscedastic and the
#'   seasonal pattern stable; or \code{"original"}, the scale of \code{y},
#'   with the components taken back one after the other (in the order
#'   level, inputs and outliers, seasonal components, irregular) so that
#'   they still add up to \code{y}: the level is the inverse transform of
#'   the level, each further column the change of the inverse transform
#'   when it is added to those before it, the irregular what is left of
#'   \code{y} (for the log, a seasonal column is the multiplicative seasonal
#'   effect in units of \code{y}), and the slope the level's change over one
#'   step. Without a transform both are the same.
#' @param ... Not used.
#'
#' @return A matrix with one row per observation (a \code{ts}, \code{zoo} or
#'   \code{xts} matrix, or a data frame with the date column first, when
#'   \code{y} had dates: its own type and dates) and the columns the model
#'   has: \code{level}; \code{slope} (types with a trend: \code{"AN"},
#'   \code{"DN"}, \code{"AA"}, \code{"DA"}, \code{"AT"}, \code{"DT"});
#'   \code{season1}, \code{season2}, ... (seasonal types, one per seasonal
#'   period, smallest period first; for the trigonometric types the sum of
#'   that period's harmonics); \code{irregular}; and one column per input and
#'   outlier (\code{input1}, ...). The slope is the level's increment, a
#'   state rather than a part of the series: the other columns add up to
#'   the series (transformed or original, see \code{scale}). The irregular
#'   is \code{NA} at missing observations. With ARMA errors, the irregular
#'   is the ARMA error (see \code{\link{ets}}).
#'
#' @examples
#' \donttest{
#' fit <- ets(AirPassengers, model = "AA", boxcox = "fixed",
#'            boxcox_lambda = 0)                    # fast: no decomposition
#' comp <- components(fit)                          # log scale
#' head(comp)
#' head(components(fit, scale = "original"))        # passengers
#' fit$comp <- comp                                 # to keep it in the fit
#' }
#'
#' @export
components <- function(object, ...) UseMethod("components")

#' @rdname components
#' @export
components.tsengine_ets <- function(object, scale = c("transformed", "original"), ...) {
  scale <- match.arg(scale)
  if (!is.null(object$comp)) {
    # fit$comp is on the model's scale
    if (scale == "transformed" || is.na(object$boxcox_lambda)) return(object$comp)
    return(present_components(undate_matrix(object$comp), object, scale))
  }
  if (is.null(object$es_type) || is.null(object$y)) {
    stop("components() needs a fit returned by ets()")
  }
  y <- object$y
  if (!is.na(object$boxcox_lambda)) y <- boxcox(y, object$boxcox_lambda)
  tfout <- object$tfout
  if (length(tfout) == 0L) tfout <- matrix(0, length(y), 0)
  arma <- if (is.null(object$arma)) c(0L, 0L) else as.integer(object$arma)
  trig <- ets_is_trig(object$es_type)
  cycles <- if (trig) as.numeric(object$harmonics) else numeric(0)
  periods <- if (trig) integer(0) else as.integer(object$seasonal_periods)
  fundamentals <- if (trig) as.numeric(object$seasonal_periods) else numeric(0)
  comp <- tsengine_etsComponents_cpp(as.numeric(y), object$es_type, periods,
                                     as.numeric(object$par), as.matrix(tfout), arma[1], arma[2], cycles, fundamentals)
  present_components(comp, object, scale)
}

# Seasonal period encoded in an internal ES type code ("AA12" -> 12; a
# seasonal code without digits -> 12, the model_ets default), NA for
# non-seasonal codes.
ets_code_period <- function(code) {
  if (nchar(code) < 2L || toupper(substr(code, 2, 2)) != "A") return(NA_integer_)
  digits <- sub("^..", "", code)
  if (nzchar(digits)) as.integer(digits) else 12L
}

# Appends the seasonal period to a seasonal ES code written without digits
# ("AA" -> "AA4" for quarterly data), when a period is known: the internal
# code model_ets() takes. ets() itself only takes and returns codes without
# digits.
ets_complete_code <- function(code, seasonal_periods) {
  code <- as.character(code)
  if (nchar(code) == 2L && toupper(substr(code, 2, 2)) == "A" &&
      !is.null(seasonal_periods) && seasonal_periods > 1) {
    code <- paste0(code, as.integer(seasonal_periods))
  }
  code
}

# An ES type code without the period's digits, as ets() reports it
# ("AA12" -> "AA").
ets_bare_code <- function(code) substr(as.character(code), 1L, 2L)
