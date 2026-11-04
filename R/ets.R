#' Exponential Smoothing, with automatic type selection
#'
#' Exponential Smoothing (simple, Holt and damped-trend, each with or
#' without an additive seasonal component), optionally with transfer-function
#' inputs and automatic outlier detection. The model is estimated by
#' reusing the \code{\link{tf}} machinery: the ES model is translated into
#' its equivalent ARIMA reduced form and fitted as a transfer-function model
#' (so the smoothing parameters \code{level}/\code{slope}/\code{seasonal}/
#' \code{damp} are the free parameters of that model), whose forecasts are
#' the forecasts of the ES model. The series is then decomposed into level,
#' seasonal and irregular components (see \emph{Decomposition}).
#'
#' When \code{model} is given, that ES type is estimated. When \code{model}
#' is \code{NULL} (the default) -- or its first element is \code{NA} -- the
#' ES type is selected automatically first, and the selected type is then
#' estimated exactly as if it had been given (so \code{method},
#' \code{outlier} and \code{h} apply to it as usual).
#'
#' @section Automatic type selection:
#' Every applicable ES type is fitted -- \code{"NN"}, \code{"AN"} and
#' \code{"DN"} always, plus \code{"NA"}, \code{"AA"} and \code{"DA"} when
#' the seasonal period is above 1 -- and the best by \code{info_criterion} is
#' kept. Only the type (and, optionally, the Box-Cox lambda) is chosen: the
#' seasonal period is fixed, and the differencing each type implies (one
#' \eqn{(1-B)} for \code{NN}, two for \code{AN}/\code{DN}, one seasonal plus
#' one regular for the seasonal types) is part of the type, never searched.
#' Because the types difference the series differently, their criteria are
#' computed over different sample sizes; every successful candidate is
#' therefore re-scored over the smallest sample size any of them achieved
#' before the winner is picked. Transfer-function inputs, if any, enter
#' every candidate with the same fixed dynamics. Outlier detection is off
#' during the selection and applied, if requested, to the selected type
#' only. The details are returned in the \code{auto} component.
#'
#' @section Several seasonal periods:
#' When \code{seasonal_periods} has two or more elements, the seasonal types
#' \code{"NA"}, \code{"AA"} and \code{"DA"} get one additive seasonal
#' component per period, each with its own smoothing parameter
#' (\code{seasonal1}, \code{seasonal2}, ..., for the periods in increasing
#' order). Give the type code without digits, e.g.
#' \code{ets(y, model = "AA", seasonal_periods = c(24, 168))}; the periods
#' are taken from \code{seasonal_periods}.
#'
#' Automatic type selection (\code{model = NULL}) works the same way with
#' several periods: every type is tried (\code{"NN"}, \code{"AN"},
#' \code{"DN"}, and \code{"NA"}/\code{"AA"}/\code{"DA"} each with one
#' seasonal component per period), put on a common sample size and
#' compared by conditional likelihood exactly as with one period. The
#' winner can still be a non-seasonal type if none of the periods help.
#'
#' With \code{bounds = "usual"} the seasonal condition is joint:
#' \eqn{seasonal_i > 0} and \eqn{seasonal_1 + \dots + seasonal_K <
#' 1 - level}, since all the seasonal components are updated by the same
#' innovation (the other parameters are restricted as with one period). The
#' optimizer works on the shares
#' \eqn{r_i = seasonal_i / (1 - level - seasonal_1 - \dots - seasonal_{i-1})},
#' each in \eqn{(0, 1)}. A share on its lower bound means \eqn{seasonal_i
#' = 0}; on its upper bound, that the seasonal parameters up to \eqn{i}
#' use all of \eqn{1 - level} (the later ones are then 0). Either way the
#' parameter is listed in \code{at_bound}.
#'
#' @section ARMA errors:
#' With \code{arma = c(p, q)} the errors of the ES model are an ARMA(p, q)
#' process instead of white noise: the innovations that update the level,
#' slope and seasonal components are
#' \eqn{d_t}, with \eqn{(1 - ar_1 B - \dots - ar_p B^p) d_t = (1 + ma_1 B +
#' \dots + ma_q B^q) e_t} and \eqn{e_t} white noise (as in the BATS/TBATS
#' models of De Livera, Hyndman & Snyder, 2011). The reduced form is the ES
#' one times the ARMA factors, and the forecasts and their intervals include
#' the ARMA part. The ARMA part is always stationary and invertible: the
#' optimizer works on the partial autocorrelations of each polynomial, which
#' cover exactly the polynomials with every root outside the unit circle
#' when they lie in \eqn{(-1, 1)}; each is kept in \eqn{[-0.997, 0.997]}
#' (0.997 being the threshold of the unit-root checks of \code{\link{tf}}).
#' One that ends on its bound -- typically an AR polynomial pushing towards
#' a unit root, a sign that the series needs another difference -- is held
#' there and the rest re-estimated, as with \code{bounds = "usual"}; the
#' coefficient of the same index (e.g. \code{ar1}) is then listed in
#' \code{at_bound}, without a standard error. The estimates
#' (\code{ma1}, ..., \code{ar1}, ..., after the ES parameters), their
#' covariance (delta method) and the table are on the natural coefficients,
#' with the same sign convention as \code{\link{tf}}. With given orders and
#' automatic type selection every candidate type gets the same ARMA errors.
#' The decomposition works with ARMA errors too (see \emph{Decomposition}).
#'
#' With \code{arma = "auto"} the orders are identified. The ES model is
#' first fitted with white-noise errors (by conditional ML); then every
#' ARMA(p, q) with \eqn{p, q \le} \code{arma_max} is fitted to its residuals
#' by the Hannan-Rissanen method (linear regressions on lagged residuals and
#' on the innovations of a long autoregression, all on a common sample),
#' estimates outside the stationary/invertible region are discarded, and the
#' best by \code{info_criterion} is chosen. By default \code{arma_max} is
#' \eqn{\min(\max(2, s - 4), 6)}, \eqn{s} the smallest seasonal period (2 for
#' quarterly data, 6 for monthly and hourly data), and 5 without seasonality:
#' the margin keeps the ARMA lags away from the seasonal ones, which the ES
#' model already carries, and the cap keeps long periods from very large
#' grids and very high orders. Hannan-Rissanen makes the whole grid cheap (a
#' few milliseconds). If the chosen orders are not white noise, the ES model
#' with those ARMA errors is fitted jointly (conditional ML, starting from the
#' white-noise ES estimates and the Hannan-Rissanen coefficients) and kept
#' only if it beats the white-noise fit by \code{info_criterion} on a common
#' sample size; the kept model is then estimated by \code{method}, with the
#' outlier detection if requested. With automatic type selection the types
#' are compared with white-noise errors and the ARMA orders identified for
#' the selected type. The outcome is in \code{arma} and
#' \code{arma_identification}, and in a line of the table.
#'
#' @section Decomposition:
#' The components (\code{comp}) do not come from the full state space, whose
#' size grows with the seasonal periods, but from the recursions of the
#' model itself (one error drives every component), which make every state
#' an exact function of the initial state and the data. The initial state,
#' and the errors at missing observations, are estimated by least squares,
#' so the components are the smoothed ones; the cost grows linearly with the
#' length of the series, also with many missing values. With several
#' periods there is one seasonal column per period.
#'
#' With ARMA errors (\code{arma}) the components move with the ARMA error
#' \eqn{d_t} (the one-step error of the ES recursions), and the least squares
#' are on its white-noise innovations \eqn{e_t}: at a missing observation the
#' unknown is \eqn{e_t}, and \eqn{d_t} follows from it and the ARMA memory.
#' The irregular is then the ARMA error left after the update of the
#' components, so it is autocorrelated by construction.
#'
#' The initial state is not fully identified: a constant can move from the
#' level to any seasonal component and, for two periods with a common
#' divisor \eqn{g > 1} (e.g. 24 and 168), a pattern of period \eqn{g} from
#' one seasonal component to the other, without changing the fit. The
#' convention is that each seasonal component starts summing to zero over
#' its period and without any pattern it shares with a smaller period (that
#' part belongs to the smaller period's component); it changes how the
#' components split, never their sum.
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
#'   \code{"N"} (no seasonal component) or \code{"A"} (additive seasonal);
#'   trailing digits give the seasonal period. E.g. \code{"NN"} (simple
#'   exponential smoothing), \code{"AN"} (Holt), \code{"DN"}, \code{"NA12"},
#'   \code{"AA12"}, \code{"DA12"}. A seasonal code without digits takes its
#'   period from \code{seasonal_periods} (or \code{frequency(y)}), and 12 if
#'   neither is available. Further elements are the transfer functions of
#'   the columns of \code{u}, in the model-string syntax of \code{\link{tf}}
#'   (e.g. \code{"(w0+w1*B)"}). To select the type automatically while
#'   fixing the inputs' dynamics, set the first element to \code{NA}, e.g.
#'   \code{model = c(NA, "(w0+w1*B)")}; in automatic mode the input models
#'   may also be left out (every input then enters as a static gain). A given
#'   ES type needs exactly one model per column of \code{u} (an error
#'   otherwise).
#' @param h Forecast horizon, a positive number of steps (default
#'   \code{12}). When \code{u} has rows beyond \code{length(y)}, those rows
#'   are the future inputs and the horizon is their number (a smaller
#'   \code{h} uses only the first \code{h} of them; a larger one is an
#'   error). When \code{u} has exactly \code{length(y)} rows, the future
#'   inputs may be given here as a matrix, one row per step and one column
#'   per input. \code{NULL} is treated as the default: Exponential Smoothing
#'   always produces forecasts.
#' @param method \code{"EML"} (exact maximum likelihood), \code{"CML"}
#'   (conditional) or \code{"NONE"} (no estimation, use \code{par0}; requires
#'   an explicit \code{model}). When not given, \code{"EML"}, except with
#'   several seasonal periods (see \code{seasonal_periods}), where it is
#'   \code{"CML"}; pass \code{method = "EML"} to estimate those by exact
#'   maximum likelihood.
#' @param outlier Automatic outlier detection vector, same as in
#'   \code{\link{tf}} (\code{0}, the default, disables it; \code{TRUE}
#'   computes the threshold from the sample size).
#' @param par0 Optional initial values for the parameters (\code{level},
#'   then \code{slope}/\code{damp}/\code{seasonal} as applicable, then
#'   \code{ma1}, ..., \code{ar1}, ... with \code{arma}, then the input
#'   parameters). ARMA values outside the stationary/invertible region are
#'   moved just inside it. \code{NULL} (the default) uses a per-type starting
#'   point, needed because the reduced-form likelihood has more than one
#'   local optimum. Requires an explicit \code{model}.
#' @param optimizer,level,biasadj See \code{\link{tf}}.
#' @param fast Fast mode (the default): only the model and its forecasts,
#'   without the decomposition (\code{comp} is \code{NULL}); \code{FALSE}
#'   also computes \code{comp} (see \emph{Decomposition}). Automatic type
#'   selection never decomposes the candidates either way; the final
#'   estimation of the selected type is always by \code{method}. A fast fit
#'   can be decomposed afterwards by \code{\link{components}}, without
#'   fitting it again.
#' @param seasonal_periods Seasonal period: used by the automatic selection
#'   (the seasonal types are tried only when it is above 1) and by seasonal
#'   codes written without digits. \code{NULL} (the default) takes the
#'   period from \code{y}'s dates when it has them (\code{frequency(y)} for
#'   a \code{ts}, otherwise inferred from the spacing of the dates, as in
#'   \code{\link{tf}}), and 1 (no seasonality) for a plain numeric vector.
#'   Several periods must always be given explicitly. A vector of two or more periods (e.g. \code{c(24, 168)})
#'   fits one additive seasonal component per period: see the section
#'   \emph{Several seasonal periods}.
#' @param boxcox Box-Cox transform of \code{y} (never of \code{u}), applied
#'   before anything else: \code{"none"}, \code{"fixed"}
#'   (\code{boxcox_lambda} as given; \code{0} is the log), \code{"auto"}
#'   (Guerrero's method, with block length the seasonal period, or 2 without
#'   seasonality) or \code{"loglevel"} (logs or levels, \eqn{\lambda = 0} or
#'   1, chosen by the Gómez-Maravall test on an airline model with the
#'   seasonal period, as in \code{\link{tf}}; see \code{\link{log_level_test}};
#'   the ES type is then selected on that scale). \code{NULL} (the default)
#'   is \code{"auto"}; pass \code{boxcox = "none"} for no transform. Every transform but \code{"none"} and a fixed
#'   \code{boxcox_lambda} of 1 needs positive data (zeros are allowed only
#'   for a fixed lambda above 0): requesting one for other data is an error,
#'   while the default is simply not applied. The forecasts (\code{py}, \code{stdpy}, \code{lower},
#'   \code{upper}) and \code{y0} are returned on the original scale; the
#'   model itself (\code{par}, \code{covpar}, \code{e}, \code{comp}, the
#'   table, the information criteria) stays on the transformed scale.
#' @param boxcox_lambda Lambda for \code{boxcox = "fixed"}.
#' @param boxcox_search_lower,boxcox_search_upper Search interval for
#'   \code{boxcox = "auto"}. Defaults \code{-1}/\code{2}.
#' @param info_criterion Criterion for the automatic selection of the type
#'   and of the ARMA orders (\code{arma = "auto"}): \code{"AICc"} (the
#'   default), \code{"AIC"}, \code{"SBC"} or \code{"HQC"}.
#' @param bounds Parameter restrictions. \code{"usual"} (the default): the
#'   usual region \eqn{0 < level < 1}, \eqn{0 < slope < level},
#'   \eqn{0 < seasonal < 1 - level}, \eqn{0.8 \le damp \le 0.98} (bounds
#'   kept \code{1e-4} inside the open intervals). The optimizer works on
#'   \code{level}, \code{slope/level}, \code{seasonal/(1-level)} and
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
#'   periods see the section \emph{Several seasonal periods}.
#' @param arma ARMA errors: \code{NULL} (the default) or \code{c(0, 0)} for
#'   white-noise errors, \code{c(p, q)} for ARMA(p, q) errors, \code{"auto"}
#'   to identify the orders; always stationary and invertible (see the
#'   section \emph{ARMA errors}).
#' @param arma_max With \code{arma = "auto"}, the largest p and q tried.
#'   \code{NULL} (the default): \eqn{\min(\max(2, s - 4), 6)}, \eqn{s} the
#'   smallest seasonal period, or 5 without seasonality. A value given here
#'   is used as it is (also above 6).
#'
#' @return An object of class \code{"tsengine_ets"}, a list with components:
#'   \describe{
#'     \item{e}{Residuals (padded at the front with their mean back to the
#'       series length).}
#'     \item{py, stdpy}{Forecasts and their standard deviations, those of
#'       the ARIMA reduced form. On the original scale of \code{y}, and dated
#'       like \code{y}, exactly as in \code{\link{tf}}.}
#'     \item{lower, upper, level, py_transformed, stdpy_transformed}{Forecast
#'       intervals, their levels and, with a Box-Cox transform, the
#'       forecasts on the transformed scale; see \code{\link{tf}}.}
#'     \item{comp}{\code{NULL} with \code{fast = TRUE} (the default; see
#'       \code{\link{components}}). Otherwise a matrix with one row per
#'       observation and columns \code{level}, \code{seasonal}
#'       (\code{seasonal1}, \code{seasonal2}, ... with several periods,
#'       smallest period first), \code{irregular} (plus one column per
#'       transfer-function input and outlier). The irregular is \code{NA} at
#'       missing observations.}
#'     \item{tfout}{The contribution of each input and outlier, one column
#'       each, on the scale of the model.}
#'     \item{es_type, seasonal_periods}{The ES type code fitted and its
#'       seasonal periods (none for a non-seasonal type).}
#'     \item{arma}{The ARMA orders of the errors, \code{c(p = , q = )}
#'       (\code{0, 0} for white noise).}
#'     \item{arma_identification}{Only with \code{arma = "auto"}: a list with
#'       \code{max_order} (the largest p and q tried), \code{hr_orders} (the
#'       Hannan-Rissanen choice), \code{score_white_noise} and
#'       \code{score_arma} (\code{info_criterion} of the white-noise and the
#'       joint ARMA fit on a common sample size, \code{NaN} when the choice
#'       was white noise) and \code{kept} (whether the ARMA errors were
#'       kept).}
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
#'       \code{arma} (see the section \emph{ARMA errors}).}
#'     \item{table}{Human-readable estimation report.}
#'     \item{boxcox_lambda}{Box-Cox lambda applied to \code{y}, \code{NA} if
#'       none.}
#'     \item{outlier}{The 7-element \code{outlier} vector used, with the
#'       threshold computed when \code{outlier[1]} was \code{TRUE}.}
#'     \item{auto}{\code{NULL} when \code{model} was given; otherwise the
#'       automatic selection: \code{best_code} (the selected type code) and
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
#' fit <- ets(y, model = "AA12")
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
#' fit6 <- ets(y, model = "AA12", arma = c(1, 1))
#' fit6
#'
#' # ARMA orders identified (up to 6), with the type selected too
#' fit7 <- ets(y, arma = "auto")
#' fit7$arma
#' fit7$arma_identification
#' }
#'
#' @export
ets <- function(y, u = NULL, model = NULL, h = 12,
                method = c("EML", "CML", "NONE"),
                outlier = 0,
                par0 = NULL,
                optimizer = c("trustregion", "armijo", "fletcher"),
                seasonal_periods = NULL,
                boxcox = NULL,
                boxcox_lambda = 1.0,
                boxcox_search_lower = -1.0,
                boxcox_search_upper = 2.0,
                info_criterion = c("AICc", "AIC", "SBC", "HQC"),
                bounds = c("usual", "none"),
                arma = NULL,
                arma_max = NULL,
                level = c(80, 95), biasadj = FALSE,
                fast = TRUE) {
  method_default <- missing(method)
  method <- match.arg(method)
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
    seasonal_periods <- as.integer(round(seasonal_periods))
  }
  multi <- length(seasonal_periods) > 1L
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
  if (is.null(h)) h <- 12
  nu <- if (is.null(u)) 0L else ncol(u)
  outlier <- resolve_outlier(outlier, length(y))
  # An explicitly requested Box-Cox transform needs suitable data; the
  # default one is simply skipped when the data can't take it.
  if (boxcox_default && boxcox_needs_positive(y, boxcox, boxcox_lambda)) boxcox <- "none"
  check_boxcox_data(y, boxcox, boxcox_lambda)
  if (!is.null(model) && !is.character(model) && !all(is.na(model))) {
    stop("model must be a character vector (ES type code, then one model string per input)")
  }

  identify <- is.null(model) || noise_is_missing(model[[1]])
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

  if (!identify) {
    if (multi) {
      code <- as.character(model[[1]])
      if (nchar(code) < 2L || toupper(substr(code, 2, 2)) != "A") {
        stop("several seasonal periods need a seasonal type (\"NA\", \"AA\" or \"DA\")")
      }
      if (nchar(code) > 2L) {
        stop(sprintf("with several seasonal periods give the type code without digits (\"%s\"); the periods come from seasonal_periods",
                     substr(code, 1, 2)))
      }
      period <- seasonal_periods
    } else {
      code <- ets_complete_code(model[[1]], seasonal_periods)
      period <- if (!is.null(seasonal_periods)) seasonal_periods else ets_code_period(code)
      period <- if (!is.na(period) && period > 1) period else integer(0)
    }
    lambda <- resolve_boxcox_lambda(y, boxcox, boxcox_lambda, period,
                                    boxcox_search_lower, boxcox_search_upper, optimizer)
    yw <- if (is.na(lambda)) y else boxcox(y, lambda)
    fit <- model_ets(yw, u = u, model = c(code, input_models), h = h, method = method,
                    outlier = outlier, par0 = par0, optimizer = optimizer, bounds = bounds,
                    seasonal_periods = if (multi) seasonal_periods else NULL,
                    components = decompose, arma = arma, arma_auto = arma_auto,
                    arma_max = if (arma_auto) resolve_arma_max(arma_max, period) else -1L,
                    arma_criterion = info_criterion)
    fit$auto <- NULL
    fit$outlier <- outlier
    fit$es_type <- code
    fit$seasonal_periods <- ets_fit_periods(code, if (multi) seasonal_periods else ets_code_period(code))
    label <- ets_display_label(code, if (multi) seasonal_periods else NULL, fit$arma)
    return(finish_fit(fit, ys, lambda, level, biasadj, label, inputs = nu > 0L))
  }

  # ---- automatic selection of the ES type ----
  if (method == "NONE") stop("method = \"NONE\" requires an explicit model")
  if (!is.null(par0)) stop("par0 requires an explicit model")
  if (is.null(seasonal_periods)) seasonal_periods <- 1L
  arma_max <- if (arma_auto) resolve_arma_max(arma_max, seasonal_periods) else -1L

  # The final fit can be taken straight from the selection when it is
  # exactly what model_ets() would be asked for (no outliers, a horizon
  # count); otherwise the selected type is refitted below.
  reuse <- outlier[1] == 0 && !is.matrix(h)

  a <- model_ets_auto(y, seasonal_periods = seasonal_periods, method = method,
                     optimizer = optimizer, info_criterion = info_criterion,
                     boxcox = boxcox, boxcox_lambda = boxcox_lambda,
                     boxcox_search_lower = boxcox_search_lower,
                     boxcox_search_upper = boxcox_search_upper,
                     h = if (reuse) h else 12, u = u, input_models = input_models,
                     bounds = bounds, components = decompose && reuse, arma = arma,
                     arma_auto = arma_auto, arma_max = arma_max)
  lambda <- if (isTRUE(a$boxcox_applied)) a$boxcox_lambda else NA_real_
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
                    arma_max = arma_max, arma_criterion = info_criterion)
  }
  label <- ets_display_label(a$best_code, if (multi && best_is_seasonal) seasonal_periods else NULL, fit$arma)
  fit$auto <- list(best_code = a$best_code, label = label, tried = a$tried)
  fit$outlier <- outlier
  fit$es_type <- a$best_code
  fit$seasonal_periods <- ets_fit_periods(a$best_code, if (multi) seasonal_periods else ets_code_period(a$best_code))
  finish_fit(fit, ys, lambda, level, biasadj, label, inputs = nu > 0L)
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
#' seasonal and irregular components, plus the contribution of each input
#' and outlier, computed from the fit itself: nothing is identified or
#' estimated again. For a fit made with \code{fast = TRUE} (the default),
#' which has no \code{comp}, it is exactly what \code{fast = FALSE} would
#' have returned as \code{comp}; for a fit made with \code{fast = FALSE} it
#' is that \code{comp}. So a model can be selected and forecast quickly,
#' and decomposed afterwards only if wanted. See the section
#' \emph{Decomposition} of \code{\link{ets}} for how the components are
#' computed.
#'
#' @param object A fit returned by \code{\link{ets}}.
#' @param ... Not used.
#'
#' @return A matrix with one row per observation and columns \code{level},
#'   \code{seasonal} (\code{seasonal1}, \code{seasonal2}, ... with several
#'   periods, smallest period first), \code{irregular}, and one column per
#'   input and outlier (\code{input1}, ...). With a Box-Cox transform, on the
#'   transformed scale. The irregular is \code{NA} at missing observations.
#'   With ARMA errors, the irregular is the ARMA error (see \code{\link{ets}}).
#'
#' @examples
#' \donttest{
#' fit <- ets(log(AirPassengers), model = "AA12")   # fast: no decomposition
#' comp <- components(fit)
#' head(comp)
#' fit$comp <- comp                                 # to keep it in the fit
#' }
#'
#' @export
components <- function(object, ...) UseMethod("components")

#' @rdname components
#' @export
components.tsengine_ets <- function(object, ...) {
  if (!is.null(object$comp)) return(object$comp)
  if (is.null(object$es_type) || is.null(object$y)) {
    stop("components() needs a fit returned by ets()")
  }
  y <- object$y
  if (!is.na(object$boxcox_lambda)) y <- boxcox(y, object$boxcox_lambda)
  tfout <- object$tfout
  if (length(tfout) == 0L) tfout <- matrix(0, length(y), 0)
  arma <- if (is.null(object$arma)) c(0L, 0L) else as.integer(object$arma)
  tsengine_etsComponents_cpp(as.numeric(y), object$es_type, as.integer(object$seasonal_periods),
                             as.numeric(object$par), as.matrix(tfout), arma[1], arma[2])
}

# Seasonal period encoded in an ES type code ("AA12" -> 12; a seasonal code
# without digits -> 12, the model_ets default), NA for non-seasonal codes.
ets_code_period <- function(code) {
  if (nchar(code) < 2L || toupper(substr(code, 2, 2)) != "A") return(NA_integer_)
  digits <- sub("^..", "", code)
  if (nzchar(digits)) as.integer(digits) else 12L
}

# Appends the seasonal period to a seasonal ES code written without digits
# ("AA" -> "AA4" for quarterly data), when a period is known.
ets_complete_code <- function(code, seasonal_periods) {
  code <- as.character(code)
  if (nchar(code) == 2L && toupper(substr(code, 2, 2)) == "A" &&
      !is.null(seasonal_periods) && seasonal_periods > 1) {
    code <- paste0(code, as.integer(seasonal_periods))
  }
  code
}
