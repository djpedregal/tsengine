#' Transfer-function / ARIMA modelling, with automatic identification
#'
#' Fits Box-Jenkins ARIMA and multi-input transfer-function (ARIMAX)
#' models,
#' \deqn{y_t = \frac{B_1(B)}{D_1(B)} u_{1,t} + \dots + \frac{B_k(B)}{D_k(B)} u_{k,t} + \frac{C(B)}{P(B)} e_t}
#' by conditional or exact maximum likelihood, with optional automatic
#' detection of additive (AO), innovative (IO), level-shift (LS) and
#' transitory-change (TC) outliers. Models are written as ratios of
#' polynomials in the backshift operator (see \code{model}).
#'
#' When \code{model} is given, the model is estimated as specified. When
#' \code{model} is \code{NULL} (the default) -- or its first (noise)
#' element is \code{NA} -- the noise model is identified automatically
#' first (the stepwise search of Hyndman & Khandakar, 2008, generalized to
#' several seasonal periods; details in the \code{auto} component), and the
#' identified model is then estimated exactly as if it had been written by
#' hand (so \code{method}, \code{outlier} and \code{h} apply to it as
#' usual) -- \strong{except} when \code{outlier} requests detection and no
#' \code{u} is given, in which case identification itself switches to the
#' outlier-robust algorithm of Gomez & Maravall (2001), which detects and
#' corrects outliers as part of identifying the model.
#'
#' @param y The output series: a numeric vector or a series with dates --
#'   \code{ts}, \code{zoo}/\code{xts}, or a data frame (also a tibble or
#'   tsibble) with one date column and one numeric column; a one-row matrix
#'   is taken as a column. May contain
#'   \code{NA}s, which are treated as missing values: each one is replaced
#'   by the model's one-step-ahead prediction from the data before it (see
#'   \code{y0} in Value), at a cost that does not grow with the number of
#'   gaps. The dates set the seasonal period (see
#'   \code{seasonal_periods}) and the dates of the forecasts (see
#'   \code{py} in Value).
#' @param u Optional input series, one column per input, with or without
#'   dates: a numeric vector or matrix, \code{ts}, \code{zoo}/\code{xts}, or a
#'   data frame (its date column, if any, is dropped and every other column
#'   must be numeric). \code{u} must have at least as many rows as
#'   \code{y}, and its rows are matched to \code{y}'s by position (when both
#'   have dates they must start at the same date). Rows beyond
#'   \code{length(y)} are the future values of the inputs, used for the
#'   forecasts (see \code{h}). A plain matrix with more columns than rows is
#'   taken to hold one input per row and is transposed. \code{NULL} (the
#'   default) fits a pure ARIMA model. A constant column (e.g. of ones),
#'   whatever its model, is the model's constant: it is dropped when
#'   the noise model is differenced (the difference would annihilate it) or
#'   when \code{constant = TRUE} adds its own; in automatic mode it is left
#'   out of the search and a constant is added to the identified model if
#'   it has no differences (see \code{constant}).
#' @param model The model. \code{NULL} (the default) identifies it
#'   automatically (see Details). Otherwise, either
#'   \itemize{
#'     \item a character vector of model strings, each a ratio of
#'       polynomials in the backshift operator \code{B}, e.g.
#'       \code{"(1+a1*B)(1+a12*B12)/(1-B)(1-B12)"}: the first element is
#'       the noise model and, if \code{u} has \code{k} columns, elements
#'       \code{2..k+1} are the transfer functions of each input (named
#'       free parameters such as \code{a1} are estimated, bare numbers are
#'       fixed coefficients). A factor of the noise denominator with only
#'       numbers and every root on the unit circle is a difference: the
#'       series is differenced by it, in the exact likelihood and the
#'       forecasts too. Besides \code{(1-B)} and \code{(1-B12)} this covers
#'       e.g. \code{(1+B2)}, \code{(1-2*B+B2)} (twice \code{(1-B)}) and the
#'       factor \eqn{1 - 2\cos(2\pi/p)B + B^2} of a cycle of any period
#'       \eqn{p}, also not an integer, written with its value
#'       (\code{"(1-1.7320508075688772*B+B2)"} for \eqn{p = 12}). A
#'       numeric factor with roots off the circle is a fixed autoregressive
#'       part. A coefficient may also be any expression of
#'       parameters and numbers with \code{+ - * / ^}, parentheses and the
#'       functions \code{exp}, \code{log}, \code{log10}, \code{sqrt},
#'       \code{abs}, \code{sin}, \code{cos}, \code{tan}, \code{atan},
#'       \code{tanh}, \code{logistic} (\eqn{1/(1+e^{-x})}), \code{min},
#'       \code{max}, which imposes constraints by reparametrization:
#'       \code{"(1+a*B+b*B2+(a+b)*B3)"} ties a coefficient to others,
#'       \code{"(1-exp(b)*B)"} keeps one positive and
#'       \code{"(1+(2*logistic(c)-1)*B)"} keeps one in \eqn{(-1, 1)}. The
#'       power of \code{B} goes last (\code{exp(b)*B2}). \code{par},
#'       standard errors and the table refer to the free parameters
#'       (\code{b}, \code{c}), not to the resulting coefficients; or
#'     \item a \code{list} of integer order vectors: the first is the
#'       noise model's SARIMA order \code{c(p, d, q, P1, D1, Q1, ..., s1,
#'       ...)} (non-seasonal AR/differencing/MA orders, then one
#'       \code{(P, D, Q)} triple per seasonal factor, then that many
#'       periods -- length \code{3 + 4*k} for \code{k} seasonal factors);
#'       every remaining element is one input's
#'       \code{c(orderNumerator, orderDenominator)}. Every coefficient is a
#'       distinct, auto-named free parameter.
#'   }
#'   A given model must have exactly one element per column of \code{u}
#'   after the noise model (an error otherwise). To identify the noise model
#'   automatically while fixing the inputs' dynamics, set the first element
#'   to \code{NA}, e.g. \code{model = c(NA, "(w0+w1*B)")} or
#'   \code{model = list(NA, c(1, 0))}; in automatic mode the inputs' models
#'   may also be left out altogether (each input then enters as a static
#'   gain). The table's \code{Model:} line shows the noise model by its
#'   orders, \code{ARIMA(p,d,q)(P,D,Q)[s]} (read off the factors of a model
#'   string; lags of a factor with gaps in brackets, \code{ARIMA(0,1,[1,3])}),
#'   followed by \code{+ inputs}, \code{+ constant} and \code{+ outliers}
#'   when the model has them; the full strings are in the \code{model}
#'   component.
#' @param h Forecast horizon, a number of steps, or \code{NULL} for no
#'   forecasts. By default the smallest seasonal period (of
#'   \code{seasonal_periods}, or of \code{y}'s dates when it is not given;
#'   e.g. 12 for monthly data, 24 for hourly data), or 6 without
#'   seasonality. When \code{u} has rows beyond
#'   \code{length(y)}, those rows are the future inputs and the horizon is
#'   their number (a smaller \code{h} uses only the first \code{h} of them;
#'   a larger one is an error). When \code{u} has exactly
#'   \code{length(y)} rows, the future inputs are held at their last value,
#'   or may be given here as a matrix (one row per forecast step, one
#'   column per input). A constant identified automatically needs no
#'   future values.
#' @param method Estimation method: \code{"EML"} (exact maximum
#'   likelihood), \code{"CML"} (conditional sum of squares), or
#'   \code{"NONE"} (no estimation; \code{par0} is used as the final
#'   parameter vector; requires an explicit \code{model}). When not given,
#'   \code{"EML"}, except for models with several seasonal periods (two or
#'   more in \code{seasonal_periods}, or two or more seasonal factors in a
#'   \code{model} given as orders), which are estimated by \code{"CML"};
#'   pass \code{method = "EML"} to estimate those by exact maximum
#'   likelihood. In automatic mode \code{method} estimates only the
#'   identified model; the search itself is estimated by
#'   \code{method_ident}.
#' @param cml_initial How the conditional likelihood starts (\code{method}
#'   \code{"CML"} and the conditional stage of \code{"EML"}): \code{"zero"}
#'   (the default), the values before the sample at zero and the first
#'   observations lost to the differences; \code{"estimate"}, those values
#'   estimated by least squares, concentrated out, over the whole sample, and
#'   counted as parameters by the criteria (Box and Jenkins' unconditional
#'   sum of squares, in closed form). With automatic identification only the
#'   final estimation; the search keeps the zero start. Not with outlier
#'   detection.
#' @param forecast_variance The innovation variance behind the forecast
#'   standard deviations (\code{stdpy}) and intervals: \code{"df"} (the
#'   default) with the degrees-of-freedom correction
#'   \eqn{\sigma^2 n/(n - k)}, \eqn{n} the residuals or innovations it
#'   averages over and \eqn{k} the estimated parameters (those at a bound
#'   included, as in the criteria), plus the initial conditions estimated
#'   with \code{cml_initial = "estimate"} in a conditional fit;
#'   \code{"ml"}, the maximum-likelihood variance without it,
#'   which ignores that the parameters were fitted on the same sample and
#'   gives intervals too narrow in short series. Only the forecast variance
#'   changes: estimates, criteria, residuals and point forecasts do not.
#' @param outlier Vector controlling automatic outlier detection,
#'   1 to 7 elements, padded with the defaults \code{c(0, 1, 1, 1, 1, 0.7,
#'   3)}: \code{outlier[1]} is the detection threshold for the t-tests:
#'   \code{FALSE} or \code{0} (the default) disables detection, \code{TRUE}
#'   computes it from the sample size \eqn{n} as
#'   \code{qnorm(1 - 0.05/(2*k*n))}, \eqn{k} the number of outlier types
#'   switched on (so the probability of any false detection is about 5\%:
#'   3.84 for \eqn{n = 100}, 4.37 for \eqn{n = 1000} with all four types),
#'   and any other number is the threshold itself. Inside \code{c()}
#'   \code{TRUE} becomes \code{1}, so a first element of \code{1} also
#'   means the automatic value. The vector actually used is returned as
#'   \code{outlier}. In automatic mode, with
#'   no \code{u}, a nonzero value also switches identification itself to
#'   the outlier-robust algorithm (see Outlier-robust identification); for a
#'   given \code{model}, or with \code{u}, it only ever means "detect
#'   outliers," as before. \code{outlier[2:5]} are
#'   the AO/IO/LS/TC on/off flags; \code{outlier[6]} is the TC AR(1) decay
#'   coefficient; \code{outlier[7]} is the maximum number of detection
#'   iterations.
#' @param par0 Optional numeric vector of initial parameter values (one per
#'   free parameter). \code{NULL} (the default) starts every free parameter
#'   at -0.1, except a constant (a mean, or a drift with one difference),
#'   which starts at the mean of the differenced series. Requires an
#'   explicit \code{model}.
#' @param optimizer Local optimizer: \code{"trustregion"} (the default),
#'   \code{"armijo"} or \code{"fletcher"} (quasi-Newton with a backtracking
#'   or a strong-Wolfe line search). All should reach the same estimates on
#'   well-posed models. \code{covpar} comes from the Hessian of the
#'   objective at the estimates (finite differences of its analytic
#'   gradient), whichever solver is used.
#' @param seasonal_periods Integer vector of seasonal periods used by the
#'   automatic identification, e.g. \code{12} for monthly data or
#'   \code{c(24, 168)} for hourly data with daily and weekly cycles.
#'   \code{NULL} (the default) takes the period from \code{y}'s dates when
#'   it has them -- \code{frequency(y)} for a \code{ts}; otherwise inferred
#'   from the spacing of the dates: 24 for hourly, 7 for daily (5 for
#'   business days without weekends), 52 for weekly, 12 for monthly, 4 for
#'   quarterly data -- and no seasonality for a plain numeric vector or
#'   annual data. Several periods must always be given explicitly. Also
#'   used as the block length for \code{boxcox = "auto"}.
#' @param boxcox Box-Cox transform of \code{y}, applied before anything
#'   else (identification and estimation then run on the transformed
#'   scale): \code{"none"} (the default), \code{"fixed"}
#'   (\code{boxcox_lambda} as given; \code{0} is the log), \code{"auto"}
#'   (lambda estimated by Guerrero's method with block length the largest
#'   of \code{seasonal_periods}, or 2 without seasonality) or
#'   \code{"loglevel"} (logs or levels, \eqn{\lambda = 0} or 1, chosen by
#'   Gómez & Maravall's test on an airline model with
#'   \code{seasonal_periods}; see \code{\link{log_level_test}}). Every
#'   transform but \code{"none"} and a fixed \code{boxcox_lambda} of 1 needs
#'   positive data (zeros are allowed only for a fixed lambda above 0): it
#'   is an error otherwise. The forecasts (\code{py}, \code{stdpy},
#'   \code{lower}, \code{upper}) and \code{y0} are returned on the original
#'   scale (see Value); everything that describes the model itself
#'   (\code{par}, \code{covpar}, \code{e}, \code{tfout}, the table and the
#'   information criteria) stays on the transformed scale, where the model
#'   was estimated.
#' @param boxcox_lambda Lambda for \code{boxcox = "fixed"}.
#' @param boxcox_search_lower,boxcox_search_upper Search interval for
#'   \code{boxcox = "auto"}. Defaults \code{-1}/\code{2}.
#' @param info_criterion Criterion driving the automatic identification:
#'   \code{"AICc"} (the default), \code{"AIC"}, \code{"SBC"} or
#'   \code{"HQC"}.
#' @param min_abs_tstat Automatic identification: after the search, each
#'   noise polynomial whose highest-lag coefficient has \eqn{|t|} below
#'   this value loses that lag (all polynomials checked against the same
#'   fit, one refit, no cascading). Default \code{1.5}; \code{0} disables
#'   pruning.
#' @param min_p,max_p,min_q,max_q Automatic identification: bounds for the
#'   non-seasonal AR/MA orders. Defaults \code{0}/\code{5}.
#' @param min_seasonal_p,max_seasonal_p,min_seasonal_q,max_seasonal_q Automatic
#'   identification: bounds for each seasonal factor's AR/MA orders.
#'   \code{NULL} (defaults \code{0} for the minima, \code{2} for the
#'   maxima), a single number recycled to every seasonal factor, or one
#'   value per element of \code{seasonal_periods} (useful when the periods
#'   are very different, e.g. \code{c(7, 365)}).
#' @param min_d,max_d Automatic identification: bounds for the non-seasonal
#'   differencing order. Defaults \code{0}/\code{2}.
#' @param min_seasonal_d,max_seasonal_d Automatic identification: bounds for
#'   each seasonal factor's differencing order, with the same
#'   \code{NULL}/scalar/vector forms as \code{min_seasonal_p}. Defaults
#'   \code{0}/\code{1}.
#' @param max_order Automatic identification: maximum of
#'   \code{p + q + sum(P) + sum(Q)}. Default \code{5}.
#' @param allow_mean Automatic identification: consider a constant when no
#'   differencing is applied. Default \code{TRUE}.
#' @param allow_drift Automatic identification: consider a drift (a linear
#'   trend, the time index \code{1, 2, ...}, which differences to a constant)
#'   when the model has one difference (\code{d = 1} or one seasonal
#'   difference), kept if it lowers the information criterion. Default
#'   \code{TRUE}.
#'   Only the default identification (Hyndman-Khandakar) without outlier
#'   detection searches it; with outliers or \code{constant = FALSE} there is
#'   none.
#' @param kpss_critical05 Automatic identification: KPSS 5\% critical value
#'   used to choose \code{d}. Default \code{0.463}.
#' @param seasonal_diff_threshold Automatic identification: threshold of the
#'   seasonal-differencing heuristic (\code{seasonal_test = "ar"}). Default
#'   \code{0.8}.
#' @param seasonal_test Automatic identification: how the number of seasonal
#'   differences is chosen. \code{"seas"} (the default): one when the
#'   seasonal strength (Wang, Smith and Hyndman 2006) of an STL
#'   decomposition (Cleveland et al. 1990; seasonal window 11, computed in
#'   the package's own C++ code, on the Box-Cox scale),
#'   \eqn{\max(0, 1 - Var(R)/Var(R + S))}, exceeds 0.64, none with
#'   \eqn{n \le 2m} or a constant series.
#'   \code{"ar"}: the AR(s)-coefficient heuristic with threshold
#'   \code{seasonal_diff_threshold}. \code{"seas"} applies to the default
#'   identification (Hyndman-Khandakar) without outlier detection and one
#'   seasonal period; otherwise \code{"ar"} is used. Either way the unit-root
#'   conversion after the search can still add a difference.
#' @param robust_max_rounds Outlier-robust identification only (automatic
#'   mode with outlier detection and no \code{u}): maximum number of robustify/identify/re-detect rounds (round
#'   0, the initial airline-model robustify step, is always run; this caps
#'   how many identification rounds follow it). Default \code{2}, the
#'   underlying algorithm's own default.
#' @param lower,upper Optional bounds on the parameters: numeric vectors
#'   named by parameter (e.g. \code{lower = c(a1 = -0.3)}; names as they
#'   appear in the model strings, or as auto-generated for the
#'   numeric-orders form, e.g. \code{ma1}, \code{sma1_1}), or unnamed, by
#'   position. \code{NA} or a missing name means unbounded. Each step of the
#'   optimizer is kept inside the box; a parameter that ends on a bound is
#'   then held fixed there and the others re-estimated (repeated while new
#'   parameters reach a bound), so that the remaining estimates, the
#'   convergence report and the standard errors are those of the
#'   constrained optimum. Held parameters are listed in \code{at_bound}, keep
#'   their place in \code{par}, count as estimated in the information
#'   criteria, and have no standard error (\code{NaN} in \code{covpar},
#'   "at bound" in the table). In automatic mode the bounds apply to the
#'   final estimation of the identified model only (not to the search), and
#'   must name parameters of that model. Outlier terms are never bounded.
#'   For constraints that are not boxes, write the coefficient as a function
#'   of free parameters in the model string instead (see \code{model}).
#' @param level Levels, in percent, of the forecast intervals returned in
#'   \code{lower}/\code{upper}. Default \code{c(80, 95)}; fractions such as
#'   \code{0.95} are accepted; \code{NULL} gives no intervals. The intervals
#'   assume Gaussian innovations on the (transformed) scale of the model:
#'   \code{py} \eqn{\pm z \cdot} \code{stdpy} without Box-Cox, the inverse
#'   transform of those limits with it (exact, and asymmetric).
#' @param biasadj With a Box-Cox transform, whether \code{py} is the mean
#'   of the forecast distribution on the original scale (\code{TRUE}) or its
#'   median (\code{FALSE}, the default: the plain inverse transform of the
#'   transformed-scale forecast). The mean is exact for the log and a
#'   second-order approximation for other lambdas. Ignored without Box-Cox.
#' @param fast Kept for compatibility with \code{\link{ets}}; \code{tf()}
#'   doesn't use it (see \code{method_ident}).
#' @param method_ident Automatic identification: how each candidate of the
#'   search is estimated and scored. \code{"HR"} (the default):
#'   Hannan-Rissanen, linear least squares (the fastest; it tends to choose
#'   smaller models). \code{"CML"}: conditional maximum likelihood (each
#'   candidate loses its first observations, and they are compared on their
#'   common sample). \code{"EML"}: exact maximum likelihood (every
#'   observation, \eqn{\sigma^2} counted as a parameter in the criteria;
#'   the slowest, especially with long seasonal periods such as 24, 52 or
#'   168). Either way the candidates are finally compared on a common
#'   sample size, and the identified model is then estimated by
#'   \code{method}. Also used by every identification round of the
#'   outlier-robust identification. Hannan-Rissanen can't take an input
#'   with a denominator or a hand-written model: with such inputs the
#'   default is \code{"CML"}, and \code{"HR"} is an error.
#' @param constant Constant term. \code{NULL} (the default): with a given
#'   model none (add one as an input if wanted); in automatic mode the
#'   identification decides (see \code{allow_mean} and \code{allow_drift}).
#'   \code{FALSE}: never (\code{allow_mean = allow_drift = FALSE}).
#'   \code{TRUE}: always -- a mean when the
#'   model has no differences, a drift (a linear trend, entered as the time
#'   index \code{1, 2, ...}, which differences to a constant) when it has
#'   one (\code{d = 1} or one seasonal difference); a given model with more
#'   differences is an error, an identified one gets a warning and no
#'   constant. It is a parameter of the model (\code{constant} or
#'   \code{drift}; a static gain \code{u<k>_b0} when \code{model} is given
#'   as orders) and needs no future values. In automatic mode it is added to
#'   the identified model when the identification didn't include one. If
#'   \code{par0} is given, the constant starts at 0. A constant column of
#'   \code{u} asks for a constant too (see \code{u}).
#'
#' @return An object of class \code{"tsengine_fit"}, a list with components:
#'   \describe{
#'     \item{residuals}{The residuals: the standardized one-step prediction
#'       errors of the exact likelihood at the estimates, whatever the
#'       \code{method}, on the model's scale (Box-Cox transformed, if any).
#'       Each is \eqn{e_t / \sqrt{D_t}}, the prediction error of the
#'       differenced series given its past divided by the square root of its
#'       variance relative to the innovation variance (\eqn{D_t \to 1}), so
#'       they are homoscedastic and in the units of the (transformed) series.
#'       One per observation of the differenced series, aligned with the end
#'       of \code{y} (the first observations lost to differencing have none),
#'       \code{NA} at missing observations, and dated like \code{y}: in its
#'       own type with the dates of its last observations, as the forecasts
#'       (a data frame with the date column and a column \code{residuals}
#'       for a data frame \code{y}). See \code{\link{residuals}}.}
#'     \item{py, stdpy}{Forecasts of \code{y} and their standard deviations,
#'       on the original scale of \code{y}. With a Box-Cox transform
#'       \code{py} is the median (or the mean, see \code{biasadj}) and
#'       \code{stdpy} the standard deviation of the forecast distribution
#'       (exact for the log, delta method otherwise). The innovation variance
#'       behind \code{stdpy} is the exact likelihood's (the mean square of
#'       \code{residuals}) for an exact fit (\code{method = "EML"}), and the
#'       conditional residuals' otherwise, with the degrees-of-freedom
#'       correction of \code{forecast_variance = "df"}. All the forecast
#'       components (\code{py}, \code{stdpy}, \code{lower}, \code{upper},
#'       \code{py_transformed}, \code{stdpy_transformed}) are dated like
#'       \code{y}: when \code{y} has dates they are series of the same type
#'       starting at the period after \code{y}'s last one (\code{ts},
#'       \code{zoo} or \code{xts} series; for a data frame, tibble or
#'       tsibble, an object of that class with \code{y}'s date column and
#'       value column name, or one column per level for \code{lower}/
#'       \code{upper}); for a numeric \code{y}, numeric vectors and
#'       matrices. The other components are always plain numbers.}
#'     \item{lower, upper}{Limits of the forecast intervals, one column per
#'       element of \code{level} (named \code{"80\%"}, \code{"95\%"}, ...),
#'       on the original scale. Absent when \code{level = NULL} or there
#'       are no forecasts. With \eqn{\lambda < 0} an upper limit beyond the
#'       range of the inverse transform is \code{Inf}.}
#'     \item{level}{The interval levels, in percent.}
#'     \item{py_transformed, stdpy_transformed}{Only with a Box-Cox
#'       transform: the forecasts and their standard deviations on the
#'       transformed scale of the model.}
#'     \item{polysnum}{List of \code{list(num=, den=)} numerator/denominator
#'       coefficient pairs, one per model component, evaluated at \code{par}.}
#'     \item{par, covpar, grad}{Parameter estimates, their covariance matrix
#'       and the objective's gradient at \code{par}.}
#'     \item{y}{The observed series, as a numeric vector on its original
#'       scale (missing values kept).}
#'     \item{y0}{\code{y} with missing values interpolated and the effects of
#'       the detected outliers removed, on the original scale.}
#'     \item{tfout}{Transfer-function responses for each input.}
#'     \item{u}{Final input matrix, including any constant and outlier
#'       dummy columns.}
#'     \item{model}{Final model strings, including any constant and outlier
#'       terms.}
#'     \item{AIC, AICc, SBC, HQC, obj}{Information criteria (per
#'       observation) and the optimized objective value. With
#'       \code{method = "EML"} the criteria, the log-likelihood and the
#'       residual variance of the table come from the exact likelihood (its
#'       one-step prediction errors and their variances; without missing
#'       values the log-likelihood is the one \code{stats::arima} reports),
#'       otherwise from the conditional residuals.}
#'     \item{info_n}{Sample size the information criteria were computed
#'       from (the number of residuals or prediction errors, missing
#'       observations left out; it depends on the differencing, so
#'       criteria of models with different differencing orders are not
#'       directly comparable).}
#'     \item{convergence, convergence_flag}{Optimizer stopping reason.}
#'     \item{at_bound}{Names of the parameters held on a bound (see
#'       \code{lower}), \code{character(0)} if none.}
#'     \item{table}{Text report (see \code{print}).}
#'     \item{boxcox_lambda}{Box-Cox lambda applied to \code{y}, \code{NA} if
#'       none.}
#'     \item{outlier}{The 7-element \code{outlier} vector used, with the
#'       threshold computed when \code{outlier[1]} was \code{TRUE}.}
#'     \item{auto}{\code{NULL} when \code{model} was given; otherwise the
#'       automatic identification: \code{noise_orders} (the identified
#'       \code{c(p, d, q, P1, D1, Q1, ..., s1, ...)}), \code{include_mean},
#'       and \code{tried}, one list per candidate visited (\code{noise_orders},
#'       \code{include_mean}, \code{aicc}, \code{score} -- the value of
#'       \code{info_criterion} --, \code{info_n}, \code{ok}, \code{par}).}
#'   }
#'
#' @seealso \code{\link{ets}} for Exponential Smoothing,
#'   \code{\link{ndiffs}}, \code{\link{nsdiffs}}, \code{\link{guerrero_lambda}}.
#'
#' @examples
#' \donttest{
#' y <- log(box_jenkins_airpas)
#'
#' # A given model: the airline model
#' fit <- tf(y, model = "(1+a1*B)(1+a12*B12)/(1-B)(1-B12)")
#' fit
#'
#' # The same with the numeric-orders shorthand, ARIMA(0,1,1)(0,1,1)[12]
#' fit2 <- tf(y, model = list(c(0, 1, 1, 0, 1, 1, 12)))
#'
#' # Automatic identification with outlier detection: outlier-robust
#' # identification since outlier[1] != 0 and no u
#' fit3 <- tf(y, seasonal_periods = 12, outlier = 3.5)
#' fit3$auto$noise_orders
#'
#' # Automatic noise model with a fixed transfer function for one input
#' x <- cumsum(rnorm(length(y)))
#' fit4 <- tf(y + 0.5 * x, u = x, model = c(NA, "(w0)"), seasonal_periods = 12)
#' }
#'
#' @export
tf <- function(y, u = NULL, model = NULL, h = default_horizon(seasonal_periods),
               method = c("EML", "CML", "NONE"),
               method_ident = c("HR", "CML", "EML"),
               cml_initial = c("zero", "estimate"),
               forecast_variance = c("df", "ml"),
               outlier = 0,
               par0 = NULL,
               optimizer = c("trustregion", "armijo", "fletcher"),
               seasonal_periods = NULL,
               boxcox = c("none", "fixed", "auto", "loglevel"),
               boxcox_lambda = 1.0,
               boxcox_search_lower = -1.0,
               boxcox_search_upper = 2.0,
               info_criterion = c("AICc", "AIC", "SBC", "HQC"),
               min_abs_tstat = 1.5,
               min_p = 0, max_p = 5, min_q = 0, max_q = 5,
               min_seasonal_p = NULL, max_seasonal_p = NULL,
               min_seasonal_q = NULL, max_seasonal_q = NULL,
               min_d = 0, max_d = 2,
               min_seasonal_d = NULL, max_seasonal_d = NULL,
               max_order = 5,
               allow_mean = TRUE,
               allow_drift = TRUE,
               kpss_critical05 = 0.463,
               seasonal_diff_threshold = 0.8,
               seasonal_test = c("seas", "ar"),
               robust_max_rounds = 2,
               lower = NULL, upper = NULL,
               level = c(80, 95), biasadj = FALSE,
               fast = TRUE, constant = NULL) {
  method_default <- missing(method)
  method <- match.arg(method)
  method_ident_default <- missing(method_ident)
  method_ident <- match.arg(method_ident)
  cml_initial <- match.arg(cml_initial)
  estimate_initial <- identical(cml_initial, "estimate")
  forecast_variance <- match.arg(forecast_variance)
  variance_df <- identical(forecast_variance, "df")
  optimizer <- match.arg(optimizer)
  identification <- identification_option()
  gm <- gm_options()
  info_criterion <- match.arg(info_criterion)
  boxcox <- match.arg(boxcox)
  seasonal_test <- match.arg(seasonal_test)

  ys <- as_output_series(y)
  if (is.null(seasonal_periods)) {
    seasonal_periods <- if (!is.na(ys$frequency) && ys$frequency > 1) ys$frequency else integer(0)
  }
  seasonal_periods <- as.integer(seasonal_periods)
  # several seasonal periods: conditional ML unless a method was chosen
  if (method_default && n_seasonal_periods(seasonal_periods, model) >= 2L) method <- "CML"
  io <- resolve_inputs(ys, u, h, missing(h))
  y <- ys$values
  u <- io$u
  h <- io$h
  nu <- if (is.null(u)) 0L else ncol(u)
  check_boxcox_data(y, boxcox, boxcox_lambda)
  outlier <- resolve_outlier(outlier, length(y))
  if (!is.null(constant) && !isTRUE(constant) && !isFALSE(constant)) {
    stop("constant must be NULL, TRUE or FALSE")
  }
  if (isFALSE(constant)) allow_mean <- allow_drift <- FALSE
  # with inputs, a count horizon holds them at their last value
  if (!is.null(u) && !is.null(h) && !is.matrix(h)) {
    h <- matrix(u[nrow(u), ], as.integer(h)[1], nu, byrow = TRUE)
  }
  steps <- if (is.null(h)) 0L else if (is.matrix(h)) nrow(h) else as.integer(h)[1]

  identify <- is.null(model) || (length(model) >= 1L && noise_is_missing(model[[1]]))

  if (!identify) {
    if (length(model) - 1L != nu) {
      stop(sprintf("model must have one element per column of u after the noise model (%d), got %d",
                   nu, length(model) - 1L))
    }
    # A constant input (e.g. a column of ones), whatever its model, is
    # dropped when the model is differenced (the difference annihilates it)
    # or when constant = TRUE adds its own constant; otherwise it is the
    # model's constant.
    ones <- constant_columns(u)
    if (length(ones)) {
      k <- noise_differences(model[[1]])
      if (isTRUE(constant) || (!is.na(k) && k >= 1L)) {
        if (!is.null(par0)) stop("par0 can't be given when a constant input is dropped; remove that input")
        d <- drop_inputs(ones, u, h, model, 1L)
        u <- d$u; h <- d$h; model <- d$models
        nu <- if (is.null(u)) 0L else ncol(u)
        ones <- integer(0)
      }
    }
    cr <- NULL
    if (isTRUE(constant)) {
      k <- noise_differences(model[[1]])
      if (is.na(k)) {
        stop("constant = TRUE: the differencing of the noise model can't be read; add the constant as an input")
      }
      if (k >= 2L) {
        stop(sprintf("constant = TRUE needs a model with at most one difference (a mean with none, a drift with one); it has %d", k))
      }
      cr <- constant_regressor(k, length(y), steps)
      ext <- add_constant_input(cr, u, h, model)
      u <- ext$u; h <- ext$h; model <- ext$model
      if (!is.null(par0)) par0 <- c(par0, 0)
    }
    lambda <- resolve_boxcox_lambda(y, boxcox, boxcox_lambda, seasonal_periods,
                                    boxcox_search_lower, boxcox_search_upper, optimizer)
    yw <- if (is.na(lambda)) y else boxcox(y, lambda)
    fit <- model_tf(yw, u = u, model = model, h = h, method = method, outlier = outlier,
                   par0 = par0, optimizer = optimizer, lower = lower, upper = upper,
                   estimate_initial = estimate_initial, forecast_variance_df = variance_df)
    fit$auto <- NULL
    fit$outlier <- outlier
    label <- if (is.numeric(model[[1]])) format_noise_orders(model[[1]])
             else noise_model_label(model[[1]], seasonal_periods)
    return(finish_fit(fit, ys, lambda, level, biasadj, label, inputs = nu > length(ones),
                      constant = if (!is.null(cr)) cr$kind else length(ones) > 0L))
  }

  # ---- automatic identification of the noise model ----
  if (method == "NONE") stop("method = \"NONE\" requires an explicit model")
  if (!is.null(par0)) stop("par0 requires an explicit model")

  # A constant input (e.g. a column of ones), whatever its model, is taken
  # out of the search and read as a request for a constant: after the
  # identification, a model without differences gets one (unless constant =
  # FALSE), a differenced model none (the difference would annihilate it).
  ones <- constant_columns(u)
  if (length(ones)) {
    d <- drop_inputs(ones, u, h, model, 1L)
    u <- d$u; h <- d$h; model <- d$models
    nu <- if (is.null(u)) 0L else ncol(u)
  }

  inputs <- resolve_auto_inputs(model, nu)
  # Hannan-Rissanen can't take an input with a denominator or a hand-written
  # model: the default is then conditional ML, an explicit "HR" an error.
  hr_unsupported <- nu > 0L && (any(nzchar(inputs$models)) || any(inputs$den_orders > 0L))
  if (method_ident == "HR" && hr_unsupported) {
    if (!method_ident_default) {
      stop("method_ident = \"HR\" can't take an input with a denominator or a hand-written model; use \"CML\" or \"EML\"")
    }
    method_ident <- "CML"
  }
  # The search's scoring: Hannan-Rissanen, or maximum likelihood, exact
  # (whatever the length and periods) or conditional.
  search <- switch(method_ident,
                   HR = list(method = "HR", max_n = 0, max_period = 12),
                   CML = list(method = "ML", max_n = 0, max_period = 12),
                   EML = list(method = "ML", max_n = Inf, max_period = Inf))

  # The search's own final fit uses `method` too, so it can be taken as the
  # final estimation when it is exactly what model_tf() would be asked for
  # (no outliers, a horizon count, no bounds); otherwise the identified model
  # is refitted below.
  reuse <- outlier[1] == 0 &&
    !is.matrix(h) && is.null(lower) && is.null(upper)
  hAuto <- if (reuse && !is.null(h)) as.integer(h)[1] else 0L

  # Outliers requested, in automatic mode, with no fixed input: identify via
  # the robust Gomez-Maravall algorithm (sec 7.4.3-7.4.4) instead of a plain
  # single-pass search -- robustify/identify/re-detect outliers over several
  # rounds, rather than identifying once with no outlier awareness and only
  # detecting them afterward on the result. modelTFautoRobust() doesn't support fixed
  # transfer-function inputs at all (see autoarima.h's own file comment),
  # so a non-NULL `u` always falls back to the plain search below regardless
  # of `outlier` -- the one case where "outliers requested" does not switch
  # to the robust algorithm.
  outlierVec <- outlier
  useRobust <- outlierVec[1] != 0 && is.null(u)

  if (useRobust) {
    lambda <- resolve_boxcox_lambda(y, boxcox, boxcox_lambda, seasonal_periods,
                                    boxcox_search_lower, boxcox_search_upper, optimizer)
    yw <- if (is.na(lambda)) y else boxcox(y, lambda)
    rob <- model_tf_auto_robust(yw, seasonal_periods = seasonal_periods,
                                identification = identification,
                                min_p = min_p, max_p = max_p, min_q = min_q, max_q = max_q,
                                min_seasonal_p = min_seasonal_p, max_seasonal_p = max_seasonal_p,
                                min_seasonal_q = min_seasonal_q, max_seasonal_q = max_seasonal_q,
                                min_d = min_d, max_d = max_d,
                                min_seasonal_d = min_seasonal_d, max_seasonal_d = max_seasonal_d,
                                max_order = max_order,
                                kpss_critical05 = kpss_critical05,
                                seasonal_diff_threshold = seasonal_diff_threshold,
                                info_criterion = info_criterion, min_abs_tstat = min_abs_tstat,
                                mr = gm$mr, ms = gm$ms,
                                gomez_unit_root_threshold = gm$gomez_unit_root_threshold,
                                gomez_invertibility_threshold = gm$gomez_invertibility_threshold,
                                gomez_cancellation_threshold = gm$gomez_cancellation_threshold,
                                gomez_mean_t_critical = gm$gomez_mean_t_critical,
                                gomez_max_step2_iterations = gm$gomez_max_step2_iterations,
                                hr_bias_correct = gm$hr_bias_correct,
                                parsimony_threshold = gm$parsimony_threshold,
                                allow_mean = allow_mean, optimizer = optimizer,
                                critical_value = outlierVec[1], max_rounds = robust_max_rounds,
                                tc_coef = outlierVec[6], outlier_max_iterations = outlierVec[7],
                                h = 0, identification_method = search$method, method = method,
                                exact_search_max_n = search$max_n,
                                exact_search_max_period = search$max_period,
                                forecast_variance_df = variance_df)
    a <- list(noise_orders = rob$identification$noise_orders,
             include_mean = rob$identification$include_mean,
             tried = rob$identification$tried,
             fit = rob$fit,
             boxcox_applied = !is.na(lambda), boxcox_lambda = lambda)
  } else if (identification == "GM") {
    a <- model_tf_auto_gm(y, seasonal_periods = seasonal_periods, u = u,
                     num_orders = inputs$num_orders, den_orders = inputs$den_orders,
                     input_models = inputs$models,
                     mr = gm$mr, ms = gm$ms,
                     gomez_unit_root_threshold = gm$gomez_unit_root_threshold,
                     gomez_invertibility_threshold = gm$gomez_invertibility_threshold,
                     gomez_cancellation_threshold = gm$gomez_cancellation_threshold,
                     gomez_mean_t_critical = gm$gomez_mean_t_critical,
                     gomez_max_step2_iterations = gm$gomez_max_step2_iterations,
                     boxcox = boxcox, boxcox_lambda = boxcox_lambda,
                     boxcox_search_lower = boxcox_search_lower,
                     boxcox_search_upper = boxcox_search_upper,
                     allow_mean = allow_mean,
                     hr_bias_correct = gm$hr_bias_correct,
                     optimizer = optimizer,
                     parsimony_threshold = gm$parsimony_threshold, h = hAuto, method = method,
                     forecast_variance_df = variance_df)
  } else {
    a <- model_tf_auto(y, seasonal_periods = seasonal_periods, u = u,
                  num_orders = inputs$num_orders, den_orders = inputs$den_orders,
                  input_models = inputs$models,
                  min_p = min_p, max_p = max_p, min_q = min_q, max_q = max_q,
                  min_seasonal_p = min_seasonal_p, max_seasonal_p = max_seasonal_p,
                  min_seasonal_q = min_seasonal_q, max_seasonal_q = max_seasonal_q,
                  min_d = min_d, max_d = max_d,
                  min_seasonal_d = min_seasonal_d, max_seasonal_d = max_seasonal_d,
                  seasonal_test = seasonal_test,
                  max_order = max_order, allow_mean = allow_mean, allow_drift = allow_drift,
                  kpss_critical05 = kpss_critical05,
                  seasonal_diff_threshold = seasonal_diff_threshold,
                  boxcox = boxcox, boxcox_lambda = boxcox_lambda,
                  boxcox_search_lower = boxcox_search_lower,
                  boxcox_search_upper = boxcox_search_upper,
                  optimizer = optimizer, info_criterion = info_criterion,
                  min_abs_tstat = min_abs_tstat, h = hAuto,
                  identification_method = search$method, method = method,
                  exact_search_max_n = search$max_n,
                  exact_search_max_period = search$max_period,
                  forecast_variance_df = variance_df)
  }
  lambda <- if (isTRUE(a$boxcox_applied)) a$boxcox_lambda else NA_real_
  # The identification's own constant: a mean without differences, a drift
  # with one (allow_drift; the search never keeps one with more).
  k_auto <- noise_differences(a$noise_orders)
  auto_constant <- if (!isTRUE(a$include_mean)) FALSE else if (k_auto == 1L) "drift" else "constant"

  # constant = TRUE: a mean (no differences) or a drift (one) is added to the
  # identified model unless the identification already included one; a
  # constant input taken out above only ever asks for a mean. `max_k` is the
  # most differences the requested constant can take (-1: none requested).
  max_k <- if (isTRUE(constant)) 1L else if (length(ones) && is.null(constant)) 0L else -1L
  cr <- NULL
  if (max_k >= 0L) {
    k <- k_auto
    if (k > max_k) {
      if (isTRUE(constant)) {
        warning(sprintf("constant = TRUE: no constant added, the identified model has %d differences", k))
      }
    } else if (isFALSE(auto_constant)) {
      cr <- constant_regressor(k, length(y), steps)
      reuse <- FALSE
    }
  }

  if (reuse) {
    fit <- a$fit
  } else {
    yw <- if (is.na(lambda)) y else boxcox(y, lambda)
    uw <- a$fit$u
    if (length(uw) == 0L || ncol(uw) == 0L) uw <- NULL
    # The identified model's inputs are u's columns, then the constant, then
    # the outlier dummies of the robust identification (pulses, future value
    # 0). With inputs the horizon must be a matrix of future values: a plain
    # count would be read as the next value of the first input.
    if (!is.null(uw) && !is.null(h) && (is.matrix(h) || nu == 0L)) {
      fut <- if (is.matrix(h)) h else matrix(0, as.integer(h)[1], 0)
      if (ncol(fut) != nu) stop(sprintf("h must have one column per input (%d), got %d", nu, ncol(fut)))
      if (identical(auto_constant, "drift")) {
        fut <- cbind(fut, length(y) + seq_len(nrow(fut)))
      } else if (identical(auto_constant, "constant")) {
        fut <- cbind(fut, 1)
      }
      if (ncol(uw) > ncol(fut)) fut <- cbind(fut, matrix(0, nrow(fut), ncol(uw) - ncol(fut)))
      h <- fut
    }
    mw <- a$fit$model
    # Started from the identification's own estimates of this same model
    # (outlier terms included), unless a constant is appended, which has no
    # estimate yet (from scratch its start is the mean of the differenced
    # series, see model_tf()).
    p0 <- a$fit$par
    if (!is.null(cr)) {
      ext <- add_constant_input(cr, uw, h, mw)
      uw <- ext$u; h <- ext$h; mw <- ext$model
      p0 <- NULL
    }
    fit <- model_tf(yw, u = uw, model = mw, h = h, method = method,
                   outlier = outlier, par0 = p0, optimizer = optimizer,
                   lower = lower, upper = upper, estimate_initial = estimate_initial,
                   forecast_variance_df = variance_df)
  }
  fit$auto <- list(noise_orders = a$noise_orders, include_mean = a$include_mean, tried = a$tried)
  fit$outlier <- outlier
  finish_fit(fit, ys, lambda, level, biasadj, format_noise_orders(a$noise_orders),
             inputs = nu > 0L, constant = if (!is.null(cr)) cr$kind else auto_constant)
}

# TRUE when the noise element of `model` asks for automatic identification
# (NA, NULL or an empty string).
noise_is_missing <- function(x) {
  is.null(x) || length(x) == 0L || (length(x) == 1L && (is.na(x) || identical(x, "")))
}

# Turns the input part of tf()'s `model` (everything after an NA noise
# element, or nothing at all when model = NULL) into model_tf_auto()'s
# num_orders/den_orders/input_models. With no input model given, every input
# enters as a static gain.
resolve_auto_inputs <- function(model, nu) {
  rest <- if (is.null(model)) list() else as.list(model)[-1]
  if (length(rest) == 0L) {
    return(list(num_orders = integer(nu), den_orders = integer(nu), models = rep("", nu)))
  }
  if (length(rest) != nu) {
    stop(sprintf("model must have one element per column of u after the noise model (%d), got %d",
                 nu, length(rest)))
  }
  if (is.list(model)) {
    ord <- lapply(rest, function(o) {
      o <- as.integer(o)
      if (length(o) != 2L) stop("each input order in a list model must be c(orderNumerator, orderDenominator)")
      o
    })
    list(num_orders = vapply(ord, `[`, integer(1), 1L),
         den_orders = vapply(ord, `[`, integer(1), 2L),
         models = rep("", nu))
  } else {
    list(num_orders = integer(nu), den_orders = integer(nu), models = as.character(unlist(rest)))
  }
}

# Number of seasonal periods of a tf() model: those of seasonal_periods
# (above 1), or the seasonal factors of a noise model given as orders
# (c(p, d, q, P1, D1, Q1, ..., s1, ...), length 3 + 4k).
n_seasonal_periods <- function(seasonal_periods, model) {
  k <- sum(seasonal_periods > 1)
  if (is.list(model) && length(model) >= 1L && is.numeric(model[[1]]) && !anyNA(model[[1]])) {
    k <- max(k, (length(model[[1]]) - 3L) %/% 4L)
  }
  k
}

# TRUE when y can't take the requested Box-Cox transform: every transform
# except "none" and a fixed lambda of 1 needs positive data (zeros are fine
# only for a fixed lambda > 0).
boxcox_needs_positive <- function(y, boxcox, lambda) {
  if (boxcox == "none" || (boxcox == "fixed" && isTRUE(lambda == 1))) return(FALSE)
  if (boxcox == "fixed" && isTRUE(lambda > 0)) any(y < 0, na.rm = TRUE) else any(y <= 0, na.rm = TRUE)
}

check_boxcox_data <- function(y, boxcox, lambda) {
  if (boxcox_needs_positive(y, boxcox, lambda)) {
    stop(sprintf("boxcox = \"%s\" needs positive data, but y has %s values; use boxcox = \"none\"",
                 boxcox, if (any(y < 0, na.rm = TRUE)) "negative" else "zero"))
  }
}

# boxcox argument of ets(): NULL defers to the identification engine
# (Gomez-Maravall's log/level test under "GM", Guerrero under "HK").
default_boxcox <- function(boxcox, identification) {
  if (is.null(boxcox)) return(if (identification == "GM") "loglevel" else "auto")
  match.arg(boxcox, c("none", "fixed", "auto", "loglevel"))
}

# The Gomez-Maravall identification is no longer documented but still
# available, through options instead of arguments of tf()/ets():
# options(tsengine.identification = "GM") selects it (default "HK"), and
# options(tsengine.gm = list(mr = 2, ...)) changes its settings (names and
# defaults in gm_options()).
identification_option <- function() {
  id <- getOption("tsengine.identification", "HK")
  if (!is.character(id) || length(id) != 1L || !id %in% c("HK", "GM")) {
    stop("option tsengine.identification must be \"HK\" or \"GM\"")
  }
  id
}

gm_options <- function() {
  gm <- list(mr = 3, ms = 1,
             gomez_unit_root_threshold = 0.97, gomez_invertibility_threshold = 0.88,
             gomez_cancellation_threshold = 0.15, gomez_mean_t_critical = 1.96,
             gomez_max_step2_iterations = 3, hr_bias_correct = TRUE, parsimony_threshold = 0.02)
  user <- getOption("tsengine.gm", list())
  bad <- setdiff(names(user), names(gm))
  if (length(bad)) stop("unknown tsengine.gm setting(s): ", paste(bad, collapse = ", "))
  utils::modifyList(gm, as.list(user))
}

# Box-Cox lambda for tf() with an explicit model, following the same rules
# model_tf_auto() applies internally (Guerrero block length = largest
# seasonal period, or 2). NA means no transform.
resolve_boxcox_lambda <- function(y, boxcox, lambda, seasonal_periods, lower, upper,
                                  optimizer = "trustregion") {
  switch(boxcox,
         none = NA_real_,
         fixed = as.numeric(lambda),
         auto = guerrero_lambda(y, if (length(seasonal_periods)) max(seasonal_periods) else 2L,
                               lower, upper),
         loglevel = log_level_test(y, seasonal_periods, optimizer)$lambda)
}
