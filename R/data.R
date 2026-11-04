#' Airline passengers
#'
#' The classic Box & Jenkins international airline passengers series:
#' monthly totals (thousands) of passengers, January 1949 to December 1960.
#' Used in the package examples and tests (log-transformed, with an
#' injected gap of missing values and a level shift).
#'
#' @format A \code{ts} object, 144 monthly observations, 1949-1960.
#' @source Box, Jenkins and Reinsel, \emph{Time Series Analysis:
#'   Forecasting and Control}; the same series as R's built-in
#'   \code{AirPassengers}.
"box_jenkins_airpas"

#' Annual Nile flow at Aswan
#'
#' Annual flow volume of the Nile at Aswan, 1871-1970 (100 observations),
#' used in \code{vignette("demo1-nile", package = "tsengine")}. The first Aswan dam
#' was finished in 1902 (observation 32); the series shows a well-known
#' level shift around 1899.
#'
#' @format A \code{ts} object, 100 annual observations, 1871-1970.
#' @source Same series as R's built-in \code{datasets::Nile}.
"nile_river"

#' Hourly Spanish electricity price and demand
#'
#' Hourly electricity price and load demand for the Spanish market, 2472
#' hourly observations (103 days) starting July 1st 2009, used in
#' \code{vignette("demo3-electricity", package = "tsengine")}.
#'
#' @format A data frame with 2472 rows and two columns: \code{price}
#'   (market price) and \code{demand} (load).
#' @source Diego J. Pedregal, \code{electricity.dat}.
"electricity_Spain"
