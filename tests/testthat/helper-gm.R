# tf()/ets() with the Gomez-Maravall identification, which is no longer an
# argument but an option (identification_option(), gm_options() in R/tf.R).
with_gm <- function(expr, gm = NULL) {
  old <- options(tsengine.identification = "GM", tsengine.gm = gm)
  on.exit(options(old))
  expr
}
