library(tsengine)
library(forecast)
cat("\014")
taylor = log(taylor)
# mf = tbats(taylor); print(mf); mfc = tbats.components(mf); mfc2 = mfc[, 2]; mff=forecast(mf, h=500)
m = tsengine::ets(taylor, seasonal_periods = c(336, 48), boxcox="fixed", boxcox_lambda = 1, 
                  method="EML", arma = "auto", h=500)
mc=components(m)
plot(mfc2, type="l"); lines(mc[,1], col="red")
plot(mfc[,1], type="l"); lines(mfc2, type = "l"); lines(mc[,1], col="red")
plot(mff); lines(m$py, col="red")


m = tsengine::ets(taylor, seasonal_periods = c(336, 48), model="DT",
                  boxcox="fixed", boxcox_lambda = 1, 
                  harmonics= c(336 / (1 : 6), 48 / (1 : 12)),
                  method="EML", h=500); print(m)
mc=components(m)
plot(mfc2, type="l"); lines(mc[,1], col="red")
plot(mfc[,1], type="l"); lines(mfc2, type = "l"); lines(mc[,1], col="red")
plot(mff); lines(m$py, col="red")

m = tsengine::ets(taylor, model="AT", seasonal_periods = c(336, 48),
                  harmonics= c(336 / (1 : 2), 48 / (1 : 2)), h=500); print(m)
m = tsengine::ets(taylor, model="AT", seasonal_periods = c(336, 48),
                  harmonics= "auto", h=500); print(m)
m = tsengine::ets(taylor, seasonal_periods = c(336, 48),
                  harmonics= "auto", h=500); print(m)
mc=components(m)
plot(mfc2, type="l"); lines(mc[,1], col="red")
plot(mfc[,1], type="l"); lines(mfc2, type = "l"); lines(mc[,1], col="red")
plot(mff); lines(m$py, col="red")

stop()

orig = 120
h = 24
m = tsengine::ets(head(AirPassengers, orig), boxcox="loglevel", h = h); print(m)
mf = forecast::ets(head(log(AirPassengers), orig)); print(mf); mff = forecast(mf, h=h)
plot(tail(log(AirPassengers), 144 - orig))
lines(m$py_transformed, col="red")
lines(mff$mean, col="blue")

plot(mff); lines(tail(log(AirPassengers, orig)), col="black"); lines(m$py_transformed, col="red")
mc = tsengine::components(m)

librm = tsengine::ets(AirPassengers); print(m)
m = tsengine::ets(AirPassengers, harmonics="auto"); print(m)
taylor = log(taylor)
# mf = tbats(taylor); print(mf); mfc = tbats.components(mf)
t1 = Sys.time()
m = tsengine::ets(taylor, seasonal_periods = c(336, 48)); print(m)
print(Sys.time() - t1)
mc = components(m)

# Este no tiene sentido porque salen parámetros mayores que 1
m = tsengine::ets(taylor, model="AT", seasonal_periods = c(336, 48),
                  harmonics= c(336 / (1 : 1), 48 / (1 : 1))); print(m)


t1 = Sys.time()
m = tsengine::ets(taylor, harmonics= c(336 / (1 : 2), 48 / (1 : 2))); print(m)
print(Sys.time() - t1)
t1 = Sys.time()
m = tsengine::ets(taylor, seasonal_periods = c(336, 48), 
                  harmonics= c(336 / (1 : 2), 48 / (1 : 2))); print(m)
print(Sys.time() - t1)
t1 = Sys.time()
m = tsengine::ets(taylor, seasonal_periods = c(336, 48), 
                  harmonics= c(336 / (1 : 6), 48 / (1 : 24))); print(m)
print(Sys.time() - t1)
t1 = Sys.time()
m = tsengine::ets(taylor, seasonal_periods = c(336, 48), harmonics= "auto"); print(m)
print(Sys.time() - t1)



y = Nile
m = tf(y); print(m); plot(m)
m = tf(y, outlier = TRUE)
m = tf(y, outlier = 3.5, model="(1+a1*B)/(1-B)"); print(m); plot(m)
m = tf(y, outlier = 3.2); print(m); plot(m)
y = Nile
y[20:22] = NA
m = tf(y); print(m); plot(m)
m = tf(y, outlier = 3.2); print(m); plot(m)

y = Nile
m1 = tsengine::ets(Nile); print(m1)
m = tsengine::ets(Nile, outlier = 3.2); print(m)
m = tsengine::ets(Nile, outlier = 3.2, boxcox = "loglevel"); print(m)
y = Nile
y[20:22] = NA
m1 = tsengine::ets(Nile); print(m1)
m = tsengine::ets(Nile, outlier = 3.2); print(m)
m = tsengine::ets(Nile, outlier = 3.2, boxcox = "loglevel"); print(m)

y = log(AirPassengers)
m = tf(y); print(m); plot(m)
m = tf(y, outlier = 4, model="(1+a1*B)(1+a12*B12)/(1-B)(1-B12)"); print(m); plot(m)
m = tf(y, outlier = 4); print(m); plot(m)
y = log(AirPassengers)
y[100:104] = NA
m = tf(y); print(m); plot(m)
m = tf(y, outlier = 4); print(m); plot(m)

y = AirPassengers
m1 = tsengine::ets(y); print(m1)
m = tsengine::ets(y, outlier = 3.2); print(m)
m = tsengine::ets(y, outlier = 3.2, boxcox = "loglevel"); print(m)
y = AirPassengers
y[20:22] = NA
m1 = tsengine::ets(y); print(m1)
m = tsengine::ets(y, outlier = 3.2); print(m)
m = tsengine::ets(y, outlier = 3.2, boxcox = "loglevel"); print(m)

load("data/electricity_Spain.rda")
yp = electricity_Spain[, 1]
yd = electricity_Spain[, 2]
m = tf(log(yd), model="(1-ma23*B23-ma24*B24-ma25*B25-ma48*B48-ma96*B96)(1-ma168*B168)/(1-ar1*B-ar2*B2-ar3*B3-ar4*B4-ar5*B5)(1-ar24*B24-ar48*B48-ar96*B96)(1-ar168*B168-ar336*B336-ar504*B504)(1-B)(1-B24)(1-B168)")
m = tf(yd, boxcox = "loglevel", h=500, seasonal_periods = c(24, 168), method="CML"); print(m); plot(m)
m = tf(yd, boxcox = "fixed", boxcox_lambda=0, h=500, seasonal_periods = c(24, 168), method="CML"); print(m); plot(m)
m1 = tf(yd, boxcox = "loglevel", h=500, , seasonal_periods = c(24, 168),
        model = "(1+a1*B)(1+a24*B24)(1+a168*B168)/(1-B)(1-B24)(1-B168)",
        method="CML"); print(m1); plot(m1)
m = tsengine::ets(yd, model="AA", seasonal_periods=c(24, 168), method = "CML", h=500); print(m); plot(m)
m = tsengine::ets(yd, seasonal_periods=c(24, 168), method = "CML", h=500); print(m); plot(m)

stop()

y = AirPassengers
y[100:104] = NA
mf = ets(head(y,132),lambda = "auto"); fy = forecast(mf, h = 12)
m = tsengine::ets(head(y,132), h = 12)
print(cbind(tail(y, 12), fy$mean, m$py))
plot(fy, 12)
lines(tail(y, 24))
lines(m$py, col="red")
lines(tail(y, 12), col="blue")


