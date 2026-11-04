library(tsengine)
cat("\014")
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
m = tf(yd, boxcox = "loglevel", h=168, seasonal_periods = c(24, 168), method="CML"); print(m); plot(m)
m = tf(yd, boxcox = "fixed", boxcox_lambda=0, h=168, seasonal_periods = c(24, 168), method="CML"); print(m); plot(m)
m1 = tf(yd, boxcox = "loglevel", h=168, , seasonal_periods = c(24, 168),
        model = "(1+a1*B)(1+a24*B24)(1+a168*B168)/(1-B)(1-B24)(1-B168)",
        method="CML"); print(m1); plot(m1)
m = tsengine::ets(yd, model="AA", seasonal_periods=c(24, 168), method = "CML", h=168); print(m); plot(m)
m = tsengine::ets(yd, seasonal_periods=c(24, 168), method = "CML", h=168); print(m); plot(m)



