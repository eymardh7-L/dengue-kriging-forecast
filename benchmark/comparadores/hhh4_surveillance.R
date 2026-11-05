# hhh4 (paquete surveillance): comparador endemico-epidemico de la Parte C.
#
# Modelo (Held, Hohle y Hofmann, 2005; Meyer y Held, 2014): Y_it | pasado ~ BinomialNegativa con
#   media  mu_it = e_it nu_it + lambda_it Y_i,t-1 + phi_it sum_j w_ji Y_j,t-1
#   endemica     log nu_it  = a0 + a1 z_i + clima_it' beta + armonicos(w(t), S = 2), con e_it = poblacion / 1e5
#                (clima: los rezagos fijos del equipo, precipitacion t-3 y t-4, temperatura t-2 y su cuadrado,
#                humedad t-1, dias con lluvia t-3)
#   autorregresiva log lambda_it = l0 + l1 z_i + armonicos(w(t), S = 1)
#   vecinos      log phi_it = f0 + f1 log(poblacion_i) + armonicos(w(t), S = 1)
#                con pesos en ley de potencia w_ji = o_ji^(-d) / sum_k o_ki^(-d) (W_powerlaw), o_ji el
#                orden de vecindad en el grafo de los 8 vecinos mas cercanos y d estimado.
#   Sobredispersion comun (NegBin1). Los armonicos usan la semana epidemiologica w(t) (1-52).
#   z_i: log de la incidencia basal del municipio con las semanas de entrenamiento,
#   log((casos_i + 0.5) / persona-semanas_i), centrado. Sustituye a los interceptos aleatorios ri() de
#   Meyer y Held en las componentes endemica y autorregresiva: con 2,191 municipios, la actualizacion de
#   la varianza de ri() exige inversas y determinantes densos de 2,201 x 2,201 en cada iteracion; el
#   primer reajuste tardo 106 min y no convergio (d -> infinito), mientras que con z_i tarda de 1 a 2 min,
#   converge y su log-verosimilitud es mayor.
#
# Ajuste por maxima verosimilitud con las semanas g <= R (z_i tambien). Desde cada origen T (con el
# ajuste vigente, R <= T) se simulan trayectorias de T + 1 a T + 12 que arrancan en los casos
# observados en T (simulate.hhh4); el clima de las semanas futuras es el visto desde T (observado si
# el rezago ya ocurrio, climatologia del anio anterior si no) y los casos posteriores a T no se usan.
#
# Uso: Rscript hhh4_surveillance.R <carpeta_trabajo> [simulaciones = 1000] [reajustes, p. ej. "56,212"]
# Salida: <trabajo>/salidas/hhh4/pron_<T>.bin (float32, (h, municipio, 28): media, varianza,
# P(Y >= 1) y los cuantiles de NIVELES) y diagnosticos_hhh4.csv.
# Si existe <trabajo>/retraso/ (robustez/retraso_comparadores.py), cada origen se simula ademas desde los casos
# adelgazados de T (ultima fila de retraso/Yr_<T>.bin) en salidas/hhh4_retraso/: mismo ajuste y misma semilla.

suppressPackageStartupMessages(library(surveillance))
args <- commandArgs(trailingOnly = TRUE)
trabajo <- args[1]
NSIM <- if (length(args) >= 2) as.integer(args[2]) else 1000L
NIVELES <- c(0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65,
             0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99, 0.005, 0.995)
COVS <- c("prec_l3", "prec_l4", "temp_l2", "rh_l1", "rain_l3", "temp_l2_2")
H <- 12L
solo <- if (length(args) >= 3) as.integer(strsplit(args[3], ",")[[1]]) else NULL  # prueba de costo
salidas <- file.path(trabajo, "salidas", "hhh4")
dir.create(salidas, recursive = TRUE, showWarnings = FALSE)
con_retraso <- dir.exists(file.path(trabajo, "retraso"))
salidas_ret <- file.path(trabajo, "salidas", "hhh4_retraso")
# <trabajo>/solo_retraso: solo los pronosticos de retraso/ (los consolidados ya estan en otra carpeta)
solo_ret <- con_retraso && file.exists(file.path(trabajo, "solo_retraso"))
if (con_retraso) dir.create(salidas_ret, recursive = TRUE, showWarnings = FALSE)

mun <- read.csv(file.path(trabajo, "municipios.csv"), colClasses = c(cvegeo = "character"))
sem <- read.csv(file.path(trabajo, "semanas.csv"))
ori <- read.csv(file.path(trabajo, "origenes.csv"))
nm <- nrow(mun); G <- nrow(sem); nv <- length(COVS)
leer <- function(nombre, n, tam = 8, tipo = "double") readBin(file.path(trabajo, nombre), tipo, n = n, size = tam)
Y <- matrix(leer("Y.bin", G * nm), nrow = G, byrow = TRUE)          # (g, municipio)
N <- matrix(leer("N.bin", G * nm), nrow = G, byrow = TRUE)
clima <- array(leer("clima.bin", nv * G * nm), dim = c(nm, G, nv))  # [municipio, g, variable]
orden <- matrix(leer("orden.bin", nm * nm, 4, "integer"), nm, nm)
dimnames(orden) <- list(mun$cvegeo, mun$cvegeo)
colnames(Y) <- colnames(N) <- mun$cvegeo
w <- sem$semana
armonico <- function(f, k) matrix(f(2 * pi * k * w / 52), G, nm)
ARM <- list(s1 = armonico(sin, 1), c1 = armonico(cos, 1), s2 = armonico(sin, 2), c2 = armonico(cos, 2))
LPOP <- log(N)

control_base <- function(filas, clima_filas, base, inicio = NULL) {
  datos <- c(lapply(ARM, function(M) M[filas, , drop = FALSE]),
             list(lpop = LPOP[filas, , drop = FALSE], lbase = matrix(base, length(filas), nm, byrow = TRUE)))
  for (k in seq_len(nv)) datos[[COVS[k]]] <- clima_filas[[k]]
  ctl <- list(end = list(f = ~ 1 + lbase + prec_l3 + prec_l4 + temp_l2 + temp_l2_2 + rh_l1 + rain_l3 +
                           s1 + c1 + s2 + c2,
                         offset = N[filas, , drop = FALSE]),
              ar = list(f = ~ 1 + lbase + s1 + c1),
              ne = list(f = ~ 1 + lpop + s1 + c1,
                        weights = W_powerlaw(maxlag = max(orden), log = TRUE, normalize = TRUE)),
              family = "NegBin1", data = datos, keep.terms = FALSE, verbose = FALSE)
  if (!is.null(inicio)) ctl$start <- inicio   # valores iniciales del reajuste anterior
  ctl
}

ajustar <- function(R, inicio = NULL) {
  filas <- 1:(R + 1L)                         # g = 0, ..., R
  base <- log((colSums(Y[filas, ]) + 0.5) / colSums(N[filas, ]))
  base <- base - mean(base)                   # incidencia basal con las semanas de entrenamiento
  st <- sts(observed = Y[filas, ], neighbourhood = orden, population = N[filas, ])
  clima_filas <- lapply(seq_len(nv), function(k) t(clima[, filas, k]))
  t0 <- Sys.time()
  ajuste <- function(ini) {
    ctl <- control_base(filas, clima_filas, base, ini)
    ctl$subset <- 5:(R + 1L)                  # g >= 4: todos los rezagos climaticos existen
    hhh4(st, ctl)
  }
  fit <- ajuste(inicio)
  if (!fit$convergence && !is.null(inicio)) fit <- ajuste(NULL)   # reintento con los valores por omision
  list(fit = fit, base = base, segundos = as.numeric(difftime(Sys.time(), t0, units = "secs")))
}

pronosticar <- function(fit, base, T) {
  cv <- array(readBin(file.path(trabajo, "cov", sprintf("cov_%d.bin", T)), "double", n = H * nm * nv, size = 4),
              dim = c(nv, nm, H))                                     # [variable, municipio, h]
  # Solo hasta la ultima semana del panel (en 2026, la 32): los horizontes posteriores no se evaluan y se
  # escriben como NA; los sorteos de los primeros horizontes son los mismos que con los 12.
  HT <- min(H, G - 1L - T)
  filas <- 1:(T + 1L + HT)                    # g = 0, ..., T + HT
  futuro <- (T + 2L):(T + 1L + HT)
  Yx <- Y[filas, ]
  Yx[futuro, ] <- NA                          # los casos posteriores al origen no se usan
  clima_filas <- lapply(seq_len(nv), function(k) {
    M <- t(clima[, filas, k])
    M[futuro, ] <- t(matrix(cv[k, , seq_len(HT)], nm, HT))   # clima de T + h visto desde T
    M
  })
  fit2 <- fit
  fit2$stsObj <- sts(observed = Yx, neighbourhood = orden, population = N[filas, ])
  ctl <- control_base(filas, clima_filas, base)
  fit2$control$data <- ctl$data
  fit2$control$end$offset <- ctl$end$offset
  fit2$terms <- NULL
  fit2$terms <- terms(fit2)                   # terminos con los datos extendidos hasta T + 12
  if (!solo_ret) escribir(simular(fit2, futuro, Y[T + 1L, ], NSIM, 1000L + T), HT, salidas, T)   # renglon = (h - 1) nm + i
  if (con_retraso) {
    yr <- matrix(readBin(file.path(trabajo, "retraso", sprintf("Yr_%d.bin", T)), "double", n = 6L * nm, size = 8),
                 nrow = 6L, byrow = TRUE)[6L, ]                        # casos adelgazados de T
    escribir(simular(fit2, futuro, yr, NSIM, 1000L + T), HT, salidas_ret, T)
  }
}

escribir <- function(M, HT, carpeta, T) {
  m <- rowMeans(M)
  v <- rowMeans(M^2) - m^2
  p1 <- rowMeans(M >= 1)
  M <- matrix(M[order(row(M), M)], HT * nm, NSIM, byrow = TRUE)
  pos <- pmax(ceiling(round(NIVELES * NSIM, 6)), 1)
  salida <- cbind(m, pmax(v, m), p1, M[, pos, drop = FALSE])
  salida <- rbind(salida, matrix(NA_real_, (H - HT) * nm, ncol(salida)))
  con <- file(file.path(carpeta, sprintf("pron_%d.bin", T)), "wb")
  writeBin(as.vector(t(salida)), con, size = 4)
  close(con)
}

# Trayectorias del modelo ajustado, vectorizadas sobre las simulaciones: el mismo esquema de simHHH4
# (surveillance 1.26.1) con las mismas componentes (get_exppreds_with_offsets, getNEweights y la
# sobredispersion de coef()), pero las nsim trayectorias avanzan juntas con un producto matricial por
# semana en lugar de .colSums(W * y) denso de 2,191 x 2,191 por trayectoria (simulate.hhh4 tardaba
# 212 s por origen). Con nsim = 1 reproduce simulate.hhh4 numero por numero; con nsim > 1 solo cambia
# el orden de los sorteos.
simular <- function(fit, futuro, y0, nsim, semilla) {
  ns <- asNamespace("surveillance")
  theta <- coef(fit)
  comp <- ns$get_exppreds_with_offsets(fit, subset = futuro, theta = theta)   # ar, ne y end: (h, municipio)
  psi <- ns$splitParams(theta, terms(fit))$overdisp
  W <- ns$getNEweights(fit, ns$coefW(theta))                                  # w_ji: de j hacia i
  set.seed(semilla)
  y <- matrix(y0, nsim, nm, byrow = TRUE)
  M <- matrix(0, length(futuro) * nm, nsim)                                   # renglon = (h - 1) nm + i
  for (h in seq_along(futuro)) {
    mu <- y * rep(comp$ar[h, ], each = nsim) + (y %*% W) * rep(comp$ne[h, ], each = nsim) +
      rep(comp$end[h, ], each = nsim)
    y <- matrix(rnbinom(nsim * nm, mu = mu, size = 1 / psi), nsim, nm)
    M[(h - 1L) * nm + seq_len(nm), ] <- t(y)
  }
  M
}

ruta_diag <- file.path(trabajo, "diagnosticos_hhh4.csv")
# Al retomar una corrida (por ejemplo, la prueba de 2026 sobre las salidas de 2022-2025), los valores iniciales
# salen de los coeficientes del reajuste anterior guardados en los diagnosticos, como si la corrida no se
# hubiera interrumpido. Igual que fixef() en la corrida seguida, la sobredispersion queda fuera: fixef() la
# devuelve como overdisp y hhh4 solo reconoce -log(overdisp), asi que arranca del valor por omision.
inicio_guardado <- function(R) {
  if (!file.exists(ruta_diag)) return(NULL)
  d0 <- read.csv(ruta_diag, check.names = FALSE)
  d0 <- d0[d0$R < R, ]
  if (!nrow(d0)) return(NULL)
  d0 <- d0[which.max(d0$R), ]
  cf0 <- unlist(d0[, setdiff(names(d0), c("anio", "R", "segundos_ajuste", "segundos_simulacion", "convergio",
                                           "loglik", "overdisp"))])
  cat(sprintf("hhh4 R = %d: valores iniciales del reajuste R = %d (diagnosticos)\n", R, d0$R))
  list(fixed = cf0)
}
inicio <- NULL
for (R in unique(ori$R_hhh4)) {
  if (!is.null(solo) && !(R %in% solo)) next
  Ts <- ori$T[ori$R_hhh4 == R]
  hechos <- solo_ret | file.exists(file.path(salidas, sprintf("pron_%d.bin", Ts)))
  if (con_retraso) hechos <- hechos & file.exists(file.path(salidas_ret, sprintf("pron_%d.bin", Ts)))
  if (all(hechos)) next
  if (is.null(inicio)) inicio <- inicio_guardado(R)
  aj <- ajustar(R, inicio)
  fit <- aj$fit
  inicio <- list(fixed = fixef(fit))
  t1 <- Sys.time()
  for (T in Ts) pronosticar(fit, aj$base, T)
  cf <- coef(fit)                             # coeficientes, log d y sobredispersion
  diag <- data.frame(anio = ori$anio[ori$T == R], R = R, segundos_ajuste = aj$segundos,
                     segundos_simulacion = as.numeric(difftime(Sys.time(), t1, units = "secs")),
                     convergio = fit$convergence, loglik = fit$loglikelihood, t(cf), check.names = FALSE)
  write.table(diag, ruta_diag, sep = ",", row.names = FALSE, col.names = !file.exists(ruta_diag),
              append = file.exists(ruta_diag))
  cat(sprintf("hhh4 R = %d: ajuste %.0f s, simulacion %.0f s, convergio %s, %d origenes\n", R, aj$segundos,
              diag$segundos_simulacion, fit$convergence, length(Ts)))
  flush.console()
}
cat("hhh4 listo\n")
