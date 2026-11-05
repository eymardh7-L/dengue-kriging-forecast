# NB-BYM2 reforzado en R-INLA: casos recientes y clima con rezagos distribuidos (DLNM). Parte C.
#
# Modelo directo por horizonte (casos semanales Y_it del municipio i en la semana t):
#   Y_it ~ BinomialNegativa(media mu_it, tamano theta)
#   log mu_it = log(n_it) + b0 + alpha_h + rho_h log(1 + r_{i,t-h}) + phi_h log(1 + rbar_{i,t-h})
#               + cb_it' gamma + b_i + s_{w(t), e(i)}
#   h           horizonte de la fila: los casos recientes entran con h semanas de rezago, asi que para
#               pronosticar T + h basta con los casos observados en T (sin simular semanas intermedias);
#   r, rbar     tasa por 100 000 de las 4 semanas t-h-3, ..., t-h del municipio y tasa conjunta de sus vecinos
#               del grafo de 8 vecinos en esas semanas. En tasas y no en conteos: con conteos la poblacion entra
#               dos veces (desplazamiento y casos) y el modelo sobreestimaba los brotes de las ciudades grandes
#               (18 459 casos nacionales a 1 semana contra 4 708 en la prueba con R = 192). Cuatro semanas y no
#               una, porque la tasa de una sola semana es muy ruidosa en los municipios pequenos;
#   alpha_h     intercepto de cada horizonte (alpha_1 = 0);
#   cb          base cruzada DLNM de temperatura, log-precipitacion y humedad con rezagos 0-12 semanas
#               (20 columnas; preparar_dlnm.py);
#   b_i, s      como en bym2_inla.R (BYM2 y estacionalidad ciclica por entidad).
# Sin efectos de anio: el nivel de la temporada lo dan los casos recientes. Con efectos de anio y de anio por
# entidad compartidos por los 12 horizontes, el efecto absorbia el nivel del brote para las filas con rezago
# largo y a 1 semana se sumaba a la tasa reciente (5 veces los casos observados en Queretaro con R = 192).
#
# Un solo ajuste estima los 12 horizontes: cada fila de entrenamiento (i, t) se asigna a un horizonte,
# h = ((i + t) mod 12) + 1, que rota entre municipios y semanas, y usa los casos de t - h. Asi cada
# coeficiente rho_h, phi_h sale de 1/12 de las filas y el tamano de los datos no cambia.
#
# Por que directo y no recursivo: con un rezago de 1 semana, rho_1 + phi_1 > 1 (0.85 + 0.43 con conteos en la
# prueba con R = 190), y en un modelo log-lineal eso hace explotar las trayectorias simuladas a varias semanas
# (media y mediana nacionales infinitas a 12 semanas en pleno brote); con tasas explota en los municipios
# pequenos. El modelo directo no simula semanas intermedias, asi que no hay realimentacion.
#
# Ajuste con las semanas 12 <= g <= R (R = origen de reajuste, columna R_bym2_dlnm de origenes.csv: cada 8
# semanas; preparar_dlnm.py). El pronostico desde T usa S muestras de la posterior conjunta y K de la
# binomial negativa por muestra, con los casos observados en T y la base cruzada de T + h vista desde T
# (climatologia del anio anterior para las semanas que aun no ocurren).
#
# Uso: Rscript bym2_dlnm_inla.R <carpeta_trabajo> [hilos = 8] [muestras_posterior = 200] [reajustes, p. ej. "56,212"]
# Salida: <trabajo>/salidas/bym2_dlnm/pron_<T>.bin (float32, (h, municipio, 28), como bym2_inla.R) y
# diagnosticos_bym2_dlnm.csv.
# Si existe <trabajo>/retraso/ (robustez/retraso_comparadores.py), cada origen se pronostica ademas con los casos
# adelgazados de las semanas T - 5, ..., T (retraso/Yr_<T>.bin) en salidas/bym2_dlnm_retraso/: mismo ajuste y mismas
# muestras de la posterior; solo cambian las tasas recientes del municipio y de sus vecinos.

suppressPackageStartupMessages(library(INLA))
args <- commandArgs(trailingOnly = TRUE)
trabajo <- args[1]
hilos <- if (length(args) >= 2) as.integer(args[2]) else 8L
S <- if (length(args) >= 3) as.integer(args[3]) else 200L
K <- 5L                                    # muestras de la binomial negativa por muestra posterior
NIVELES <- c(0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65,
             0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99, 0.005, 0.995)
H <- 12L
G0 <- 12L                                  # primera semana (base 0) con los 12 rezagos del clima y de los casos
solo <- if (length(args) >= 4) as.integer(strsplit(args[4], ",")[[1]]) else NULL
salidas <- file.path(trabajo, "salidas", "bym2_dlnm")
dir.create(salidas, recursive = TRUE, showWarnings = FALSE)
con_retraso <- dir.exists(file.path(trabajo, "retraso"))
salidas_ret <- file.path(trabajo, "salidas", "bym2_dlnm_retraso")
# <trabajo>/solo_retraso: solo los pronosticos de retraso/ (los consolidados ya estan en otra carpeta)
solo_ret <- con_retraso && file.exists(file.path(trabajo, "solo_retraso"))
if (con_retraso) dir.create(salidas_ret, recursive = TRUE, showWarnings = FALSE)
set.seed(20223)

mun <- read.csv(file.path(trabajo, "municipios.csv"), colClasses = c(cvegeo = "character"))
sem <- read.csv(file.path(trabajo, "semanas.csv"))
ori <- read.csv(file.path(trabajo, "origenes.csv"))
CB_NOM <- readLines(file.path(trabajo, "columnas_dlnm.txt"))
nm <- nrow(mun); G <- nrow(sem); P <- length(CB_NOM)
leer <- function(nombre, n, tam = 8) readBin(file.path(trabajo, nombre), "double", n = n, size = tam)
Y <- matrix(leer("Y.bin", G * nm), nrow = G, byrow = TRUE)          # (g, municipio)
N <- matrix(leer("N.bin", G * nm), nrow = G, byrow = TRUE)
cb <- array(leer("cb.bin", G * nm * P, 4), dim = c(P, nm, G))       # [columna, municipio, g]
aristas <- read.csv(file.path(trabajo, "aristas.csv")) + 1L
A <- Matrix::sparseMatrix(i = c(aristas$i, aristas$j), j = c(aristas$j, aristas$i), x = 1, dims = c(nm, nm))
suma4 <- function(M) M + rbind(0, M[-G, ]) + rbind(0, 0, M[-c(G - 1, G), ]) + rbind(0, 0, 0, M[-((G - 2):G), ])
Y4 <- suma4(Y); N4 <- suma4(N)                                       # semanas g-3, ..., g
LY <- log1p(Y4 / N4)                                                 # tasa por 100 000 de 4 semanas, (g, municipio)
LV <- log1p(as.matrix(Y4 %*% A) / pmax(as.matrix(N4 %*% A), 1e-9))   # tasa conjunta de los vecinos (A simetrica)
ent <- mun$entidad
n_ent <- 32L
anios <- sort(unique(sem$anio))
n_anios <- length(anios)
anio_g <- match(sem$anio, anios)
AR_P <- paste0("ar_p", 1:H); AR_V <- paste0("ar_v", 1:H); IH <- paste0("ih", 2:H)

pc <- function(u, a) list(prec = list(prior = "pc.prec", param = c(u, a)))
formula <- as.formula(paste(
  "y ~ 1 +", paste(c(IH, AR_P, AR_V, CB_NOM), collapse = " + "),
  "+ f(im, model = 'bym2', graph = A, scale.model = TRUE, constr = TRUE,",
  "    hyper = list(prec = list(prior = 'pc.prec', param = c(1, 0.01)), phi = list(prior = 'pc', param = c(0.5, 2 / 3))))",
  "+ f(semana, model = 'rw2', cyclic = TRUE, scale.model = TRUE, replicate = ent_i, values = 1:52, hyper = pc(1, 0.01))",
  "+ offset(log_n)"))

datos_hasta <- function(R) {
  gs <- G0:R
  fi <- gs + 1L
  im <- rep(1:nm, times = length(gs))
  g <- rep(gs, each = nm)
  hh <- ((im + g) %% H) + 1L                                          # horizonte de cada fila (rota)
  d <- data.frame(y = as.vector(t(Y[fi, ])), log_n = log(as.vector(t(N[fi, ]))),
                  im = im, ent_i = rep(ent, times = length(gs)),
                  semana = rep(sem$semana[fi], each = nm), anio_i = rep(anio_g[fi], each = nm))
  d$anio_ent <- (d$anio_i - 1L) * n_ent + d$ent_i
  fila_rez <- cbind(g - hh + 1L, im)                                  # (fila de LY, municipio) de t - h
  xp <- LY[fila_rez]; xv <- LV[fila_rez]
  for (k in 1:H) {
    d[[AR_P[k]]] <- ifelse(hh == k, xp, 0)
    d[[AR_V[k]]] <- ifelse(hh == k, xv, 0)
    if (k >= 2) d[[IH[k - 1]]] <- as.numeric(hh == k)
  }
  for (k in seq_len(P)) d[[CB_NOM[k]]] <- as.vector(cb[k, , fi])
  d
}

ajustar <- function(R) {
  d <- datos_hasta(R)
  t0 <- Sys.time()
  fit <- inla(formula, family = "nbinomial", data = d,
              control.compute = list(config = TRUE),
              control.inla = list(strategy = "gaussian", int.strategy = "eb"),
              control.predictor = list(compute = FALSE),
              num.threads = paste0(hilos, ":1"), verbose = FALSE)
  seg <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  fijos <- c("(Intercept)", IH, AR_P, AR_V, CB_NOM)
  sel <- c(setNames(as.list(rep(1, length(fijos))), fijos), list(im = 1:nm, semana = 0))
  t1 <- Sys.time()
  ps <- inla.posterior.sample(S, fit, selection = sel, num.threads = paste0(hilos, ":1"))
  lat <- sapply(ps, function(s) s$latent[, 1])
  nombre_size <- grep("^size for the nbinomial", names(ps[[1]]$hyperpar), value = TRUE)
  theta <- sapply(ps, function(s) s$hyperpar[[nombre_size]])
  rn <- rownames(lat)
  bloque <- function(pref) lat[startsWith(rn, paste0(pref, ":")), , drop = FALSE]
  post <- list(b0 = bloque("(Intercept)"), alpha = rbind(0, do.call(rbind, lapply(IH, bloque))),
               rho = do.call(rbind, lapply(AR_P, bloque)), phi = do.call(rbind, lapply(AR_V, bloque)),
               gamma = do.call(rbind, lapply(CB_NOM, bloque)),
               bym = bloque("im")[1:nm, , drop = FALSE], estac = bloque("semana"), theta = theta)
  hip <- fit$summary.hyperpar
  fe <- fit$summary.fixed
  diag <- data.frame(R = R, filas = nrow(d), segundos_ajuste = seg,
                     segundos_muestreo = as.numeric(difftime(Sys.time(), t1, units = "secs")),
                     t(setNames(fe[c(AR_P, AR_V), "mean"], paste0("beta_", c(AR_P, AR_V)))),
                     t(setNames(hip$mean, paste0("hip_", rownames(hip)))), check.names = FALSE)
  list(post = post, diag = diag)
}

pronosticar <- function(post, T, Yv = NULL, carpeta = salidas) {
  t0 <- Sys.time()
  cv <- array(readBin(file.path(trabajo, "cov_dlnm", sprintf("cb_%d.bin", T)), "double", n = H * nm * P, size = 4),
              dim = c(P, nm, H))                                      # [columna, municipio, h]
  salida <- matrix(NA_real_, H * nm, 3L + length(NIVELES))
  NS <- S * K
  pos <- pmax(ceiling(round(NIVELES * NS, 6)), 1)
  th <- matrix(post$theta, nm, S, byrow = TRUE)
  xp <- LY[T + 1L, ]; xv <- LV[T + 1L, ]                              # casos observados en T (fila g + 1)
  if (!is.null(Yv)) {                                                 # casos adelgazados de T - 3, ..., T
    y4 <- colSums(Yv[(nrow(Yv) - 3L):nrow(Yv), , drop = FALSE]); n4 <- N4[T + 1L, ]
    xp <- log1p(y4 / n4)
    xv <- log1p(as.vector(y4 %*% A) / pmax(as.vector(n4 %*% A), 1e-9))
  }
  for (h in seq_len(H)) {
    g <- T + h                                                        # base 0
    gi <- min(g, G - 1L) + 1L
    w <- sem$semana[gi]
    eta <- t(cv[, , h]) %*% post$gamma + matrix(post$b0 + post$alpha[h, ], nm, S, byrow = TRUE) +
      outer(xp, post$rho[h, ]) + outer(xv, post$phi[h, ]) + post$bym +
      post$estac[(ent - 1L) * 52L + w, , drop = FALSE] + log(N[gi, ])
    mu <- exp(eta)
    m <- rowMeans(mu)
    v <- rowMeans(mu + mu^2 * (1 + 1 / th)) - m^2
    p1 <- 1 - rowMeans(exp(-th * log1p(mu / th)))
    Ys <- matrix(rnbinom(nm * NS, size = rep(as.vector(th), K), mu = rep(as.vector(mu), K)), nm, NS)
    Ys <- matrix(Ys[order(row(Ys), Ys)], nm, NS, byrow = TRUE)       # cada renglon ordenado
    filas <- (h - 1L) * nm + seq_len(nm)
    salida[filas, ] <- cbind(m, pmax(v, m), p1, Ys[, pos, drop = FALSE])
  }
  con <- file(file.path(carpeta, sprintf("pron_%d.bin", T)), "wb")
  writeBin(as.vector(t(salida)), con, size = 4)
  close(con)
  as.numeric(difftime(Sys.time(), t0, units = "secs"))
}

ruta_diag <- file.path(trabajo, "diagnosticos_bym2_dlnm.csv")
for (R in unique(ori$R_bym2_dlnm)) {
  if (!is.null(solo) && !(R %in% solo)) next
  Ts <- ori$T[ori$R_bym2_dlnm == R]
  hechos <- solo_ret | file.exists(file.path(salidas, sprintf("pron_%d.bin", Ts)))
  if (con_retraso) hechos <- hechos & file.exists(file.path(salidas_ret, sprintf("pron_%d.bin", Ts)))
  if (all(hechos)) next
  aj <- ajustar(R)
  seg_sim <- if (solo_ret) 0 else sum(sapply(Ts, function(T) pronosticar(aj$post, T)))
  if (con_retraso) for (T in Ts) {
    Yv <- matrix(readBin(file.path(trabajo, "retraso", sprintf("Yr_%d.bin", T)), "double", n = 6L * nm, size = 8),
                 nrow = 6L, byrow = TRUE)                              # semanas T - 5, ..., T
    pronosticar(aj$post, T, Yv, salidas_ret)
  }
  aj$diag$segundos_simulacion <- seg_sim
  aj$diag$origenes <- length(Ts)
  write.table(cbind(anio = ori$anio[ori$T == R], aj$diag), ruta_diag, sep = ",", row.names = FALSE,
              col.names = !file.exists(ruta_diag), append = file.exists(ruta_diag))
  cat(sprintf("BYM2-DLNM R = %d: %d filas, ajuste %.0f s, muestreo %.0f s, pronostico %.0f s (%d origenes), rho_1 = %.2f, rho_12 = %.2f\n",
              R, aj$diag$filas, aj$diag$segundos_ajuste, aj$diag$segundos_muestreo, seg_sim, length(Ts),
              aj$diag$beta_ar_p1, aj$diag$beta_ar_p12))
  flush.console()
}
cat("BYM2-DLNM listo\n")
