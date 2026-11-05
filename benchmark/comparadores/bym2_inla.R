# NB-BYM2 en R-INLA: comparador bayesiano areal de la Parte C.
#
# Modelo (casos semanales Y_it del municipio i en la semana t):
#   Y_it ~ BinomialNegativa(media mu_it, tamano theta)
#   log mu_it = log(n_it) + b0 + clima_it' beta + b_i + s_{w(t), e(i)} + a_{anio(t)} + c_{anio(t), e(i)}
#   n_it      poblacion / 1e5 (desplazamiento);
#   clima_it  rezagos fijos del equipo: precipitacion t-3 y t-4, temperatura t-2 (y su cuadrado),
#             humedad t-1 y dias con lluvia t-3 (NASA POWER, estandarizados);
#   b_i       BYM2 municipal (Riebler et al., 2016) sobre el grafo simetrico de los 8 vecinos mas
#             cercanos, escalado; previas PC: P(sd > 1) = 0.01 y P(phi < 0.5) = 2/3;
#   s_{w,e}   estacionalidad ciclica (RW2 ciclico sobre la semana epidemiologica 1-52) replicada por
#             entidad, con precision comun;
#   a, c      efecto de anio nacional y efecto de anio por entidad (iid), que permiten que el nivel de
#             transmision de cada anio se aprenda con las semanas ya observadas.
#
# Ajuste con las semanas g <= R (R = origen de reajuste); los pronosticos desde un origen T >= R usan
# muestras de la posterior conjunta (inla.posterior.sample) y, para cada una, 5 muestras de la
# binomial negativa. Un anio sin datos todavia (el primer origen de cada anio) toma su efecto de la
# previa, con la precision muestreada. Las covariables de T + h son las vistas desde T (clima
# observado si el rezago ya ocurrio y climatologia del anio anterior si no; preparar_entradas.py).
#
# Uso: Rscript bym2_inla.R <carpeta_trabajo> [hilos = 16] [muestras_posterior = 200] [reajustes, p. ej. "56,212"]
# Salida: <trabajo>/salidas/bym2/pron_<T>.bin (float32, (h, municipio, 28): media, varianza,
# P(Y >= 1) y los cuantiles de NIVELES) y diagnosticos_bym2.csv.

suppressPackageStartupMessages(library(INLA))
args <- commandArgs(trailingOnly = TRUE)
trabajo <- args[1]
hilos <- if (length(args) >= 2) as.integer(args[2]) else 16L
S <- if (length(args) >= 3) as.integer(args[3]) else 200L
K <- 5L                                    # muestras de la binomial negativa por muestra posterior
NIVELES <- c(0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65,
             0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99, 0.005, 0.995)
COVS <- c("prec_l3", "prec_l4", "temp_l2", "rh_l1", "rain_l3", "temp_l2_2")
H <- 12L
solo <- if (length(args) >= 4) as.integer(strsplit(args[4], ",")[[1]]) else NULL  # prueba de costo
salidas <- file.path(trabajo, "salidas", "bym2")
dir.create(salidas, recursive = TRUE, showWarnings = FALSE)
set.seed(20221)

mun <- read.csv(file.path(trabajo, "municipios.csv"), colClasses = c(cvegeo = "character"))
sem <- read.csv(file.path(trabajo, "semanas.csv"))
ori <- read.csv(file.path(trabajo, "origenes.csv"))
nm <- nrow(mun); G <- nrow(sem); nv <- length(COVS)
leer <- function(nombre, n, tam = 8, tipo = "double") readBin(file.path(trabajo, nombre), tipo, n = n, size = tam)
Y <- matrix(leer("Y.bin", G * nm), nrow = G, byrow = TRUE)          # (g, municipio)
N <- matrix(leer("N.bin", G * nm), nrow = G, byrow = TRUE)
clima <- array(leer("clima.bin", nv * G * nm), dim = c(nm, G, nv))  # [municipio, g, variable]
aristas <- read.csv(file.path(trabajo, "aristas.csv")) + 1L
grafo <- Matrix::sparseMatrix(i = c(aristas$i, aristas$j), j = c(aristas$j, aristas$i), x = 1, dims = c(nm, nm))
ent <- mun$entidad
n_ent <- 32L
anios <- sort(unique(sem$anio))
n_anios <- length(anios)
anio_g <- match(sem$anio, anios)                                     # indice 1..n_anios de cada g

pc <- function(u, a) list(prec = list(prior = "pc.prec", param = c(u, a)))
formula <- y ~ 1 + prec_l3 + prec_l4 + temp_l2 + rh_l1 + rain_l3 + temp_l2_2 +
  f(im, model = "bym2", graph = grafo, scale.model = TRUE, constr = TRUE,
    hyper = list(prec = list(prior = "pc.prec", param = c(1, 0.01)),
                 phi = list(prior = "pc", param = c(0.5, 2 / 3)))) +
  f(semana, model = "rw2", cyclic = TRUE, scale.model = TRUE, replicate = ent_i, values = 1:52,
    hyper = pc(1, 0.01)) +
  f(anio_i, model = "iid", values = 1:n_anios, hyper = pc(1, 0.01)) +
  f(anio_ent, model = "iid", values = 1:(n_anios * n_ent), hyper = pc(1, 0.01))

datos_hasta <- function(R) {
  gs <- 4:R                                  # g en base 0 con todos los rezagos climaticos
  fi <- gs + 1L
  d <- data.frame(y = as.vector(t(Y[fi, ])), log_n = log(as.vector(t(N[fi, ]))),
                  im = rep(1:nm, times = length(gs)), ent_i = rep(ent, times = length(gs)),
                  semana = rep(sem$semana[fi], each = nm), anio_i = rep(anio_g[fi], each = nm))
  d$anio_ent <- (d$anio_i - 1L) * n_ent + d$ent_i
  for (k in seq_len(nv)) d[[COVS[k]]] <- as.vector(clima[, fi, k])
  d
}

ajustar <- function(R) {
  d <- datos_hasta(R)
  t0 <- Sys.time()
  fit <- inla(update(formula, . ~ . + offset(log_n)), family = "nbinomial", data = d,
              control.compute = list(config = TRUE),
              control.inla = list(strategy = "gaussian", int.strategy = "eb"),
              control.predictor = list(compute = FALSE),
              num.threads = paste0(hilos, ":1"), verbose = FALSE)
  seg <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  sel <- c(list("(Intercept)" = 1), setNames(as.list(rep(1, nv)), COVS),
           list(im = 1:nm, semana = 0, anio_i = 0, anio_ent = 0))
  t1 <- Sys.time()
  ps <- inla.posterior.sample(S, fit, selection = sel, num.threads = paste0(hilos, ":1"))
  lat <- sapply(ps, function(s) s$latent[, 1])
  nombre_size <- grep("^size for the nbinomial", names(ps[[1]]$hyperpar), value = TRUE)
  theta <- sapply(ps, function(s) s$hyperpar[[nombre_size]])
  rn <- rownames(lat)
  bloque <- function(pref) lat[startsWith(rn, paste0(pref, ":")), , drop = FALSE]
  post <- list(b0 = bloque("(Intercept)"), beta = do.call(rbind, lapply(COVS, bloque)),
               bym = bloque("im")[1:nm, , drop = FALSE], estac = bloque("semana"),
               anio = bloque("anio_i"), anio_ent = bloque("anio_ent"), theta = theta)
  hip <- fit$summary.hyperpar
  fe <- fit$summary.fixed
  diag <- data.frame(R = R, filas = nrow(d), segundos_ajuste = seg,
                     segundos_muestreo = as.numeric(difftime(Sys.time(), t1, units = "secs")),
                     t(setNames(fe$mean, paste0("beta_", rownames(fe)))),
                     t(setNames(hip$mean, paste0("hip_", rownames(hip)))), check.names = FALSE)
  list(post = post, diag = diag)
}

pronosticar <- function(post, T) {
  cv <- array(readBin(file.path(trabajo, "cov", sprintf("cov_%d.bin", T)), "double", n = H * nm * nv, size = 4),
              dim = c(nv, nm, H))                                     # [variable, municipio, h]
  salida <- matrix(NA_real_, H * nm, 3L + length(NIVELES))
  NS <- S * K
  pos <- pmax(ceiling(round(NIVELES * NS, 6)), 1)                    # cuantil = inversa de la ECDF
  th <- matrix(post$theta, nm, S, byrow = TRUE)
  for (h in seq_len(H)) {
    g <- T + h                                                        # base 0
    gi <- min(g, G - 1L) + 1L
    w <- sem$semana[gi]; a <- anio_g[gi]
    eta <- t(cv[, , h]) %*% post$beta +
      matrix(post$b0, nm, S, byrow = TRUE) + post$bym +
      post$estac[(ent - 1L) * 52L + w, , drop = FALSE] +
      matrix(post$anio[a, ], nm, S, byrow = TRUE) +
      post$anio_ent[(a - 1L) * n_ent + ent, , drop = FALSE] + log(N[gi, ])
    mu <- exp(eta)
    m <- rowMeans(mu)
    v <- rowMeans(mu + mu^2 * (1 + 1 / th)) - m^2
    p1 <- 1 - rowMeans(exp(-th * log1p(mu / th)))
    Ys <- matrix(rnbinom(nm * NS, size = rep(as.vector(th), K), mu = rep(as.vector(mu), K)), nm, NS)
    Ys <- matrix(Ys[order(row(Ys), Ys)], nm, NS, byrow = TRUE)       # cada renglon ordenado
    filas <- (h - 1L) * nm + seq_len(nm)
    salida[filas, ] <- cbind(m, pmax(v, m), p1, Ys[, pos, drop = FALSE])
  }
  con <- file(file.path(salidas, sprintf("pron_%d.bin", T)), "wb")
  writeBin(as.vector(t(salida)), con, size = 4)
  close(con)
}

ruta_diag <- file.path(trabajo, "diagnosticos_bym2.csv")
for (R in unique(ori$R_bym2)) {
  if (!is.null(solo) && !(R %in% solo)) next
  Ts <- ori$T[ori$R_bym2 == R]
  hechos <- file.exists(file.path(salidas, sprintf("pron_%d.bin", Ts)))
  if (all(hechos)) next
  aj <- ajustar(R)
  for (T in Ts) pronosticar(aj$post, T)
  write.table(cbind(anio = ori$anio[ori$T == R], aj$diag), ruta_diag, sep = ",", row.names = FALSE,
              col.names = !file.exists(ruta_diag), append = file.exists(ruta_diag))
  cat(sprintf("BYM2 R = %d: %d filas, ajuste %.0f s, muestreo %.0f s, %d origenes\n", R, aj$diag$filas,
              aj$diag$segundos_ajuste, aj$diag$segundos_muestreo, length(Ts)))
  flush.console()
}
cat("BYM2 listo\n")
