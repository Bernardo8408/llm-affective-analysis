# ==============================================================================
# SCRIPT DEFINITIVO: DEDUPLICAÇÃO E H2 GLOBAL
# ==============================================================================
library(readr)
library(dplyr)
library(tidyr)
library(lme4)

setwd("C:/Users/berna/OneDrive/Área de Trabalho/DISSERTAÇÃO/IPSA")

# 1. Carregando e DEDUPLICANDO as bases brutas (A Mágica acontece aqui)
db_em <- read_csv2("analise_emocoes_chunks_raw.csv") %>% 
  rename(raciocinio_llm_emocao = raciocinio_llm) %>%
  distinct(id_video, chunk_id, .keep_all = TRUE) # Remove duplicatas da emoção

db_fr <- read_csv2("analise_frames_chunks_raw.csv") %>% 
  rename(raciocinio_llm_frame = raciocinio_llm) %>%
  distinct(id_video, chunk_id, .keep_all = TRUE) # Remove duplicatas dos frames

df_videos <- read_csv("base_dissertacao_completa_2026.csv")

# 2. O Join Seguro (1 para 1)
# Agora ele não vai dar aquele aviso vermelho de "many-to-many"
db_final <- left_join(db_fr, db_em, by = c("id_video", "chunk_id"))

# 3. Preparação dos Lags
df_metadata <- df_videos %>%
  dplyr::select(id_video, comentarios, visualizacoes, duracao_segundos, canal, vies_politico)

db_h1_completa <- db_final %>%
  left_join(df_metadata, by = "id_video") %>%
  arrange(id_video, chunk_id) %>%
  group_by(id_video) %>%
  mutate(
    lag1_desconfianca = lag(frame_desconfianca_epistemica, n = 1),
    lag1_ameaca       = lag(frame_ameaca_a_liberdade, n = 1),
    lag1_vitimismo    = lag(frame_vitimismo, n = 1),
    lag1_religioso    = lag(frame_religioso_moral, n = 1),
    lag1_raiva        = lag(emocao_raiva, n = 1),
    lag1_medo         = lag(emocao_medo, n = 1),
    lag1_alegria      = lag(emocao_alegria, n = 1),
    lag1_nojo         = lag(emocao_nojo, n = 1)
  ) %>%
  ungroup()

db_h1_limpa <- db_h1_completa %>%
  filter(!is.na(canal)) %>%
  filter(!is.na(lag1_desconfianca))

# 4. Agregação da H2
db_h2_refinado <- db_h1_limpa %>%
  group_by(id_video) %>%
  summarize(
    canal            = first(canal),
    comentarios      = mean(comentarios, na.rm = TRUE),
    visualizacoes    = mean(visualizacoes, na.rm = TRUE),
    vies_politico    = first(vies_politico),
    duracao_segundos = mean(duracao_segundos, na.rm = TRUE),
    ocorr_raiva      = sum(lag1_desconfianca * emocao_raiva,  na.rm = TRUE),
    ocorr_bateria    = sum(lag1_nojo * emocao_raiva,           na.rm = TRUE),
    ocorr_nojo       = sum((lag1_desconfianca + lag1_vitimismo) * emocao_nojo, na.rm = TRUE),
    ocorr_medo       = sum(lag1_ameaca * emocao_medo,          na.rm = TRUE),
    via_raiva        = ifelse(ocorr_raiva   > 0, 1, 0),
    via_bateria      = ifelse(ocorr_bateria > 0, 1, 0),
    via_nojo         = ifelse(ocorr_nojo    > 0, 1, 0),
    via_medo         = ifelse(ocorr_medo    > 0, 1, 0)
  ) %>%
  mutate(
    n_vias_eea       = via_raiva + via_bateria + via_nojo + via_medo,
    duracao_segundos_z = scale(duracao_segundos)
  ) %>%
  ungroup()

db_h2_refinado$vies_politico <- factor(db_h2_refinado$vies_politico,
                                       levels = c("Indeterminado", "Direita", "Esquerda", "Extrema-Direita"))

# 5. O Modelo Limpo
cat("\n=== CALCULANDO MODELO DEFINITIVO ===\n")
mod_teste <- glmer.nb(
  as.integer(comentarios) ~ n_vias_eea + vies_politico + duracao_segundos_z + offset(log(visualizacoes + 1)) + (1 | canal),
  data = db_h2_refinado,
  control = glmerControl(optimizer = "nloptwrap", calc.derivs = FALSE, optCtrl = list(maxfun = 1e6))
)

irr_vias <- exp(fixef(mod_teste)["n_vias_eea"])
cat("\n======================================================\n")
cat("A REALIDADE ESTATÍSTICA DA TESE:\n")
cat(sprintf("IRR PURO para n_vias_eea: %.4f\n", irr_vias))
cat("======================================================\n")

cat("\n=== TESTE DE RENDIMENTO INDIVIDUAL DAS VIAS (GLOBAL) ===\n")
mod_vias_individuais <- glmer.nb(
  as.integer(comentarios) ~ via_raiva + via_medo + via_nojo + via_bateria + vies_politico + duracao_segundos_z + offset(log(visualizacoes + 1)) + (1 | canal),
  data = db_h2_refinado,
  control = glmerControl(optimizer = "nloptwrap", calc.derivs = FALSE, optCtrl = list(maxfun = 1e6))
)

resultados_individuais <- tidy(mod_vias_individuais, exponentiate = TRUE, conf.int = TRUE) %>% 
  filter(term %in% c("via_raiva", "via_medo", "via_nojo", "via_bateria")) %>%
  select(term, estimate, p.value) %>%
  arrange(desc(estimate))

print(resultados_individuais)


cat("\n=== TESTE DE RENDIMENTO INDIVIDUAL DAS VIAS (GLOBAL) ===\n")
mod_vias_individuais <- glmer.nb(
  as.integer(comentarios) ~ via_raiva + via_medo + via_nojo + via_bateria + vies_politico + duracao_segundos_z + offset(log(visualizacoes + 1)) + (1 | canal),
  data = db_h2_refinado,
  control = glmerControl(optimizer = "nloptwrap", calc.derivs = FALSE, optCtrl = list(maxfun = 1e6))
)

resultados_individuais <- tidy(mod_vias_individuais, exponentiate = TRUE, conf.int = TRUE) %>% 
  filter(term %in% c("via_raiva", "via_medo", "via_nojo", "via_bateria")) %>%
  select(term, estimate, p.value) %>%
  arrange(desc(estimate))

print(resultados_individuais)

cat("\n=== TESTE DE RENDIMENTO DAS VIAS POR VIÉS POLÍTICO ===\n")

grupos <- c("Esquerda", "Indeterminado", "Direita", "Extrema-Direita")

resultados_vias_por_ideologia <- map_dfr(grupos, function(grupo) {
  df_g <- db_h2_refinado %>% filter(vies_politico == grupo)
  
  # Trava de segurança para grupos muito pequenos
  if (n_distinct(df_g$canal) < 3) return(NULL) 

  mod <- tryCatch({
    glmer.nb(
      as.integer(comentarios) ~ via_raiva + via_medo + via_nojo + via_bateria + 
        duracao_segundos_z + offset(log(visualizacoes + 1)) + (1 | canal),
      data    = df_g,
      control = glmerControl(optimizer = "nloptwrap", calc.derivs = FALSE, optCtrl = list(maxfun = 1e6))
    )
  }, error = function(e) return(NULL))

  if (is.null(mod)) return(NULL)
  
  # Extrair os IRRs e organizar
  tidy(mod, conf.int = TRUE, exponentiate = TRUE) %>%
    filter(term %in% c("via_raiva", "via_medo", "via_nojo", "via_bateria")) %>%
    mutate(
      grupo = grupo, 
      Significativo = ifelse(p.value < 0.05, "*", "ns")
    ) %>%
    select(grupo, term, estimate, p.value, Significativo)
})

# Mostrar a tabela final formatada, agrupada por ideologia e ordenada pelo maior efeito
resultados_vias_por_ideologia %>%
  arrange(grupo, desc(estimate)) %>%
  print(n = 20)


cat("\n=== TESTE DE SATURAÇÃO DE RAIVA (EXTREMA-DIREITA) ===\n")
teste_saturacao <- db_h1_limpa %>%
  filter(vies_politico == "Extrema-Direita") %>%
  group_by(id_video) %>%
  summarize(
    total_chunks = n(),
    chunks_com_raiva = sum(emocao_raiva, na.rm = TRUE),
    densidade_raiva = chunks_com_raiva / total_chunks
  )

# Mostrando os percentis exatos (Mediana, P75, P90)
quantis_raiva <- quantile(teste_saturacao$densidade_raiva, probs = c(0.5, 0.75, 0.90), na.rm = TRUE)
print(quantis_raiva)




cat("\n=== AUDITORIA DA TABELA 1 (H1 SINCRONA) ===\n")

# Contagem real de chunks e vídeos após deduplicação
n_chunks <- nrow(db_h1_limpa)
n_videos <- n_distinct(db_h1_limpa$id_video)
n_canais <- n_distinct(db_h1_limpa$canal)

cat(sprintf("Novo N: %d chunks, %d vídeos, %d canais\n\n", n_chunks, n_videos, n_canais))

# Variáveis preditoras (Frames)
frames <- c("frame_desconfianca_epistemica", "frame_ameaca_a_liberdade", 
            "frame_vitimismo", "frame_religioso_moral")

# Função para rodar e extrair os dados limpos
rodar_h1 <- function(emocao_alvo) {
  form <- as.formula(paste(emocao_alvo, "~", paste(frames, collapse = " + "), "+ vies_politico + (1|canal)"))
  
  mod <- glmer(form, data = db_h1_limpa, family = binomial, 
               control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 1e5)))
  
  tidy_mod <- broom.mixed::tidy(mod) %>%
    filter(term %in% frames) %>%
    select(term, estimate, std.error, p.value) %>%
    mutate(
      emocao = emocao_alvo,
      significancia = case_when(
        p.value < 0.001 ~ "***",
        p.value < 0.01 ~ "**",
        p.value < 0.05 ~ "*",
        TRUE ~ ""
      )
    )
  return(tidy_mod)
}

# Rodando para as 4 emoções da Tabela 1
res_raiva   <- rodar_h1("emocao_raiva")
res_medo    <- rodar_h1("emocao_medo")
res_alegria <- rodar_h1("emocao_alegria")
res_nojo    <- rodar_h1("emocao_nojo")

# Unindo e exibindo de forma fácil para copiar
tabela_1_atualizada <- bind_rows(res_raiva, res_medo, res_alegria, res_nojo) %>%
  mutate(Texto_Final = sprintf("%.3f%s (%.3f)", estimate, significancia, std.error)) %>%
  select(emocao, term, Texto_Final) %>%
  pivot_wider(names_from = emocao, values_from = Texto_Final)

print(tabela_1_atualizada)



cat("\n=== AUDITORIA DA TABELA 2 (H1 SEQUENCIAL: t-1 -> t) ===\n")

# Variáveis preditoras (Frames defasados no tempo t-1)
lags <- c("lag1_desconfianca", "lag1_ameaca", "lag1_vitimismo", "lag1_religioso")

# Função para rodar e extrair os dados limpos
rodar_h1_lag <- function(emocao_alvo) {
  # Montando a fórmula: emocao (t) ~ lags (t-1) + vies_politico + (1|canal)
  form <- as.formula(paste(emocao_alvo, "~", paste(lags, collapse = " + "), "+ vies_politico + (1|canal)"))
  
  mod <- glmer(form, data = db_h1_limpa, family = binomial, 
               control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 1e5)))
  
  tidy_mod <- broom.mixed::tidy(mod) %>%
    filter(term %in% lags) %>%
    select(term, estimate, std.error, p.value) %>%
    mutate(
      emocao = emocao_alvo,
      significancia = case_when(
        p.value < 0.001 ~ "***",
        p.value < 0.01 ~ "**",
        p.value < 0.05 ~ "*",
        TRUE ~ ""
      )
    )
  return(tidy_mod)
}

# Rodando para as 4 emoções sequenciais
res_raiva_lag   <- rodar_h1_lag("emocao_raiva")
res_medo_lag    <- rodar_h1_lag("emocao_medo")
res_alegria_lag <- rodar_h1_lag("emocao_alegria")
res_nojo_lag    <- rodar_h1_lag("emocao_nojo")

# Unindo e formatando para o Word
tabela_2_atualizada <- bind_rows(res_raiva_lag, res_medo_lag, res_alegria_lag, res_nojo_lag) %>%
  mutate(Texto_Final = sprintf("%.3f%s (%.3f)", estimate, significancia, std.error)) %>%
  select(emocao, term, Texto_Final) %>%
  pivot_wider(names_from = emocao, values_from = Texto_Final)

print(tabela_2_atualizada)




cat("\n=== AUDITORIA DA BATERIA MORAL (BIDIRECIONAL) ===\n")

# Modelo 1: Nojo (t-1) -> Raiva (t)
mod_nojo_raiva <- glmer(emocao_raiva ~ lag1_nojo + vies_politico + (1|canal), 
                        data = db_h1_limpa, family = binomial,
                        control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 1e5)))

# Modelo 2: Raiva (t-1) -> Nojo (t)
mod_raiva_nojo <- glmer(emocao_nojo ~ lag1_raiva + vies_politico + (1|canal), 
                        data = db_h1_limpa, family = binomial,
                        control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 1e5)))

# Formatação dos resultados
res_loop <- bind_rows(
  broom.mixed::tidy(mod_nojo_raiva) %>% filter(term == "lag1_nojo") %>% mutate(direcao = "Nojo(t-1) -> Raiva(t)"),
  broom.mixed::tidy(mod_raiva_nojo) %>% filter(term == "lag1_raiva") %>% mutate(direcao = "Raiva(t-1) -> Nojo(t)")
) %>%
  mutate(Texto_Final = sprintf("β=%.3f, SE=%.3f, p%s", 
                               estimate, std.error, 
                               ifelse(p.value < 0.001, "<.001", sprintf("=%.3f", p.value)))) %>%
  select(direcao, Texto_Final)

print(res_loop)


cat("\n=== TESTE DA BATERIA ALTERNATIVA (MEDO E RAIVA) ===\n")

# Modelo 1: Medo (t-1) -> Raiva (t)
mod_medo_raiva <- glmer(emocao_raiva ~ lag1_medo + vies_politico + (1|canal), 
                        data = db_h1_limpa, family = binomial,
                        control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 1e5)))

# Modelo 2: Raiva (t-1) -> Medo (t)
mod_raiva_medo <- glmer(emocao_medo ~ lag1_raiva + vies_politico + (1|canal), 
                        data = db_h1_limpa, family = binomial,
                        control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 1e5)))

# Formatação dos resultados
res_loop_medo <- bind_rows(
  broom.mixed::tidy(mod_medo_raiva) %>% filter(term == "lag1_medo") %>% mutate(direcao = "Medo(t-1) -> Raiva(t)"),
  broom.mixed::tidy(mod_raiva_medo) %>% filter(term == "lag1_raiva") %>% mutate(direcao = "Raiva(t-1) -> Medo(t)")
) %>%
  mutate(Texto_Final = sprintf("β=%.3f, SE=%.3f, p%s", 
                               estimate, std.error, 
                               ifelse(p.value < 0.001, "<.001", sprintf("=%.3f", p.value)))) %>%
  select(direcao, Texto_Final)

print(res_loop_medo)


cat("\n=== AUDITORIA DA TABELA 3 (H2 GLOBAL) ===\n")

# Extraindo os IRRs, Intervalos de Confiança e P-valores do modelo Global
# Substitua 'mod_h2_global' pelo nome do objeto do seu modelo glmer.nb
tabela_3_atualizada <- broom.mixed::tidy(mod_h2_global, exponentiate = TRUE, conf.int = TRUE) %>%
  filter(effect == "fixed" & term != "(Intercept)") %>%
  mutate(
    IRR = sprintf("%.3f", estimate),
    CI = sprintf("[%0.3f – %0.3f]", conf.low, conf.high),
    p_formatado = case_when(
      p.value < 0.001 ~ "<.001 ***",
      p.value < 0.01 ~ sprintf(".%03.0f **", p.value * 1000),
      p.value < 0.05 ~ sprintf(".%03.0f *", p.value * 1000),
      TRUE ~ sprintf(".%03.0f", p.value * 1000)
    )
  ) %>%
  select(Variable = term, IRR, CI, p = p_formatado)

print(tabela_3_atualizada)



cat("\n=== AUDITORIA DA TABELA 4 (H2 ESTRATIFICADA: ÍNDICE AGREGADO) ===\n")

grupos <- c("Direita", "Esquerda", "Extrema-Direita", "Indeterminado")

resultados_estratificados <- map_dfr(grupos, function(grupo) {
  df_g <- db_h2_refinado %>% filter(vies_politico == grupo)
  n_vid <- n_distinct(df_g$id_video)
  
  mod <- tryCatch({
    glmer.nb(
      as.integer(comentarios) ~ n_vias_eea + duracao_segundos_z + offset(log(visualizacoes + 1)) + (1 | canal),
      data    = df_g,
      control = glmerControl(optimizer = "nloptwrap", calc.derivs = FALSE, optCtrl = list(maxfun = 1e6))
    )
  }, error = function(e) return(NULL))
  
  if (is.null(mod)) return(NULL)
  
  broom.mixed::tidy(mod, conf.int = TRUE, exponentiate = TRUE) %>%
    filter(term == "n_vias_eea") %>%
    mutate(
      Group = grupo,
      `N Videos` = n_vid,
      IRR = estimate,
      Delta = (estimate - 1) * 100,
      CI_low = conf.low,
      CI_high = conf.high,
      p_val = p.value
    ) %>%
    select(Group, `N Videos`, IRR, Delta, CI_low, CI_high, p_val)
})

# Formatando a saída perfeitamente para colar no Word
tabela_4_atualizada <- resultados_estratificados %>%
  mutate(
    IRR = sprintf("%.3f", IRR),
    `Δ%` = sprintf("%+.1f%%", Delta),
    `95% CI` = sprintf("[%0.3f – %0.3f]", CI_low, CI_high),
    p = case_when(
      p_val < 0.001 ~ "<.001 ***",
      p_val < 0.01 ~ sprintf(".%03.0f **", p_val * 1000),
      p_val < 0.05 ~ sprintf(".%03.0f *", p_val * 1000),
      TRUE ~ sprintf(".%03.0f ns", p_val * 1000)
    )
  ) %>%
  select(Group, `N Videos`, IRR, `Δ%`, `95% CI`, p)

print(tabela_4_atualizada)


cat("\n=== H2b ROBUSTO: FORÇANDO CONVERGÊNCIA ===\n")

# Rodando o modelo com otimizador nloptwrap e limites expandidos
mod_h2b_robusto <- glmer.nb(
  comentarios ~ emocao_raiva_densidade_z + via_medo + via_nojo + via_bateria +
    duracao_segundos_z + offset(log(visualizacoes + 1)) + (1 | canal),
  data    = df_ed_completo,
  control = glmerControl(
    optimizer = "nloptwrap", 
    calc.derivs = FALSE, 
    optCtrl = list(maxfun = 1e6)
  )
)

# Extraindo a Tabela 5
tabela_5_atualizada <- broom.mixed::tidy(mod_h2b_robusto, conf.int = TRUE, exponentiate = TRUE) %>%
  filter(effect == "fixed" & term != "(Intercept)") %>%
  mutate(
    IRR = sprintf("%.3f", estimate),
    CI = sprintf("[%0.3f – %0.3f]", conf.low, conf.high),
    p_formatado = case_when(
      p.value < 0.001 ~ "<.001 ***",
      p.value < 0.01 ~ sprintf(".%03.0f **", p.value * 1000),
      p.value < 0.05 ~ sprintf(".%03.0f *", p.value * 1000),
      TRUE ~ sprintf(".%03.0f ns", p.value * 1000)
    )
  ) %>%
  select(Variable = term, IRR, CI, p = p_formatado)

print(tabela_5_atualizada)







cat("\n=== TABELA 6: VIAS ISOLADAS PARA DIREITA E ESQUERDA ===\n")

# Modelo para a Direita
df_direita <- db_h2_refinado %>% filter(vies_politico == "Direita") %>%
  left_join(df_videos %>% select(id_video, emocao_raiva_densidade), by = "id_video") %>%
  filter(!is.na(emocao_raiva_densidade)) %>%
  mutate(emocao_raiva_densidade_z = scale(emocao_raiva_densidade))

mod_direita <- glmer.nb(
  comentarios ~ emocao_raiva_densidade_z + via_medo + via_nojo + via_bateria + duracao_segundos_z + offset(log(visualizacoes + 1)) + (1 | canal),
  data = df_direita, control = glmerControl(optimizer = "nloptwrap", calc.derivs = FALSE, optCtrl = list(maxfun = 1e6))
)

# Modelo para a Esquerda
df_esquerda <- db_h2_refinado %>% filter(vies_politico == "Esquerda") %>%
  left_join(df_videos %>% select(id_video, emocao_raiva_densidade), by = "id_video") %>%
  filter(!is.na(emocao_raiva_densidade)) %>%
  mutate(emocao_raiva_densidade_z = scale(emocao_raiva_densidade))

mod_esquerda <- glmer.nb(
  comentarios ~ emocao_raiva_densidade_z + via_medo + via_nojo + via_bateria + duracao_segundos_z + offset(log(visualizacoes + 1)) + (1 | canal),
  data = df_esquerda, control = glmerControl(optimizer = "nloptwrap", calc.derivs = FALSE, optCtrl = list(maxfun = 1e6))
)

# Mostrando apenas os coeficientes das Vias para ambos
tidy_dir <- broom.mixed::tidy(mod_direita, exponentiate = T) %>% filter(term %in% c("via_medo", "via_nojo", "via_bateria")) %>% mutate(Grupo = "Direita")
tidy_esq <- broom.mixed::tidy(mod_esquerda, exponentiate = T) %>% filter(term %in% c("via_medo", "via_nojo", "via_bateria")) %>% mutate(Grupo = "Esquerda")
print(bind_rows(tidy_dir, tidy_esq) %>% select(Grupo, term, estimate, p.value))
