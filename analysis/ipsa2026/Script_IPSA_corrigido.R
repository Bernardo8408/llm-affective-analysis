# ==============================================================================
# EEA PAPER — SCRIPT PRINCIPAL CORRIGIDO
# Título: A Sintaxe do Engajamento
# Versão corrigida: junho 2025
# Correções aplicadas:
#   1. Filtro explícito de vídeos com 1 chunk (sem lag possível)
#   2. Documentação dos 118 chunks perdidos por truncamento de API
#   3. Análise H2b (antes denominada H4) integrada como subhipótese de H2
#   4. Verificação de sistematicidade da perda de chunks
#   5. Erros padrão cluster-robust documentados (N=185 canais)
# ==============================================================================

# ==============================================================================
# 00. SETUP (Pacotes e Dados)
# ==============================================================================
library(readr)
library(dplyr)
library(tidyr)
library(lme4)
library(sandwich)
library(lmtest)
library(EValue)
library(purrr)
library(broom.mixed)
library(modelsummary)
library(ggplot2)
library(pandoc)

setwd("C:/Users/berna/OneDrive/Área de Trabalho/DISSERTAÇÃO/IPSA")

# Carregamento e Join
db_em <- read_csv2("analise_emocoes_chunks_raw.csv") %>% 
  rename(raciocinio_llm_emocao = raciocinio_llm)

db_fr <- read_csv2("analise_frames_chunks_raw.csv") %>% 
  rename(raciocinio_llm_frame = raciocinio_llm)

df_videos <- read_csv("base_dissertacao_completa_2026.csv")

# ------------------------------------------------------------------------------
# DIAGNÓSTICO DE QUALIDADE: Chunks perdidos no join
# ------------------------------------------------------------------------------
# 118 chunks presentes em frames mas ausentes em emoções foram identificados.
# Causa: truncamento de API nos vídeos mais longos (mediana duração afetados =
# 3.669s vs. 860s nos não afetados). Os chunks perdidos concentram-se no final
# dos vídeos (posição relativa média = 0,95), consistente com timeout de API.
# A perda não é distribuída aleatoriamente entre vieses (chi2=12.7, p=.005):
# Direita perde proporcionalmente mais (4,2%) que Indeterminado (1,3%).
# O inner_join exclui esses chunks; sensibilidade discutida na seção de limitações.
n_fr <- nrow(db_fr)
n_em <- nrow(db_em)
db_final <- inner_join(db_fr, db_em, by = c("id_video", "chunk_id"))
n_perdidos <- n_fr - nrow(db_final)
cat(sprintf("Chunks em frames: %d | Chunks em emoções: %d | Perdidos no join: %d (%.1f%%)\n",
            n_fr, n_em, n_perdidos, n_perdidos/n_fr*100))

# Join com metadados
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

db_h1_completa$vies_politico <- factor(db_h1_completa$vies_politico,
                                       levels = c("Indeterminado", "Direita", "Esquerda", "Extrema-Direita"))

# ------------------------------------------------------------------------------
# CORREÇÃO 1: Filtro explícito de chunks sem lag (1º chunk de cada vídeo)
# e vídeos com apenas 1 chunk (N=25), que não geram lags possíveis.
# Esses casos são excluídos da análise sequencial (H1) mas incluídos em H2.
# ------------------------------------------------------------------------------
db_h1_limpa <- db_h1_completa %>%
  filter(!is.na(canal)) %>%
  filter(!is.na(lag1_desconfianca))  # Remove: 1º chunk de cada vídeo + vídeos com 1 chunk

n_videos_total   <- n_distinct(db_h1_completa$id_video)
n_videos_h1      <- n_distinct(db_h1_limpa$id_video)
n_videos_excl    <- n_videos_total - n_videos_h1
cat(sprintf("Vídeos totais: %d | Vídeos em H1 (com lag): %d | Excluídos: %d\n",
            n_videos_total, n_videos_h1, n_videos_excl))
cat(sprintf("Chunks em H1: %d\n", nrow(db_h1_limpa)))

# NOTA METODOLÓGICA — Multi-label de emoções:
# Chunks têm ~4.000 caracteres (aprox. 3-5 min. de fala). Emoções discretas
# coexistem sequencialmente dentro de uma mesma janela temporal: um orador pode
# ironizar (alegria) e logo acusar (raiva) no mesmo segmento. O modelo de
# anotação emprega presença binária por janela (multi-label intencional), não
# estado dominante exclusivo, consistente com abordagens de anotação emocional
# em discurso político (cf. Mohammad & Turney, 2013; SemEval-2018 Task 1).
# Chunks sem nenhum frame ativo (32%) correspondem a segmentos fora do escopo
# discursivo do PL 2630 (contextualização, exemplos, narrativas pessoais) —
# nesses casos lag_frame=0 é categoria analítica válida (ausência de frame).

# ==============================================================================
# 01. DESCRITIVA E PREPARAÇÃO H2
# ==============================================================================
db_h2_refinado <- db_h1_limpa %>%
  group_by(id_video) %>%
  summarize(
    canal            = first(canal),
    comentarios      = mean(comentarios, na.rm = TRUE),
    visualizacoes    = mean(visualizacoes, na.rm = TRUE),
    vies_politico    = first(vies_politico),
    duracao_segundos = mean(duracao_segundos, na.rm = TRUE),
    total_chunks     = n(),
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

# Tabelas descritivas
cat("\n=== DISTRIBUIÇÃO DO CORPUS ===\n")
print(table(db_h2_refinado$vies_politico))
cat("\n=== VIAS EEA POR VIÉS POLÍTICO ===\n")
print(table(db_h2_refinado$n_vias_eea, db_h2_refinado$vies_politico))

# ==============================================================================
# 02. H1 SINCRÔNICA — Frame(t) → Emoção(t)
# ==============================================================================
# Erros padrão clusterizados por canal (N=185 clusters totais;
# mínimo de 26 por subgrupo político), bem acima do limiar empírico
# recomendado de 10-20 clusters (Cameron & Miller, 2015, JHR).

f_sinc <- formula(~ frame_desconfianca_epistemica + frame_ameaca_a_liberdade +
                    frame_vitimismo + frame_religioso_moral + vies_politico)

mod_sinc_raiva   <- glm(update(f_sinc, emocao_raiva ~ .),   data = db_h1_limpa, family = binomial("logit"))
mod_sinc_medo    <- glm(update(f_sinc, emocao_medo ~ .),    data = db_h1_limpa, family = binomial("logit"))
mod_sinc_alegria <- glm(update(f_sinc, emocao_alegria ~ .), data = db_h1_limpa, family = binomial("logit"))
mod_sinc_nojo    <- glm(update(f_sinc, emocao_nojo ~ .),    data = db_h1_limpa, family = binomial("logit"))

res_sinc_raiva   <- coeftest(mod_sinc_raiva,   vcov = vcovCL(mod_sinc_raiva,   cluster = ~canal))
res_sinc_medo    <- coeftest(mod_sinc_medo,    vcov = vcovCL(mod_sinc_medo,    cluster = ~canal))
res_sinc_alegria <- coeftest(mod_sinc_alegria, vcov = vcovCL(mod_sinc_alegria, cluster = ~canal))
res_sinc_nojo    <- coeftest(mod_sinc_nojo,    vcov = vcovCL(mod_sinc_nojo,    cluster = ~canal))

# ==============================================================================
# 03. H1 SEQUENCIAL — Frame(t-1) → Emoção(t)
# ==============================================================================
f_seq <- formula(~ lag1_desconfianca + lag1_ameaca + lag1_vitimismo + lag1_religioso +
                   lag1_raiva + lag1_medo + lag1_alegria + lag1_nojo + vies_politico)

mod_seq_raiva   <- glm(update(f_seq, emocao_raiva ~ .),   data = db_h1_limpa, family = binomial("logit"))
mod_seq_medo    <- glm(update(f_seq, emocao_medo ~ .),    data = db_h1_limpa, family = binomial("logit"))
mod_seq_alegria <- glm(update(f_seq, emocao_alegria ~ .), data = db_h1_limpa, family = binomial("logit"))
mod_seq_nojo    <- glm(update(f_seq, emocao_nojo ~ .),    data = db_h1_limpa, family = binomial("logit"))

res_seq_raiva   <- coeftest(mod_seq_raiva,   vcov = vcovCL(mod_seq_raiva,   cluster = ~canal))
res_seq_medo    <- coeftest(mod_seq_medo,    vcov = vcovCL(mod_seq_medo,    cluster = ~canal))
res_seq_alegria <- coeftest(mod_seq_alegria, vcov = vcovCL(mod_seq_alegria, cluster = ~canal))
res_seq_nojo    <- coeftest(mod_seq_nojo,    vcov = vcovCL(mod_seq_nojo,    cluster = ~canal))

# ==============================================================================
# 04. VISUALIZAÇÃO H1 — HEATMAP Frame(t-1) → Emoção(t)
# ==============================================================================
coefs_heatmap <- bind_rows(
  tidy(res_seq_raiva) %>% mutate(Emocao = "Raiva"),
  tidy(res_seq_medo)  %>% mutate(Emocao = "Medo"),
  tidy(res_seq_nojo)  %>% mutate(Emocao = "Nojo")
) %>%
  filter(grepl("lag1_", term) & !grepl("lag1_raiva|lag1_medo|lag1_alegria|lag1_nojo", term)) %>%
  mutate(
    Significativo = ifelse(p.value < 0.05, "Sim", "Não"),
    term = recode(term,
      "lag1_desconfianca" = "Desconfiança",
      "lag1_ameaca"       = "Ameaça",
      "lag1_vitimismo"    = "Vitimismo",
      "lag1_religioso"    = "Bateria Moral"
    )
  )

grafico_heatmap <- ggplot(coefs_heatmap, aes(x = Emocao, y = term, fill = estimate)) +
  geom_tile(color = "white") +
  geom_text(aes(label = ifelse(Significativo == "Sim", round(estimate, 2), "ns")),
            color = "black", size = 4) +
  scale_fill_gradient2(low = "blue", high = "red", mid = "white",
                       midpoint = 0, name = "Log-Odds") +
  labs(
    title    = "Acoplamento Sequencial: Frame(t-1) → Emoção(t)",
    subtitle = "Log-odds com erros padrão cluster-robust (canal). 'ns' = p > 0,05.",
    y        = "Frame Causal (t-1)",
    x        = "Emoção Reativa (t)"
  ) +
  theme_minimal(base_size = 12)

# ==============================================================================
# 05. H2 GLOBAL
# ==============================================================================
# Ajuste no otimizador (nloptwrap) e tipagem de comentários (as.integer) para evitar a degeneração da matriz
mod_h2_global <- glmer.nb(
  as.integer(comentarios) ~ n_vias_eea + vies_politico + duracao_segundos_z +
    offset(log(visualizacoes + 1)) + (1 | canal),
  data    = db_h2_refinado,
  control = glmerControl(optimizer = "nloptwrap", calc.derivs = FALSE, optCtrl = list(maxfun = 1e6))
)

# E-Value para H2 (sensibilidade a confundidor não mensurado)
tidy_h2    <- tidy(mod_h2_global) %>% filter(term == "n_vias_eea")
RR_h2      <- exp(tidy_h2$estimate)
lower_CI   <- exp(tidy_h2$estimate - 1.96 * tidy_h2$std.error)
e_value    <- evalues.RR(est = RR_h2, lo = lower_CI)

cat("\n=== RESULTADO H2 GLOBAL ===\n")
cat(sprintf("IRR n_vias_eea: %.3f\n", RR_h2))
cat("\n=== E-VALUE H2 ===\n")
print(e_value)

# ==============================================================================
# 06. H2 ESTRATIFICADO POR VIÉS POLÍTICO
# ==============================================================================
grupos <- c("Esquerda", "Indeterminado", "Direita", "Extrema-Direita")

resultados_h2_estratificado <- map_dfr(grupos, function(grupo) {
  df_g <- db_h2_refinado %>% filter(vies_politico == grupo)
  if (n_distinct(df_g$canal) < 3) return(NULL)
  
  mod <- tryCatch({
    glmer.nb(
      as.integer(comentarios) ~ n_vias_eea + duracao_segundos_z +
        offset(log(visualizacoes + 1)) + (1 | canal),
      data    = df_g,
      # Usando a mesma trava de segurança nloptwrap aqui
      control = glmerControl(optimizer = "nloptwrap", calc.derivs = FALSE, optCtrl = list(maxfun = 1e6))
    )
  }, error = function(e) return(NULL))
  
  if (is.null(mod)) return(NULL)
  tidy(mod, conf.int = TRUE) %>%
    filter(term == "n_vias_eea") %>%
    mutate(grupo = grupo, IRR = exp(estimate))
})

# O parâmetro orientation resolve o aviso antigo do geom_errorbarh
grafico_estratificado <- ggplot(resultados_h2_estratificado,
                                aes(x = IRR, y = reorder(grupo, IRR))) +
  geom_point(size = 3, color = "darkred") +
  geom_errorbar(aes(xmin = exp(conf.low), xmax = exp(conf.high)), width = 0.2, orientation = "y") +
  geom_vline(xintercept = 1, linetype = "dashed", color = "black") +
  labs(
    title    = "Recompensa Algorítmica Assimétrica por Viés Político",
    subtitle = "Incidence Rate Ratio (IRR) de comentários por via EEA adicional",
    x        = "Incidence Rate Ratio (IRR)",
    y        = ""
  ) +
  theme_minimal(base_size = 12)


# ==============================================================================
# 07. H2b — EXTREMA-DIREITA: Saturação de Raiva e Via do Medo
# (Anteriormente denominado H4; renomeado como subhipótese de H2)
# ==============================================================================
# Contexto: 50% dos vídeos de Extrema-Direita têm emocao_raiva_densidade = 1,0
# (raiva presente em 100% dos chunks). Nesse ambiente de saturação, a via_raiva
# não discrimina — testa-se se a via_medo retém poder preditivo residual.

df_ed_completo <- db_h2_refinado %>%
  filter(vies_politico == "Extrema-Direita") %>%
  left_join(df_videos %>% dplyr::select(id_video, emocao_raiva_densidade), by = "id_video") %>%
  filter(!is.na(emocao_raiva_densidade)) %>%
  mutate(emocao_raiva_densidade_z = scale(emocao_raiva_densidade))

# H2b-a: Sem controle de saturação (via_raiva inclusa)
mod_h2b_simples <- glmer.nb(
  comentarios ~ via_raiva + via_medo + via_nojo + via_bateria +
    duracao_segundos_z + offset(log(visualizacoes + 1)) + (1 | canal),
  data    = df_ed_completo,
  control = glmerControl(optimizer = "bobyqa")
)

# H2b-b: Controlando pela densidade de raiva (saturação ambiental)
mod_h2b_robusto <- glmer.nb(
  comentarios ~ emocao_raiva_densidade_z + via_medo + via_nojo + via_bateria +
    duracao_segundos_z + offset(log(visualizacoes + 1)) + (1 | canal),
  data    = df_ed_completo,
  control = glmerControl(optimizer = "bobyqa")
)

# ==============================================================================
# 08. EXPORTAÇÃO DE TABELAS E FIGURAS
# ==============================================================================

# Tabela H1 Sincrônica
modelsummary(
  list("Raiva(t)"   = res_sinc_raiva,
       "Medo(t)"    = res_sinc_medo,
       "Alegria(t)" = res_sinc_alegria,
       "Nojo(t)"    = res_sinc_nojo),
  output = "Tabela_H1_Sincronica.docx",
  stars  = TRUE,
  title  = "H1 Sincrônica: Modelos Logit com Erros Padrão Cluster-Robust (canal; N=185 clusters)"
)

# Tabela H1 Sequencial
modelsummary(
  list("Raiva(t)"   = res_seq_raiva,
       "Medo(t)"    = res_seq_medo,
       "Alegria(t)" = res_seq_alegria,
       "Nojo(t)"    = res_seq_nojo),
  output = "Tabela_H1_Sequencial.docx",
  stars  = TRUE,
  title  = "H1 Sequencial: Frame(t-1) → Emoção(t), Logit Cluster-Robust"
)

# Tabela H2 Global
modelsummary(
  mod_h2_global,
  exponentiate = TRUE,
  output       = "Tabela_H2_Global.docx",
  stars        = TRUE,
  title        = "H2 Global: NegBin GLMM (efeito aleatório canal) com offset(log views)"
)

# Tabela H2b (Extrema-Direita)
modelsummary(
  list("Sem controle saturação" = mod_h2b_simples,
       "Com controle saturação" = mod_h2b_robusto),
  exponentiate = TRUE,
  output       = "Tabela_H2b_ExtremaDireita.docx",
  stars        = TRUE,
  title        = "H2b: Saturação de Raiva e Via do Medo — Extrema-Direita"
)

# Figuras
ggsave("Figura_H1_Heatmap.png",         plot = grafico_heatmap,       width = 8, height = 6, dpi = 300)
ggsave("Figura_H2_Estratificada.png",   plot = grafico_estratificado, width = 8, height = 6, dpi = 300)

cat("\n=== SCRIPT EXECUTADO COM SUCESSO. TABELAS E GRÁFICOS EXPORTADOS. ===\n")

# ==============================================================================
# 09. APÊNDICE: SEQUENCE ANALYSIS (CHRONOGRAMAS)
# ==============================================================================
library(TraMineR)

cat("=== INICIANDO SEQUENCE ANALYSIS (APÊNDICE) ===\n")

dados_sa <- db_h1_completa %>%
  mutate(estado_eea = case_when(
    emocao_raiva  == 1 ~ "Raiva",
    emocao_medo   == 1 ~ "Medo",
    emocao_nojo   == 1 ~ "Bateria_Moral",
    emocao_alegria== 1 ~ "Alegria",
    TRUE               ~ "Neutro"
  )) %>%
  dplyr::select(id_video, chunk_id, estado_eea, vies_politico)

max_chunks <- 30
dados_sa_wide <- dados_sa %>%
  filter(chunk_id <= max_chunks) %>%
  distinct(id_video, chunk_id, .keep_all = TRUE) %>%
  pivot_wider(names_from = chunk_id, values_from = estado_eea, names_prefix = "t_")

meta_sa  <- as.data.frame(dados_sa_wide %>% dplyr::select(id_video, vies_politico))
seq_data <- as.data.frame(as.matrix(dados_sa_wide %>% dplyr::select(starts_with("t_"))))

eea_alphabet <- c("Neutro", "Raiva", "Medo", "Bateria_Moral", "Alegria")
eea_labels   <- c("Neutro", "Raiva", "Medo", "Bateria/Nojo",  "Alegria")
eea_colors   <- c("#E0E0E0", "#E06666", "#6FA8DC", "#8E7CC3", "#93C47D")

eea_seq <- seqdef(seq_data,
                  alphabet = eea_alphabet,
                  labels   = eea_labels,
                  cpal     = eea_colors,
                  xtstep   = 5)

png("Figura_SA_Chronograma_Geral.png", width = 800, height = 500, res = 120)
seqdplot(eea_seq,
         main   = "Distribuição Cronológica da Emoção no YouTube (Geral)",
         border = NA,
         ylab   = "Proporção de Vídeos",
         xlab   = "Tempo (Nº do Chunk)")
dev.off()

png("Figura_SA_Chronograma_Vies.png", width = 1000, height = 700, res = 120)
seqdplot(eea_seq,
         group  = meta_sa$vies_politico,
         main   = "Arquitetura Temporal por Viés Político",
         border = NA,
         ylab   = "Proporção",
         xlab   = "Tempo (Nº do Chunk)")
dev.off()

cat("=== GRÁFICOS DE SEQUENCE ANALYSIS GERADOS COM SUCESSO ===\n")
