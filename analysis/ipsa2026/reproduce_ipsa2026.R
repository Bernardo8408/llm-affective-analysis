# IPSA 2026 — retrospective consolidation of recovered author scripts.
# AI-assisted assembly/documentation, 2026-11-30; NOT an original July 2026 script.
# Candidate reproduction, not yet executed in R. No calibration to paper targets.
# Sources: IPSA_v3.R (preparation, H1, batteries, H2/A1);
# Script_IPSA_corrigido.R and author-supplied .Rhistory (H2 and E-value).
# Usage in RStudio: Sys.setenv(IPSA_DATA_DIR="D:/DISSERTAÇÃO/IPSA")
#                  source("reproduce_ipsa2026.R", encoding="UTF-8")
# Or: Rscript reproduce_ipsa2026.R INPUT_DIRECTORY [OUTPUT_DIRECTORY]
# Input files are not included; original CSVs and original row order are required.
# No automatic package installation, source-data edits, or network operations.

local({
  pkgs <- c("readr", "dplyr", "lme4", "broom.mixed", "EValue")
  missing <- pkgs[!vapply(pkgs, requireNamespace, logical(1), quietly=TRUE)]
  if (length(missing)) stop("Install missing R packages first: ", paste(missing, collapse=", "))
  suppressPackageStartupMessages({
    library(readr)
    library(dplyr)
    library(lme4)
  })
  args <- if (interactive()) character() else commandArgs(trailingOnly=TRUE)
  data_dir <- if (length(args)>=1) args[1] else Sys.getenv("IPSA_DATA_DIR", unset=getwd())
  data_dir <- normalizePath(data_dir, mustWork=TRUE)
  out <- if (length(args)>=2) args[2] else Sys.getenv("IPSA_OUTPUT_DIR", unset=file.path(data_dir, "IPSA_replication_output"))
  dir.create(out, recursive=TRUE, showWarnings=FALSE)
  out <- normalizePath(out, mustWork=TRUE)
  inputs <- file.path(data_dir, c("analise_emocoes_chunks_raw.csv", "analise_frames_chunks_raw.csv", "base_dissertacao_completa_2026.csv"))
  if (!all(file.exists(inputs))) stop("Missing input(s): ", paste(inputs[!file.exists(inputs)], collapse=", "))
  write.csv(data.frame(file=basename(inputs), md5=unname(tools::md5sum(inputs))), file.path(out,"input_manifest.csv"), row.names=FALSE)
  writeLines(capture.output(sessionInfo()), file.path(out,"session_info.txt"))

  # Preparation: IPSA_v3.R lines 11–75, same first-record rule and left join.
  em_raw <- read_csv2(inputs[1], show_col_types=FALSE) %>% rename(raciocinio_llm_emocao=raciocinio_llm)
  fr_raw <- read_csv2(inputs[2], show_col_types=FALSE) %>% rename(raciocinio_llm_frame=raciocinio_llm)
  df_videos <- read_csv(inputs[3], show_col_types=FALSE)
  if (anyDuplicated(df_videos$id_video)) stop("Video metadata keys not unique; investigate source file.")
  db_em <- distinct(em_raw, id_video, chunk_id, .keep_all=TRUE)
  db_fr <- distinct(fr_raw, id_video, chunk_id, .keep_all=TRUE)
  db_final <- left_join(db_fr, db_em, by=c("id_video","chunk_id"))
  df_metadata <- df_videos %>% select(id_video, comentarios, visualizacoes, duracao_segundos, canal, vies_politico)
  db_h1_completa <- db_final %>% left_join(df_metadata, by="id_video") %>%
    arrange(id_video, chunk_id) %>% group_by(id_video) %>%
    mutate(lag1_desconfianca=lag(frame_desconfianca_epistemica, n=1),
           lag1_ameaca=lag(frame_ameaca_a_liberdade, n=1),
           lag1_vitimismo=lag(frame_vitimismo, n=1),
           lag1_religioso=lag(frame_religioso_moral, n=1),
           lag1_raiva=lag(emocao_raiva, n=1), lag1_medo=lag(emocao_medo, n=1),
           lag1_alegria=lag(emocao_alegria, n=1), lag1_nojo=lag(emocao_nojo, n=1)) %>% ungroup()
  db_h1_limpa <- db_h1_completa %>% filter(!is.na(canal), !is.na(lag1_desconfianca))

  # Same H2 aggregation, including na.rm=TRUE and duration standardization.
  db_h2_refinado <- db_h1_limpa %>% group_by(id_video) %>%
    summarize(canal=first(canal), comentarios=mean(comentarios,na.rm=TRUE),
              visualizacoes=mean(visualizacoes,na.rm=TRUE), vies_politico=first(vies_politico),
              duracao_segundos=mean(duracao_segundos,na.rm=TRUE),
              ocorr_raiva=sum(lag1_desconfianca*emocao_raiva,na.rm=TRUE),
              ocorr_bateria=sum(lag1_nojo*emocao_raiva,na.rm=TRUE),
              ocorr_nojo=sum((lag1_desconfianca+lag1_vitimismo)*emocao_nojo,na.rm=TRUE),
              ocorr_medo=sum(lag1_ameaca*emocao_medo,na.rm=TRUE),
              via_raiva=ifelse(ocorr_raiva>0,1,0), via_bateria=ifelse(ocorr_bateria>0,1,0),
              via_nojo=ifelse(ocorr_nojo>0,1,0), via_medo=ifelse(ocorr_medo>0,1,0)) %>%
    mutate(n_vias_eea=via_raiva+via_bateria+via_nojo+via_medo,
           duracao_segundos_z=scale(duracao_segundos)) %>% ungroup()
  db_h2_refinado$vies_politico <- factor(db_h2_refinado$vies_politico,
    levels=c("Indeterminado","Direita","Esquerda","Extrema-Direita"))
  gaps <- db_h1_completa %>% group_by(id_video) %>%
    mutate(gap=chunk_id-lag(chunk_id)) %>% ungroup()
  diagnostic <- data.frame(metric=c("raw_frame_rows","raw_emotion_rows","duplicate_frame_rows",
    "duplicate_emotion_rows","unmatched_frame_keys","deduplicated_join_rows","lag_filtered_rows",
    "lag_filtered_missing_anger","lag_filtered_videos","lag_filtered_channels","nonadjacent_lags",
    "H2_videos","H2_channels"),
    value=c(nrow(fr_raw),nrow(em_raw),nrow(fr_raw)-nrow(db_fr),nrow(em_raw)-nrow(db_em),
      nrow(anti_join(db_fr,db_em,by=c("id_video","chunk_id"))),nrow(db_final),nrow(db_h1_limpa),
      sum(is.na(db_h1_limpa$emocao_raiva)),n_distinct(db_h1_limpa$id_video),
      n_distinct(db_h1_limpa$canal),sum(gaps$gap>1,na.rm=TRUE),
      nrow(db_h2_refinado),n_distinct(db_h2_refinado$canal)))
  write.csv(diagnostic,file.path(out,"sample_diagnostics.csv"),row.names=FALSE)
  print(diagnostic)
  print(table(db_h2_refinado$vies_politico, useNA="ifany"))
  descriptives <- db_h2_refinado %>% summarize(
    mean_duration=mean(duracao_segundos), median_duration=median(duracao_segundos),
    mean_comments=mean(comentarios), median_comments=median(comentarios),
    sd_comments=sd(comentarios), min_comments=min(comentarios), max_comments=max(comentarios))
  if ("transcricao" %in% names(df_videos)) {
    descriptives$mean_transcript_characters <- mean(nchar(df_videos$transcricao[match(db_h2_refinado$id_video,df_videos$id_video)]),na.rm=TRUE)
  }
  write.csv(descriptives,file.path(out,"descriptives.csv"),row.names=FALSE)

  # All fits below are fixed by recovered source, never by expected results.
  # Model-level warnings/errors and diagnostics are retained instead of silently dropping failures.
  fits <- list()
  results <- list()
  diagnostics <- list()
  capture_fit <- function(id, expression, data, terms, irr=FALSE) {
    warnings <- character()
    err <- ""
    fit <- tryCatch(withCallingHandlers(force(expression), warning=function(w) {
      warnings <<- c(warnings, conditionMessage(w))
      invokeRestart("muffleWarning")
    }), error=function(e) {err <<- conditionMessage(e); NULL})
    if (is.null(fit)) {
      diagnostics[[id]] <<- data.frame(model=id,n=NA_integer_,videos=NA_integer_,channels=NA_integer_,
        singular=NA,optimizer=NA_character_,opt_code=NA_character_,convergence_messages=NA_character_,
        warnings=paste(warnings,collapse=" | "),error=err)
      message(id, ": ERROR: ",err)
      return(invisible(NULL))
    }
    fits[[id]] <<- fit
    mf <- model.frame(fit)
    used <- complete.cases(data[,all.vars(formula(fit)),drop=FALSE])
    nv <- if (sum(used)==nobs(fit)) n_distinct(data$id_video[used]) else NA_integer_
    opt <- fit@optinfo
    diagnostics[[id]] <<- data.frame(model=id,n=nobs(fit),videos=nv,channels=n_distinct(mf$canal),
      singular=isSingular(fit),optimizer=paste(opt$optimizer,collapse=";"),
      opt_code=paste(opt$conv$opt,collapse=";"),
      convergence_messages=paste(unlist(opt$conv$lme4$messages),collapse=" | "),
      warnings=paste(warnings,collapse=" | "),error="")
    tab <- tryCatch(broom.mixed::tidy(fit,effects="fixed",exponentiate=irr,conf.int=irr),
      error=function(e) {message(id,": extraction ERROR: ",conditionMessage(e)); NULL})
    if (!is.null(tab)) {
      if (!irr) {tab$conf.low <- NA_real_; tab$conf.high <- NA_real_}
      results[[id]] <<- tab %>% filter(term %in% terms) %>%
        transmute(model=id,term,estimate,std.error,conf.low,conf.high,p.value)
    } else {
      diagnostics[[id]]$error <<- "Coefficient extraction failed"
    }
    message(id, ": n=",nobs(fit))
    invisible(fit)
  }

  # H1: v3 lines 183–265; no lagged emotion controls in these final candidate fits.
  frames <- c("frame_desconfianca_epistemica","frame_ameaca_a_liberdade",
    "frame_vitimismo","frame_religioso_moral")
  lags <- c("lag1_desconfianca","lag1_ameaca","lag1_vitimismo","lag1_religioso")
  emotions <- c("raiva","medo","alegria","nojo")
  h1_control <- glmerControl(optimizer="bobyqa",optCtrl=list(maxfun=1e5))
  for (stage in c("T1","T2")) {
    terms <- if (stage=="T1") frames else lags
    for (emotion in emotions) {
      form <- as.formula(paste0("emocao_",emotion," ~ ",paste(terms,collapse=" + ")," + vies_politico + (1|canal)"))
      capture_fit(paste(stage,emotion,sep="_"),glmer(form,data=db_h1_limpa,family=binomial,
        control=h1_control),db_h1_limpa,terms)
    }
  }
  # v3 lines 270–317: two directional models for each emotional pair.
  for (pair in list(c("nojo","raiva"),c("raiva","nojo"),c("medo","raiva"),c("raiva","medo"))) {
    term <- paste0("lag1_",pair[1])
    form <- as.formula(paste0("emocao_",pair[2]," ~ ",term," + vies_politico + (1|canal)"))
    capture_fit(paste("battery",pair[1],pair[2],sep="_"),
      glmer(form,data=db_h1_limpa,family=binomial,control=h1_control),db_h1_limpa,term)
  }

  # H2: historical .Rhistory lines 290–352 and v3 lines 342–389.
  # Retain historical control arguments, including calc.derivs=FALSE and maxfun;
  # this does not assert convergence. nloptwrap may use maxeval rather than maxfun.
  nb_control <- glmerControl(optimizer="nloptwrap",calc.derivs=FALSE,optCtrl=list(maxfun=1e6))
  mod_h2_global <- capture_fit("T3",glmer.nb(
    as.integer(comentarios) ~ n_vias_eea + vies_politico + duracao_segundos_z +
      offset(log(visualizacoes+1)) + (1|canal),data=db_h2_refinado,control=nb_control),
    db_h2_refinado,c("n_vias_eea","duracao_segundos_z","vies_politicoDireita",
      "vies_politicoEsquerda","vies_politicoExtrema-Direita"),TRUE)
  groups <- c(Right="Direita",Left="Esquerda",FarRight="Extrema-Direita",NonPartisan="Indeterminado")
  for (g in names(groups)) {
    df_g <- filter(db_h2_refinado,vies_politico==groups[[g]])
    capture_fit(paste0("T4_",g),glmer.nb(as.integer(comentarios) ~ n_vias_eea +
      duracao_segundos_z + offset(log(visualizacoes+1)) + (1|canal),
      data=df_g,control=nb_control),df_g,"n_vias_eea",TRUE)
  }

  # H2b and A1: original video-level anger density, standardized within subgroup.
  # Rebuild missing df_ed_completo from historical history lines 386–390/398–402.
  make_density_data <- function(g) {
    db_h2_refinado %>% filter(vies_politico==g) %>%
      left_join(select(df_videos,id_video,emocao_raiva_densidade),by="id_video") %>%
      filter(!is.na(emocao_raiva_densidade)) %>%
      mutate(emocao_raiva_densidade_z=scale(emocao_raiva_densidade))
  }
  density_formula <- comentarios ~ emocao_raiva_densidade_z + via_medo + via_nojo +
    via_bateria + duracao_segundos_z + offset(log(visualizacoes+1)) + (1|canal)
  density_terms <- c("emocao_raiva_densidade_z","via_medo","via_nojo","via_bateria","duracao_segundos_z")
  df_ed_completo <- make_density_data("Extrema-Direita")
  # Two historical Table 5 candidates are reported independently. No automatic winner.
  capture_fit("T5_bobyqa",glmer.nb(density_formula,data=df_ed_completo,
    control=glmerControl(optimizer="bobyqa")),df_ed_completo,density_terms,TRUE)
  capture_fit("T5_nloptwrap",glmer.nb(density_formula,data=df_ed_completo,
    control=nb_control),df_ed_completo,density_terms,TRUE)
  for (g in c("Right","Left")) {
    df_g <- make_density_data(groups[[g]])
    capture_fit(paste0("A1_",g),glmer.nb(density_formula,data=df_g,control=nb_control),
      df_g,c("via_medo","via_nojo","via_bateria"),TRUE)
  }

  # E-value: original history lines 471–476, on the actual fitted global coefficient.
  if (!is.null(mod_h2_global)) {
    tryCatch({
      h2 <- broom.mixed::tidy(mod_h2_global,effects="fixed") %>% filter(term=="n_vias_eea")
      ev <- EValue::evalues.RR(est=exp(h2$estimate),lo=exp(h2$estimate-1.96*h2$std.error))
      writeLines(capture.output(print(ev)),file.path(out,"E_value.txt"))
    },error=function(e) writeLines(conditionMessage(e),file.path(out,"E_value_error.txt")))
  }

  # Fixed manuscript reference values, transcribed from PDF Tables 1–5/A1 and section 4.2.
  # These are only compared AFTER estimation. They are never inputs to model fitting.
  h1_ref <- function(id, terms, b, se, sig) data.frame(model=id,term=terms,
    ref_estimate=b,ref_se=se,ref_low=NA_real_,ref_high=NA_real_,ref_p=NA_real_,ref_sig=sig)
  nb_ref <- function(id,terms,b,lo,hi,p) data.frame(model=id,term=terms,ref_estimate=b,
    ref_se=NA_real_,ref_low=lo,ref_high=hi,ref_p=p,ref_sig=ifelse(p==0,"***",NA_character_))
  ref <- bind_rows(
    h1_ref("T1_raiva",frames,c(1.285,1.240,1.034,.041),c(.189,.136,.176,.224),c("***","***","***","ns")),
    h1_ref("T1_medo",frames,c(-.067,1.210,.543,.247),c(.092,.095,.094,.142),c("ns","***","***","ns")),
    h1_ref("T1_alegria",frames,c(.057,-.582,.061,.122),c(.092,.102,.095,.141),c("ns","***","ns","ns")),
    h1_ref("T1_nojo",frames,c(.561,.221,.202,.306),c(.090,.101,.094,.142),c("***","*","*","*")),
    h1_ref("T2_raiva",lags,c(.659,.437,.373,-.169),c(.148,.129,.146,.195),c("***","***","*","ns")),
    h1_ref("T2_medo",lags,c(.022,.644,.278,-.152),c(.088,.095,.092,.132),c("ns","***","**","ns")),
    h1_ref("T2_alegria",lags,c(.088,-.269,-.035,.363),c(.090,.103,.095,.137),c("ns","**","ns","**")),
    h1_ref("T2_nojo",lags,c(.297,.007,.280,.090),c(.090,.103,.094,.138),c("***","ns","**","ns")),
    h1_ref("battery_nojo_raiva","lag1_nojo",.832,.115,"***"),
    h1_ref("battery_raiva_nojo","lag1_raiva",.989,.124,"***"),
    h1_ref("battery_medo_raiva","lag1_medo",.225,.095,"*") %>% mutate(ref_p=.018),
    h1_ref("battery_raiva_medo","lag1_raiva",.571,.099,"***"),
    nb_ref("T3",c("n_vias_eea","duracao_segundos_z","vies_politicoDireita","vies_politicoEsquerda","vies_politicoExtrema-Direita"),
      c(1.056,.635,.861,.680,.766),c(1.011,.597,.628,.514,.600),c(1.105,.676,1.182,.898,.979),c(.015,0,.355,.007,.033)),
    nb_ref("T4_Right","n_vias_eea",1.242,1.098,1.404,0),
    nb_ref("T4_Left","n_vias_eea",1.131,1.022,1.252,.017),
    nb_ref("T4_FarRight","n_vias_eea",1.040,.978,1.106,.209),
    nb_ref("T4_NonPartisan","n_vias_eea",1.035,.924,1.159,.557),
    nb_ref("T5_bobyqa",density_terms,c(1.009,1.283,1.016,.920,.569),
      c(.941,1.057,.865,.772,.515),c(1.082,1.557,1.207,1.097,.629),c(.798,.012,.853,.355,0)),
    nb_ref("T5_nloptwrap",density_terms,c(1.009,1.283,1.016,.920,.569),
      c(.941,1.057,.865,.772,.515),c(1.082,1.557,1.207,1.097,.629),c(.798,.012,.853,.355,0)),
    nb_ref("A1_Right",c("via_medo","via_nojo","via_bateria"),c(1.572,1.332,1.125),
      c(1.072,.886,.793),c(2.305,2.002,1.594),c(.021,.169,.509)),
    nb_ref("A1_Left",c("via_medo","via_nojo","via_bateria"),c(1.273,1.299,.910),
      c(.968,.993,.665),c(1.674,1.701,1.246),c(.084,.057,.557))
  )
  actual <- if (length(results)) bind_rows(results) else data.frame(model=character(),term=character(),
    estimate=numeric(),std.error=numeric(),conf.low=numeric(),conf.high=numeric(),p.value=numeric())
  match_round <- function(a,b) is.na(b) | (!is.na(a) & abs(a-b)<.00050001)
  compare <- ref %>% left_join(actual,by=c("model","term")) %>%
    mutate(actual_sig=case_when(is.na(p.value)~NA_character_,p.value<.001~"***",
      p.value<.01~"**",p.value<.05~"*",TRUE~"ns"),
      estimate_match=match_round(estimate,ref_estimate),
      se_match=match_round(std.error,ref_se),
      ci_match=match_round(conf.low,ref_low)&match_round(conf.high,ref_high),
      p_match=case_when(is.na(ref_p)~TRUE,ref_p==0~!is.na(p.value)&p.value<.001,
        TRUE~match_round(p.value,ref_p)),
      sig_match=is.na(ref_sig)|(!is.na(actual_sig)&actual_sig==ref_sig),
      status=case_when(is.na(estimate)~"MISSING",estimate_match&se_match&ci_match&p_match&sig_match~"MATCH",TRUE~"DIFF"))
  write.csv(actual,file.path(out,"model_estimates.csv"),row.names=FALSE)
  write.csv(bind_rows(diagnostics),file.path(out,"model_diagnostics.csv"),row.names=FALSE)
  write.csv(compare,file.path(out,"comparison_to_paper.csv"),row.names=FALSE)
  writeLines(capture.output(sessionInfo()),file.path(out,"session_info.txt"))
  print(table(compare$model,compare$status))
  print(compare %>% filter(status!="MATCH") %>% select(model,term,ref_estimate,estimate,status))
  cat("\nOutputs: ",out,"\n",sep="")
  cat("MATCH means agreement at displayed precision only; not proof of convergence or validity.\n")
  cat("Review model_diagnostics.csv and all DIFF/MISSING rows. T5 candidates are not selected automatically.\n")
})
