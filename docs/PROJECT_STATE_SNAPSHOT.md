# Snapshot de Estado — Paper 2 (SUS Amputations Bahia Spatial XAI)
Data: 18/12/2026 | Pré-registro OSF: https://osf.io/67wn2 (CC-BY 4.0) | Paper 1 DOI: 10.5281/zenodo.25366555

## Artefatos Congelados
- `data/processed/bahia_417_master.csv` (N=417, 0 ausentes, 31.445 AIH 2015-2024 | 34.649 AIH 2015-2025)
- `data/processed/bahia_417_malha.gpkg` (Malha IBGE Malhas v3 + 10 Regiões Intermediárias, offline-first)
- `data/processed/SHA256SUMS.txt` | `requirements-lock.txt` | `docs/DEVIATIONS_LOG.md`
- `src/01_fetch_merge.py` | `src/02_spatial_xai.py` | `src/03_stress_test_blindagem.py`
- `outputs/tables/`: `resumo_espacial_h1.csv`, `municipios_lisa_clusters.csv`, `comparacao_modelos_h2.csv`, `shap_ranking_h3_h4.csv`, `stress_test_cv_specs.csv`, `stress_test_negbin_irr.csv`
- `outputs/figures/`: `fig1_mapa_taxas_lisa.png` (300 DPI), `fig2_shap_summary.png` (300 DPI)

## Resultados Auditados (Zero Alucinação)
- H1: Moran Bruto 2015-2024 (Queen) = 0.4206 (z=14.501, p=0.001); EB Local (Queen) = 0.7983 (z=26.823, p=0.001); EB Local (kNN=6) = 0.7943.
- LISA FDR (q<0.05): EB Local = 44 HH (Ilhéus-Itabuna=19, SAJ=9, Salvador=8, Feira=7, Conquista=1), 59 LL, 1 LH, 313 NS. Bruto = 16 HH (15/16 interseção exata com EB).
- H2 (Spatial Block CV, 5 folds, 10 Regiões Intermediárias): ElasticNet R2_OOF=0.2061 (IC95 [0.133, 0.277], RMSE=7.471) > Ridge 0.2033 > XGBoost 0.1779 (RMSE=7.602). Winsorizado 1-99%: ElasticNet 0.2235. Sensibilidade 2015-2025: ElasticNet 0.2213.
- H3/H4 (TreeSHAP OOF, Spearman=0.920): densidade_demografica (3.1714, r=+0.975), pct_idosos_60m (0.9704, r=+0.835), aps_cobertura_pct (0.6632, r=-0.230), pib_per_capita (0.2705, r=+0.028).
- Stress Tests Pós-Registro (18 polos >=100k hab):
  - ElasticNet + log_dist_polo: R2_OOF=0.2533 (RMSE=7.245).
  - SEM (ML_Error): AIC=2759.68 (vs OLS 2809.13), lambda=0.4931 (p=5.42e-17). Betas: log_dist_polo=-2.8472 (p=2.94e-7), log_dens=+1.9766 (p=0.00016), pct_idosos_60m=+1.6187 (p=0.00021), aps_cap100=-0.0726 (p=0.8424), log_pib=-0.2582 (p=0.5241).
  - NegBin (offset log pop): log_dens IRR=1.2097 (p<0.0001), pct_idosos_60m IRR=1.0867 (p<0.0001), log_dist_polo IRR=0.8911 (p<0.0001), log_pib IRR=0.9293 (p=0.0004), aps_cap100 IRR=1.0243 (p=0.1847).
