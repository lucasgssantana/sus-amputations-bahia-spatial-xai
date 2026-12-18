import hashlib
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import requests
from libpysal.weights import Queen, KNN
from esda.moran import Moran, Moran_Local
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.linear_model import RidgeCV, ElasticNetCV
from sklearn.metrics import r2_score, root_mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor
import shap
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT_TAB = ROOT / "outputs" / "tables"
OUT_FIG = ROOT / "outputs" / "figures"
OUT_TAB.mkdir(parents=True, exist_ok=True)
OUT_FIG.mkdir(parents=True, exist_ok=True)


def load_or_fetch_malha() -> gpd.GeoDataFrame:
    """Carrega malha local congelada (offline-first) ou baixa 1x direto da API oficial do IBGE."""
    gpkg_path = PROC / "bahia_417_malha.gpkg"
    if gpkg_path.exists():
        print("[Offline-First] Carregando malha congelada local:", gpkg_path.name)
        return gpd.read_file(gpkg_path)

    print("[IBGE Malhas v3] Baixando GeoJSON oficial dos 417 municípios da Bahia...")
    url_geo = "https://servicodados.ibge.gov.br/api/v3/malhas/estados/29?formato=application/vnd.geo+json&qualidade=intermediaria&intrarregiao=municipio"
    r_geo = requests.get(url_geo, timeout=120)
    r_geo.raise_for_status()
    tmp_json = PROC / "_tmp_ba.geojson"
    tmp_json.write_bytes(r_geo.content)
    gdf_mun = gpd.read_file(tmp_json)
    tmp_json.unlink(missing_ok=True)
    gdf_mun["cod_ibge7"] = gdf_mun["codarea"].astype(str).str.strip()

    print("[IBGE Localidades v1] Baixando Regiões Geográficas Intermediárias (blocos espaciais)...")
    url_loc = "https://servicodados.ibge.gov.br/api/v1/localidades/estados/29/municipios"
    r_loc = requests.get(url_loc, timeout=120)
    r_loc.raise_for_status()
    rows = []
    for m in r_loc.json():
        ri = m["regiao-imediata"]["regiao-intermediaria"]
        rows.append({
            "cod_ibge7": str(m["id"]),
            "regiao_intermediaria_id": str(ri["id"]),
            "regiao_intermediaria_nome": ri["nome"],
        })
    df_reg = pd.DataFrame(rows)
    gdf_mun = gdf_mun[["cod_ibge7", "geometry"]].merge(df_reg, on="cod_ibge7", how="left")
    gdf_mun.to_file(gpkg_path, driver="GPKG")

    sha = hashlib.sha256(gpkg_path.read_bytes()).hexdigest()
    with open(PROC / "SHA256SUMS.txt", "a", encoding="utf-8") as f:
        f.write(f"{sha}  bahia_417_malha.gpkg\n")
    return gdf_mun


def local_empirical_bayes(events: np.ndarray, pop: np.ndarray, w) -> np.ndarray:
    rates = events / pop
    eb = np.zeros_like(rates, dtype=float)
    for i in range(len(rates)):
        nbrs = [i] + list(w.neighbors[i])
        e_loc = events[nbrs]
        p_loc = pop[nbrs]
        m_i = e_loc.sum() / p_loc.sum()
        p_bar = p_loc.mean()
        s2_i = np.sum(p_loc * (e_loc / p_loc - m_i) ** 2) / p_loc.sum()
        v_i = max(s2_i - m_i / p_bar, 0.0)
        w_i = v_i / (v_i + m_i / pop[i]) if (v_i + m_i / pop[i]) > 0 else 0.0
        eb[i] = (w_i * rates[i] + (1.0 - w_i) * m_i) * 100_000.0
    return eb


def bootstrap_ci(y_true, y_pred, metric_fn, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = [metric_fn(y_true[idx], y_pred[idx]) for idx in (rng.integers(0, n, n) for _ in range(n_boot))]
    return np.percentile(vals, [2.5, 97.5])


def main():
    print("[1/5] Carregando dataset mestre e malha cartográfica (zero geobr/duckdb)...")
    df = pd.read_csv(PROC / "bahia_417_master.csv", dtype={"cod_ibge6": str, "cod_ibge7": str})
    gdf_mun = load_or_fetch_malha()
    gdf = gdf_mun.merge(df, on="cod_ibge7", how="inner").reset_index(drop=True)
    assert len(gdf) == 417, f"Esperado 417 municípios, obtido {len(gdf)}"
    print(f"Blocos espaciais (Regiões Intermediárias IBGE): {gdf['regiao_intermediaria_id'].nunique()}")

    # === H1: ESTATÍSTICA ESPACIAL ===
    print("[2/5] Executando H1 (Queen, kNN=6, Bayesiano Empírico Local, Moran's I e LISA FDR)...")
    w_queen = Queen.from_dataframe(gdf, use_index=False)
    w_queen.transform = "r"
    w_knn = KNN.from_dataframe(gdf, k=6)
    w_knn.transform = "r"

    gdf["taxa_eb_2015_2024"] = local_empirical_bayes(
        gdf["aih_2015_2024"].values / 10.0, gdf["pop_censo2022"].values, w_queen
    )
    gdf["taxa_eb_2015_2025"] = local_empirical_bayes(
        gdf["aih_2015_2025"].values / 11.0, gdf["pop_censo2022"].values, w_queen
    )

    spatial_rows = []
    for label, col, w_mat in [
        ("Bruta 2015-2024 (Queen)", "taxa_anual_2015_2024", w_queen),
        ("EB Local 2015-2024 (Queen)", "taxa_eb_2015_2024", w_queen),
        ("Bruta 2015-2025 (Queen)", "taxa_anual_2015_2025", w_queen),
        ("EB Local 2015-2024 (kNN=6)", "taxa_eb_2015_2024", w_knn),
    ]:
        mi = Moran(gdf[col].values, w_mat, permutations=999)
        spatial_rows.append({
            "especificacao": label,
            "moran_I": round(mi.I, 4),
            "z_sim": round(mi.z_sim, 3),
            "p_sim_unilateral": round(mi.p_sim, 4),
        })

    lisa = Moran_Local(gdf["taxa_eb_2015_2024"].values, w_queen, permutations=999, seed=SEED)
    _, q_vals, _, _ = multipletests(lisa.p_sim, alpha=0.05, method="fdr_bh")
    quad_map = {1: "Alto-Alto (HH)", 2: "Baixo-Alto (LH)", 3: "Baixo-Baixo (LL)", 4: "Alto-Baixo (HL)"}
    gdf["lisa_q"] = q_vals
    gdf["lisa_cluster"] = np.where(q_vals < 0.05, pd.Series(lisa.q).map(quad_map), "Não significativo")

    df_spatial = pd.DataFrame(spatial_rows)
    df_spatial.to_csv(OUT_TAB / "resumo_espacial_h1.csv", index=False, encoding="utf-8-sig")
    gdf[["cod_ibge6", "municipio", "regiao_intermediaria_nome", "taxa_anual_2015_2024", "taxa_eb_2015_2024", "lisa_q", "lisa_cluster"]].to_csv(
        OUT_TAB / "municipios_lisa_clusters.csv", index=False, encoding="utf-8-sig"
    )

    # === H2: MODELAGEM PREDITIVA (SPATIAL BLOCK CV) ===
    print("[3/5] Executando H2 (Spatial Block CV 5-fold: Ridge, ElasticNet vs. XGBoost)...")
    features = ["aps_cobertura_pct", "pct_idosos_60m", "pib_per_capita", "densidade_demografica"]
    X = gdf[features].copy()
    groups = gdf["regiao_intermediaria_id"].values

    skew_vals = X.skew()
    log_cols = [i for i, c in enumerate(features) if abs(skew_vals[c]) > 2.0]
    print("Skewness das covariáveis:", skew_vals.round(2).to_dict())
    print("Colunas com log1p nos baselines lineares:", [features[i] for i in log_cols])

    def log_skewed(arr):
        arr = np.array(arr, dtype=float, copy=True)
        for idx in log_cols:
            arr[:, idx] = np.log1p(np.maximum(arr[:, idx], 0.0))
        return arr

    gkf = GroupKFold(n_splits=5)

    def eval_target(y_vec, target_label):
        oof_ridge = np.zeros(len(y_vec))
        oof_enet = np.zeros(len(y_vec))
        oof_xgb = np.zeros(len(y_vec))
        oof_shap = np.zeros((len(y_vec), len(features)))
        fold_shap_ranks = []

        for tr_idx, te_idx in gkf.split(X, y_vec, groups):
            X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
            y_tr, y_te = y_vec[tr_idx], y_vec[te_idx]

            pipe_ridge = Pipeline([
                ("log", FunctionTransformer(log_skewed)),
                ("scaler", StandardScaler()),
                ("model", RidgeCV(alphas=np.logspace(-2, 3, 50))),
            ])
            pipe_ridge.fit(X_tr, y_tr)
            oof_ridge[te_idx] = pipe_ridge.predict(X_te)

            pipe_enet = Pipeline([
                ("log", FunctionTransformer(log_skewed)),
                ("scaler", StandardScaler()),
                ("model", ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], alphas=np.logspace(-2, 2, 30), random_state=SEED, max_iter=5000)),
            ])
            pipe_enet.fit(X_tr, y_tr)
            oof_enet[te_idx] = pipe_enet.predict(X_te)

            xgb_base = XGBRegressor(objective="reg:squarederror", random_state=SEED, n_jobs=-1)
            grid = GridSearchCV(
                xgb_base,
                param_grid={
                    "max_depth": [2, 3, 4],
                    "learning_rate": [0.03, 0.05],
                    "n_estimators": [100, 200],
                    "min_child_weight": [5, 10],
                    "subsample": [0.8],
                    "colsample_bytree": [0.8],
                    "reg_lambda": [1.0, 5.0],
                },
                cv=3,
                scoring="neg_root_mean_squared_error",
                n_jobs=-1,
            )
            grid.fit(X_tr, y_tr)
            best_xgb = grid.best_estimator_
            oof_xgb[te_idx] = best_xgb.predict(X_te)

            explainer = shap.TreeExplainer(best_xgb)
            sv = explainer.shap_values(X_te)
            oof_shap[te_idx] = sv
            fold_shap_ranks.append(np.abs(sv).mean(axis=0))

        rows = []
        for m_name, preds in [("Ridge", oof_ridge), ("ElasticNet", oof_enet), ("XGBoost", oof_xgb)]:
            r2 = r2_score(y_vec, preds)
            rmse = root_mean_squared_error(y_vec, preds)
            mae = mean_absolute_error(y_vec, preds)
            rmse_ci = bootstrap_ci(y_vec, preds, root_mean_squared_error)
            r2_ci = bootstrap_ci(y_vec, preds, r2_score)
            rows.append({
                "desfecho": target_label,
                "modelo": m_name,
                "R2_oof": round(r2, 4),
                "R2_IC95": f"[{r2_ci[0]:.3f}, {r2_ci[1]:.3f}]",
                "RMSE_oof": round(rmse, 3),
                "RMSE_IC95": f"[{rmse_ci[0]:.2f}, {rmse_ci[1]:.2f}]",
                "MAE_oof": round(mae, 3),
            })
        return rows, oof_shap, fold_shap_ranks

    y_prim = gdf["taxa_anual_2015_2024"].values
    p1, p99 = np.percentile(y_prim, [1, 99])
    y_wins = np.clip(y_prim, p1, p99)
    y_sens = gdf["taxa_anual_2015_2025"].values

    rows_prim, oof_shap, fold_ranks = eval_target(y_prim, "Primario (2015-2024)")
    rows_wins, _, _ = eval_target(y_wins, "Winsorizado 1-99% (2015-2024)")
    rows_sens, _, _ = eval_target(y_sens, "Sensibilidade (2015-2025)")

    df_models = pd.DataFrame(rows_prim + rows_wins + rows_sens)
    df_models.to_csv(OUT_TAB / "comparacao_modelos_h2.csv", index=False, encoding="utf-8-sig")

    # === H3 e H4: TREESHAP OUT-OF-FOLD ===
    print("[4/5] Calculando estabilidade TreeSHAP (H3/H4)...")
    corrs = [spearmanr(fold_ranks[i], fold_ranks[j])[0] for i in range(len(fold_ranks)) for j in range(i + 1, len(fold_ranks))]
    mean_spearman = float(np.nanmean(corrs))

    shap_summary = pd.DataFrame({
        "preditor": features,
        "mean_abs_shap": np.abs(oof_shap).mean(axis=0).round(4),
        "corr_feature_shap": [round(spearmanr(X[c], oof_shap[:, i])[0], 3) for i, c in enumerate(features)],
    }).sort_values("mean_abs_shap", ascending=False)
    shap_summary.to_csv(OUT_TAB / "shap_ranking_h3_h4.csv", index=False, encoding="utf-8-sig")

    # === FIGURAS DE PUBLICAÇÃO (300 DPI) ===
    print("[5/5] Gerando figuras (300 DPI)...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=300)
    gdf.plot(column="taxa_eb_2015_2024", cmap="YlOrRd", legend=True, ax=axes[0], edgecolor="gray", linewidth=0.15)
    axes[0].set_title("Taxa Anual Suavizada (EB Local / 100 mil hab., 2015–2024)")
    axes[0].axis("off")

    color_map = {
        "Alto-Alto (HH)": "#d7191c",
        "Baixo-Baixo (LL)": "#2c7bb6",
        "Alto-Baixo (HL)": "#fdae61",
        "Baixo-Alto (LH)": "#abd9e9",
        "Não significativo": "#f0f0f0",
    }
    gdf.plot(color=gdf["lisa_cluster"].map(color_map), ax=axes[1], edgecolor="gray", linewidth=0.15)
    axes[1].set_title("Clusters Espaciais LISA (FDR q < 0,05)")
    axes[1].axis("off")
    plt.tight_layout()
    plt.savefig(OUT_FIG / "fig1_mapa_taxas_lisa.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5), dpi=300)
    shap.summary_plot(oof_shap, X, show=False)
    plt.title("TreeSHAP Out-of-Fold (Spatial Block CV)")
    plt.tight_layout()
    plt.savefig(OUT_FIG / "fig2_shap_summary.png", dpi=300)
    plt.close()

    print("\n=== RESULTADOS H1 (ESPACIAL) ===")
    print(df_spatial.to_string(index=False))
    print("\nContagem de Clusters LISA (FDR q < 0,05):")
    print(gdf["lisa_cluster"].value_counts().to_string())
    print("\n=== RESULTADOS H2 (SPATIAL BLOCK CV) ===")
    print(df_models.to_string(index=False))
    print(f"\n=== RESULTADOS H3/H4 (TREESHAP OOF | Spearman entre folds = {mean_spearman:.3f}) ===")
    print(shap_summary.to_string(index=False))


if __name__ == "__main__":
    main()
