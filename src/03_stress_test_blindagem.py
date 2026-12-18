import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import statsmodels.api as sm
from libpysal.weights import Queen
from esda.moran import Moran
from spreg import OLS, ML_Lag, ML_Error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNetCV
from sklearn.metrics import r2_score, root_mean_squared_error

warnings.filterwarnings("ignore")
SEED = 42
ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT_TAB = ROOT / "outputs" / "tables"


def main():
    df = pd.read_csv(PROC / "bahia_417_master.csv", dtype={"cod_ibge6": str, "cod_ibge7": str})
    gdf = gpd.read_file(PROC / "bahia_417_malha.gpkg").merge(df, on="cod_ibge7", how="inner").reset_index(drop=True)
    w = Queen.from_dataframe(gdf, use_index=False)
    w.transform = "r"

    # === 1. ENGENHARIA DE CONTORNO: DISTÂNCIA A POLOS (>=100k hab) E APS TETO 100% ===
    gdf_proj = gdf.to_crs(epsg=5880)  # SIRGAS 2000 / Brazil Polyconic (metros)
    centroids = gdf_proj.geometry.centroid
    polos_mask = gdf_proj["pop_censo2022"] >= 100_000
    polos_pts = centroids[polos_mask]
    gdf["dist_polo_km"] = [pt.distance(polos_pts).min() / 1000.0 for pt in centroids]
    gdf["aps_cap100"] = np.minimum(gdf["aps_cobertura_pct"], 100.0)

    # Transformações log1p para variáveis assimétricas
    gdf["log_dens"] = np.log1p(gdf["densidade_demografica"])
    gdf["log_pib"] = np.log1p(gdf["pib_per_capita"])
    gdf["log_aps"] = np.log1p(gdf["aps_cobertura_pct"])
    gdf["log_dist_polo"] = np.log1p(gdf["dist_polo_km"])

    y = gdf["taxa_anual_2015_2024"].values
    groups = gdf["regiao_intermediaria_id"].values
    gkf = GroupKFold(n_splits=5)

    # === TESTE 1 & 2: SPATIAL BLOCK CV (ORIGINAL vs APS CAP 100% vs +DIST_POLO) ===
    print(f"=== POLOS REGIONAIS DETECTADOS (pop >= 100k): {polos_mask.sum()} municípios ===")
    specs = {
        "A_Original_4vars": ["log_aps", "pct_idosos_60m", "log_pib", "log_dens"],
        "B_APS_Cap100": ["aps_cap100", "pct_idosos_60m", "log_pib", "log_dens"],
        "C_Com_Dist_Polo": ["aps_cap100", "pct_idosos_60m", "log_pib", "log_dens", "log_dist_polo"],
    }

    cv_rows = []
    oof_best = None
    for name, cols in specs.items():
        X = gdf[cols].values
        oof = np.zeros(len(y))
        for tr, te in gkf.split(X, y, groups):
            pipe = Pipeline([
                ("sc", StandardScaler()),
                ("m", ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], alphas=np.logspace(-2, 2, 30), cv=5, random_state=SEED, max_iter=5000)),
            ])
            pipe.fit(X[tr], y[tr])
            oof[te] = pipe.predict(X[te])
        if name == "C_Com_Dist_Polo":
            oof_best = oof
        # Fit full para inspecionar coeficientes padronizados
        pipe_full = Pipeline([
            ("sc", StandardScaler()),
            ("m", ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], alphas=np.logspace(-2, 2, 30), cv=5, random_state=SEED, max_iter=5000)),
        ]).fit(X, y)
        coefs = dict(zip(cols, np.round(pipe_full.named_steps["m"].coef_, 3)))
        cv_rows.append({
            "especificacao": name,
            "R2_oof": round(r2_score(y, oof), 4),
            "RMSE_oof": round(root_mean_squared_error(y, oof), 3),
            "coefs_padronizados": str(coefs),
        })

    df_cv = pd.DataFrame(cv_rows)
    df_cv.to_csv(OUT_TAB / "stress_test_cv_specs.csv", index=False, encoding="utf-8-sig")
    print("\n=== TESTES 1 & 2: SENSIBILIDADE APS 100% E DISTÂNCIA A POLOS (SPATIAL BLOCK CV) ===")
    print(df_cv.to_string(index=False))

    # === TESTE 3: AUTOCORRELAÇÃO RESIDUAL + ECONOMETRIA ESPACIAL (OLS vs SLM vs SEM) ===
    res_oof = y - oof_best
    mi_res = Moran(res_oof, w, permutations=999)
    print(f"\n=== TESTE 3A: MORAN'S I NOS RESÍDUOS OOF (ElasticNet + Dist Polo) ===")
    print(f"Moran's I residual = {mi_res.I:.4f} | z = {mi_res.z_sim:.3f} | p = {mi_res.p_sim:.4f}")

    x_cols = ["aps_cap100", "pct_idosos_60m", "log_pib", "log_dens", "log_dist_polo"]
    X_std = StandardScaler().fit_transform(gdf[x_cols].values)
    y_col = y.reshape(-1, 1)

    m_ols = OLS(y_col, X_std, w=w, name_y="taxa_2015_2024", name_x=x_cols, spat_diag=True)
    m_slm = ML_Lag(y_col, X_std, w=w, name_y="taxa_2015_2024", name_x=x_cols)
    m_sem = ML_Error(y_col, X_std, w=w, name_y="taxa_2015_2024", name_x=x_cols)

    print("\n=== TESTE 3B: ECONOMETRIA ESPACIAL (OLS vs SLM vs SEM) ===")
    print(f"OLS      | R2 = {m_ols.r2:.4f} | AIC = {m_ols.aic:.2f}")
    print(f"ML_Lag   | Pseudo-R2 = {m_slm.pr2:.4f} | AIC = {m_slm.aic:.2f} | rho = {m_slm.rho:.4f} (p={m_slm.z_stat[-1][1]:.4g})")
    print(f"ML_Error | Pseudo-R2 = {m_sem.pr2:.4f} | AIC = {m_sem.aic:.2f} | lambda = {m_sem.lam:.4f} (p={m_sem.z_stat[-1][1]:.4g})")

    print("\nCoeficientes ML_Error (SEM — controle de erro espacial):")
    for nm, b, z_p in zip(["const"] + x_cols + ["lambda"], m_sem.betas.flatten(), m_sem.z_stat):
        print(f"  {nm:16s}: beta = {b:+.4f} | z = {z_p[0]:+.2f} | p = {z_p[1]:.4g}")

    # === TESTE 4: MODELO DE CONTAGEM (BINOMIAL NEGATIVA COM OFFSET POPULACIONAL) ===
    X_nb = sm.add_constant(pd.DataFrame(X_std, columns=x_cols))
    offset_pop = np.log(gdf["pop_censo2022"].values)
    nb_model = sm.GLM(
        gdf["aih_2015_2024"].values,
        X_nb,
        family=sm.families.NegativeBinomial(alpha=1.0),
        offset=offset_pop,
    ).fit()
    # Estima alpha via MLE (NegativeBinomialP) para precisão exata
    nb_mle = sm.NegativeBinomial(gdf["aih_2015_2024"].values, X_nb, offset=offset_pop).fit(disp=False)
    print("\n=== TESTE 4: BINOMIAL NEGATIVA (CONTAGEM AIH 2015-2024 + OFFSET log(POP)) ===")
    nb_res = pd.DataFrame({
        "preditor": nb_mle.params.index,
        "IRR_por_1DP": np.exp(nb_mle.params.values).round(4),
        "p_valor": nb_mle.pvalues.values.round(4),
    })
    print(nb_res.to_string(index=False))
    nb_res.to_csv(OUT_TAB / "stress_test_negbin_irr.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
