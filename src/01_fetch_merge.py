import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)


def fetch_sidra(url: str, desc: str) -> pd.DataFrame:
    print(f"[IBGE/SIDRA] Baixando {desc}...")
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    data = r.json()
    return pd.DataFrame(data[1:]).rename(columns=data[0])


def main():
    # 1. Desfecho SIH/SUS (aba Base, Fonte F24 = Município Res)
    sih_path = RAW / "Amputacoes_Bahia_2015-2025.xlsx"
    df_base = pd.read_excel(sih_path, sheet_name="Base")
    df_f24 = df_base[df_base["Fonte"].astype(str).str.strip() == "F24"].copy()

    # Extrai código IBGE 6 dígitos de Código (fallback para Categoria)
    df_f24["cod_ibge6"] = df_f24["Código"].astype(str).str.extract(r"(\d{6})")
    mask_na = df_f24["cod_ibge6"].isna()
    if mask_na.any():
        df_f24.loc[mask_na, "cod_ibge6"] = df_f24.loc[mask_na, "Categoria"].astype(str).str.extract(r"(\d{6})")[0]
    df_f24 = df_f24.dropna(subset=["cod_ibge6"]).copy()

    df_f24["Ano"] = pd.to_numeric(df_f24["Ano"], errors="coerce")
    df_f24["Frequência"] = pd.to_numeric(df_f24["Frequência"], errors="coerce").fillna(0)

    sih_prim = (
        df_f24[df_f24["Ano"].between(2015, 2024)]
        .groupby("cod_ibge6", as_index=False)["Frequência"]
        .sum()
        .rename(columns={"Frequência": "aih_2015_2024"})
    )
    sih_sens = (
        df_f24[df_f24["Ano"].between(2015, 2025)]
        .groupby("cod_ibge6", as_index=False)["Frequência"]
        .sum()
        .rename(columns={"Frequência": "aih_2015_2025"})
    )
    df_sih = sih_prim.merge(sih_sens, on="cod_ibge6", how="outer").fillna(0)

    # 2. e-Gestor AB (Cobertura Potencial APS 12/2022)
    df_aps = pd.read_excel(RAW / "egestor_aps_ba.xlsx")
    df_aps["cod_ibge6"] = df_aps["Código IBGE"].astype(str).str.zfill(6).str[:6]
    df_aps["aps_cobertura_pct"] = (
        df_aps["Cobertura APS"].astype(str).str.replace("%", "", regex=False).str.replace(",", ".", regex=False).astype(float)
    )
    df_aps["pop_egestor_2022"] = pd.to_numeric(df_aps["População"], errors="coerce")
    df_aps = df_aps[["cod_ibge6", "Município", "aps_cobertura_pct", "pop_egestor_2022"]].rename(columns={"Município": "municipio"})

    # 3. IBGE SIDRA — População + Densidade Demográfica (Censo 2022, Tabela 4714)
    url_dens = "https://apisidra.ibge.gov.br/values/t/4714/n6/in%20n3%2029/v/93,614/p/2022"
    df_4714 = fetch_sidra(url_dens, "População e Densidade (Censo 2022)")
    df_4714["cod_ibge7"] = df_4714["Município (Código)"].astype(str)
    df_4714["cod_ibge6"] = df_4714["cod_ibge7"].str[:6]
    df_4714["Valor"] = pd.to_numeric(df_4714["Valor"], errors="coerce")
    piv_4714 = df_4714.pivot_table(index=["cod_ibge6", "cod_ibge7"], columns="Variável (Código)", values="Valor", aggfunc="first").reset_index()
    piv_4714 = piv_4714.rename(columns={"93": "pop_censo2022", "614": "densidade_demografica"})

    # 4. IBGE SIDRA — Proporção de idosos 60+ (Censo 2022, Tabela 9514)
    url_idade = "https://apisidra.ibge.gov.br/values/t/9514/n6/in%20n3%2029/v/93/p/2022/c2/6794/c287/100362,93095,93096,93097,93098,49108,49109,60040,60041,6653/c286/113635"
    df_idade = fetch_sidra(url_idade, "Faixas etárias 60+ (Censo 2022)")
    df_idade["cod_ibge6"] = df_idade["Município (Código)"].astype(str).str[:6]
    df_idade["Valor"] = pd.to_numeric(df_idade["Valor"], errors="coerce").fillna(0)
    tot = df_idade[df_idade["Idade (Código)"] == "100362"].set_index("cod_ibge6")["Valor"]
    idosos = df_idade[df_idade["Idade (Código)"] != "100362"].groupby("cod_ibge6")["Valor"].sum()
    df_idosos = pd.DataFrame({"pct_idosos_60m": (idosos / tot) * 100}).reset_index()

    # 5. IBGE SIDRA — PIB per capita municipal mais recente (Tabela 5938, último ano)
    url_pib = "https://apisidra.ibge.gov.br/values/t/5938/n6/in%20n3%2029/v/37/p/last%201"
    df_pib = fetch_sidra(url_pib, "PIB municipal (último ano disponível)")
    df_pib["cod_ibge6"] = df_pib["Município (Código)"].astype(str).str[:6]
    df_pib["pib_mil_reais"] = pd.to_numeric(df_pib["Valor"], errors="coerce")
    df_pib = df_pib[["cod_ibge6", "pib_mil_reais", "Ano"]].rename(columns={"Ano": "pib_ano"})

    # 6. Merge mestre (base censitária: 417 municípios)
    df = (
        piv_4714
        .merge(df_aps, on="cod_ibge6", how="left")
        .merge(df_idosos, on="cod_ibge6", how="left")
        .merge(df_pib, on="cod_ibge6", how="left")
        .merge(df_sih, on="cod_ibge6", how="left")
    )
    df["aih_2015_2024"] = df["aih_2015_2024"].fillna(0)
    df["aih_2015_2025"] = df["aih_2015_2025"].fillna(0)
    df["pib_per_capita"] = (df["pib_mil_reais"] * 1000.0) / df["pop_censo2022"]

    # Taxas médias anuais por 100 mil hab.
    df["taxa_anual_2015_2024"] = ((df["aih_2015_2024"] / 10.0) / df["pop_censo2022"]) * 100_000
    df["taxa_anual_2015_2025"] = ((df["aih_2015_2025"] / 11.0) / df["pop_censo2022"]) * 100_000

    out_csv = PROC / "bahia_417_master.csv"
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    sha = hashlib.sha256(out_csv.read_bytes()).hexdigest()
    (PROC / "SHA256SUMS.txt").write_text(f"{sha}  bahia_417_master.csv\n", encoding="utf-8")

    print("\n=== AUDITORIA DO DATASET MESTRE ===")
    print(f"Municípios (esperado 417): {len(df)}")
    print(f"Total AIH 2015-2024: {df['aih_2015_2024'].sum():.0f} | 2015-2025: {df['aih_2015_2025'].sum():.0f}")
    print("Valores ausentes por coluna:\n", df.isna().sum())
    print("\nResumo numérico:\n", df[["taxa_anual_2015_2024", "aps_cobertura_pct", "pct_idosos_60m", "pib_per_capita", "densidade_demografica"]].describe().round(2))


if __name__ == "__main__":
    main()


