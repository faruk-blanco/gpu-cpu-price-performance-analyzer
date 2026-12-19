from pathlib import Path
import numpy as np
import pandas as pd

PROCESSED_DIR= Path("data/processed")
INPUT_PATH= PROCESSED_DIR / "hardware_clean.parquet"
OUTPUT_PATH= PROCESSED_DIR / "hardware_metrics.parquet"


def flag_iqr_outliers(series: pd.Series) -> pd.Series:
    """Marca valores atípicos usando la regla clásica 1.5 * IQR."""
    q1= series.quantile(0.25)
    q3= series.quantile(0.75)
    iqr= q3 - q1
    lower= q1 - 1.5 * iqr
    upper= q3 + 1.5 * iqr
    return (series < lower) | (series > upper)


def compute_pareto_frontier(df: pd.DataFrame) -> pd.Series:
    """
    Identifica componentes en la Frontera de Pareto:
    ningún otro componente del mismo grupo es más barato y a la vez tiene mayor score.
    """
    sorted_df= df.sort_values(["price_usd", "score"], ascending=[True, False])
    pareto_ids= []
    best_score= -np.inf

    for idx, row in sorted_df.iterrows():
        if row["score"] > best_score:
            pareto_ids.append(idx)
            best_score= row["score"]

    return df.index.isin(pareto_ids)


def main():
    df= pd.read_parquet(INPUT_PATH)

    # Métricas base de valor y eficiencia
    df["perf_per_dollar"]= df["score"] / df["price_usd"]
    df["cost_per_100_pts"]= (df["price_usd"] / df["score"]) * 100
    df["perf_per_watt"]= np.where(
        (df["tdp_watts"].notna()) & (df["tdp_watts"] > 0),
        df["score"] / df["tdp_watts"],
        np.nan
    )

    # Inicializa banderas
    df["is_price_outlier"]= False
    df["is_value_outlier"]= False
    df["is_pareto"]= False

    # Calcula IQR y Frontera de Pareto por separado para GPUs y CPUs
    for comp_type, group in df.groupby("component_type"):
        idx= group.index
        df.loc[idx, "is_price_outlier"]= flag_iqr_outliers(group["price_usd"])
        df.loc[idx, "is_value_outlier"]= flag_iqr_outliers(group["perf_per_dollar"])
        df.loc[idx, "is_pareto"]= compute_pareto_frontier(group)

    df.to_parquet(OUTPUT_PATH, index=False)

    print(f"Archivo guardado en: {OUTPUT_PATH} ({len(df)} filas)")
    for comp_type, group in df.groupby("component_type"):
        print(
            f"  - {comp_type}: "
            f"{group['is_pareto'].sum()} en Frontera de Pareto | "
            f"{group['is_value_outlier'].sum()} outliers de valor | "
            f"{group['is_price_outlier'].sum()} outliers de precio"
        )


if __name__ == "__main__":
    main()