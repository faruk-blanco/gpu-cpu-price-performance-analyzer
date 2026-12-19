from pathlib import Path
import re
import numpy as np
import pandas as pd

RAW_DIR= Path("data/raw")
PROCESSED_DIR= Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def make_canonical_key(text: str) -> str:
    """Normaliza nombres de GPUs/CPUs para poder cruzar datasets."""
    if pd.isna(text):
        return ""
    s= str(text).lower()
    # Quita marcas ensambladoras comunes y palabras ruido
    noise= [
        "nvidia", "amd", "intel", "geforce", "radeon",
        "asus", "msi", "gigabyte", "zotac", "evga", "pny", "sapphire", "xfx", "powercolor",
        "laptop", "mobile", "edition", "founders", "oc", "gaming"
    ]
    for word in noise:
        s= re.sub(rf"\b{word}\b", " ", s)
    # Quita símbolos y espacios extra
    s= re.sub(r"[^a-z0-9]", "", s)
    return s


def extract_number(value):
    """Extrae el primer número válido (entero o decimal) de un texto."""
    if pd.isna(value):
        return np.nan
    match= re.search(r"(\d+(?:\.\d+)?)", str(value).replace(",", ""))
    return float(match.group(1)) if match else np.nan


def detect_brand(name: str, component_type: str) -> str:
    s= str(name).lower()
    if any(k in s for k in ["geforce", "rtx", "gtx", "nvidia", "quadro", "titan"]):
        return "NVIDIA"
    if any(k in s for k in ["radeon", "rx ", "amd", "ryzen", "athlon", "epyc", "threadripper", "vega"]):
        return "AMD"
    if any(k in s for k in ["intel", "core i", "xeon", "arc ", "celeron", "pentium", "ultra "]):
        return "Intel"
    return "Other" if component_type == "GPU" else "Unknown"


def clean_gpus() -> pd.DataFrame:
    df_bench= pd.read_csv(RAW_DIR / "GPU_benchmarks_v7.csv")
    df_meta= pd.read_csv(RAW_DIR / "gpu_metadata.csv")

    df_bench["key"]= df_bench["gpuName"].apply(make_canonical_key)
    df_meta["key"]= df_meta["Name"].apply(make_canonical_key)
    df_meta["vram_gb"]= df_meta["VRAM"].apply(extract_number)

    # Cruza VRAM desde gpu_metadata sin duplicar filas
    df_meta_small= df_meta[["key", "vram_gb"]].drop_duplicates(subset=["key"])
    df= df_bench.merge(df_meta_small, on="key", how="left")

    out= pd.DataFrame({
        "component_type": "GPU",
        "name": df["gpuName"].astype(str).str.strip(),
        "brand": df["gpuName"].apply(lambda x: detect_brand(x, "GPU")),
        "category": df["category"].fillna("Unknown").astype(str),
        "price_usd": pd.to_numeric(df["price"], errors="coerce"),
        "score": pd.to_numeric(df["G3Dmark"], errors="coerce"),
        "tdp_watts": pd.to_numeric(df["TDP"], errors="coerce"),
        "vram_gb": df["vram_gb"],
        "date": df["testDate"].astype(str),
        "key": df["key"]
    })

    # Filtra filas sin precio o sin puntaje de rendimiento
    out= out.dropna(subset=["price_usd", "score"])
    out= out[(out["price_usd"] > 0) & (out["score"] > 0)]

    # Imputa TDP nulo con la mediana por marca (solo si existen datos de TDP)
    if out["tdp_watts"].notna().any():
        out["tdp_watts"]= out["tdp_watts"].fillna(
            out.groupby("brand")["tdp_watts"].transform("median")
        )
    out= out.drop_duplicates(subset=["name"])
    return out


def clean_cpus() -> pd.DataFrame:
    df= pd.read_csv(RAW_DIR / "data_cleaned.csv")

    cpu_mark= (
        pd.to_numeric(df["cpuMark"], errors="coerce")
        if "cpuMark" in df.columns
        else pd.Series(np.nan, index=df.index)
    )
    has_cpu_mark= cpu_mark.notna().any()
    score_series= cpu_mark if has_cpu_mark else pd.to_numeric(df["rank"], errors="coerce")

    out= pd.DataFrame({
        "component_type": "CPU",
        "name": df["name"].astype(str).str.strip(),
        "brand": df["name"].apply(lambda x: detect_brand(x, "CPU")),
        "category": df["category"].fillna("Unknown").astype(str),
        "price_usd": pd.to_numeric(df["price"], errors="coerce"),
        "score": score_series,
        "tdp_watts": pd.to_numeric(df["tdp"], errors="coerce"),
        "vram_gb": np.nan,
        "date": df["date"].astype(str),
        "key": df["name"].apply(make_canonical_key)
    })

    out= out.dropna(subset=["price_usd", "score"])
    out= out[(out["price_usd"] > 0) & (out["score"] > 0)]

    # Solo invierte el puntaje si no venía cpuMark (cuando se usa 'rank', menor es mejor)
    if not has_cpu_mark:
        max_rank= out["score"].max()
        out["score"]= (max_rank + 1) - out["score"]

    if out["tdp_watts"].notna().any():
        out["tdp_watts"]= out["tdp_watts"].fillna(
            out.groupby("brand")["tdp_watts"].transform("median")
        )
    out= out.drop_duplicates(subset=["name"])
    return out


def main():
    gpus= clean_gpus()
    cpus= clean_cpus()
    combined= pd.concat([gpus, cpus], ignore_index=True)

    output_path= PROCESSED_DIR / "hardware_clean.parquet"
    combined.to_parquet(output_path, index=False)

    print(f"GPUs limpias: {len(gpus)}")
    print(f"CPUs limpias: {len(cpus)}")
    print(f"Total guardado en {output_path}: {len(combined)} filas")


if __name__ == "__main__":
    main()