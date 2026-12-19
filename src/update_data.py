from datetime import date
from pathlib import Path
import re
import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

RAW_DIR= Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)
TODAY= date.today()

HEADERS= {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    )
}


def clean_num(val):
    if val is None or pd.isna(val):
        return np.nan
    s= str(val).replace(",", "").replace("*", "").replace("$", "").strip()
    m= re.search(r"(\d+(?:\.\d+)?)", s)
    return float(m.group(1)) if m else np.nan


def get_soup(url: str) -> BeautifulSoup:
    resp= requests.get(url, headers=HEADERS, timeout=25)
    resp.raise_for_status()
    return BeautifulSoup(resp.text, "html.parser")


def parse_cputable(url: str, score_keywords: tuple[str, ...]) -> pd.DataFrame:
    soup= get_soup(url)
    table= soup.find("table", id="cputable")
    if not table:
        print(f"  [aviso] No se encontró table#cputable en {url}")
        return pd.DataFrame()

    thead= table.find("thead")
    header_row= (thead.find("tr") if thead else None) or table.find("tr")
    if not header_row:
        return pd.DataFrame()

    headers= [th.get_text(" ", strip=True) for th in header_row.find_all(["th", "td"])]
    print(f"  Columnas en {url.split('/')[-1]}: {headers}")

    h_low= [h.lower() for h in headers]
    name_idx= next((i for i, h in enumerate(h_low) if "name" in h), None)
    price_idx= next((i for i, h in enumerate(h_low) if "price" in h), None)

    score_idx= None
    for kw in score_keywords:
        score_idx= next(
            (i for i, h in enumerate(h_low) if kw in h and "value" not in h and "thread" not in h),
            None
        )
        if score_idx is not None:
            break

    if None in (name_idx, score_idx, price_idx):
        print(f"  [aviso] No se mapearon columnas (name={name_idx}, score={score_idx}, price={price_idx})")
        return pd.DataFrame()

    body= table.find("tbody") or table
    needed= max(name_idx, score_idx, price_idx) + 1
    rows= []
    for tr in body.find_all("tr"):
        tds= tr.find_all("td")
        if len(tds) < needed:
            continue
        name= tds[name_idx].get_text(" ", strip=True)
        score= clean_num(tds[score_idx].get_text(" ", strip=True))
        price= clean_num(tds[price_idx].get_text(" ", strip=True))
        if name and not np.isnan(score) and not np.isnan(price) and score > 0 and price > 0:
            rows.append({"name": name, "score_raw": score, "price": price})

    df= pd.DataFrame(rows)
    print(f"  -> {len(df)} filas válidas desde table#cputable")
    return df


def parse_chartlist(url: str) -> pd.DataFrame:
    soup= get_soup(url)
    rows= []
    for li in soup.select(".chartlist li"):
        name_el= li.select_one(".prdname")
        score_el= li.select_one(".mark-neww")
        price_el= li.select_one(".price-neww")
        if not (name_el and score_el and price_el):
            continue
        name= name_el.get_text(" ", strip=True)
        score= clean_num(score_el.get_text(" ", strip=True))
        price= clean_num(price_el.get_text(" ", strip=True))
        if name and not np.isnan(score) and not np.isnan(price) and score > 0 and price > 0:
            rows.append({"name": name, "score_raw": score, "price": price})

    df= pd.DataFrame(rows)
    print(f"  -> {len(df)} filas válidas desde .chartlist ({url.split('/')[-1]})")
    return df


def merge_sources(df_value: pd.DataFrame, df_list: pd.DataFrame) -> pd.DataFrame:
    frames= [d for d in (df_value, df_list) if not d.empty]
    if not frames:
        return pd.DataFrame()
    combined= pd.concat(frames, ignore_index=True)
    combined["name_key"]= combined["name"].str.strip().str.lower()
    # Prioriza el registro de las listas Value si el modelo aparece en ambas páginas
    combined= combined.drop_duplicates(subset=["name_key"], keep="first").drop(columns=["name_key"])
    return combined.reset_index(drop=True)


def update_gpus():
    print("Descargando GPUs actualizadas de PassMark...")
    df_val= parse_chartlist("https://www.videocardbenchmark.net/gpu_value.html")
    df_list= parse_cputable(
        "https://www.videocardbenchmark.net/gpu_list.php",
        score_keywords=("g3d", "passmark", "mark")
    )
    merged= merge_sources(df_val, df_list)
    if merged.empty:
        raise RuntimeError("No se obtuvieron GPUs válidas. No se sobrescribió GPU_benchmarks_v7.csv.")

    out= pd.DataFrame({
        "gpuName": merged["name"].str.strip(),
        "G3Dmark": merged["score_raw"],
        "G2Dmark": np.nan,
        "price": merged["price"],
        "gpuValue": (merged["score_raw"] / merged["price"]).round(2),
        "TDP": np.nan,
        "powerPerformance": np.nan,
        "testDate": str(TODAY.year),
        "category": "Desktop"
    })
    out_path= RAW_DIR / "GPU_benchmarks_v7.csv"
    out.to_csv(out_path, index=False)
    print(f"OK -> {len(out)} GPUs guardadas en {out_path}\n")


def update_cpus():
    print("Descargando CPUs actualizadas de PassMark...")
    df_val= parse_chartlist("https://www.cpubenchmark.net/cpu_value_available.html")
    df_list= parse_cputable(
        "https://www.cpubenchmark.net/cpu_list.php",
        score_keywords=("cpu mark", "passmark", "mark")
    )
    merged= merge_sources(df_val, df_list)
    if merged.empty:
        raise RuntimeError("No se obtuvieron CPUs válidas. No se sobrescribió data_cleaned.csv.")

    merged= merged.sort_values("score_raw", ascending=False).reset_index(drop=True)
    merged["rank"]= merged.index + 1

    name_clean= merged["name"].str.strip()
    cpu_count= np.where(
        name_clean.str.contains(r"\[Quad CPU\]", case=False, regex=True), 4,
        np.where(name_clean.str.contains(r"\[Dual CPU\]", case=False, regex=True), 2, 1)
    )

    out= pd.DataFrame({
        "name": name_clean,
        "price": merged["price"],
        "tdp": np.nan,
        "date": TODAY.isoformat(),
        "socket": "Unknown",
        "category": "Desktop",
        "speed": np.nan,
        "turbo": np.nan,
        "cpuCount": cpu_count,
        "cores": np.nan,
        "logicals": np.nan,
        "rank": merged["rank"],
        "cpuMark": merged["score_raw"],
        "samples": np.nan
    })
    out_path= RAW_DIR / "data_cleaned.csv"
    out.to_csv(out_path, index=False)
    print(f"OK -> {len(out)} CPUs guardadas en {out_path}\n")


if __name__ == "__main__":
    update_gpus()
    update_cpus()