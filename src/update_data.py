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
    # Prioriza #mark .chartlist para no mezclar pestañas secundarias si existen en la misma página
    items= soup.select("#mark .chartlist li")
    source_tag= "#mark .chartlist"
    if not items:
        items= soup.select(".chartlist li")
        source_tag= ".chartlist"

    rows= []
    for li in items:
        name_el= li.select_one(".prdname")
        score_el= li.select_one(".mark-neww") or li.select_one(".count")
        price_el= li.select_one(".price-neww")
        if not (name_el and score_el and price_el):
            continue
        name= name_el.get_text(" ", strip=True)
        score= clean_num(score_el.get_text(" ", strip=True))
        price= clean_num(price_el.get_text(" ", strip=True))
        if name and not np.isnan(score) and not np.isnan(price) and score > 0 and price > 0:
            rows.append({"name": name, "score_raw": score, "price": price})

    df= pd.DataFrame(rows)
    page= url.split("/")[-1]
    if not df.empty and "cpubenchmark.net" in url:
        amd_n= df["name"].str.contains(r"AMD|Ryzen|Athlon|Threadripper|EPYC|FX-", case=False, na=False).sum()
        ryz_n= df["name"].str.contains("Ryzen", case=False, na=False).sum()
        print(
            f"  -> {len(df):4d} filas ({page}, {source_tag}) | "
            f"AMD={amd_n:3d} (Ryzen={ryz_n:3d}) | score={df['score_raw'].min():.0f}-{df['score_raw'].max():.0f}"
        )
    else:
        print(f"  -> {len(df)} filas válidas desde {source_tag} ({page})")
    return df


def merge_sources(*dataframes: pd.DataFrame) -> pd.DataFrame:
    frames= [d for d in dataframes if d is not None and not d.empty]
    if not frames:
        return pd.DataFrame()
    combined= pd.concat(frames, ignore_index=True)
    combined["name_key"]= combined["name"].str.strip().str.lower()
    # Prioriza el orden en que se pasan las fuentes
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
    cpu_urls= [
        "https://www.cpubenchmark.net/cpu_value_available.html",
        "https://www.cpubenchmark.net/high_end_cpus.html",
        "https://www.cpubenchmark.net/mid_range_cpus.html",
        "https://www.cpubenchmark.net/midlow_range_cpus.html",
        "https://www.cpubenchmark.net/low_end_cpus.html",
        "https://www.cpubenchmark.net/desktop.html",
        "https://www.cpubenchmark.net/server.html",
        # Al final para no pisar precios actuales con históricos
        "https://www.cpubenchmark.net/cpu_value_alltime.html",
    ]
    frames= []
    for url in cpu_urls:
        try:
            frames.append(parse_chartlist(url))
        except Exception as e:
            print(f"  [aviso] Error descargando {url.split('/')[-1]}: {e}")

    # Se omite cpu_list.php porque su HTML estático solo devuelve CPUs Intel (0 AMD)
    merged= merge_sources(*frames)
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
    amd_n= name_clean.str.contains(r"AMD|Ryzen|Athlon|Threadripper|EPYC|FX-", case=False, na=False).sum()
    intel_n= name_clean.str.contains(r"Intel|Core|Xeon|Pentium|Celeron", case=False, na=False).sum()
    ryzen_n= name_clean.str.contains("Ryzen", case=False, na=False).sum()
    print(f"OK -> {len(out)} CPUs guardadas en {out_path} (Intel={intel_n}, AMD={amd_n}, Ryzen={ryzen_n})\n")


if __name__ == "__main__":
    update_gpus()
    update_cpus()