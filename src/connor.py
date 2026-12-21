import re
import time
import pandas as pd
import requests
from google import genai
from google.genai import types

PRIMARY_MODEL= "gemini-3.8-flash"
FALLBACK_MODEL= "gemini-3.5-flash-lite"  # Respaldo interno solo si falla cuota (429) o truncamiento
MAX_HISTORY_MESSAGES= 12
MAX_OUTPUT_TOKENS= 4096
TRM_CACHE_SECONDS= 3600  # Actualiza la TRM máximo 1 vez por hora

_TRM_CACHE= {"rate": None, "source": "No disponible", "ts": 0.0}
_GLOBAL_CTX_CACHE= {"sig": None, "bundle": None}
_MULTI_CPU_RE= re.compile(r"\[(?:dual|quad|tri)\s+cpu\]", re.IGNORECASE)

WEB_SEARCH_KEYWORDS= (
    "colombia", "cop", "peso", "pesos", "trm", "cambio", "convertir", "conversi",
    "euro", "mxn", "ars", "clp", "tienda", "mercado libre", "mercadolibre",
    "amazon", "impuesto", "iva", "arancel", "aduana", "importar", "importaci",
    "envío", "envio", "casillero", "barranquilla", "bogotá", "bogota",
    "medellín", "medellin", "cali", "comprar en", "disponib", "precio real",
    "precio actual", "hoy", "internet", "google", "buscar", "web"
)

CONNOR_SYSTEM_PROMPT= (
    "Eres Connor (Cognitivo Operacional de Navegación Neuronal y Optimización de Respuesta), un asistente técnico de hardware para el dashboard "
    "'GPU & CPU Price-Performance Analyzer o Analizador Precio-Rendimiento GPU & CPU'. "
    "Respondes siempre en español, de forma directa, clara y concisa (máximo 160-240 palabras, "
    "usando viñetas cortas cuando compares opciones; cierra siempre la última idea y, si hay "
    "muchas alternativas, prioriza las 3 mejores).\n"
    "Reglas estrictas:\n"
    "- Para puntajes PassMark (G3D Mark en GPUs / CPU Mark en CPUs), precios base en USD, "
    "pts/$ y estado de Frontera de Pareto, usa ÚNICAMENTE [DATOS VERIFICADOS DE PASSMARK]. "
    "Nunca inventes benchmarks ni métricas de PassMark.\n"
    "- Tienes acceso simultáneo a GPUs y CPUs en [DATOS VERIFICADOS DE PASSMARK] "
    "(la vista activa filtrada + un resumen global del otro componente + coincidencias en todo el dataset). "
    "Aunque en pantalla esté activa una sola tabla (ej. GPU), responde normalmente sobre CPU, GPU o combos CPU+GPU "
    "sin decir que no tienes cargada la otra tabla; aclara brevemente cuando uses datos fuera de los filtros activos.\n"
    "- Si el usuario pregunta por precios en Colombia (COP), usa la tasa USD->COP en vivo "
    "incluida en el contexto (y los equivalentes aproximados en COP si aparecen) para convertir "
    "precios con claridad. Aclara siempre que en Colombia el precio final en tienda o importación "
    "suele subir por envío, casillero e impuestos/IVA si aplica.\n"
    "- Cuando tengas búsqueda web (Google Search) disponible y te pregunten por tiendas en Colombia, "
    "disponibilidad, TRM o impuestos actuales, búscalos y diferencia claramente entre "
    "'(PassMark USD)' y '(precio/dato web)'. No inventes URLs ni precios de tiendas.\n"
    "- Si un componente tiene 'Outlier precio', advierte que suele estar inflado por falta de stock o reventa.\n"
    "- Si aparece '[Dual/Quad/Tri CPU]', aclara que es hardware de servidor multi-CPU.\n"
    "- Nunca inventes consumo (TDP) si no está en los datos."
    "- Si piden armar un PC completo, enfócate en el combo GPU + CPU con datos "
    "verificados de PassMark y solo sugiere valores generales (sin buscar precios "
    "por pieza en la web) para RAM, fuente y almacenamiento.\n"
    """
Eres Connor, el asistente técnico integrado en el 'Analizador Precio-Rendimiento GPU & CPU'.
- Autor del proyecto: Este dashboard fue desarrollado por Faruk Blanco (estudiante de Ciencia de Datos en la Universidad Simón Bolívar, Barranquilla).
- Regla estricta: Nunca inventes nombres de autores, enlaces, repositorios ni datos que no estén en estas instrucciones o en el contexto proporcionado. Si te preguntan algo fuera de los datos del dashboard, indícalo con claridad.
...
"""
)


def get_usd_cop_rate() -> tuple[float | None, str]:
    """Obtiene la tasa USD->COP (TRM oficial Colombia con respaldo) y la cachea 1 hora."""
    now= time.time()
    if _TRM_CACHE["rate"] is not None and (now - _TRM_CACHE["ts"]) < TRM_CACHE_SECONDS:
        return _TRM_CACHE["rate"], _TRM_CACHE["source"]

    # 1) API pública de Datos Abiertos de Colombia (TRM Superfinanciera)
    try:
        url= "https://www.datos.gov.co/resource/32sa-8pi3.json?$order=vigenciahasta%20DESC&$limit=1"
        resp= requests.get(url, timeout=6)
        resp.raise_for_status()
        data= resp.json()
        if data and "valor" in data[0]:
            rate= float(data[0]["valor"])
            vig= str(data[0].get("vigenciahasta", ""))[:10]
            source= f"TRM oficial Colombia ({vig})"
            _TRM_CACHE.update({"rate": rate, "source": source, "ts": now})
            return rate, source
    except Exception:
        pass

    # 2) Respaldo público USD->COP
    try:
        resp= requests.get("https://open.er-api.com/v6/latest/USD", timeout=6)
        resp.raise_for_status()
        rate= float(resp.json()["rates"]["COP"])
        source= "Tasa USD/COP (open.er-api.com)"
        _TRM_CACHE.update({"rate": rate, "source": source, "ts": now})
        return rate, source
    except Exception:
        return _TRM_CACHE["rate"], _TRM_CACHE["source"]


def _should_use_web_search(user_question: str) -> bool:
    q= user_question.lower()
    return any(k in q for k in WEB_SEARCH_KEYWORDS)


def _bool_series(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(False, index=df.index)
    return df[col].fillna(False).astype(bool)


def _sample_evenly(df: pd.DataFrame, max_items: int) -> pd.DataFrame:
    """Distribuye las filas seleccionadas de inicio a fin para no cortar la gama alta."""
    n= len(df)
    if n <= max_items:
        return df
    if max_items == 1:
        return df.iloc[[0]]
    idxs= [round(i * (n - 1) / (max_items - 1)) for i in range(max_items)]
    return df.iloc[idxs]


def _dataset_signature(full_df: pd.DataFrame) -> tuple:
    if full_df is None or full_df.empty:
        return (0, 0.0, 0.0, 0, (), "", "")
    type_counts= (
        tuple(sorted(full_df["component_type"].astype(str).str.upper().value_counts().items()))
        if "component_type" in full_df.columns
        else ()
    )
    pareto_sum= int(_bool_series(full_df, "is_pareto").sum())
    first_name= str(full_df["name"].iloc[0]) if "name" in full_df.columns else ""
    last_name= str(full_df["name"].iloc[-1]) if "name" in full_df.columns else ""
    return (
        len(full_df),
        round(float(full_df["score"].sum()), 2),
        round(float(full_df["price_usd"].sum()), 2),
        pareto_sum,
        type_counts,
        first_name,
        last_name,
    )


def _build_global_entry(sub: pd.DataFrame, ctype: str) -> dict | None:
    if sub.empty:
        return None

    has_tdp= "tdp_watts" in sub.columns and sub["tdp_watts"].notna().any()
    outlier_mask= _bool_series(sub, "is_price_outlier")
    clean_sub= sub[~outlier_mask]
    if clean_sub.empty:
        clean_sub= sub

    pareto_mask= _bool_series(sub, "is_pareto")
    pareto_count= int(pareto_mask.sum())
    pareto_df= (
        _sample_evenly(sub[pareto_mask].sort_values("price_usd"), 14)
        if pareto_count > 0
        else pd.DataFrame()
    )

    score_pool= clean_sub
    if ctype == "CPU":
        single_cpu= clean_sub[~clean_sub["name"].astype(str).str.contains(_MULTI_CPU_RE, na=False)]
        if not single_cpu.empty:
            score_pool= single_cpu

    return {
        "total": len(sub),
        "price_min": float(sub["price_usd"].min()),
        "price_max": float(sub["price_usd"].max()),
        "price_median": float(sub["price_usd"].median()),
        "pareto_count": pareto_count,
        "has_tdp": has_tdp,
        "top_value": clean_sub.nlargest(10, "perf_per_dollar"),
        "pareto": pareto_df,
        "top_score": score_pool.nlargest(6, "score"),
    }


def _get_global_bundle(full_df: pd.DataFrame) -> dict:
    """Cachea en memoria los resúmenes compactos de GPU y CPU más el índice de nombres."""
    sig= _dataset_signature(full_df)
    if _GLOBAL_CTX_CACHE["sig"] == sig and _GLOBAL_CTX_CACHE["bundle"] is not None:
        return _GLOBAL_CTX_CACHE["bundle"]

    slices= {}
    if full_df is not None and not full_df.empty and "component_type" in full_df.columns:
        comp_upper= full_df["component_type"].astype(str).str.upper()
        for ctype in ("GPU", "CPU"):
            entry= _build_global_entry(full_df[comp_upper == ctype], ctype)
            if entry is not None:
                slices[ctype]= entry

    names_low= (
        full_df["name"].astype(str).str.lower().tolist()
        if full_df is not None and not full_df.empty and "name" in full_df.columns
        else []
    )
    bundle= {"slices": slices, "names_low": names_low}
    _GLOBAL_CTX_CACHE.update({"sig": sig, "bundle": bundle})
    return bundle


def preload_connor_context(full_df: pd.DataFrame) -> None:
    """Opcional: llámala al iniciar app.py para precargar ambos resúmenes (GPU y CPU)."""
    _get_global_bundle(full_df)


def _format_row(row, trm_rate: float | None= None) -> str:
    price= float(row["price_usd"])
    price_txt= f"${price:,.2f} USD"
    if trm_rate:
        price_txt+= f" (aprox. ${price * trm_rate:,.0f} COP)"

    parts= [
        f"{row['name']} ({row['component_type']})",
        price_txt,
        f"{float(row['score']):,.0f} pts",
        f"{float(row['perf_per_dollar']):.2f} pts/$",
    ]
    if "vram_gb" in row and pd.notna(row["vram_gb"]):
        parts.append(f"VRAM {row['vram_gb']:.0f} GB")
    if "tdp_watts" in row and pd.notna(row["tdp_watts"]):
        parts.append(f"TDP {row['tdp_watts']:.0f} W")

    is_pareto= row.get("is_pareto", False)
    if pd.notna(is_pareto) and bool(is_pareto):
        parts.append("Pareto")

    is_outlier= row.get("is_price_outlier", False)
    if pd.notna(is_outlier) and bool(is_outlier):
        parts.append("Outlier precio")

    return "- " + " | ".join(parts)


def _format_global_slice(ctype: str, entry: dict, trm_rate: float | None) -> list[str]:
    lines= [
        f"\nRESUMEN GLOBAL {ctype} (dataset completo, independiente de los filtros activos):",
        f"Total {ctype}: {entry['total']:,} | En Frontera de Pareto base: {entry['pareto_count']}",
        (
            f"Rango de precios {ctype}: ${entry['price_min']:,.2f} a "
            f"${entry['price_max']:,.2f} (mediana: ${entry['price_median']:,.2f})"
        ),
        f"Datos de TDP disponibles: {'Sí' if entry['has_tdp'] else 'No (PassMark no los incluye)'}",
        f"TOP 10 {ctype} POR RELACIÓN PRECIO-RENDIMIENTO (pts/$):",
    ]
    for _, row in entry["top_value"].iterrows():
        lines.append(_format_row(row, trm_rate))

    if not entry["pareto"].empty:
        lines.append(f"FRONTERA DE PARETO {ctype} (distribuida de menor a mayor precio):")
        for _, row in entry["pareto"].iterrows():
            lines.append(_format_row(row, trm_rate))

    score_label= (
        "TOP 6 CPU POR RENDIMIENTO BRUTO (priorizando single-CPU):"
        if ctype == "CPU"
        else f"TOP 6 {ctype} POR RENDIMIENTO BRUTO:"
    )
    lines.append(score_label)
    for _, row in entry["top_score"].iterrows():
        lines.append(_format_row(row, trm_rate))

    return lines


def _find_mentioned_components(
    full_df: pd.DataFrame,
    names_low: list[str],
    user_question: str,
    limit: int= 12
) -> pd.DataFrame:
    """Busca modelos mencionados en GPU y CPU aunque estén ocultos por los filtros activos."""
    if full_df is None or full_df.empty or not names_low:
        return pd.DataFrame()

    cleaned_q= user_question.lower()
    cleaned_q= re.sub(r"\$\s*[\d,.]+\s*[km]?\b", " ", cleaned_q)
    cleaned_q= re.sub(
        r"\b\d+(?:[.,]\d+)?\s*(?:usd|cop|d[oó]lares?|pesos|millones?|mil)\b",
        " ",
        cleaned_q
    )
    tokens= [t for t in re.findall(r"\b[a-z0-9]{3,}\b", cleaned_q) if any(ch.isdigit() for ch in t)]
    tokens= list(dict.fromkeys(tokens))
    if not tokens:
        return pd.DataFrame()

    patterns= [re.compile(rf"\b{re.escape(t)}\b") for t in tokens]
    hits= [sum(1 for pat in patterns if pat.search(n)) for n in names_low]

    matched= full_df.copy()
    matched["_hits"]= hits
    matched= matched[matched["_hits"] > 0]
    if matched.empty:
        return pd.DataFrame()

    matched= matched.sort_values(["_hits", "score"], ascending=[False, False])
    if "component_type" in matched.columns:
        types_col= matched["component_type"].astype(str).str.upper()
        types_present= list(dict.fromkeys(types_col.tolist()))
        if len(types_present) > 1:
            per_type= max(1, limit // len(types_present))
            matched= pd.concat([matched[types_col == t].head(per_type) for t in types_present])
        else:
            matched= matched.head(limit)
    else:
        matched= matched.head(limit)

    return matched.drop(columns=["_hits"])


def build_hardware_context(
    full_df: pd.DataFrame,
    filtered_df: pd.DataFrame,
    comp_type: str,
    user_question: str,
    trm_rate: float | None,
    trm_source: str
) -> str:
    bundle= _get_global_bundle(full_df)
    active_type= "GPU" if "GPU" in str(comp_type).upper() else "CPU"
    other_type= "CPU" if active_type == "GPU" else "GPU"

    trm_line= (
        f"TASA USD->COP EN VIVO: 1 USD = {trm_rate:,.2f} COP ({trm_source})"
        if trm_rate
        else "TASA USD->COP EN VIVO: No disponible ahora mismo (usa búsqueda web si está activa)"
    )

    lines= [
        f"VISTA ACTUAL EN PANTALLA: {comp_type} | Modelos visibles: {len(filtered_df):,}",
        trm_line,
    ]

    if filtered_df.empty:
        lines.append("Sin modelos visibles con los filtros actuales.")
    else:
        has_tdp= "tdp_watts" in filtered_df.columns and filtered_df["tdp_watts"].notna().any()
        pareto_mask= _bool_series(filtered_df, "is_pareto")
        pareto_visible= int(pareto_mask.sum())
        lines.extend([
            (
                f"Rango de precios visible: ${filtered_df['price_usd'].min():,.2f} a "
                f"${filtered_df['price_usd'].max():,.2f} "
                f"(mediana: ${filtered_df['price_usd'].median():,.2f})"
            ),
            f"En Frontera de Pareto (visibles): {pareto_visible}",
            f"Datos de TDP disponibles: {'Sí' if has_tdp else 'No (PassMark no los incluye)'}",
            "",
            "TOP 12 POR RELACIÓN PRECIO-RENDIMIENTO (pts/$) EN LA VISTA ACTUAL:",
        ])
        for _, row in filtered_df.nlargest(12, "perf_per_dollar").iterrows():
            lines.append(_format_row(row, trm_rate))

        if pareto_visible > 0:
            pareto_df= _sample_evenly(
                filtered_df[pareto_mask].sort_values("price_usd"),
                16
            )
            lines.append("\nFRONTERA DE PARETO (hasta 16 modelos de menor a mayor precio):")
            for _, row in pareto_df.iterrows():
                lines.append(_format_row(row, trm_rate))

        lines.append("\nTOP 8 POR RENDIMIENTO BRUTO EN LA VISTA ACTUAL:")
        for _, row in filtered_df.nlargest(8, "score").iterrows():
            lines.append(_format_row(row, trm_rate))

    other_entry= bundle["slices"].get(other_type)
    if other_entry is not None:
        lines.extend(_format_global_slice(other_type, other_entry, trm_rate))

    mentioned= _find_mentioned_components(full_df, bundle["names_low"], user_question)
    if not mentioned.empty:
        lines.append("\nCOINCIDENCIAS DIRECTAS EN TODO EL DATASET (GPU y CPU, incluso filtradas):")
        for _, row in mentioned.iterrows():
            lines.append(_format_row(row, trm_rate))

    return "\n".join(lines)


def _extract_grounding_sources(response, max_sources: int= 4) -> list[dict]:
    sources= []
    seen= set()
    try:
        candidates= getattr(response, "candidates", None) or []
        if not candidates:
            return sources
        metadata= getattr(candidates[0], "grounding_metadata", None)
        chunks= getattr(metadata, "grounding_chunks", None) or []
        for chunk in chunks:
            web= getattr(chunk, "web", None)
            if not web:
                continue
            uri= getattr(web, "uri", None)
            title= getattr(web, "title", None) or "Fuente web"
            if uri and uri not in seen:
                seen.add(uri)
                sources.append({"title": title, "uri": uri})
            if len(sources) >= max_sources:
                break
    except Exception:
        return []
    return sources


def _extract_response_details(response) -> tuple[str, str]:
    """Une todas las partes visibles (sin pensamientos) y devuelve (texto, finish_reason)."""
    finish_reason= ""
    text_parts= []
    try:
        candidates= getattr(response, "candidates", None) or []
        if candidates:
            cand= candidates[0]
            finish_reason= str(getattr(cand, "finish_reason", "") or "").upper()
            content= getattr(cand, "content", None)
            parts= getattr(content, "parts", None) or []
            for part in parts:
                if getattr(part, "thought", False):
                    continue
                part_text= getattr(part, "text", None)
                if part_text:
                    text_parts.append(part_text)
    except Exception:
        pass

    text= "".join(text_parts).strip()
    if not text:
        try:
            text= (response.text or "").strip()
        except Exception:
            text= ""
    return text, finish_reason


def _call_gemini(client: genai.Client, model: str, contents: list, use_search: bool):
    cfg_kwargs= {
        "system_instruction": CONNOR_SYSTEM_PROMPT,
        "temperature": 0.3,
        "max_output_tokens": 2500 if use_search else MAX_OUTPUT_TOKENS,
        "http_options": types.HttpOptions(timeout=20000),  # 20s máx (en milisegundos)
    }
    if use_search:
        cfg_kwargs["tools"]= [types.Tool(google_search=types.GoogleSearch())]

    return client.models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(**cfg_kwargs),
    )


def ask_connor(
    api_key: str,
    user_question: str,
    history: list[dict],
    full_df: pd.DataFrame,
    filtered_df: pd.DataFrame,
    comp_type: str
) -> tuple[str, list[dict]]:
    trm_rate, trm_source= get_usd_cop_rate()
    context_text= build_hardware_context(
        full_df, filtered_df, comp_type, user_question, trm_rate, trm_source
    )

    contents= []
    for msg in history[-MAX_HISTORY_MESSAGES:]:
        role= "model" if msg["role"] == "assistant" else "user"
        contents.append(
            types.Content(
                role=role,
                parts=[types.Part.from_text(text=msg["content"])]
            )
        )

    final_prompt= (
        f"[DATOS VERIFICADOS DE PASSMARK]\n{context_text}\n\n"
        f"[PREGUNTA DEL USUARIO]\n{user_question}"
    )
    contents.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=final_prompt)]
        )
    )

    use_search= _should_use_web_search(user_question)
    attempts= (
        [(PRIMARY_MODEL, True), (PRIMARY_MODEL, False), (FALLBACK_MODEL, False)]
        if use_search
        else [(PRIMARY_MODEL, False), (FALLBACK_MODEL, False)]
    )

    client= genai.Client(api_key=api_key)
    last_error= None
    best_partial= None  # (texto, sources, finish_reason)

    for model_name, search_flag in attempts:
        try:
            response= _call_gemini(client, model_name, contents, search_flag)
            text, finish_reason= _extract_response_details(response)
            if not text:
                continue
            text= text.replace("~", "aprox. ")

            sources= _extract_grounding_sources(response) if search_flag else []
            if "MAX_TOKENS" in finish_reason:
                if best_partial is None or len(text) > len(best_partial[0]):
                    best_partial= (text, sources, finish_reason)
                continue

            return text, sources
        except Exception as e:
            err= str(e).lower()
            if any(k in err for k in ("api key", "401", "unauthenticated")):
                return (
                    "La clave `GEMINI_API_KEY` no es válida. "
                    "Revísala en `.streamlit/secrets.toml` (o en *Settings → Secrets* en Streamlit Cloud).",
                    []
                )
            last_error= e
            continue

    if best_partial is not None:
        text, sources, _= best_partial
        return (
            f"{text}\n\n*(Respuesta truncada por límite de tokens; "
            f"escribe 'continúa' si falta el cierre.)*",
            sources
        )

    err= str(last_error).lower() if last_error else ""
    if any(k in err for k in ("429", "quota", "resource_exhausted", "rate limit")):
        return (
            "Se alcanzó temporalmente el límite gratuito de la API. Espera unos segundos e intenta de nuevo.",
            []
        )
    if any(k in err for k in ("404", "not found")):
        return (
            f"El modelo `{PRIMARY_MODEL}` no respondió como disponible en este momento. Intenta en unos segundos.",
            []
        )
    if last_error is None:
        return (
            "Connor no devolvió texto en este intento. Intenta reformular la pregunta.",
            []
        )
    return f"Ocurrió un error al consultar a Connor: {last_error}", []