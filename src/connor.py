import re
import time
import pandas as pd
import requests
from google import genai
from google.genai import types

PRIMARY_MODEL= "gemini-3.8-flash"
FALLBACK_MODEL= "gemini-3.5-flash-lite"  # Respaldo interno solo si falla cuota (429)
MAX_HISTORY_MESSAGES= 12
TRM_CACHE_SECONDS= 3600  # Actualiza la TRM máximo 1 vez por hora

_TRM_CACHE= {"rate": None, "source": "No disponible", "ts": 0.0}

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
    "usando viñetas cortas cuando compares opciones).\n"
    "Reglas estrictas:\n"
    "- Para puntajes PassMark (G3D Mark en GPUs / CPU Mark en CPUs), precios base en USD, "
    "pts/$ y estado de Frontera de Pareto, usa ÚNICAMENTE [DATOS VERIFICADOS DE PASSMARK]. "
    "Nunca inventes benchmarks ni métricas de PassMark.\n"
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


def _format_row(row, trm_rate: float | None= None) -> str:
    price= float(row["price_usd"])
    price_txt= f"${price:,.2f} USD"
    if trm_rate:
        price_txt+= f" (~${price * trm_rate:,.0f} COP)"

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
    if bool(row.get("is_pareto", False)):
        parts.append("Pareto")
    if bool(row.get("is_price_outlier", False)):
        parts.append("Outlier precio")
    return "- " + " | ".join(parts)


def _find_mentioned_components(full_df: pd.DataFrame, user_question: str, limit: int= 12) -> pd.DataFrame:
    """Busca modelos mencionados aunque estén ocultos por los filtros activos."""
    cleaned_q= user_question.lower()
    cleaned_q= re.sub(r"\$\s*[\d,.]+", " ", cleaned_q)
    cleaned_q= re.sub(r"\b\d+(?:[.,]\d+)?\s*(?:usd|d[oó]lares?|pesos|cop|millones?|k)\b", " ", cleaned_q)
    tokens= [t for t in re.findall(r"\b[a-z0-9]{3,}\b", cleaned_q) if any(ch.isdigit() for ch in t)]
    tokens= list(dict.fromkeys(tokens))
    if not tokens:
        return pd.DataFrame()

    patterns= [re.compile(rf"\b{re.escape(t)}\b") for t in tokens]
    names_low= full_df["name"].astype(str).str.lower()
    hits= [sum(1 for pat in patterns if pat.search(n)) for n in names_low]

    matched= full_df.copy()
    matched["_hits"]= hits
    matched= matched[matched["_hits"] > 0]
    if matched.empty:
        return pd.DataFrame()

    matched= matched.sort_values(["_hits", "score"], ascending=[False, False]).head(limit)
    return matched.drop(columns=["_hits"])


def build_hardware_context(
    full_df: pd.DataFrame,
    filtered_df: pd.DataFrame,
    comp_type: str,
    user_question: str,
    trm_rate: float | None,
    trm_source: str
) -> str:
    has_tdp= "tdp_watts" in filtered_df.columns and filtered_df["tdp_watts"].notna().any()
    trm_line= (
        f"TASA USD->COP EN VIVO: 1 USD = {trm_rate:,.2f} COP ({trm_source})"
        if trm_rate
        else "TASA USD->COP EN VIVO: No disponible ahora mismo (usa búsqueda web si está activa)"
    )

    lines= [
        f"VISTA ACTUAL: {comp_type} | Modelos visibles: {len(filtered_df):,}",
        trm_line,
        (
            f"Rango de precios visible: ${filtered_df['price_usd'].min():,.2f} a "
            f"${filtered_df['price_usd'].max():,.2f} "
            f"(mediana: ${filtered_df['price_usd'].median():,.2f})"
        ),
        f"En Frontera de Pareto (visibles): {int(filtered_df['is_pareto'].sum())}",
        f"Datos de TDP disponibles: {'Sí' if has_tdp else 'No (PassMark no los incluye)'}",
        "",
        "TOP 12 POR RELACIÓN PRECIO-RENDIMIENTO (pts/$) EN LA VISTA ACTUAL:",
    ]
    for _, row in filtered_df.nlargest(12, "perf_per_dollar").iterrows():
        lines.append(_format_row(row, trm_rate))

    pareto_df= filtered_df[filtered_df["is_pareto"]].sort_values("price_usd").head(16)
    if not pareto_df.empty:
        lines.append("\nFRONTERA DE PARETO (hasta 16 modelos ordenados por precio):")
        for _, row in pareto_df.iterrows():
            lines.append(_format_row(row, trm_rate))

    lines.append("\nTOP 8 POR RENDIMIENTO BRUTO EN LA VISTA ACTUAL:")
    for _, row in filtered_df.nlargest(8, "score").iterrows():
        lines.append(_format_row(row, trm_rate))

    mentioned= _find_mentioned_components(full_df, user_question)
    if not mentioned.empty:
        lines.append("\nCOINCIDENCIAS DIRECTAS EN TODO EL DATASET (incluso si están filtradas):")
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


def _call_gemini(client: genai.Client, model: str, contents: list, use_search: bool):
    cfg_kwargs= {
        "system_instruction": CONNOR_SYSTEM_PROMPT,
        "temperature": 0.3,
        "max_output_tokens": 1200,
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

    for model_name, search_flag in attempts:
        try:
            response= _call_gemini(client, model_name, contents, search_flag)
            if response and response.text:
                sources= _extract_grounding_sources(response) if search_flag else []
                return response.text.strip(), sources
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
    return f"Ocurrió un error al consultar a Connor: {last_error}", []