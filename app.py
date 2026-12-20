import os
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.connor import ask_connor, get_usd_cop_rate

st.set_page_config(
    page_title="Analizador Precio-Rendimiento GPU & CPU",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)
st.markdown(
    """
    <style>
      /* AMD (1.ª etiqueta) */
      div[data-testid="stMultiSelect"] span[data-baseweb="tag"]:nth-of-type(1) {
        background-color: #ED1C24 !important;
        color: #FFFFFF !important;
      }
      /* Intel (2.ª etiqueta) */
      div[data-testid="stMultiSelect"] span[data-baseweb="tag"]:nth-of-type(2) {
        background-color: #0071C5 !important;
        color: #FFFFFF !important;
      }
      /* NVIDIA (3.ª etiqueta) */
      div[data-testid="stMultiSelect"] span[data-baseweb="tag"]:nth-of-type(3) {
        background-color: #76B900 !important;
        color: #000000 !important;
      }
      /* Other (4.ª etiqueta) */
      div[data-testid="stMultiSelect"] span[data-baseweb="tag"]:nth-of-type(4) {
        background-color: #6B7280 !important;
        color: #FFFFFF !important;
      }

      /* Color de la 'x' en NVIDIA */
      div[data-testid="stMultiSelect"] span[data-baseweb="tag"]:nth-of-type(3) svg {
        fill: #000000 !important;
      }
      /* Color de la 'x' en AMD, Intel y Other */
      div[data-testid="stMultiSelect"] span[data-baseweb="tag"]:nth-of-type(1) svg,
      div[data-testid="stMultiSelect"] span[data-baseweb="tag"]:nth-of-type(2) svg,
      div[data-testid="stMultiSelect"] span[data-baseweb="tag"]:nth-of-type(4) svg {
        fill: #FFFFFF !important;
      }
    </style>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    """
    <style>
      /* --- Base global fluida --- */
      .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        padding-left: clamp(0.75rem, 2.5vw, 2.5rem);
        padding-right: clamp(0.75rem, 2.5vw, 2.5rem);
        max-width: 100%;
      }

      /* Evita desbordamientos horizontales por textos largos o URLs */
      [data-testid="stChatMessageContent"],
      [data-testid="stMarkdownContainer"] {
        overflow-wrap: anywhere;
        word-break: break-word;
      }

      /* Tablas y gráficas siempre dentro del ancho disponible */
      [data-testid="stDataFrame"],
      [data-testid="stPlotlyChart"] {
        width: 100% !important;
        max-width: 100% !important;
        overflow-x: auto;
      }

      /* Etiquetas de filtros (ej. Marca) se ajustan en varias líneas si falta espacio */
      div[data-baseweb="select"] > div {
        flex-wrap: wrap;
      }

      /* --- Laptops bajitas (ej. 1366x768) --- */
      @media (max-height: 820px) {
        .block-container {
          padding-top: 0.9rem;
          padding-bottom: 1.2rem;
        }
        [data-testid="stChatMessage"] {
          padding: 0.55rem 0.7rem;
        }
        [data-testid="stMetric"] {
          padding: 0.4rem 0.6rem;
        }
      }

      /* --- Tablets y pantallas medianas (<= 1024px) --- */
      @media (max-width: 1024px) {
        /* Hace que las tarjetas de métricas y columnas respiren mejor */
        [data-testid="stHorizontalBlock"] {
          flex-wrap: wrap;
          gap: 0.75rem;
        }
        [data-testid="stHorizontalBlock"] > [data-testid="column"],
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
          min-width: 240px;
          flex: 1 1 240px;
        }
        /* Títulos escalables */
        h1 { font-size: clamp(1.4rem, 3.2vw, 2rem) !important; }
        h2 { font-size: clamp(1.2rem, 2.6vw, 1.5rem) !important; }
        h3 { font-size: clamp(1.05rem, 2.2vw, 1.25rem) !important; }
      }

      /* --- Celulares (<= 768px) --- */
      @media (max-width: 768px) {
        .block-container {
          padding-top: 0.75rem;
          padding-left: 0.65rem;
          padding-right: 0.65rem;
        }
        /* Apila las columnas verticalmente */
        [data-testid="stHorizontalBlock"] > [data-testid="column"],
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
          min-width: 100% !important;
          flex: 1 1 100% !important;
        }
        /* Pestañas con scroll horizontal limpio en móvil */
        [data-testid="stTabs"] [role="tablist"] {
          overflow-x: auto;
          flex-wrap: nowrap;
        }
        [data-testid="stChatMessageContent"] {
          font-size: 0.92rem;
        }
        [data-testid="stMetricValue"] {
          font-size: 1.35rem !important;
        }
      }
    </style>
    """,
    unsafe_allow_html=True,
)

# Permite arrastrar la barra lateral libremente y ampliar su tope máximo
st.markdown(
    """
    <style>
    @media (min-width: 768px) {
        section[data-testid="stSidebar"][aria-expanded="true"] {
            max-width: 700px !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

DATA_PATH= Path("data/processed/hardware_metrics.parquet")

BRAND_COLORS= {
    "NVIDIA": "#76B900",  # Verde NVIDIA
    "AMD": "#ED1C24",     # Rojo AMD
    "Intel": "#0071C5",   # Azul Intel
    "Other": "#808080",   # Gris
    "Others": "#808080",  # Gris
}


@st.cache_data
def load_data(file_mtime: float, file_size: int) -> pd.DataFrame:
    return pd.read_parquet(DATA_PATH)


def compute_pareto_mask(frame: pd.DataFrame) -> pd.Series:
    if frame.empty:
        return pd.Series(dtype=bool, index=frame.index)
    ordered= frame.sort_values(["price_usd", "score"], ascending=[True, False])
    best_score= -float("inf")
    pareto_idx= []
    for idx, row in ordered.iterrows():
        if row["score"] > best_score:
            pareto_idx.append(idx)
            best_score= row["score"]
    return pd.Series(frame.index.isin(pareto_idx), index=frame.index)


def get_api_key() -> str | None:
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    return os.getenv("GEMINI_API_KEY")


def _render_chat_msg(msg: dict):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            links= " · ".join(f"[{s['title']}]({s['uri']})" for s in msg["sources"])
            st.caption(f"Fuentes web: {links}")


def render_connor_sidebar(df: pd.DataFrame, filtered: pd.DataFrame, comp_type: str):
    with st.sidebar:
        st.divider()
        st.subheader("Asistente IA — Connor")

        trm_rate, _= get_usd_cop_rate()
        if trm_rate:
            st.caption(f"TRM actual: **${trm_rate:,.0f} COP**")

        api_key= get_api_key()
        if not api_key:
            st.warning(
                "Agrega `GEMINI_API_KEY = \"TU_CLAVE\"` en `.streamlit/secrets.toml` "
                "(o en **Settings → Secrets** en Streamlit Cloud)."
            )
            return

        if "connor_messages" not in st.session_state:
            st.session_state["connor_messages"]= []

        col_info, col_clear= st.columns([1.8, 1.0], vertical_alignment="center")
        col_info.caption(f"**{len(filtered):,} {comp_type}s** visibles")
        if col_clear.button("Limpiar", use_container_width=True, key="connor_clear"):
            st.session_state["connor_messages"]= []
            st.rerun()

        pending_prompt= None
        if st.button(f"Top 3 {comp_type} valor", use_container_width=True, key="q_top3"):
            pending_prompt= f"Recomiéndame las 3 mejores {comp_type} calidad-precio de la vista actual y explica por qué."
        if st.button("Presupuesto de $300 USD", use_container_width=True, key="q_budget"):
            pending_prompt= f"Tengo un presupuesto máximo de $300 USD. ¿Qué {comp_type} me conviene según los datos actuales?"
        if st.button("Precios en Colombia (COP)", use_container_width=True, key="q_cop"):
            pending_prompt= f"Convierte a pesos colombianos (COP) el Top 3 calidad-precio de {comp_type} y dime qué considerar al comprar en Colombia."

        chat_box= st.container(height=340)
        with chat_box:
            if not st.session_state["connor_messages"]:
                with st.chat_message("assistant"):
                    st.markdown(
                        f"Hola, soy **Connor**. Veo **{len(filtered):,} {comp_type}s** con tus filtros. "
                        "Pregúntame en USD o en pesos colombianos (COP)."
                    )
            for msg in st.session_state["connor_messages"]:
                _render_chat_msg(msg)

        user_input= st.chat_input(f"Pregúntale a Connor ({comp_type})...", key="connor_chat_input")
        prompt= pending_prompt or user_input

        if prompt:
            user_msg= {"role": "user", "content": prompt}
            st.session_state["connor_messages"].append(user_msg)
            with chat_box:
                _render_chat_msg(user_msg)
                with st.chat_message("assistant"):
                    with st.spinner("Analizando..."):
                        reply, sources= ask_connor(
                            api_key=api_key,
                            user_question=prompt,
                            history=st.session_state["connor_messages"][:-1],
                            full_df=df,
                            filtered_df=filtered,
                            comp_type=comp_type
                        )
                    st.markdown(reply)
                    if sources:
                        links= " · ".join(f"[{s['title']}]({s['uri']})" for s in sources)
                        st.caption(f"Fuentes web: {links}")
            st.session_state["connor_messages"].append(
                {"role": "assistant", "content": reply, "sources": sources}
            )


def main():
    st.title("Analizador Precio-Rendimiento GPU & CPU")

    if not DATA_PATH.exists():
        st.error(f"No se encontró `{DATA_PATH}`. Ejecuta primero `src/cleaner.py` y `src/metrics.py`.")
        return

    stat= DATA_PATH.stat()
    df= load_data(stat.st_mtime, stat.st_size)

    gpu_dates= df.loc[df["component_type"] == "GPU", "date"].dropna()
    gpu_year= str(gpu_dates.max())[:4] if not gpu_dates.empty else "N/D"
    has_tdp= "tdp_watts" in df.columns and df["tdp_watts"].notna().any()
    eficiencia_txt= ", eficiencia energética" if has_tdp else ""

    st.markdown(
        f"Explora la relación **precio-rendimiento**{eficiencia_txt} y la **Frontera de Pareto** "
        f"sobre **{len(df):,}** componentes reales de PassMark "
        f"(datos actualizados a {gpu_year}). "
        "El **puntaje (`pts`)** usa *PassMark G3D Mark* en GPUs y *PassMark CPU Mark* en CPUs (**mayor es mejor**)."
    )

    # --- Sidebar Filters ---
    st.sidebar.header("Filtros")
    comp_type= st.sidebar.radio("Tipo de componente", ["GPU", "CPU"], horizontal=True)
    subset= df[df["component_type"] == comp_type].copy()

    if comp_type == "CPU":
        hide_multi= st.sidebar.checkbox("Ocultar multi-CPU ([Dual/Quad])", value=True)
        if hide_multi:
            subset= subset[
                ~subset["name"].str.contains(r"\[(?:Dual|Quad|Tri) CPU\]", case=False, na=False, regex=True)
            ]

        hide_server_old= st.sidebar.checkbox(
            "Ocultar servidor y gamas antiguas (Xeon, EPYC, Pentium, Celeron, Core 2)",
            value=True
        )
        if hide_server_old:
            subset= subset[
                ~subset["name"].str.contains(
                    r"\b(?:Xeon|EPYC|Pentium|Celeron|Atom|Core\s*2|Core2|Itanium)\b",
                    case=False,
                    na=False,
                    regex=True
                )
            ]

    available_brands= sorted(subset["brand"].dropna().unique())
    selected_brands= st.sidebar.multiselect(
        "Marca",
        available_brands,
        default=available_brands,
        key=f"brands_{comp_type}"
    )
    subset= subset[subset["brand"].isin(selected_brands)]

    hide_outliers= st.sidebar.checkbox("Ocultar outliers de precio (IQR)", value=True)
    if hide_outliers and "is_price_outlier" in subset.columns:
        subset= subset[~subset["is_price_outlier"]]

    only_pareto= st.sidebar.checkbox("Mostrar solo Frontera de Pareto", value=False)

    if subset.empty:
        st.warning("No hay componentes que coincidan con los filtros seleccionados.")
        return

    score_min= st.sidebar.number_input(
        "Puntaje mínimo (pts)",
        min_value=0.0,
        value=0.0,
        step=1000.0,
        key=f"score_min_{comp_type}"
    )
    if score_min > 0:
        subset= subset[subset["score"] >= score_min]
        if subset.empty:
            st.warning("No hay componentes por encima de ese puntaje mínimo.")
            return

    min_p= float(subset["price_usd"].min())
    max_p= float(subset["price_usd"].max())

    st.sidebar.write("Rango de precio (USD)")
    col_min, col_max= st.sidebar.columns(2)
    price_min= col_min.number_input(
        "Mín ($)",
        min_value=0.0,
        value=min_p,
        step=10.0,
        key=f"price_min_{comp_type}"
    )
    price_max= col_max.number_input(
        "Máx ($)",
        min_value=0.0,
        value=max_p,
        step=10.0,
        key=f"price_max_{comp_type}"
    )

    filtered= subset[
        (subset["price_usd"] >= price_min) &
        (subset["price_usd"] <= price_max)
    ].copy()

    if filtered.empty:
        st.warning("Ajusta el rango de precio para ver resultados.")
        return

    # Recalcula la Frontera de Pareto sobre la vista filtrada actual
    filtered["is_pareto"]= compute_pareto_mask(filtered)

    if only_pareto:
        filtered= filtered[filtered["is_pareto"]].copy()
        if filtered.empty:
            st.warning("No hay componentes en la Frontera de Pareto con estos filtros.")
            return

    has_tdp_view= "tdp_watts" in filtered.columns and filtered["tdp_watts"].notna().any()

    # --- KPIs ---
    best_row= filtered.loc[filtered["perf_per_dollar"].idxmax()]
    c1, c2, c3, c4= st.columns(4)
    c1.metric("Componentes visibles", f"{len(filtered):,}")
    c2.metric("En Frontera de Pareto", f"{int(filtered['is_pareto'].sum())}")
    c3.metric("Precio mediano", f"${filtered['price_usd'].median():,.0f}")
    c4.metric(
        "Mejor valor ($/perf)",
        best_row["name"][:22],
        f"{best_row['perf_per_dollar']:.2f} pts/$"
    )

    st.divider()

    # --- Gráfico 1: Precio vs Rendimiento + Frontera de Pareto ---
    st.subheader(f"Precio vs. Rendimiento ({comp_type})")
    if has_tdp_view:
        scatter_custom= ["name", "perf_per_dollar", "tdp_watts"]
        hover_tpl= (
            "<b>%{customdata[0]}</b><br>"
            "Precio: $%{x:,.2f}<br>"
            "Rendimiento: %{y:,.0f} pts<br>"
            "Valor: %{customdata[1]:.2f} pts/$<br>"
            "TDP: %{customdata[2]:.0f} W"
            "<extra></extra>"
        )
    else:
        scatter_custom= ["name", "perf_per_dollar"]
        hover_tpl= (
            "<b>%{customdata[0]}</b><br>"
            "Precio: $%{x:,.2f}<br>"
            "Rendimiento: %{y:,.0f} pts<br>"
            "Valor: %{customdata[1]:.2f} pts/$"
            "<extra></extra>"
        )

    fig= px.scatter(
        filtered,
        x="price_usd",
        y="score",
        color="brand",
        color_discrete_map=BRAND_COLORS,
        custom_data=scatter_custom,
        labels={"price_usd": "Precio (USD)", "score": "Puntaje de rendimiento", "brand": "Marca"},
        height=500
    )
    fig.update_traces(hovertemplate=hover_tpl)

    pareto_pts= filtered[filtered["is_pareto"]].sort_values("price_usd")
    if not pareto_pts.empty:
        fig.add_trace(
            go.Scatter(
                x=pareto_pts["price_usd"],
                y=pareto_pts["score"],
                mode="lines+markers",
                name="Frontera de Pareto",
                line=dict(color="#FFD700", width=2.5, dash="dash"),
                marker=dict(size=9, symbol="diamond", color="#FFD700"),
                text=pareto_pts["name"],
                hovertemplate="<b>%{text}</b><br>Precio: $%{x:,.2f}<br>Score: %{y:,.0f}<extra>Pareto</extra>"
            )
        )

    st.plotly_chart(fig, use_container_width=True)

    # --- Gráfico 2: Top 15 Rendimiento por Dólar ---
    st.subheader("Top 15 mejor relación Rendimiento / Dólar")
    top15= filtered.nlargest(15, "perf_per_dollar").sort_values("perf_per_dollar", ascending=True)
    fig_bar= px.bar(
        top15,
        x="perf_per_dollar",
        y="name",
        color="brand",
        color_discrete_map=BRAND_COLORS,
        orientation="h",
        hover_data={"price_usd": ":$.2f", "score": ":,.0f"},
        labels={"perf_per_dollar": "Puntos por dólar", "name": "Componente", "brand": "Marca"},
        height=460
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    # --- Tabla de datos ---
    st.subheader("Detalle de componentes")
    if not has_tdp_view:
        st.caption("La fuente actual de PassMark no incluye TDP, por lo que `tdp_watts` y `perf_per_watt` se ocultan automáticamente.")

    display_cols= [
        "name", "brand", "price_usd", "score",
        "perf_per_dollar", "tdp_watts", "perf_per_watt", "is_pareto"
    ]
    display_cols= [c for c in display_cols if c in filtered.columns and filtered[c].notna().any()]

    st.dataframe(
        filtered[display_cols].sort_values("perf_per_dollar", ascending=False),
        use_container_width=True,
        hide_index=True
    )

    # --- Asistente IA: Connor en la barra lateral ---
    render_connor_sidebar(df, filtered, comp_type)


if __name__ == "__main__":
    main()