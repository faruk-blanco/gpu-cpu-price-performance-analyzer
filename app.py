from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Analizador de Precio-Rendimiento de GPUs y CPUs",
    page_icon="",
    layout="wide"
)

DATA_PATH= Path("data/processed/hardware_metrics.parquet")


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_parquet(DATA_PATH)


def main():
    st.title("Analizador de Precio-Rendimiento de GPUs y CPUs")

    if not DATA_PATH.exists():
        st.error(f"No se encontró `{DATA_PATH}`. Ejecuta primero `src/cleaner.py` y `src/metrics.py`.")
        return

    df= load_data()

    gpu_dates= df.loc[df["component_type"] == "GPU", "date"].dropna()
    cpu_dates= df.loc[df["component_type"] == "CPU", "date"].dropna()
    gpu_year= str(gpu_dates.max())[:4] if not gpu_dates.empty else "N/D"
    cpu_date= str(cpu_dates.max())[:10] if not cpu_dates.empty else "N/D"
    has_tdp= "tdp_watts" in df.columns and df["tdp_watts"].notna().any()
    eficiencia_txt= ", eficiencia energética" if has_tdp else ""

    st.markdown(
    f"Encuentra los mejores componentes según su relación **calidad-precio**{eficiencia_txt} "
    f"entre **{len(df):,}** opciones reales de PassMark (GPUs hasta el **{gpu_year}** · CPUs hasta el **{cpu_date}**). "
    "Usamos los puntajes (`pts`) de *G3D Mark* y *CPU Mark* para medir el rendimiento: **a mayor puntaje, mejor**."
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
    if only_pareto:
        subset= subset[subset["is_pareto"]]

    if subset.empty:
        st.warning("No hay componentes que coincidan con los filtros seleccionados.")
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


if __name__ == "__main__":
    main()