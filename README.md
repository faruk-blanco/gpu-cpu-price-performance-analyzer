# GPU & CPU Price-Performance Analyzer

Dashboard interactivo para analizar la relación **precio-rendimiento** y la **Frontera de Pareto** de tarjetas gráficas (GPU) y procesadores (CPU) con datos reales y actualizados de **PassMark** (diciembre de 2026: **620 GPUs** y **1,975 CPUs**, **2,595 componentes** en total).

---

## ¿Qué hace el proyecto?

* **Descarga datos actualizados** directamente desde PassMark (modelos, precios en USD y puntajes *G3D Mark* / *CPU Mark*).
* **Limpia y prepara los datos** unificando nombres, detectando marcas (`NVIDIA`, `AMD`, `Intel`), cruzando memoria **VRAM** en GPUs y calculando métricas de valor (`perf_per_dollar`), **Frontera de Pareto** y valores atípicos de precio (**IQR**).
* **Muestra un dashboard en Streamlit** con:
  * Gráfico interactivo **Precio vs. Rendimiento** con la línea de la **Frontera de Pareto**.
  * Gráfico **Top 15** con mejor relación puntos por dólar.
  * Filtros en la barra lateral por tipo (`GPU` / `CPU`), marca, rango de precio, *outliers* de precio, Frontera de Pareto y opción para ocultar servidores multi-CPU (`[Dual/Quad/Tri CPU]`).
  * Indicadores clave (KPIs) y tabla ordenable de componentes.

---

## Estructura del proyecto

```text
gpu-cpu-price-performance-analyzer/
├── app.py                      # Dashboard interactivo en Streamlit
├── README.md                   # Esta guía
├── src/
│   ├── update_data.py          # Descarga GPUs y CPUs actualizadas desde PassMark
│   ├── cleaner.py              # Limpia, normaliza y une VRAM -> hardware_clean.parquet
│   └── metrics.py              # Calcula pts/$, Pareto y outliers -> hardware_metrics.parquet
└── data/
    ├── raw/
    │   ├── GPU_benchmarks_v7.csv   # Generado automáticamente por update_data.py
    │   ├── data_cleaned.csv        # Generado automáticamente por update_data.py
    │   └── gpu_metadata.csv        # Archivo base con VRAM de GPUs (no borrar)
    └── processed/
        ├── hardware_clean.parquet      # Generado por cleaner.py
        └── hardware_metrics.parquet    # Generado por metrics.py (lo lee app.py)
```

---

## Requisitos previos

* **Python 3.11 o superior** instalado.
* **Conexión a internet** (solo necesaria cuando quieras actualizar los datos desde PassMark).

---

## Cómo correr el proyecto paso a paso

Los comandos están pensados para **Windows (PowerShell)** dentro de la carpeta del proyecto.

### 1. Abrir la carpeta del proyecto

```powershell
cd gpu-cpu-price-performance-analyzer
```

### 2. Crear y activar el entorno virtual (solo la primera vez)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

> Si PowerShell bloquea la activación por políticas de ejecución, corre primero:
> ```powershell
> Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
> .venv\Scripts\Activate.ps1
> ```
> En macOS o Linux, actívalo con: `source .venv/bin/activate`.

### 3. Instalar las dependencias

```powershell
pip install pandas numpy requests beautifulsoup4 plotly streamlit pyarrow
```

### 4. Descargar y procesar los datos

Ejecuta estos tres scripts en orden:

```powershell
python src\update_data.py
python src\cleaner.py
python src\metrics.py
```

* `update_data.py`: baja los datos más recientes de PassMark y guarda `GPU_benchmarks_v7.csv` y `data_cleaned.csv` en `data/raw/`.
* `cleaner.py`: limpia ambos archivos, cruza VRAM desde `gpu_metadata.csv` y guarda `data/processed/hardware_clean.parquet`.
* `metrics.py`: calcula `perf_per_dollar`, `is_pareto` e `is_price_outlier`, y guarda `data/processed/hardware_metrics.parquet`.

*(Si ya tienes `data/processed/hardware_metrics.parquet` generado y solo quieres ver el dashboard, puedes saltar directo al paso 5.)*

### 5. Iniciar el dashboard

```powershell
streamlit run app.py
```

Se abrirá automáticamente en tu navegador (normalmente en `http://localhost:8501`).

---

## Cómo actualizar los datos más adelante

Cuando quieras traer precios y modelos nuevos de PassMark:

1. Activa `.venv` en la terminal.
2. Vuelve a correr:
   ```powershell
   python src\update_data.py
   python src\cleaner.py
   python src\metrics.py
   ```
3. En el navegador de Streamlit, presiona **`R`** (o el botón **Rerun**) para recargar el dashboard. Si ves datos anteriores, abre el menú superior derecho de Streamlit y elige **Clear cache**.

---

## Fuentes de datos y detalles importantes

* **GPUs:** [PassMark Video Card Benchmarks](https://www.videocardbenchmark.net/) (`gpu_value.html` y `gpu_list.php`) usando **PassMark G3D Mark** (**mayor es mejor**).
* **CPUs:** [PassMark CPU Benchmarks](https://www.cpubenchmark.net/) (`cpu_value_available.html` y `cpu_list.php`) usando **PassMark CPU Mark** (**mayor es mejor**). Si un CSV antiguo no incluye la columna `cpuMark`, `cleaner.py` invierte automáticamente `rank` como respaldo.
* **VRAM (GPUs):** se obtiene cruzando nombres normalizados contra `data/raw/gpu_metadata.csv`.
* **TDP y eficiencia energética:** las listas públicas de PassMark usadas en `update_data.py` no incluyen consumo en vatios (`TDP`), por lo que `tdp_watts` y `perf_per_watt` se ocultan automáticamente en la interfaz cuando vienen vacíos.
* **Precios inflados por falta de stock:** algunos modelos descontinuados muestran precios atípicos en PassMark (por ejemplo, la `GeForce RTX 4090` a `$4,699.95` frente a la `GeForce RTX 5090` a `$1,999.97`). Mantén marcada la casilla **Ocultar outliers de precio (IQR)** para evitar que distorsionen el gráfico.
* **Servidores multi-CPU:** PassMark incluye configuraciones de doble o cuádruple procesador (`[Dual CPU]`, `[Quad CPU]`). Por defecto vienen ocultas mediante el filtro **Ocultar multi-CPU ([Dual/Quad])**.

---

## Problemas comunes

* **`No se encontró data/processed/hardware_metrics.parquet`:** ejecuta `python src\cleaner.py` y `python src\metrics.py` (o los tres scripts del paso 4).
* **`FileNotFoundError` con `gpu_metadata.csv`:** confirma que `data/raw/gpu_metadata.csv` siga dentro de esa carpeta; no lo genera `update_data.py`.
* **`RuntimeError` al correr `update_data.py`:** ocurre si PassMark bloquea temporalmente la descarga o cambia su HTML. El script se detiene a propósito sin sobrescribir tus CSV anteriores con