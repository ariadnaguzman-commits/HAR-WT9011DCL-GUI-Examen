# Examen parcial II: interfaz gráfica para adquisición y clasificación de AVD con sensor inercial WT9011DCL

Aplicación de escritorio desarrollada en Python con PyQt6 y pyqtgraph para la adquisición, visualización en tiempo real, procesamiento por lotes y clasificación automática de actividades locomotoras humanas (HAR): caminar, brincar y subir escaleras. Utiliza señales inerciales de seis ejes del sensor WitMotion WT9011DCL, con una frecuencia de muestreo de 50 Hz.

Integra el pipeline de procesamiento y clasificación del proyecto integrativo, además de un modo de simulación para realizar pruebas sin conectar el sensor físico.

> **Nota sobre el sensor y la simulación:** el sistema conserva la comunicación Bluetooth Low Energy (BLE) con el sensor WitMotion WT9011DCL mediante `BLEScannerWorker` y `BLEStreamWorker`, implementados en `src/sensor_ble.py`. También incluye `SimStreamWorker` en `src/sim_sensor.py`, que reproduce señales de prueba a 50 Hz desde archivos CSV para probar la captura, el guardado de sesiones y el procesamiento sin disponer del sensor físico.

## 1. Estructura del repositorio

```text
HAR-WT9011DCL-GUI-Examen/
├── data/
│   ├── raw/                         # Grabaciones capturadas o simuladas (.csv).
│   └── test_samples/                # Archivos de prueba (.csv / .mat).
├── docs/                            # Capturas de pantalla de la interfaz.
├── models/
│   └── har_pipeline.joblib          # Modelo, escalador, características y clases.
├── src/
│   ├── __init__.py
│   ├── acquisition.py               # Adquisición experimental por consola vía BLE.
│   ├── config.py                    # Parámetros generales y configuración BLE.
│   ├── gui_app.py                   # Interfaz gráfica principal.
│   ├── processing.py                # Preprocesamiento y extracción de características.
│   ├── sensor_ble.py                # Trabajadores BLE con PyQt6.
│   ├── sim_sensor.py                # Simulador de flujo de señales.
│   └── train_evaluate.py            # Entrenamiento y evaluación del modelo.
├── requirements.txt                 # Dependencias del proyecto.
└── README.md
```

### 1.1. Descripción de los archivos principales

- **`src/config.py`:** centraliza las rutas del proyecto, la frecuencia de muestreo (50 Hz), el tamaño y traslape de las ventanas (100 muestras y 50 %), el descarte inicial opcional (50 muestras), las clases objetivo y los parámetros BLE del sensor.
- **`src/processing.py`:** lee archivos `.csv` y `.mat` con las señales de los seis ejes (`ax`, `ay`, `az`, `gx`, `gy`, `gz`), aplica ventanas deslizantes y calcula 48 características estadísticas en el dominio del tiempo (media, desviación estándar, mínimo, máximo, rango y RMS).
- **`src/sensor_ble.py`:** decodifica las tramas del sensor WT9011DCL e implementa `BLEScannerWorker` y `BLEStreamWorker` con `QThread` y `pyqtSignal` de PyQt6.
- **`src/sim_sensor.py`:** implementa `SimStreamWorker` y `resolver_archivo_simulacion` para emitir muestras a 50 Hz desde archivos CSV cuando no hay un sensor físico.
- **`src/train_evaluate.py`:** entrena y evalúa los modelos de clasificación y exporta el pipeline en `models/har_pipeline.joblib`, junto con el escalador, las características seleccionadas y las clases.
- **`src/gui_app.py`:** implementa la ventana principal `HARMainWindow` con PyQt6 y pyqtgraph. Incluye los tres modos de operación, con un flujo de izquierda a derecha, tablas separadas, paneles de métricas y gráficas.
- **`src/acquisition.py`:** realiza adquisiciones experimentales desde la consola con Bleak y asyncio, utilizando el sensor físico.

## 2. Metodología y procesamiento de señales

### 2.1. Señales inerciales y parámetros de segmentación

Se utilizan señales inerciales de seis ejes a 50 Hz:

- **Aceleración triaxial** (`ax`, `ay`, `az`), expresada en unidades de gravedad (\(g\)).
- **Velocidad angular triaxial** (`gx`, `gy`, `gz`), expresada en grados por segundo (°/s).

En la adquisición mediante BLE se utiliza la característica con el siguiente UUID:

```text
0000ffe4-0000-1000-8000-00805f9a34fb
```

Cuando no hay un sensor físico disponible, `SimStreamWorker` envía el flujo de prueba desde archivos de simulación.

Los parámetros de segmentación son:

| Parámetro | Valor |
|---|---:|
| Frecuencia de muestreo (FS) | 50 Hz |
| Duración de cada ventana | 2 s |
| Muestras por ventana (`WINDOW_SIZE`) | 100 |
| Traslape entre ventanas | 50 % |
| Paso entre ventanas (`STEP_SIZE`) | 50 muestras (1 s) |
| Descarte inicial opcional (`DISCARD_INITIAL_SAMPLES`) | 50 muestras (1 s) |
| Características por ventana | 48 |

### 2.2. Preprocesamiento y clasificación

Cada ventana de 100 muestras se convierte en un vector de 48 características estadísticas en el dominio del tiempo.

El pipeline guardado en `models/har_pipeline.joblib` aplica la selección de características y el escalado correspondientes para clasificar entre tres actividades locomotoras:

- Caminar.
- Brincar.
- Subir escaleras.

También calcula la confianza de cada predicción y muestra los resultados por ventana o en tiempo real, según el modo activo.

## 3. Instalación y ejecución

### Paso 1. Verificar Python y Git

Abre una terminal (PowerShell o Windows Terminal) y comprueba las versiones de Python (3.10 a 3.12) y Git:

```powershell
python --version
```

```powershell
git --version
```

### Paso 2. Clonar el repositorio y configurar el entorno

Clona el repositorio desde GitHub (reemplaza el marcador por la URL del repositorio):

```powershell
git clone <URL_DEL_REPOSITORIO_EXAMEN>
```

Accede al directorio del proyecto:

```powershell
cd HAR-WT9011DCL-GUI-Examen
```

Crea y activa el entorno virtual:

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\Activate.ps1
```

Actualiza pip e instala las dependencias:

```powershell
python -m pip install --upgrade pip
```

```powershell
pip install -r requirements.txt
```

Entre las bibliotecas incluidas se encuentran PyQt6, pyqtgraph, NumPy, Pandas, SciPy, Scikit-learn, Joblib y Bleak.

### Paso 3. Ejecutar la aplicación gráfica

Desde la raíz del repositorio `HAR-WT9011DCL-GUI-Examen` y con el entorno virtual activo, ejecuta:

```powershell
python -m src.gui_app
```

## 4. Guía de uso

### Modo A. Procesamiento de archivos

Permite cargar archivos `.csv` o `.mat` desde el disco para visualizar las señales y realizar la clasificación por lotes.

1. Abre la pestaña **Modo A: Lote (.csv / .mat)**.
2. Haz clic en **Seleccionar archivo (.csv / .mat)** y elige un archivo de `data/test_samples/`. Por ejemplo:
   - `S01_03_caminar_lento_r1.csv`
   - `S01_05_brincar_alto_r1.csv`
3. Marca o desmarca **Descartar inicio (50 muestras)** según el archivo.
4. Haz clic en **Ejecutar inferencia**.

La aplicación grafica las señales cargadas (`ay` y `gx`). Del lado izquierdo muestra la tabla de variables y características por ventana; del lado derecho presenta el panel de métricas (número de ventanas, Accuracy, F1-macro y matriz de confusión, cuando hay etiquetas reales), junto con la tabla de predicciones y confianza.

### Modo B. Adquisición y procesamiento por lotes

Permite adquirir señales en vivo, guardarlas y procesarlas con el mismo pipeline del Modo A.

1. Abre la pestaña **Modo B: Adquisición BLE + Lote**.
2. Elige la fuente de datos:
   - **Simulación:** deja marcada la opción **Simular sensor (sin BLE)** y selecciona el CSV de prueba.
   - **Sensor físico:** desmarca la simulación, escanea o ingresa la dirección MAC del WT9011DCL y establece la conexión.
3. Haz clic en **Iniciar captura (Modo B)** para visualizar las gráficas en vivo del acelerómetro (`ay`, en \(g\)) y del giroscopio (`gx`, en °/s).
4. Haz clic en **Detener y procesar**.

La sesión se guarda en `data/raw/` y el bloque capturado se procesa con el pipeline del Modo A. Al finalizar, se muestra del lado izquierdo la tabla de variables por ventana y, del lado derecho, el resumen de la sesión junto con la tabla de predicciones y confianza.

### Modo C. Clasificación continua en tiempo real

Permite realizar clasificaciones de forma continua mediante ventanas deslizantes.

1. Abre la pestaña **Modo C: Tiempo Real (Ventanas)**.
2. Configura **Simular sensor (sin BLE)** o revisa/escanea la MAC y ajusta **Confianza mínima visual** si lo necesitas.
3. Haz clic en **Iniciar tiempo real (Modo C)**.
4. La aplicación muestra:
   - La actividad predicha.
   - El nivel de confianza en porcentaje.
   - Una barra de confianza.
   - Las probabilidades por clase.
   - Las gráficas en vivo de magnitud de aceleración (\(|acc|\)) y velocidad angular (\(|giro|\)).

Para terminar, haz clic en **Detener tiempo real**.

## 5. Capturas de pantalla

Las capturas de los tres modos de operación están guardadas en `docs/`:

- ![Modo A](docs/modo_a.png) Procesamiento por lotes.
- ![Modo B](docs/modo_b.png) Adquisición en vivo y procesamiento por lotes.
- ![Modo C](docs/modo_c.png) Clasificación en tiempo real.