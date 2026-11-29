import csv
import sys
from collections import deque
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyqtgraph as pg
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

try:
    from src.config import (
        BASE_DIR,
        CLASES,
        DATA_RAW_DIR,
        DATA_TEST_DIR,
        DEFAULT_SENSOR_ADDRESS,
        DEFAULT_SENSOR_NAME,
        DISCARD_INITIAL_SAMPLES,
        FS,
        MODEL_PATH,
        SENSOR_COLS,
        STEP_SIZE,
        WINDOW_SIZE,
    )
    from src.processing import (
        FEATURE_NAMES,
        cargar_archivo,
        extraer_caracteristicas_ventana,
        procesar_dataframe,
    )
    from src.sensor_ble import BLEScannerWorker, BLEStreamWorker
    from src.sim_sensor import SimStreamWorker, resolver_archivo_simulacion
except ImportError:
    from config import (
        BASE_DIR,
        CLASES,
        DATA_RAW_DIR,
        DATA_TEST_DIR,
        DEFAULT_SENSOR_ADDRESS,
        DEFAULT_SENSOR_NAME,
        DISCARD_INITIAL_SAMPLES,
        FS,
        MODEL_PATH,
        SENSOR_COLS,
        STEP_SIZE,
        WINDOW_SIZE,
    )
    from processing import (
        FEATURE_NAMES,
        cargar_archivo,
        extraer_caracteristicas_ventana,
        procesar_dataframe,
    )
    from sensor_ble import BLEScannerWorker, BLEStreamWorker
    from sim_sensor import SimStreamWorker, resolver_archivo_simulacion


pg.setConfigOption("background", "#252d3c")
pg.setConfigOption("foreground", "#f1f5f9")

PANEL_RESULTADOS_STYLE = (
    "padding: 10px; background-color: #323d52; color: #f8fafc; "
    "border: 1px solid #5b6b87; border-radius: 6px; font-size: 13px;"
)


class HARMainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Examen Parcial II - HAR WT9011DCL (Modos A, B y C)")
        self.resize(1340, 780)

        self.artefacto: dict | None = None
        self.model = None
        self.scaler = None
        self.selected_features: list[str] = []
        self.classes: list[str] = list(CLASES)
        self.win_size: int = WINDOW_SIZE
        self.step_size: int = STEP_SIZE
        self.fs: int = FS

        self._sincronizando_controles = False

        # Estado BLE / Simulacion compartido entre Modo B y Modo C
        self.scanner_worker: BLEScannerWorker | None = None
        self.stream_worker = None
        self.active_ble_mode: str | None = None  # "B" o "C"
        self.is_connected: bool = False
        self.ruta_sim_csv: Path | None = None

        # Buffers Modo B (captura de bloque + guardado)
        self.modo_b_samples: list[tuple[float, float, float, float, float, float, float]] = []
        self.modo_b_plot_t = deque(maxlen=250)
        self.modo_b_plot_ax = deque(maxlen=250)
        self.modo_b_plot_gx = deque(maxlen=250)

        # Buffers Modo C (stream continuo + ventana deslizante)
        self.modo_c_ring_6ejes = deque(maxlen=max(WINDOW_SIZE * 4, 400))
        self.modo_c_samples_since_step: int = 0
        self.modo_c_has_first_window: bool = False
        self.modo_c_plot_t = deque(maxlen=250)
        self.modo_c_plot_acc = deque(maxlen=250)
        self.modo_c_plot_giro = deque(maxlen=250)

        self._cargar_modelo()
        self._construir_ui()
        self._inicializar_archivo_simulacion()
        self._actualizar_estado_fuente_ui()

        # Timer de refresco grafico a ~25 Hz para no saturar la UI
        self.plot_timer = QTimer(self)
        self.plot_timer.timeout.connect(self._refrescar_graficas_vivo)
        self.plot_timer.start(40)

    def _inicializar_archivo_simulacion(self) -> None:
        try:
            ruta = resolver_archivo_simulacion(None)
            self.ruta_sim_csv = ruta
            self.lbl_sim_archivo.setText(f"CSV sim: {ruta.name}")
        except Exception:
            self.ruta_sim_csv = None
            self.lbl_sim_archivo.setText("CSV sim: no hallado")

    def _seleccionar_archivo_simulacion(self) -> None:
        inicio_dir = str(DATA_TEST_DIR if DATA_TEST_DIR.exists() else BASE_DIR)
        archivo, _ = QFileDialog.getOpenFileName(
            self,
            "Seleccionar CSV para simular sensor",
            inicio_dir,
            "Archivos CSV (*.csv)",
        )
        if not archivo:
            return
        self.ruta_sim_csv = Path(archivo)
        self.lbl_sim_archivo.setText(f"CSV sim: {self.ruta_sim_csv.name}")

    def _on_sim_checkbox_cambiado(self, estado: int) -> None:
        if self._sincronizando_controles:
            return
        activa = bool(estado == Qt.CheckState.Checked.value)
        self._sincronizando_controles = True
        try:
            self.chk_simular_ble.setChecked(activa)
            self.chk_simular_c.setChecked(activa)
        finally:
            self._sincronizando_controles = False
        self._actualizar_estado_fuente_ui()

    def _on_mac_cambiada_desde_c(self, texto: str) -> None:
        if self._sincronizando_controles:
            return
        self._sincronizando_controles = True
        try:
            if self.txt_mac_ble.text() != texto:
                self.txt_mac_ble.setText(texto)
        finally:
            self._sincronizando_controles = False
        self._actualizar_estado_fuente_ui()

    def _on_mac_cambiada_desde_b(self, texto: str) -> None:
        if self._sincronizando_controles:
            return
        self._sincronizando_controles = True
        try:
            if self.txt_mac_c.text() != texto:
                self.txt_mac_c.setText(texto)
        finally:
            self._sincronizando_controles = False
        self._actualizar_estado_fuente_ui()

    def _actualizar_estado_fuente_ui(self) -> None:
        sim_activa = self.chk_simular_ble.isChecked()
        stream_activo = self.stream_worker is not None and self.stream_worker.isRunning()
        mac_actual = self.txt_mac_ble.text().strip() or DEFAULT_SENSOR_ADDRESS

        self.lbl_sim_archivo.setEnabled(sim_activa)
        self.btn_elegir_sim.setEnabled(sim_activa and not stream_activo)
        self.btn_escanear_ble.setEnabled((not sim_activa) and not stream_activo)
        self.cmb_dispositivos_ble.setEnabled((not sim_activa) and not stream_activo)
        self.txt_mac_ble.setEnabled((not sim_activa) and not stream_activo)
        self.txt_mac_c.setEnabled((not sim_activa) and not stream_activo)
        self.btn_escanear_c.setEnabled((not sim_activa) and not stream_activo)
        self.chk_simular_ble.setEnabled(not stream_activo)
        self.chk_simular_c.setEnabled(not stream_activo)

        if not self.is_connected and self.active_ble_mode is None:
            if sim_activa:
                self.lbl_ble_estado.setText("Fuente: SIMULACION (sin sensor fisico)")
                self.lbl_ble_estado.setStyleSheet("color: #7dd3fc; font-weight: bold;")
                self.lbl_estado_c.setText("Fuente: Simulacion (sin BLE)")
                self.lbl_estado_c.setStyleSheet("color: #7dd3fc; font-weight: bold;")
            else:
                self.lbl_ble_estado.setText(f"BLE: Desconectado ({mac_actual})")
                self.lbl_ble_estado.setStyleSheet("color: #fca5a5; font-weight: bold;")
                self.lbl_estado_c.setText(f"BLE listo: {mac_actual}")
                self.lbl_estado_c.setStyleSheet("color: #f8fafc; font-weight: bold;")

    def _cargar_modelo(self) -> None:
        if not MODEL_PATH.exists():
            QMessageBox.warning(
                self,
                "Modelo no encontrado",
                f"No se encontro el archivo del modelo en:\n{MODEL_PATH}\n\n"
                "Verifica que models/har_pipeline.joblib exista en el repositorio.",
            )
            return

        try:
            artefacto = joblib.load(MODEL_PATH)
            if isinstance(artefacto, dict) and "model" in artefacto:
                self.artefacto = artefacto
                self.model = artefacto["model"]
                self.scaler = artefacto.get("scaler")
                self.selected_features = list(artefacto.get("selected_features", FEATURE_NAMES))
                self.classes = list(artefacto.get("classes", CLASES))
                self.win_size = int(artefacto.get("window_size", WINDOW_SIZE))
                self.step_size = int(artefacto.get("step_size", STEP_SIZE))
                self.fs = int(artefacto.get("fs", FS))
            else:
                self.model = artefacto
                self.selected_features = list(FEATURE_NAMES)
        except Exception as exc:
            QMessageBox.critical(self, "Error al cargar modelo", f"No se pudo cargar el modelo:\n{exc}")

    def _predecir_dataframe_ventanas(self, df_vent: pd.DataFrame) -> tuple[np.ndarray, np.ndarray | None]:
        if self.model is None:
            raise RuntimeError("No hay un modelo cargado en memoria.")

        faltantes = [c for c in self.selected_features if c not in df_vent.columns]
        if faltantes:
            raise ValueError(f"Faltan caracteristicas requeridas para inferencia: {faltantes}")

        X_df = df_vent[self.selected_features]
        X = X_df.to_numpy(dtype=np.float64)
        if self.scaler is not None:
            X = self.scaler.transform(X_df)

        preds = self.model.predict(X)
        probs = self.model.predict_proba(X) if hasattr(self.model, "predict_proba") else None
        return preds, probs

    def _predecir_ventana_cruda(self, ventana_6ejes: np.ndarray) -> tuple[str, float, np.ndarray | None]:
        if self.model is None:
            raise RuntimeError("No hay un modelo cargado en memoria.")

        feats_48 = extraer_caracteristicas_ventana(ventana_6ejes)
        serie_48 = pd.Series(feats_48, index=FEATURE_NAMES)
        X_df = pd.DataFrame(
            [serie_48[self.selected_features].to_numpy(dtype=np.float64)],
            columns=self.selected_features,
        )
        X_vec = X_df.to_numpy(dtype=np.float64)

        if self.scaler is not None:
            X_vec = self.scaler.transform(X_df)

        pred = str(self.model.predict(X_vec)[0])
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(X_vec)[0]
            confianza = float(np.max(probs))
            return pred, confianza, probs

        return pred, 1.0, None

    def _construir_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(10, 8, 10, 8)
        main_layout.setSpacing(6)

        # Barra superior de estado del modelo y BLE/Simulacion
        top_bar = QHBoxLayout()
        modelo_nombre = (
            self.artefacto.get("best_model_name", type(self.model).__name__)
            if self.artefacto
            else ("No cargado" if self.model is None else type(self.model).__name__)
        )
        self.lbl_modelo_info = QLabel(
            f"Modelo: <b>{modelo_nombre}</b> | Ventana: <b>{self.win_size}</b> muestras | "
            f"Paso: <b>{self.step_size}</b> | Fs: <b>{self.fs} Hz</b>"
        )
        self.lbl_ble_estado = QLabel("BLE: Desconectado")
        self.lbl_ble_estado.setStyleSheet("color: #fca5a5; font-weight: bold;")

        top_bar.addWidget(self.lbl_modelo_info)
        top_bar.addStretch()
        top_bar.addWidget(self.lbl_ble_estado)
        main_layout.addLayout(top_bar)

        # Pestanas principales
        self.tabs = QTabWidget()
        main_layout.addWidget(self.tabs)

        self.tab_a = QWidget()
        self.tab_b = QWidget()
        self.tab_c = QWidget()

        self.tabs.addTab(self.tab_a, "Modo A: Lote (.csv / .mat)")
        self.tabs.addTab(self.tab_b, "Modo B: Adquisicion BLE + Lote")
        self.tabs.addTab(self.tab_c, "Modo C: Tiempo Real (Ventanas)")

        self._armar_tab_modo_a()
        self._armar_tab_modo_b()
        self._armar_tab_modo_c()

    # =========================================================================
    # MODO A: PROCESAMIENTO POR LOTE DESDE ARCHIVO (.csv / .mat)
    # =========================================================================
    def _armar_tab_modo_a(self) -> None:
        layout = QVBoxLayout(self.tab_a)
        layout.setSpacing(6)

        controles = QHBoxLayout()
        self.btn_cargar_archivo = QPushButton("Seleccionar archivo (.csv / .mat)")
        self.lbl_archivo_a = QLabel("Ningun archivo cargado")
        self.chk_descartar_a = QCheckBox(f"Descartar inicio ({DISCARD_INITIAL_SAMPLES} muestras)")
        self.chk_descartar_a.setChecked(False)
        self.btn_procesar_a = QPushButton("Ejecutar inferencia")
        self.btn_procesar_a.setEnabled(False)

        controles.addWidget(self.btn_cargar_archivo)
        controles.addWidget(self.lbl_archivo_a, stretch=1)
        controles.addWidget(self.chk_descartar_a)
        controles.addWidget(self.btn_procesar_a)
        layout.addLayout(controles)

        # Grafica de las senales cargadas en Modo A
        plots_a = QHBoxLayout()
        self.plot_a_acc = pg.PlotWidget(title="Senal cargada - Acelerometro ay [g]")
        self.plot_a_acc.setMinimumHeight(175)
        self.plot_a_acc.showGrid(x=True, y=True, alpha=0.25)
        self.curve_a_acc = self.plot_a_acc.plot(pen=pg.mkPen("#60a5fa", width=2))

        self.plot_a_gyr = pg.PlotWidget(title="Senal cargada - Giroscopio gx [°/s]")
        self.plot_a_gyr.setMinimumHeight(175)
        self.plot_a_gyr.showGrid(x=True, y=True, alpha=0.25)
        self.curve_a_gyr = self.plot_a_gyr.plot(pen=pg.mkPen("#fb923c", width=2))

        plots_a.addWidget(self.plot_a_acc)
        plots_a.addWidget(self.plot_a_gyr)
        layout.addLayout(plots_a, stretch=1)

        # Izquierda: variables/caracteristicas | Derecha: metricas y predicciones
        cuerpo_a = QHBoxLayout()

        box_vars_a = QGroupBox("Variables y caracteristicas por ventana")
        lay_vars_a = QVBoxLayout(box_vars_a)
        self.tabla_vars_a = QTableWidget()
        lay_vars_a.addWidget(self.tabla_vars_a)

        box_res_a = QGroupBox("Metricas y predicciones")
        lay_res_a = QVBoxLayout(box_res_a)
        self.lbl_metricas_a = QLabel("Ventanas: 0 | Accuracy: - | F1-macro: - | Matriz: -")
        self.lbl_metricas_a.setWordWrap(True)
        self.lbl_metricas_a.setMinimumHeight(86)
        self.lbl_metricas_a.setFrameShape(QFrame.Shape.StyledPanel)
        self.lbl_metricas_a.setStyleSheet(PANEL_RESULTADOS_STYLE)

        self.tabla_preds_a = QTableWidget()
        lay_res_a.addWidget(self.lbl_metricas_a)
        lay_res_a.addWidget(self.tabla_preds_a, stretch=1)

        cuerpo_a.addWidget(box_vars_a, stretch=3)
        cuerpo_a.addWidget(box_res_a, stretch=2)
        layout.addLayout(cuerpo_a, stretch=3)

        self.ruta_archivo_a: Path | None = None
        self.btn_cargar_archivo.clicked.connect(self._seleccionar_archivo_modo_a)
        self.btn_procesar_a.clicked.connect(self._ejecutar_modo_a)

    def _graficar_dataframe_modo_a(self, df_raw: pd.DataFrame) -> None:
        if df_raw.empty:
            self.curve_a_acc.setData([], [])
            self.curve_a_gyr.setData([], [])
            return

        if "tiempo" in df_raw.columns:
            t_vals = pd.to_numeric(df_raw["tiempo"], errors="coerce").to_numpy(dtype=np.float64)
            if np.isnan(t_vals).any():
                t_vals = np.arange(len(df_raw), dtype=np.float64) / float(self.fs)
        else:
            t_vals = np.arange(len(df_raw), dtype=np.float64) / float(self.fs)

        ay_vals = df_raw["ay"].to_numpy(dtype=np.float64) if "ay" in df_raw.columns else np.zeros(len(df_raw))
        gx_vals = df_raw["gx"].to_numpy(dtype=np.float64) if "gx" in df_raw.columns else np.zeros(len(df_raw))

        self.curve_a_acc.setData(t_vals, ay_vals)
        self.curve_a_gyr.setData(t_vals, gx_vals)

    def _seleccionar_archivo_modo_a(self) -> None:
        inicio_dir = str(DATA_TEST_DIR if DATA_TEST_DIR.exists() else BASE_DIR)
        archivo, _ = QFileDialog.getOpenFileName(
            self,
            "Seleccionar senal del sensor",
            inicio_dir,
            "Archivos de datos (*.csv *.mat);;CSV (*.csv);;MATLAB (*.mat)",
        )
        if not archivo:
            return
        self.ruta_archivo_a = Path(archivo)
        self.lbl_archivo_a.setText(self.ruta_archivo_a.name)
        self.btn_procesar_a.setEnabled(True)

        try:
            df_preview = cargar_archivo(self.ruta_archivo_a)
            self._graficar_dataframe_modo_a(df_preview)
        except Exception:
            pass

    def _ejecutar_modo_a(self) -> None:
        if self.ruta_archivo_a is None:
            return
        try:
            df_raw = cargar_archivo(self.ruta_archivo_a)
            self._graficar_dataframe_modo_a(df_raw)

            discard = DISCARD_INITIAL_SAMPLES if self.chk_descartar_a.isChecked() else 0
            df_vent = procesar_dataframe(
                df_raw,
                window_size=self.win_size,
                step_size=self.step_size,
                discard_initial=discard,
            )
            preds, probs = self._predecir_dataframe_ventanas(df_vent)

            cols_meta = [c for c in ["muestra_inicio", "muestra_fin", "movimiento"] if c in df_vent.columns]
            cols_vars = [c for c in FEATURE_NAMES if c in df_vent.columns]
            if not cols_vars:
                cols_vars = [c for c in df_vent.columns if c not in cols_meta]
            df_vars = df_vent[cols_meta + cols_vars]

            datos_preds = {}
            if "muestra_inicio" in df_vent.columns:
                datos_preds["muestra_inicio"] = df_vent["muestra_inicio"].to_numpy()
            if "muestra_fin" in df_vent.columns:
                datos_preds["muestra_fin"] = df_vent["muestra_fin"].to_numpy()
            if "movimiento" in df_vent.columns:
                datos_preds["real"] = df_vent["movimiento"].to_numpy()
            datos_preds["prediccion"] = preds
            if probs is not None:
                datos_preds["confianza"] = np.round(np.max(probs, axis=1), 4)
            df_preds = pd.DataFrame(datos_preds)

            max_filas = 200
            self._poblar_tabla(self.tabla_vars_a, df_vars, max_filas=max_filas)
            self._poblar_tabla(self.tabla_preds_a, df_preds, max_filas=max_filas)
            nota_tabla = f" (primeras {max_filas} filas)" if len(df_vent) > max_filas else ""

            if "movimiento" in df_vent.columns:
                y_true = df_vent["movimiento"].astype(str).to_numpy()
                acc = accuracy_score(y_true, preds)
                f1_m = f1_score(y_true, preds, average="macro", zero_division=0)
                cm = confusion_matrix(y_true, preds, labels=self.classes)
                cm_str = " | ".join(f"{cls}: {cm[i].tolist()}" for i, cls in enumerate(self.classes))
                self.lbl_metricas_a.setText(
                    f"<b>Ventanas:</b> {len(df_vent)} | <b>Accuracy:</b> {acc:.2%} | "
                    f"<b>F1-macro:</b> {f1_m:.4f}{nota_tabla}<br>"
                    f"<span style='color:#f1f5f9; font-size:12px;'>"
                    f"Matriz (filas=real, cols=pred) {self.classes}: {cm_str}"
                    f"</span>"
                )
            else:
                conteo = pd.Series(preds).value_counts().to_dict()
                self.lbl_metricas_a.setText(
                    f"<b>Ventanas procesadas:</b> {len(df_vent)} | "
                    f"<b>Predicciones:</b> {conteo}{nota_tabla}"
                )
        except Exception as exc:
            QMessageBox.critical(self, "Error en Modo A", f"No se pudo procesar el archivo:\n{exc}")

    # =========================================================================
    # MODO B: ADQUISICION BLE EN VIVO + GUARDADO + PROCESAMIENTO POR LOTE
    # =========================================================================
    def _armar_tab_modo_b(self) -> None:
        layout = QVBoxLayout(self.tab_b)
        layout.setSpacing(6)

        ble_box = QGroupBox("Conexion BLE - WitMotion WT9011DCL (o Simulacion)")
        ble_vlayout = QVBoxLayout(ble_box)
        ble_vlayout.setContentsMargins(8, 6, 8, 6)
        ble_vlayout.setSpacing(4)

        fila_ble = QHBoxLayout()
        self.btn_escanear_ble = QPushButton("Escanear BLE")
        self.cmb_dispositivos_ble = QComboBox()
        self.cmb_dispositivos_ble.setMinimumWidth(220)
        self.cmb_dispositivos_ble.addItem(f"{DEFAULT_SENSOR_NAME} ({DEFAULT_SENSOR_ADDRESS})", DEFAULT_SENSOR_ADDRESS)

        self.txt_mac_ble = QLineEdit(DEFAULT_SENSOR_ADDRESS)
        self.txt_mac_ble.setMaximumWidth(170)
        self.txt_mac_ble.setPlaceholderText("AA:BB:CC:DD:EE:FF")

        self.btn_iniciar_b = QPushButton("Iniciar captura (Modo B)")
        self.btn_detener_b = QPushButton("Detener y procesar")
        self.btn_detener_b.setEnabled(False)

        fila_ble.addWidget(self.btn_escanear_ble)
        fila_ble.addWidget(self.cmb_dispositivos_ble)
        fila_ble.addWidget(QLabel("MAC:"))
        fila_ble.addWidget(self.txt_mac_ble)
        fila_ble.addWidget(self.btn_iniciar_b)
        fila_ble.addWidget(self.btn_detener_b)
        ble_vlayout.addLayout(fila_ble)

        fila_sim = QHBoxLayout()
        self.chk_simular_ble = QCheckBox("Simular sensor (sin BLE)")
        self.chk_simular_ble.setChecked(True)
        self.lbl_sim_archivo = QLabel("CSV sim: cargando...")
        self.btn_elegir_sim = QPushButton("Elegir CSV simulacion...")
        self.chk_descartar_b = QCheckBox(f"Descartar inicio ({DISCARD_INITIAL_SAMPLES} muestras)")
        self.chk_descartar_b.setChecked(False)

        fila_sim.addWidget(self.chk_simular_ble)
        fila_sim.addWidget(self.lbl_sim_archivo, stretch=1)
        fila_sim.addWidget(self.btn_elegir_sim)
        fila_sim.addWidget(self.chk_descartar_b)
        ble_vlayout.addLayout(fila_sim)

        layout.addWidget(ble_box)

        plots_layout = QHBoxLayout()
        self.plot_b_acc = pg.PlotWidget(title="Acelerometro en vivo - ay [g]")
        self.plot_b_acc.setMinimumHeight(165)
        self.plot_b_acc.showGrid(x=True, y=True, alpha=0.25)
        self.curve_b_acc = self.plot_b_acc.plot(pen=pg.mkPen("#60a5fa", width=2))

        self.plot_b_gyr = pg.PlotWidget(title="Giroscopio en vivo - gx [°/s]")
        self.plot_b_gyr.setMinimumHeight(165)
        self.plot_b_gyr.showGrid(x=True, y=True, alpha=0.25)
        self.curve_b_gyr = self.plot_b_gyr.plot(pen=pg.mkPen("#fb923c", width=2))

        plots_layout.addWidget(self.plot_b_acc)
        plots_layout.addWidget(self.plot_b_gyr)
        layout.addLayout(plots_layout, stretch=1)

        cuerpo_b = QHBoxLayout()

        box_vars_b = QGroupBox("Variables y caracteristicas por ventana")
        lay_vars_b = QVBoxLayout(box_vars_b)
        self.tabla_vars_b = QTableWidget()
        lay_vars_b.addWidget(self.tabla_vars_b)

        box_res_b = QGroupBox("Resumen y predicciones del bloque")
        lay_res_b = QVBoxLayout(box_res_b)
        self.lbl_resumen_b = QLabel("Muestras capturadas: 0 | Archivo guardado: -")
        self.lbl_resumen_b.setWordWrap(True)
        self.lbl_resumen_b.setMinimumHeight(74)
        self.lbl_resumen_b.setFrameShape(QFrame.Shape.StyledPanel)
        self.lbl_resumen_b.setStyleSheet(PANEL_RESULTADOS_STYLE)

        self.tabla_preds_b = QTableWidget()
        lay_res_b.addWidget(self.lbl_resumen_b)
        lay_res_b.addWidget(self.tabla_preds_b, stretch=1)

        cuerpo_b.addWidget(box_vars_b, stretch=3)
        cuerpo_b.addWidget(box_res_b, stretch=2)
        layout.addLayout(cuerpo_b, stretch=3)

        self.chk_simular_ble.stateChanged.connect(self._on_sim_checkbox_cambiado)
        self.txt_mac_ble.textChanged.connect(self._on_mac_cambiada_desde_b)
        self.btn_escanear_ble.clicked.connect(self._escanear_ble)
        self.cmb_dispositivos_ble.currentIndexChanged.connect(self._sincronizar_mac_combo)
        self.btn_elegir_sim.clicked.connect(self._seleccionar_archivo_simulacion)
        self.btn_iniciar_b.clicked.connect(self._iniciar_modo_b)
        self.btn_detener_b.clicked.connect(self._detener_stream_ble)

    def _sincronizar_mac_combo(self) -> None:
        mac = self.cmb_dispositivos_ble.currentData()
        if mac:
            self.txt_mac_ble.setText(str(mac))
            self._actualizar_estado_fuente_ui()

    def _escanear_ble(self) -> None:
        if self.scanner_worker is not None and self.scanner_worker.isRunning():
            return
        self.btn_escanear_ble.setEnabled(False)
        self.btn_escanear_c.setEnabled(False)
        self.lbl_ble_estado.setText("BLE: Escaneando...")
        self.lbl_ble_estado.setStyleSheet("color: #fcd34d; font-weight: bold;")
        self.lbl_estado_c.setText("BLE: Escaneando...")
        self.lbl_estado_c.setStyleSheet("color: #fcd34d; font-weight: bold;")

        self.scanner_worker = BLEScannerWorker(timeout=4.0, parent=self)
        self.scanner_worker.devices_found.connect(self._on_devices_found)
        self.scanner_worker.scan_error.connect(self._on_scan_error)
        self.scanner_worker.finished.connect(self._on_scan_finished)
        self.scanner_worker.start()

    def _on_scan_finished(self) -> None:
        habilitado = not self.chk_simular_ble.isChecked()
        self.btn_escanear_ble.setEnabled(habilitado)
        self.btn_escanear_c.setEnabled(habilitado)

    def _on_devices_found(self, devices: list[tuple[str, str]]) -> None:
        self.cmb_dispositivos_ble.clear()
        if not devices:
            self.cmb_dispositivos_ble.addItem(
                f"No encontrados (default {DEFAULT_SENSOR_ADDRESS})", DEFAULT_SENSOR_ADDRESS
            )
            self.lbl_ble_estado.setText("BLE: Sin dispositivos encontrados")
            self.lbl_ble_estado.setStyleSheet("color: #fca5a5; font-weight: bold;")
            self.lbl_estado_c.setText("BLE: Sin dispositivos encontrados")
            self.lbl_estado_c.setStyleSheet("color: #fca5a5; font-weight: bold;")
            return

        for nombre, mac in devices:
            self.cmb_dispositivos_ble.addItem(f"{nombre} ({mac})", mac)
        self.txt_mac_ble.setText(devices[0][1])
        self.lbl_ble_estado.setText(f"BLE: {len(devices)} dispositivo(s) hallado(s)")
        self.lbl_ble_estado.setStyleSheet("color: #6ee7b7; font-weight: bold;")
        self.lbl_estado_c.setText(f"BLE listo: {devices[0][1]}")
        self.lbl_estado_c.setStyleSheet("color: #6ee7b7; font-weight: bold;")

    def _on_scan_error(self, msg: str) -> None:
        self.lbl_ble_estado.setText("BLE: Error en escaneo")
        self.lbl_ble_estado.setStyleSheet("color: #fca5a5; font-weight: bold;")
        self.lbl_estado_c.setText("BLE: Error en escaneo")
        self.lbl_estado_c.setStyleSheet("color: #fca5a5; font-weight: bold;")
        QMessageBox.warning(self, "Escaneo BLE", msg)

    def _obtener_mac_activa(self) -> str | None:
        mac = self.txt_mac_ble.text().strip()
        if not mac:
            QMessageBox.warning(
                self, "Direccion MAC faltante", "Ingresa o escanea la direccion MAC del WT9011DCL."
            )
            return None
        return mac

    def _iniciar_stream_ble(self, modo: str) -> bool:
        if self.stream_worker is not None and self.stream_worker.isRunning():
            QMessageBox.information(
                self,
                "Transmision activa",
                f"Ya hay una transmision corriendo en el Modo {self.active_ble_mode}. Detenla antes de iniciar otra.",
            )
            return False

        self.active_ble_mode = modo

        if self.chk_simular_ble.isChecked():
            self.stream_worker = SimStreamWorker(
                csv_path=self.ruta_sim_csv,
                fs=self.fs,
                loop_stream=True,
                parent=self,
            )
        else:
            mac = self._obtener_mac_activa()
            if not mac:
                self.active_ble_mode = None
                return False
            self.stream_worker = BLEStreamWorker(address=mac, parent=self)

        self.stream_worker.sample_received.connect(self._on_sample_received)
        self.stream_worker.status_changed.connect(self._on_ble_status_changed)
        self.stream_worker.finished.connect(self._on_stream_finished)
        self.stream_worker.start()
        return True

    def _detener_stream_ble(self) -> None:
        if self.stream_worker is not None and self.stream_worker.isRunning():
            self.stream_worker.stop()

    def _iniciar_modo_b(self) -> None:
        self.modo_b_samples.clear()
        self.modo_b_plot_t.clear()
        self.modo_b_plot_ax.clear()
        self.modo_b_plot_gx.clear()
        self.curve_b_acc.setData([], [])
        self.curve_b_gyr.setData([], [])
        self.tabla_vars_b.setRowCount(0)
        self.tabla_vars_b.setColumnCount(0)
        self.tabla_preds_b.setRowCount(0)
        self.tabla_preds_b.setColumnCount(0)

        if self._iniciar_stream_ble("B"):
            self.btn_iniciar_b.setEnabled(False)
            self.btn_detener_b.setEnabled(True)
            self.btn_iniciar_c.setEnabled(False)
            self._actualizar_estado_fuente_ui()

    def _on_ble_status_changed(self, mensaje: str, conectado: bool) -> None:
        self.is_connected = conectado
        prefijo = "SIMULACION" if self.chk_simular_ble.isChecked() else "BLE"
        texto = f"[{prefijo}] {mensaje}"
        color = "#6ee7b7" if conectado else ("#fcd34d" if "Conectando" in mensaje else "#7dd3fc")
        self.lbl_ble_estado.setText(texto)
        self.lbl_ble_estado.setStyleSheet(f"color: {color}; font-weight: bold;")
        self.lbl_estado_c.setText(texto)
        self.lbl_estado_c.setStyleSheet(f"color: {color}; font-weight: bold;")

    def _on_sample_received(self, muestra: tuple) -> None:
        t_rel, ax, ay, az, gx, gy, gz = muestra

        if self.active_ble_mode == "B":
            self.modo_b_samples.append((t_rel, ax, ay, az, gx, gy, gz))
            self.modo_b_plot_t.append(t_rel)
            self.modo_b_plot_ax.append(ay)
            self.modo_b_plot_gx.append(gx)
            if len(self.modo_b_samples) % 10 == 0:
                fuente = "[SIMULACION]" if self.chk_simular_ble.isChecked() else "[BLE]"
                self.lbl_resumen_b.setText(
                    f"{fuente} Capturando en vivo... Muestras: <b>{len(self.modo_b_samples)}</b> | t = {t_rel:.2f} s"
                )

        elif self.active_ble_mode == "C":
            self.modo_c_plot_t.append(t_rel)
            acc_mag = float(np.sqrt(ax * ax + ay * ay + az * az))
            giro_mag = float(np.sqrt(gx * gx + gy * gy + gz * gz))
            self.modo_c_plot_acc.append(acc_mag)
            self.modo_c_plot_giro.append(giro_mag)

            self.modo_c_ring_6ejes.append((ax, ay, az, gx, gy, gz))
            self.modo_c_samples_since_step += 1

            n_buf = len(self.modo_c_ring_6ejes)
            debe_evaluar = False
            if not self.modo_c_has_first_window and n_buf >= self.win_size:
                debe_evaluar = True
                self.modo_c_has_first_window = True
                self.modo_c_samples_since_step = 0
            elif (
                self.modo_c_has_first_window
                and n_buf >= self.win_size
                and self.modo_c_samples_since_step >= self.step_size
            ):
                debe_evaluar = True
                self.modo_c_samples_since_step = 0

            if debe_evaluar:
                ventana = np.array(list(self.modo_c_ring_6ejes)[-self.win_size :], dtype=np.float64)
                self._evaluar_ventana_modo_c(ventana)

    def _on_stream_finished(self) -> None:
        modo_terminado = self.active_ble_mode
        self.active_ble_mode = None
        self.is_connected = False

        self.btn_iniciar_b.setEnabled(True)
        self.btn_detener_b.setEnabled(False)
        self.btn_iniciar_c.setEnabled(True)
        self.btn_detener_c.setEnabled(False)
        self._actualizar_estado_fuente_ui()

        if modo_terminado == "B":
            self._finalizar_y_procesar_modo_b()

    def _finalizar_y_procesar_modo_b(self) -> None:
        if not self.modo_b_samples:
            self.lbl_resumen_b.setText("Sesion finalizada sin muestras capturadas.")
            return

        DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        es_sim = self.chk_simular_ble.isChecked()
        prefijo_archivo = "sim_sesion" if es_sim else "ble_sesion"
        etiqueta_fuente = "[SIMULACION]" if es_sim else "[BLE]"
        ruta_csv = DATA_RAW_DIR / f"{prefijo_archivo}_{timestamp}.csv"

        with ruta_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["tiempo", *SENSOR_COLS])
            writer.writerows(self.modo_b_samples)

        try:
            df_raw = cargar_archivo(ruta_csv)
            discard = DISCARD_INITIAL_SAMPLES if self.chk_descartar_b.isChecked() else 0
            df_vent = procesar_dataframe(
                df_raw,
                window_size=self.win_size,
                step_size=self.step_size,
                discard_initial=discard,
            )
            preds, probs = self._predecir_dataframe_ventanas(df_vent)

            cols_meta = [c for c in ["muestra_inicio", "muestra_fin"] if c in df_vent.columns]
            cols_vars = [c for c in FEATURE_NAMES if c in df_vent.columns]
            if not cols_vars:
                cols_vars = [c for c in df_vent.columns if c not in cols_meta]
            df_vars = df_vent[cols_meta + cols_vars]

            datos_preds = {}
            if "muestra_inicio" in df_vent.columns:
                datos_preds["muestra_inicio"] = df_vent["muestra_inicio"].to_numpy()
            if "muestra_fin" in df_vent.columns:
                datos_preds["muestra_fin"] = df_vent["muestra_fin"].to_numpy()
            datos_preds["prediccion"] = preds
            if probs is not None:
                datos_preds["confianza"] = np.round(np.max(probs, axis=1), 4)
            df_preds = pd.DataFrame(datos_preds)

            max_filas = 200
            self._poblar_tabla(self.tabla_vars_b, df_vars, max_filas=max_filas)
            self._poblar_tabla(self.tabla_preds_b, df_preds, max_filas=max_filas)
            nota_tabla = f" (primeras {max_filas})" if len(df_vent) > max_filas else ""

            conteo = pd.Series(preds).value_counts().to_dict()
            self.lbl_resumen_b.setText(
                f"<b>{etiqueta_fuente}</b> Muestras: <b>{len(self.modo_b_samples)}</b> | "
                f"Guardado: <b>{ruta_csv.name}</b><br>"
                f"<b>Ventanas:</b> {len(df_vent)} | <b>Predicciones:</b> {conteo}{nota_tabla}"
            )
        except Exception as exc:
            self.lbl_resumen_b.setText(
                f"<b>{etiqueta_fuente}</b> Guardado en: <b>{ruta_csv.name}</b> "
                f"({len(self.modo_b_samples)} muestras) | Aviso al procesar lote: {exc}"
            )

    # =========================================================================
    # MODO C: CLASIFICACION CONTINUA EN TIEMPO REAL CON VENTANAS DESLIZANTES
    # =========================================================================
    def _armar_tab_modo_c(self) -> None:
        layout = QVBoxLayout(self.tab_c)
        layout.setSpacing(6)

        controles = QHBoxLayout()
        self.chk_simular_c = QCheckBox("Simular sensor (sin BLE)")
        self.chk_simular_c.setChecked(True)
        self.txt_mac_c = QLineEdit(DEFAULT_SENSOR_ADDRESS)
        self.txt_mac_c.setMaximumWidth(155)
        self.txt_mac_c.setPlaceholderText("AA:BB:CC:DD:EE:FF")
        self.btn_escanear_c = QPushButton("Escanear BLE")
        self.lbl_estado_c = QLabel("Fuente: Simulacion (sin BLE)")
        self.lbl_estado_c.setStyleSheet("color: #7dd3fc; font-weight: bold;")

        self.btn_iniciar_c = QPushButton("Iniciar tiempo real (Modo C)")
        self.btn_detener_c = QPushButton("Detener tiempo real")
        self.btn_detener_c.setEnabled(False)
        self.spn_umbral_conf = QSpinBox()
        self.spn_umbral_conf.setRange(0, 100)
        self.spn_umbral_conf.setValue(50)
        self.spn_umbral_conf.setSuffix(" %")

        controles.addWidget(self.chk_simular_c)
        controles.addWidget(QLabel("MAC:"))
        controles.addWidget(self.txt_mac_c)
        controles.addWidget(self.btn_escanear_c)
        controles.addWidget(self.lbl_estado_c)
        controles.addWidget(self.btn_iniciar_c)
        controles.addWidget(self.btn_detener_c)
        controles.addStretch()
        controles.addWidget(QLabel("Confianza minima visual:"))
        controles.addWidget(self.spn_umbral_conf)
        layout.addLayout(controles)

        # Panel destacado de actividad predicha y confianza
        card = QFrame()
        card.setStyleSheet(
            "QFrame { background-color: #323d52; color: #f8fafc; "
            "border: 1px solid #5b6b87; border-radius: 6px; padding: 10px; }"
        )
        card_layout = QGridLayout(card)
        card_layout.setVerticalSpacing(6)

        self.lbl_clase_c = QLabel("ACTIVIDAD: -")
        self.lbl_clase_c.setStyleSheet(
            "font-size: 24px; font-weight: bold; color: #7dd3fc; border: none; padding: 0px;"
        )

        self.lbl_confianza_c = QLabel("Confianza: 0.0%")
        self.lbl_confianza_c.setStyleSheet(
            "font-size: 16px; font-weight: bold; color: #f8fafc; border: none; padding: 0px;"
        )

        self.barra_conf_c = QProgressBar()
        self.barra_conf_c.setRange(0, 100)
        self.barra_conf_c.setValue(0)
        self.barra_conf_c.setMinimumHeight(24)
        self.barra_conf_c.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.barra_conf_c.setStyleSheet(
            "QProgressBar { background-color: #252d3c; color: #f8fafc; "
            "border: 1px solid #5b6b87; border-radius: 5px; text-align: center; font-weight: bold; }"
            "QProgressBar::chunk { background-color: #3b82f6; border-radius: 4px; }"
        )

        self.lbl_probs_c = QLabel("Probabilidades por clase: -")
        self.lbl_probs_c.setStyleSheet("color: #f1f5f9; font-size: 13px; border: none; padding: 0px;")

        card_layout.addWidget(self.lbl_clase_c, 0, 0)
        card_layout.addWidget(self.lbl_confianza_c, 0, 1, alignment=Qt.AlignmentFlag.AlignRight)
        card_layout.addWidget(self.barra_conf_c, 1, 0, 1, 2)
        card_layout.addWidget(self.lbl_probs_c, 2, 0, 1, 2)
        layout.addWidget(card)

        # Graficas en tiempo real de magnitudes de aceleracion y giroscopio
        plots_c = QHBoxLayout()
        self.plot_c_acc = pg.PlotWidget(title="Magnitud Aceleracion |acc| [g]")
        self.plot_c_acc.showGrid(x=True, y=True, alpha=0.25)
        self.curve_c_acc = self.plot_c_acc.plot(pen=pg.mkPen("#6ee7b7", width=2))

        self.plot_c_gyr = pg.PlotWidget(title="Magnitud Giroscopio |giro| [°/s]")
        self.plot_c_gyr.showGrid(x=True, y=True, alpha=0.25)
        self.curve_c_gyr = self.plot_c_gyr.plot(pen=pg.mkPen("#fcd34d", width=2))

        plots_c.addWidget(self.plot_c_acc)
        plots_c.addWidget(self.plot_c_gyr)
        layout.addLayout(plots_c, stretch=1)

        self.chk_simular_c.stateChanged.connect(self._on_sim_checkbox_cambiado)
        self.txt_mac_c.textChanged.connect(self._on_mac_cambiada_desde_c)
        self.btn_escanear_c.clicked.connect(self._escanear_ble)
        self.btn_iniciar_c.clicked.connect(self._iniciar_modo_c)
        self.btn_detener_c.clicked.connect(self._detener_stream_ble)

    def _iniciar_modo_c(self) -> None:
        self.modo_c_ring_6ejes.clear()
        self.modo_c_samples_since_step = 0
        self.modo_c_has_first_window = False
        self.modo_c_plot_t.clear()
        self.modo_c_plot_acc.clear()
        self.modo_c_plot_giro.clear()
        self.curve_c_acc.setData([], [])
        self.curve_c_gyr.setData([], [])
        self.lbl_clase_c.setText(f"ACTIVIDAD: Esperando {self.win_size} muestras...")
        self.lbl_confianza_c.setText("Confianza: 0.0%")
        self.barra_conf_c.setValue(0)
        self.lbl_probs_c.setText("Probabilidades por clase: -")

        if self._iniciar_stream_ble("C"):
            self.btn_iniciar_c.setEnabled(False)
            self.btn_detener_c.setEnabled(True)
            self.btn_iniciar_b.setEnabled(False)
            self._actualizar_estado_fuente_ui()

    def _evaluar_ventana_modo_c(self, ventana_6ejes: np.ndarray) -> None:
        try:
            pred, conf, probs = self._predecir_ventana_cruda(ventana_6ejes)
        except Exception as exc:
            self.lbl_clase_c.setText(f"Error inferencia: {exc}")
            return

        umbral = self.spn_umbral_conf.value() / 100.0
        etiqueta_mostrar = pred if conf >= umbral else f"{pred} (baja conf.)"
        self.lbl_clase_c.setText(f"ACTIVIDAD: {etiqueta_mostrar.upper()}")

        pct = int(round(conf * 100))
        self.lbl_confianza_c.setText(f"Confianza: {conf:.1%}")
        self.barra_conf_c.setValue(max(0, min(100, pct)))

        if probs is not None:
            estimador_clases = getattr(self.model, "classes_", self.classes)
            detalle = " | ".join(
                f"{cls}: {float(p):.1%}" for cls, p in zip(estimador_clases, probs)
            )
            self.lbl_probs_c.setText(f"Probabilidades por clase: {detalle}")

    # =========================================================================
    # UTILIDADES COMPARTIDAS
    # =========================================================================
    def _refrescar_graficas_vivo(self) -> None:
        if self.active_ble_mode == "B" and len(self.modo_b_plot_t) > 1:
            t_arr = np.array(self.modo_b_plot_t, dtype=np.float64)
            self.curve_b_acc.setData(t_arr, np.array(self.modo_b_plot_ax, dtype=np.float64))
            self.curve_b_gyr.setData(t_arr, np.array(self.modo_b_plot_gx, dtype=np.float64))
        elif self.active_ble_mode == "C" and len(self.modo_c_plot_t) > 1:
            t_arr = np.array(self.modo_c_plot_t, dtype=np.float64)
            self.curve_c_acc.setData(t_arr, np.array(self.modo_c_plot_acc, dtype=np.float64))
            self.curve_c_gyr.setData(t_arr, np.array(self.modo_c_plot_giro, dtype=np.float64))

    def _poblar_tabla(self, tabla: QTableWidget, df: pd.DataFrame, max_filas: int = 200) -> None:
        df_sub = df.head(max_filas)
        tabla.clear()
        tabla.setRowCount(len(df_sub))
        tabla.setColumnCount(len(df_sub.columns))
        tabla.setHorizontalHeaderLabels([str(c) for c in df_sub.columns])

        for r_idx, (_, fila) in enumerate(df_sub.iterrows()):
            for c_idx, val in enumerate(fila):
                texto = f"{val:.4f}" if isinstance(val, (float, np.floating)) else str(val)
                item = QTableWidgetItem(texto)
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                tabla.setItem(r_idx, c_idx, item)

        tabla.resizeColumnsToContents()

    def closeEvent(self, event) -> None:
        self.plot_timer.stop()
        if self.stream_worker is not None and self.stream_worker.isRunning():
            self.stream_worker.stop()
            self.stream_worker.wait(2000)
        if self.scanner_worker is not None and self.scanner_worker.isRunning():
            self.scanner_worker.wait(2000)
        super().closeEvent(event)


def main() -> None:
    app = QApplication(sys.argv)
    ventana = HARMainWindow()
    ventana.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()