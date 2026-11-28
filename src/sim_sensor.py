import time
from pathlib import Path
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

try:
    from src.config import DATA_TEST_DIR, FS, SENSOR_COLS
    from src.processing import cargar_archivo
except ImportError:
    from config import DATA_TEST_DIR, FS, SENSOR_COLS
    from processing import cargar_archivo


def resolver_archivo_simulacion(archivo_seleccionado: str | Path | None = None) -> Path:
    """Busca un CSV válido para simular el stream a FS Hz."""
    if archivo_seleccionado:
        ruta = Path(archivo_seleccionado)
        if ruta.exists() and ruta.is_file():
            return ruta

    if DATA_TEST_DIR.exists():
        csvs = sorted(DATA_TEST_DIR.glob("*.csv"))
        if csvs:
            return csvs[0]

    raise FileNotFoundError(
        f"No se encontró un archivo .csv para simular en {DATA_TEST_DIR}."
    )


class SimStreamWorker(QThread):
    """
    Simula una transmisión continua del WT9011DCL a FS Hz reproduciendo
    un archivo .csv real en bucle (o una sola pasada) sin requerir BLE físico.
    """

    sample_received = pyqtSignal(tuple)      # (t_rel, ax, ay, az, gx, gy, gz)
    status_changed = pyqtSignal(str, bool)   # (mensaje, esta_activo)

    def __init__(
        self,
        csv_path: str | Path | None = None,
        fs: int = FS,
        loop_stream: bool = True,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.csv_path = csv_path
        self.fs = max(1, int(fs))
        self.loop_stream = loop_stream
        self._stop_requested = False

    def stop(self) -> None:
        self._stop_requested = True

    def run(self) -> None:
        try:
            ruta = resolver_archivo_simulacion(self.csv_path)
            df = cargar_archivo(ruta)
            datos = df[SENSOR_COLS].to_numpy(dtype=np.float64)
            if len(datos) == 0:
                self.status_changed.emit("Simulación: el archivo no tiene muestras.", False)
                return
        except Exception as exc:
            self.status_changed.emit(f"Error en simulación: {exc}", False)
            return

        periodo = 1.0 / float(self.fs)
        t_inicio = time.perf_counter()
        idx = 0
        n_filas = len(datos)

        self.status_changed.emit(f"Simulando ({ruta.name}) a {self.fs} Hz", True)

        while not self._stop_requested:
            t_objetivo = t_inicio + (idx * periodo)
            ahora = time.perf_counter()
            espera = t_objetivo - ahora
            if espera > 0:
                time.sleep(min(espera, 0.05))
                continue

            fila = datos[idx % n_filas]
            t_rel = round(time.perf_counter() - t_inicio, 4)
            self.sample_received.emit(
                (
                    t_rel,
                    float(fila[0]),
                    float(fila[1]),
                    float(fila[2]),
                    float(fila[3]),
                    float(fila[4]),
                    float(fila[5]),
                )
            )
            idx += 1

            if not self.loop_stream and idx >= n_filas:
                break

        self.status_changed.emit("Simulación detenida.", False)