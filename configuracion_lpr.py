
from pathlib import Path

# =========================================================
# 1. RUTAS DEL PROYECTO
# =========================================================

RAIZ = Path(__file__).resolve().parent

MODELO_VEHICULOS = (
    RAIZ / "modelos" / "yolo11n.pt"
)

MODELO_MATRICULAS = (
    RAIZ / "resultados" / "entrenamientos"
    / "detector_yolo11n_v2" / "weights" / "best.pt"
)

MODELOS_OCR = RAIZ / "modelos" / "easyocr"

# =========================================================
# 2. CONFIGURACION DEL DETECTOR DE VEHICULOS
# =========================================================

VEHICULOS_IMGSZ = 640
VEHICULOS_CONF = 0.25
VEHICULOS_IOU = 0.45
VEHICULOS_AGNOSTIC_NMS = True
VEHICULOS_MAX_DET = 300

CLASES_VEHICULOS = [2, 3, 5, 7]

NOMBRES_VEHICULOS = {
    2: "Automovil",
    3: "Motocicleta",
    5: "Autobus",
    7: "Camion"
}

MARGEN_VEHICULO = 0.05

# =========================================================
# 3. DETECCION DIRECTA DE MATRICULAS
# =========================================================

DIRECTA_IMGSZ = 1280
DIRECTA_CONF = 0.25
DIRECTA_IOU = 0.45

# =========================================================
# 4. DETECCION DE MATRICULAS EN DOS ETAPAS
# =========================================================

DOS_ETAPAS_IMGSZ = 320
DOS_ETAPAS_CONF = 0.25
DOS_ETAPAS_IOU = 0.45

NMS_GLOBAL_IOU = 0.45

# =========================================================
# 5. CONFIGURACION OCR
# =========================================================

OCR_UMBRAL_DIRECTO = 0.50
OCR_UMBRAL_FINAL = 0.40

# =========================================================
# 6. CONFIGURACION GENERAL
# =========================================================

MODO_PREDETERMINADO = "directa"

MODOS_VALIDOS = (
    "directa",
    "dos_etapas"
)

# None permite seleccionar automaticamente GPU o CPU.
DISPOSITIVO = None

HILOS_CPU = 4

# =========================================================
# 7. DIRECTORIOS DE RESULTADOS
# =========================================================

RESULTADOS_LPR = (
    RAIZ / "resultados" / "evaluacion_lpr_integrado"
)
