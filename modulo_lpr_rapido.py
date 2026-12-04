
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from ultralytics import YOLO

import configuracion_lpr as cfg
from modulo_ocr_rapido import OCRMatriculas
from modulo_servicio import clasificar_servicio


# =========================================================
# 1. FUNCIONES AUXILIARES
# =========================================================

def sincronizar_dispositivo(dispositivo):

    if str(dispositivo).startswith("cuda"):
        torch.cuda.synchronize(dispositivo)


def limitar_caja(caja, ancho, alto):

    x1, y1, x2, y2 = caja

    x1 = max(0, min(ancho, int(np.floor(x1))))
    y1 = max(0, min(alto, int(np.floor(y1))))

    x2 = max(0, min(ancho, int(np.ceil(x2))))
    y2 = max(0, min(alto, int(np.ceil(y2))))

    return (x1, y1, x2, y2)


def caja_valida(caja):

    x1, y1, x2, y2 = caja

    return x2 > x1 and y2 > y1


def area_caja(caja):

    x1, y1, x2, y2 = caja

    return (
        max(0, x2 - x1)
        * max(0, y2 - y1)
    )


def area_interseccion(a, b):

    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])

    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    return (
        max(0, x2 - x1)
        * max(0, y2 - y1)
    )


def calcular_iou(a, b):

    interseccion = area_interseccion(a, b)

    union = (
        area_caja(a)
        + area_caja(b)
        - interseccion
    )

    return interseccion / union if union > 0 else 0.0


def ampliar_caja(caja, margen, ancho, alto):

    x1, y1, x2, y2 = caja

    dx = (x2 - x1) * margen
    dy = (y2 - y1) * margen

    ampliada = (
        x1 - dx,
        y1 - dy,
        x2 + dx,
        y2 + dy
    )

    return limitar_caja(ampliada, ancho, alto)


def centro_caja(caja):

    x1, y1, x2, y2 = caja

    return (
        (x1 + x2) / 2,
        (y1 + y2) / 2
    )


def punto_en_caja(punto, caja):

    x, y = punto
    x1, y1, x2, y2 = caja

    return (
        x1 <= x < x2
        and y1 <= y < y2
    )


def cobertura_matricula(matricula, vehiculo):

    area = area_caja(matricula)

    if area <= 0:
        return 0.0

    return (
        area_interseccion(matricula, vehiculo)
        / area
    )


def recortar_imagen(imagen, caja):

    alto, ancho = imagen.shape[:2]

    caja = limitar_caja(caja, ancho, alto)

    if not caja_valida(caja):
        return None

    x1, y1, x2, y2 = caja

    recorte = imagen[y1:y2, x1:x2]

    if recorte.size == 0:
        return None

    return recorte.copy()


def aplicar_nms_global(detecciones, umbral_iou):

    pendientes = sorted(
        detecciones,
        key=lambda d: d["confianza"],
        reverse=True
    )

    seleccionadas = []

    while pendientes:

        mejor = pendientes.pop(0)

        seleccionadas.append(mejor)

        pendientes = [
            d for d in pendientes
            if calcular_iou(
                mejor["caja"],
                d["caja"]
            ) <= umbral_iou
        ]

    return seleccionadas


# =========================================================
# 2. CLASE PRINCIPAL DEL SISTEMA LPR
# =========================================================

class SistemaLPR:

    def __init__(
        self,
        modo=None,
        dispositivo=None,
        verbose=True
    ):

        inicio_general = time.perf_counter()

        self.verbose = verbose

        # -------------------------------------------------
        # Seleccion del modo de funcionamiento
        # -------------------------------------------------

        self.modo = (
            cfg.MODO_PREDETERMINADO
            if modo is None
            else modo
        )

        if self.modo not in (
            "directa",
            "dos_etapas"
        ):
            raise ValueError(
                f"Modo LPR no valido: {self.modo}"
            )

        # -------------------------------------------------
        # Seleccion del dispositivo
        # -------------------------------------------------

        if dispositivo is None:

            dispositivo = (
                "cuda:0"
                if torch.cuda.is_available()
                else "cpu"
            )

        self.dispositivo = torch.device(
            dispositivo
        )

        self.gpu = (
            self.dispositivo.type == "cuda"
        )

        if self.gpu:

            if not torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA solicitado pero no disponible"
                )

            if self.dispositivo.index is None:
                self.dispositivo = torch.device(
                    "cuda:0"
                )

            if self.dispositivo.index != 0:
                raise ValueError(
                    "Esta version admite CUDA:0 o CPU"
                )

            self.nombre_dispositivo = (
                torch.cuda.get_device_name(
                    self.dispositivo
                )
            )

        else:

            if self.dispositivo.type != "cpu":
                raise ValueError(
                    "Dispositivo no compatible"
                )

            self.nombre_dispositivo = "CPU"

        # -------------------------------------------------
        # Verificacion de archivos
        # -------------------------------------------------

        archivos_requeridos = [
            Path(cfg.MODELO_VEHICULOS),
            Path(cfg.MODELO_MATRICULAS),
            Path(cfg.MODELOS_OCR)
            / "craft_mlt_25k.pth",
            Path(cfg.MODELOS_OCR)
            / "english_g2.pth"
        ]

        faltantes = [
            str(ruta)
            for ruta in archivos_requeridos
            if not ruta.is_file()
        ]

        if faltantes:

            raise FileNotFoundError(
                "Archivos requeridos no encontrados:\n"
                + "\n".join(faltantes)
            )

        self.tiempos_carga = {}

        if self.verbose:

            print("=" * 60)
            print("INICIALIZACION DEL SISTEMA LPR")
            print("=" * 60)
            print("Modo:", self.modo)
            print(
                "Dispositivo:",
                self.dispositivo
            )
            print(
                "Hardware:",
                self.nombre_dispositivo
            )
            print()

        # -------------------------------------------------
        # Cargar detector de vehiculos
        # -------------------------------------------------

        inicio = time.perf_counter()

        self.detector_vehiculos = YOLO(
            str(cfg.MODELO_VEHICULOS)
        )

        self.detector_vehiculos.to(
            self.dispositivo
        )

        sincronizar_dispositivo(
            self.dispositivo
        )

        self.tiempos_carga["vehiculos"] = (
            time.perf_counter() - inicio
        ) * 1000

        if self.verbose:

            print(
                "Detector de vehiculos: OK | "
                f"{self.tiempos_carga['vehiculos']:.2f} ms"
            )

        # -------------------------------------------------
        # Cargar detector de matriculas
        # -------------------------------------------------

        inicio = time.perf_counter()

        self.detector_matriculas = YOLO(
            str(cfg.MODELO_MATRICULAS)
        )

        self.detector_matriculas.to(
            self.dispositivo
        )

        sincronizar_dispositivo(
            self.dispositivo
        )

        self.tiempos_carga["matriculas"] = (
            time.perf_counter() - inicio
        ) * 1000

        if self.verbose:

            print(
                "Detector de matriculas: OK | "
                f"{self.tiempos_carga['matriculas']:.2f} ms"
            )

        # -------------------------------------------------
        # Cargar motor OCR
        # -------------------------------------------------

        inicio = time.perf_counter()

        self.ocr = OCRMatriculas(
            carpeta_modelos=cfg.MODELOS_OCR,
            gpu=self.gpu,
            umbral_directo=cfg.OCR_UMBRAL_DIRECTO,
            umbral_final=cfg.OCR_UMBRAL_FINAL
        )

        sincronizar_dispositivo(
            self.dispositivo
        )

        self.tiempos_carga["ocr"] = (
            time.perf_counter() - inicio
        ) * 1000

        if self.verbose:

            print(
                "Motor OCR: OK | "
                f"{self.tiempos_carga['ocr']:.2f} ms"
            )

        # -------------------------------------------------
        # Tiempo total de inicializacion
        # -------------------------------------------------

        self.tiempos_carga["total"] = (
            time.perf_counter() - inicio_general
        ) * 1000

        if self.verbose:

            print()
            print(
                "Tiempo total: "
                f"{self.tiempos_carga['total']:.2f} ms"
            )
            print("SISTEMA LPR INICIALIZADO")
            print("=" * 60)

    # -----------------------------------------------------
    # Cambiar modo sin recargar modelos
    # -----------------------------------------------------

    def cambiar_modo(self, modo):

        if modo not in (
            "directa",
            "dos_etapas"
        ):
            raise ValueError(
                f"Modo LPR no valido: {modo}"
            )

        self.modo = modo

    # -----------------------------------------------------
    # Consultar informacion del sistema
    # -----------------------------------------------------

    def informacion(self):

        return {
            "modo": self.modo,
            "dispositivo": str(
                self.dispositivo
            ),
            "hardware": self.nombre_dispositivo,
            "gpu": self.gpu,
            "clases_vehiculos": {
                i: self.detector_vehiculos.names[i]
                for i in cfg.CLASES_VEHICULOS
            },
            "clases_matriculas": dict(
                self.detector_matriculas.names
            ),
            "tiempos_carga_ms": dict(
                self.tiempos_carga
            )
        }


    # =====================================================
    # 3. DETECCION DE VEHICULOS
    # =====================================================

    @staticmethod
    def validar_imagen(imagen):

        if not isinstance(imagen, np.ndarray):

            raise TypeError(
                "La imagen debe ser un arreglo NumPy"
            )

        if imagen.size == 0:

            raise ValueError(
                "La imagen esta vacia"
            )

        if imagen.ndim != 3:

            raise ValueError(
                "La imagen debe tener tres dimensiones"
            )

        if imagen.shape[2] != 3:

            raise ValueError(
                "La imagen debe tener tres canales BGR"
            )

        if imagen.dtype != np.uint8:

            raise ValueError(
                "La imagen debe ser de tipo uint8"
            )

        return imagen.shape[:2]


    # -----------------------------------------------------
    # Detectar vehiculos en una imagen
    # -----------------------------------------------------

    def detectar_vehiculos(self, imagen):

        sincronizar_dispositivo(
            self.dispositivo
        )

        inicio = time.perf_counter()

        alto, ancho = self.validar_imagen(
            imagen
        )

        # Ejecutar detector YOLO

        resultado = self.detector_vehiculos.predict(
            source=imagen,
            imgsz=cfg.VEHICULOS_IMGSZ,
            conf=cfg.VEHICULOS_CONF,
            iou=cfg.VEHICULOS_IOU,
            classes=cfg.CLASES_VEHICULOS,
            agnostic_nms=cfg.VEHICULOS_AGNOSTIC_NMS,
            max_det=cfg.VEHICULOS_MAX_DET,
            device=str(self.dispositivo),
            verbose=False
        )[0]

        vehiculos = []

        # Extraer detecciones

        if resultado.boxes is not None:

            cajas = (
                resultado.boxes.xyxy
                .detach().cpu().numpy()
            )

            confianzas = (
                resultado.boxes.conf
                .detach().cpu().numpy()
            )

            clases = (
                resultado.boxes.cls
                .detach().cpu().numpy()
            )

            for caja, confianza, clase in zip(
                cajas,
                confianzas,
                clases
            ):

                clase_id = int(clase)

                if clase_id not in cfg.CLASES_VEHICULOS:
                    continue

                # Limitar coordenadas

                caja = limitar_caja(
                    caja,
                    ancho,
                    alto
                )

                if not caja_valida(caja):
                    continue

                # Aplicar margen adicional

                caja_ampliada = ampliar_caja(
                    caja,
                    cfg.MARGEN_VEHICULO,
                    ancho,
                    alto
                )

                if not caja_valida(caja_ampliada):
                    continue

                # Registrar vehiculo

                vehiculos.append({
                    "id": len(vehiculos) + 1,
                    "clase_id": clase_id,
                    "clase": cfg.NOMBRES_VEHICULOS[
                        clase_id
                    ],
                    "confianza": float(confianza),
                    "caja": caja,
                    "caja_ampliada": caja_ampliada
                })

        # Registrar tiempos de procesamiento

        sincronizar_dispositivo(
            self.dispositivo
        )

        tiempos = {
            "preprocesamiento_ms": float(
                resultado.speed.get(
                    "preprocess", 0.0
                )
            ),
            "inferencia_ms": float(
                resultado.speed.get(
                    "inference", 0.0
                )
            ),
            "postprocesamiento_ms": float(
                resultado.speed.get(
                    "postprocess", 0.0
                )
            ),
            "total_ms": (
                time.perf_counter() - inicio
            ) * 1000
        }

        return vehiculos, tiempos
    # 4. Deteccion de matriculas
    def detectar_matriculas(self, imagen, vehiculos=None):
        alto, ancho = self.validar_imagen(imagen)
        sincronizar_dispositivo(self.dispositivo)
        inicio = time.perf_counter()
        tiempos = dict(preprocesamiento_ms=0., inferencia_ms=0., postprocesamiento_ms=0.)
        detecciones = []
        if self.modo == 'directa':
            entradas = [(imagen, 0, 0, None)]
            parametros = (cfg.DIRECTA_IMGSZ, cfg.DIRECTA_CONF, cfg.DIRECTA_IOU)
        else:
            if vehiculos is None:
                vehiculos, _ = self.detectar_vehiculos(imagen)
            entradas = []
            for v in vehiculos:
                x1,y1,x2,y2 = limitar_caja(v['caja_ampliada'], ancho, alto)
                recorte = recortar_imagen(imagen, (x1,y1,x2,y2))
                if recorte is not None:
                    entradas.append((recorte,x1,y1,v['id']))
            parametros = (cfg.DOS_ETAPAS_IMGSZ, cfg.DOS_ETAPAS_CONF, cfg.DOS_ETAPAS_IOU)
        for entrada, dx, dy, origen in entradas:
            r = self.detector_matriculas.predict(source=entrada, imgsz=parametros[0], conf=parametros[1], iou=parametros[2], classes=[0], device=str(self.dispositivo), verbose=False)[0]
            for clave, nombre in [('preprocess','preprocesamiento_ms'),('inference','inferencia_ms'),('postprocess','postprocesamiento_ms')]:
                tiempos[nombre] += float(r.speed.get(clave,0))
            if r.boxes is None:
                continue
            for caja, conf in zip(r.boxes.xyxy.detach().cpu().numpy(), r.boxes.conf.detach().cpu().numpy()):
                x1,y1,x2,y2 = limitar_caja(caja, entrada.shape[1], entrada.shape[0])
                caja = (x1+dx,y1+dy,x2+dx,y2+dy)
                if caja_valida(caja):
                    detecciones.append(dict(caja=caja, confianza=float(conf), vehiculo_origen=origen))
        if self.modo == 'dos_etapas':
            detecciones = aplicar_nms_global(detecciones,cfg.NMS_GLOBAL_IOU)
        for i,d in enumerate(detecciones,1):
            d['id'] = i
        sincronizar_dispositivo(self.dispositivo)
        tiempos['total_ms'] = (time.perf_counter()-inicio)*1000
        return detecciones, tiempos

    @staticmethod
    def asociar_matriculas(matriculas, vehiculos):
        for m in matriculas:
            candidatos = [v for v in vehiculos if punto_en_caja(centro_caja(m['caja']),v['caja_ampliada']) and cobertura_matricula(m['caja'],v['caja_ampliada']) >= .8]
            v = max(candidatos,key=lambda v:(v['id']==m.get('vehiculo_origen'), cobertura_matricula(m['caja'],v['caja']), -area_caja(v['caja'])),default=None)
            m['vehiculo_id'] = v['id'] if v else None
            m['clase_vehiculo'] = v['clase'] if v else 'No determinado'
        return matriculas

    def procesar_imagen(self, imagen):
        self.validar_imagen(imagen)
        sincronizar_dispositivo(self.dispositivo)
        inicio = time.perf_counter()
        vehiculos,tv = self.detectar_vehiculos(imagen)
        vehiculos = sorted(vehiculos, key=lambda v: area_caja(v["caja"]), reverse=True)[:1]
        matriculas,tm = self.detectar_matriculas(imagen,vehiculos)
        matriculas = sorted(matriculas, key=lambda m: m["confianza"], reverse=True)[:1]
        self.asociar_matriculas(matriculas,vehiculos)
        inicio_ocr = time.perf_counter()
        for m in matriculas:
            recorte = recortar_imagen(imagen, m['caja'])

            servicio = clasificar_servicio(recorte)

            m['servicio'] = servicio['servicio']
            m['color_matricula'] = servicio['color']
            m['amarillo_pct'] = servicio['amarillo_pct']
            m['blanco_pct'] = servicio['blanco_pct']

            m['ocr'] = self.ocr.reconocer(
                recorte,
                m.get('clase_vehiculo', 'No determinado')
            )
            m['matricula'] = m['ocr']['prediccion']
        sincronizar_dispositivo(self.dispositivo)
        to = (time.perf_counter()-inicio_ocr)*1000
        return dict(modo=self.modo,vehiculos=vehiculos,matriculas=matriculas,tiempos=dict(vehiculos=tv,matriculas=tm,ocr_ms=to,total_ms=(time.perf_counter()-inicio)*1000))

    @staticmethod
    def anotar_imagen(imagen, resultado):
        salida = imagen.copy()
        for objetos,color in [(resultado['vehiculos'],(255,0,0)),(resultado['matriculas'],(0,255,0))]:
            for d in objetos:
                x1,y1,x2,y2 = d['caja']
                cv2.rectangle(salida,(x1,y1),(x2-1,y2-1),color,2)
                texto = d.get('clase',d.get('matricula') or 'Sin lectura')
                cv2.putText(salida,texto,(x1,max(15,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.5,color,2)
        return salida
