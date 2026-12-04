"""OCR escalonado de matriculas. Entrada: imagen BGR de OpenCV."""
import re
import time
from pathlib import Path
import cv2
import easyocr
import torch

ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
ROIS = {"Completa": (0., 0., 1., 1.), "Sin_municipio": (0., 0., 1., .80)}
CONFIGURACIONES = {
    "A": ("Sin_municipio", "Original", 1),
    "B": ("Sin_municipio", "Otsu", 1),
    "C": ("Sin_municipio", "Original", 3),
}

def normalizar(texto):
    return re.sub(
        r"[^A-Z0-9]",
        "",
        str(texto).upper()
    )


def es_motocicleta(clase):
    clase = str(clase).lower()
    return "moto" in clase


def extraer_candidatos(texto, clase="No determinado"):

    clase = str(clase).lower().strip()

    if es_motocicleta(clase):
        patron = r"(?=([A-Z]{3}[0-9]{2}[A-Z]))"

    elif clase in ("no determinado", "", "none"):
        patron = r"(?=([A-Z]{3}[0-9]{2}[A-Z0-9]))"

    else:
        patron = r"(?=([A-Z]{3}[0-9]{3}))"

    return re.findall(patron, normalizar(texto))


def distancia_edicion(a, b):

    anterior = list(range(len(b) + 1))

    for i, ca in enumerate(a, 1):

        actual = [i]

        for j, cb in enumerate(b, 1):

            actual.append(min(
                actual[j - 1] + 1,
                anterior[j] + 1,
                anterior[j - 1] + (ca != cb)
            ))

        anterior = actual

    return anterior[-1]


def recortar_roi(imagen, limites):

    h, w = imagen.shape[:2]

    x1, y1, x2, y2 = limites

    x1 = int(w * x1)
    y1 = int(h * y1)

    x2 = max(x1 + 1, int(w * x2))
    y2 = max(y1 + 1, int(h * y2))

    return imagen[y1:y2, x1:x2].copy()


def preprocesar(imagen, metodo, escala):

    imagen = cv2.resize(
        imagen,
        None,
        fx=escala,
        fy=escala,
        interpolation=cv2.INTER_CUBIC
    )

    if metodo == "Original":
        return imagen

    gris = cv2.cvtColor(
        imagen,
        cv2.COLOR_BGR2GRAY
    )

    if metodo == "CLAHE":

        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )

        return clahe.apply(gris)

    if metodo == "Otsu":

        _, binaria = cv2.threshold(
            gris,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        return binaria

    raise ValueError(metodo)


def seleccionar_candidato(bloques, clase="No determinado"):

    candidatos = {}

    for coordenadas, texto, confianza in bloques:

        for candidato in extraer_candidatos(texto, clase):

            confianza = float(confianza)

            candidatos[candidato] = max(
                candidatos.get(candidato, 0),
                confianza
            )

    # Solo aceptar una secuencia unica.
    # No se utiliza el GT para seleccionar.

    if len(candidatos) == 1:

        texto = next(iter(candidatos))

        return (
            texto,
            candidatos[texto],
            "CANDIDATO_UNICO",
            candidatos
        )

    if len(candidatos) > 1:

        return (
            "",
            0.0,
            "AMBIGUA",
            candidatos
        )

    return (
        "",
        0.0,
        "SIN_CANDIDATO",
        candidatos
    )


class OCRMatriculas:
    def __init__(self, carpeta_modelos=None, gpu=None,
                 umbral_directo=0.50, umbral_final=0.40):
        self.gpu = torch.cuda.is_available() if gpu is None else gpu
        self.umbral_directo = umbral_directo
        self.umbral_final = umbral_final
        carpeta = Path(carpeta_modelos) if carpeta_modelos else Path(__file__).resolve().parent / "modelos/easyocr"
        self.reader = easyocr.Reader(["en"], gpu=self.gpu,
            model_storage_directory=str(carpeta), download_enabled=False,
            verbose=False)

    def _evaluar(self, imagen, origen, clase="No determinado"):
        roi, metodo, escala = CONFIGURACIONES[origen]

        if es_motocicleta(clase):
            roi = "Completa" 
        entrada = preprocesar(recortar_roi(imagen, ROIS[roi]), metodo, escala)
        bloques = self.reader.recognize(entrada, detail=1, paragraph=False,
                                       allowlist=ALLOWLIST, decoder="greedy",
                                       reformat=True)
        texto, confianza, estado, candidatos = seleccionar_candidato(bloques, clase)
        return dict(prediccion=texto, confianza=confianza, estado=estado,
                    origen=origen, candidatos=candidatos,
                    bloques=[str(b[1]) for b in bloques])

    def reconocer(self, imagen, clase="No determinado"):
        if imagen is None or imagen.size == 0 or imagen.ndim != 3 or imagen.shape[2] != 3:
            raise ValueError("Se requiere una imagen BGR no vacia")
        inicio = time.perf_counter()
        intentos = [self._evaluar(imagen, "A", clase)]
        a = intentos[0]
        if a["prediccion"] and a["confianza"] >= max(self.umbral_directo, self.umbral_final):
            elegido = a
        else:
            intentos.append(
                self._evaluar(imagen, "B", clase)
            )

            validos = [
                r for r in intentos
                if r["prediccion"]
                and r["confianza"] >= self.umbral_final
            ]

            # Tercer intento exclusivo para motocicletas.
            if es_motocicleta(clase) and not validos:

                intentos.append(
                    self._evaluar(imagen, "C", clase)
                )

                validos = [
                    r for r in intentos
                    if r["prediccion"]
                    and r["confianza"] >= self.umbral_final
                ]

            elegido = max(
                validos,
                key=lambda r: r["confianza"]
            ) if validos else None
        if self.gpu:
            torch.cuda.synchronize()
        return dict(prediccion=elegido["prediccion"] if elegido else "",
                    confianza=elegido["confianza"] if elegido else 0.0,
                    origen=elegido["origen"] if elegido else "NINGUNO",
                    estado="ACEPTADA" if elegido else "RECHAZADA",
                    ejecuciones=len(intentos), intentos=intentos,
                    tiempo_ms=(time.perf_counter()-inicio)*1000)
