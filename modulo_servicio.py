"""Clasificacion visual del servicio por color de matricula."""

import cv2
import numpy as np


def clasificar_servicio(imagen):

    resultado = {
        "servicio": "No determinado",
        "color": "No determinado",
        "amarillo_pct": 0.0,
        "blanco_pct": 0.0
    }

    if imagen is None or imagen.size == 0:
        return resultado

    if imagen.ndim != 3 or imagen.shape[2] != 3:
        return resultado

    h, w = imagen.shape[:2]

    if h < 10 or w < 10:
        return resultado

    # Eliminar los bordes del recorte.
    mx = int(w * 0.08)
    my = int(h * 0.08)

    roi = imagen[my:h-my, mx:w-mx]

    # Conversion de BGR a HSV.
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # Fondo amarillo.
    mascara_amarilla = cv2.inRange(
        hsv,
        np.array([15, 65, 80]),
        np.array([40, 255, 255])
    )

    # Fondo blanco.
    mascara_blanca = cv2.inRange(
        hsv,
        np.array([0, 0, 140]),
        np.array([179, 60, 255])
    )

    total = roi.shape[0] * roi.shape[1]

    amarillo = cv2.countNonZero(
        mascara_amarilla
    ) / total

    blanco = cv2.countNonZero(
        mascara_blanca
    ) / total

    resultado["amarillo_pct"] = round(
        amarillo * 100, 2
    )

    resultado["blanco_pct"] = round(
        blanco * 100, 2
    )

    if amarillo >= 0.35 and amarillo > blanco * 1.3:

        resultado["servicio"] = "Particular"
        resultado["color"] = "Amarillo"

    elif blanco >= 0.40 and blanco > amarillo * 1.3:

        resultado["servicio"] = "Publico"
        resultado["color"] = "Blanco"

    return resultado
