# Identificador de placas de vehículo con cámara e IA

Proyecto académico de reconocimiento automático de matrículas
vehiculares mediante visión artificial e inteligencia artificial,
implementado en una Raspberry Pi 4.

## Información académica

- Institución: Unidades Tecnológicas de Santander (UTS).
- Programa: Ingeniería Electrónica.
- Asignatura: Sistemas Operativos.
- Grupo: E152.
- Docente: Jeyson Castillo Bohórquez.
- Año: 2026.

## Integrantes

- Román Lenym Arellano Chaparro.
- Paula Andrea Pinzón Sanabria.
- Andres Juan Jaimes Delgado.
- Duván Camilo Velazquez Barros.
- Jean Karlo Rodriguez Villamizar.

## Hardware

- Raspberry Pi 4 Model B de 4 GB.
- Raspberry Pi Camera Module 3.
- Pantalla táctil DSI de 5 pulgadas.
- Tarjeta microSD de 32 GB.

## Tecnologías utilizadas

- Raspberry Pi OS de 64 bits.
- Python.
- OpenCV.
- Ultralytics YOLO.
- PyTorch.
- EasyOCR.
- Flask.
- Picamera2.
- SQLite.

## Funcionamiento

1. Captura continua de imágenes mediante la cámara.
2. Detección de vehículos mediante inteligencia artificial.
3. Localización de la matrícula.
4. Preprocesamiento de la región detectada.
5. Reconocimiento óptico de caracteres.
6. Validación del formato de matrícula.
7. Confirmación mediante coincidencias temporales.
8. Clasificación del vehículo y tipo de servicio.
9. Visualización y almacenamiento de resultados.

## Funcionalidades

- Video en directo.
- Detección de vehículos y matrículas.
- Reconocimiento de matrículas colombianas.
- Interfaz web accesible desde la red local.
- Confirmación temporal de lecturas.
- Historial de matrículas reconocidas.
- Exportación de registros en formato CSV.
- Visualización de temperatura y rendimiento.

## Estructura del código

- servidor_estable.py: aplicación principal.
- modulo_lpr_rapido.py: procesamiento integrado.
- modulo_ocr_rapido.py: reconocimiento de caracteres.
- modulo_servicio.py: clasificación del servicio.
- configuracion_lpr.py: parámetros del sistema.
- modulo_lpr.py: módulo base de reconocimiento.
- modulo_ocr.py: módulo base de OCR.

## Ejecución

Con el entorno y los modelos previamente configurados:

    python servidor_estable.py

Acceder desde un navegador conectado a la misma red:

    http://IP_RASPBERRY:5000

## Resultados

Se verificó el reconocimiento de automóviles particulares,
vehículos de servicio público y autobuses, así como el
funcionamiento del historial y la exportación CSV.

## Limitaciones

- Dificultad para reconocer algunos caracteres, especialmente
  M y W.
- Sensibilidad a elementos que obstruyen las matrículas.
- Dependencia de la iluminación, resolución y perspectiva.
- Reconocimiento de motocicletas con resultados variables.
- Reconocimiento simultáneo de dos matrículas no validado.
- Procedencia geográfica no disponible sin información verificable.

## Alcance del repositorio

Este repositorio contiene el código fuente del prototipo.
Los pesos de los modelos, registros de matrículas y datos
experimentales no se incluyen en esta publicación.

Proyecto desarrollado con fines académicos.

## Ubicación de los modelos

Para ejecutar el sistema se requieren los siguientes
archivos y directorios:

    modelos/yolo11n.pt
    modelos/easyocr/
    resultados/entrenamientos/detector_yolo11n_v2/weights/best.pt

El archivo best.pt corresponde al modelo personalizado
para la detección de matrículas vehiculares.

Los pesos deben obtenerse por separado antes de ejecutar
el sistema.
