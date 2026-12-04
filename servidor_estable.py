import time, threading, sqlite3, csv, io, traceback, re
from pathlib import Path
from datetime import datetime
import cv2
import torch
from flask import Flask, Response, jsonify, request
from picamera2 import Picamera2
from libcamera import controls
from modulo_lpr_rapido import SistemaLPR

BASE = Path(__file__).resolve().parent
DB = BASE / 'historial_lpr.sqlite3'
app = Flask(__name__)
lock = threading.Lock()
stop = threading.Event()
frame = live = annotated = None
seq = 0
state = dict(mensaje='Iniciando', vehiculos=0, matriculas=0, lecturas=[], ms=0, fps_video=0, ciclo=0, temperatura=None)
COOLDOWN = 60
VENTANA = 8.0
COINCIDENCIAS = 3
PERMANENCIA = 10.0

class Estabilizador:
    def __init__(self):
        self.votos = {}
        self.visibles = {}

    def actualizar(self, items, ahora):
        self.votos = {p: [(t,m) for t,m in v if ahora-t <= VENTANA]
                      for p,v in self.votos.items()}
        self.votos = {p:v for p,v in self.votos.items() if v}
        unicos = {}
        for m in items:
            p = m['matricula']
            clase = m['vehiculo'].lower()
            patron = r'[A-Z]{3}[0-9]{2}[A-Z]' if 'moto' in clase else (r'[A-Z]{3}[0-9]{2}[A-Z0-9]' if clase in ('no determinado','','none') else r'[A-Z]{3}[0-9]{3}')
            if re.fullmatch(patron,p) and (p not in unicos or m['confianza'] > unicos[p]['confianza']):
                unicos[p] = m
        confirmadas = []
        for p,m in unicos.items():
            v = self.votos.setdefault(p,[])
            v.append((ahora,m.copy()))
            if len(v) >= COINCIDENCIAS:
                mejor = max((x for _,x in v), key=lambda x:x['confianza'])
                confirmadas.append(mejor)
                self.visibles[p] = (ahora,mejor)
        # Mantener las confirmaciones recientes y, en ausencia de nuevas, la ultima.
        if self.visibles:
            ultimo = max(t for t,_ in self.visibles.values())
            self.visibles = {p:(t,m) for p,(t,m) in self.visibles.items()
                             if ahora-t <= PERMANENCIA or t == ultimo}
        visibles = [m for t,m in sorted(self.visibles.values(),key=lambda x:x[0],reverse=True)]
        return confirmadas, visibles


def conectar():
    return sqlite3.connect(DB, timeout=10)

def iniciar_db():
    with conectar() as c:

        c.execute("""
            CREATE TABLE IF NOT EXISTS lecturas (
                id INTEGER PRIMARY KEY,
                fecha TEXT,
                matricula TEXT,
                vehiculo TEXT,
                confianza REAL,
                procedencia TEXT,
                servicio TEXT DEFAULT 'No determinado',
                color_matricula TEXT DEFAULT 'No determinado'
            )
        """)

        columnas = {
            fila[1]
            for fila in c.execute(
                "PRAGMA table_info(lecturas)"
            )
        }

        for campo in ("servicio", "color_matricula"):
            if campo not in columnas:
                c.execute(
                    f"ALTER TABLE lecturas ADD COLUMN "
                    f"{campo} TEXT DEFAULT 'No determinado'"
                )

        c.execute(
            "CREATE INDEX IF NOT EXISTS idx_placa "
            "ON lecturas(matricula, fecha)"
        )


def registrar(items):

    ahora = datetime.now()
    fecha = ahora.isoformat(timespec='seconds')

    with conectar() as c:

        for m in items:

            p = m['matricula']

            anterior = c.execute(
                "SELECT fecha FROM lecturas "
                "WHERE matricula=? "
                "ORDER BY id DESC LIMIT 1",
                (p,)
            ).fetchone()

            if anterior and (
                ahora - datetime.fromisoformat(anterior[0])
            ).total_seconds() < COOLDOWN:
                continue

            c.execute(
                """
                INSERT INTO lecturas (
                    fecha,
                    matricula,
                    vehiculo,
                    confianza,
                    procedencia,
                    servicio,
                    color_matricula
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    fecha,
                    p,
                    m['vehiculo'],
                    m['confianza'],
                    'Procedencia no disponible',
                    m.get('servicio', 'No determinado'),
                    m.get('color_matricula', 'No determinado')
                )
            )


def captura():
    global frame, live, seq
    cam = None
    try:
        cam = Picamera2()
        cam.configure(cam.create_video_configuration(main={'size':(1280,720),'format':'RGB888'},buffer_count=4))
        ajustes = {'AfMode':controls.AfModeEnum.Continuous,'AfRange':controls.AfRangeEnum.Macro,'AfSpeed':controls.AfSpeedEnum.Fast}
        cam.set_controls({k:v for k,v in ajustes.items() if k in cam.camera_controls})
        cam.start()
        t = time.monotonic(); n=0
        while not stop.is_set():
            inicio=time.monotonic()
            im=cam.capture_array()
            ok,j=cv2.imencode('.jpg',cv2.resize(im,(800,450)),[cv2.IMWRITE_JPEG_QUALITY,75])
            with lock:
                frame=im; seq+=1
                if ok: live=j.tobytes()
                n+=1
                if time.monotonic()-t>=2:
                    state['fps_video']=round(n/(time.monotonic()-t),1); t=time.monotonic(); n=0
            stop.wait(max(0,.1-(time.monotonic()-inicio)))
    except Exception as e:
        traceback.print_exc()
        with lock: state['mensaje']='Error cámara: '+str(e)
        stop.set()
    finally:
        if cam is not None: cam.close()

def procesar():
    global annotated
    try:
        torch.set_num_threads(4)
        cv2.setNumThreads(1)
        s=SistemaLPR(modo='dos_etapas',dispositivo='cpu')
        anterior=-1
        estabilizador=Estabilizador()
        while not stop.is_set():
            with lock:
                im=frame.copy() if frame is not None and seq!=anterior else None
                anterior=seq
            if im is None:
                stop.wait(.1); continue
            with lock:
                if state['ciclo'] == 0:
                    state['mensaje']='Realizando primer análisis...'
            r=s.procesar_imagen(im)
            items = [
                dict(
                    matricula=m['matricula'],
                    vehiculo=m['clase_vehiculo'],
                    confianza=round(
                        float(m['ocr']['confianza']), 3
                    ),
                    servicio=m.get(
                        'servicio', 'No determinado'
                    ),
                    color_matricula=m.get(
                        'color_matricula', 'No determinado'
                    )
                )
                for m in r['matriculas']
                if m['ocr']['estado'] == 'ACEPTADA'
                and m['matricula']
            ]
            confirmadas, visibles = estabilizador.actualizar(items, time.monotonic())
            if confirmadas: registrar(confirmadas)

            if confirmadas:
                mensaje_ciclo = 'Matrícula confirmada'
            elif items:
                mensaje_ciclo = 'Verificando matrícula'
            elif r['matriculas']:
                mensaje_ciclo = 'Matrícula detectada - Sin lectura válida'
            elif r['vehiculos']:
                mensaje_ciclo = 'Vehículo detectado - Sin matrícula localizada'
            else:
                mensaje_ciclo = 'Esperando vehículo'

            if visibles and not confirmadas:
                mensaje_ciclo += ' | Lectura anterior conservada'

            ok,j=cv2.imencode('.jpg',cv2.resize(s.anotar_imagen(im,r),(800,450)))
            try: temp=round(int(Path('/sys/class/thermal/thermal_zone0/temp').read_text())/1000,1)
            except (OSError,ValueError): temp=None
            with lock:
                if ok: annotated=j.tobytes()
                state.update(mensaje=mensaje_ciclo,vehiculos=len(r['vehiculos']),matriculas=len(r['matriculas']),lecturas=visibles,ms=round(r['tiempos']['total_ms']),temperatura=temp,ciclo=state['ciclo']+1)
            print('Ciclo',state['ciclo'], 'total_ms',state['ms'], 'vehiculos_ms',round(r['tiempos']['vehiculos']['total_ms']), 'matriculas_ms',round(r['tiempos']['matriculas']['total_ms']), 'ocr_ms',round(r['tiempos']['ocr_ms']), 'intentos_ocr',sum(m['ocr']['ejecuciones'] for m in r['matriculas']), 'candidatas',items,'confirmadas',confirmadas,flush=True)
            stop.wait(.2)
    except Exception as e:
        traceback.print_exc()
        with lock: state['mensaje']='Error LPR: '+str(e)

@app.route('/video')
def video():
    def gen():
        previo=None
        while not stop.is_set():
            with lock: j=live
            if j is None or j is previo:
                time.sleep(.03); continue
            previo=j
            yield b'--frame\r\nContent-Type: image/jpeg\r\n\r\n'+j+b'\r\n'
    return Response(gen(),mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/analisis')
def analisis():
    with lock: j=annotated
    return Response(j or b'',status=200 if j else 503,mimetype='image/jpeg',headers={'Cache-Control':'no-store'})

@app.route('/estado')
def estado():
    with lock: return jsonify(state.copy())

def consultar(q,limite=None):
    sql='SELECT fecha,matricula,vehiculo,confianza,procedencia,servicio,color_matricula FROM lecturas WHERE matricula LIKE ? ORDER BY id DESC'
    args=['%'+re.sub('[^A-Z0-9]','',q.upper())+'%']
    if limite: sql+=' LIMIT ?'; args.append(limite)
    with conectar() as c:
        c.row_factory=sqlite3.Row
        return [dict(r) for r in c.execute(sql,args)]

@app.route('/historial')
def historial(): return jsonify(consultar(request.args.get('q',''),200))

@app.route('/exportar')
def exportar():
    f=io.StringIO(); w=csv.writer(f,delimiter=';'); w.writerow(['Fecha','Matricula','Vehiculo','Confianza OCR','Procedencia','Servicio','Color matricula'])
    for r in consultar(request.args.get('q','')): w.writerow(r.values())
    return Response('\ufeff'+f.getvalue(),mimetype='text/csv',headers={'Content-Disposition':'attachment; filename=historial_lpr.csv'})

@app.route('/')
def inicio():
    return '''<!doctype html><html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>LPR</title><style>
*{box-sizing:border-box}body{margin:0;padding:8px;background:#0f172a;color:#f1f5f9;font:14px Arial}header,nav{display:flex;align-items:center;gap:8px;flex-wrap:wrap}h1{font-size:20px;margin:4px 0}button,input,a{font:inherit;padding:9px;border-radius:6px}button,a{background:#334155;color:white;border:0;text-decoration:none}section{background:#1e293b;padding:8px;border-radius:8px;margin:6px 0}.views{display:grid;grid-template-columns:1fr 1fr;gap:8px}.views img{width:100%;aspect-ratio:16/9;object-fit:contain;background:#020617;display:block}.plate{display:inline-block;background:#eac34e;color:#111;padding:5px 9px;font-size:20px;font-weight:bold;border-radius:4px}table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:6px;border-bottom:1px solid #475569}#hist{overflow:auto}small{color:#cbd5e1}</style>
<header><h1>Reconocimiento de matrículas</h1><small id="msg">Iniciando...</small></header><nav><button onclick="mostrar(false)">Monitor</button><button onclick="mostrar(true)">Historial</button><a href="/exportar">Exportar CSV</a></nav>
<div id="monitor"><section id="stats">Esperando cámara...</section><div class="views"><section>Video en directo<img src="/video"></section><section>Último fotograma analizado<img id="analisis"></section></div><section id="lecturas">Esperando confirmación (3 coincidencias)...</section></div>
<div id="hist" hidden><section><input id="q" placeholder="Buscar matrícula"><button onclick="historial()">Buscar</button></section><table><thead><tr><th>Fecha</th><th>Matrícula</th><th>Vehículo</th><th>Servicio</th><th>Color</th><th>Conf.</th></tr></thead><tbody id="filas"></tbody></table></div>
<script>let ciclo=0;const $=id=>document.getElementById(id);function mostrar(h){$('monitor').hidden=h;$('hist').hidden=!h;if(h)historial()}
async function actualizar(){try{let d=await(await fetch('/estado',{cache:'no-store'})).json();$('msg').textContent=d.mensaje;$('stats').textContent=`Vehículos: ${d.vehiculos} | Matrículas: ${d.matriculas} | Video: ${d.fps_video} FPS | Análisis: ${d.ms} ms | CPU: ${d.temperatura??'--'} °C`;if(d.ciclo!==ciclo){ciclo=d.ciclo;$('analisis').src='/analisis?c='+ciclo;$('lecturas').replaceChildren();if(d.lecturas.length){let h=document.createElement('strong');h.textContent='Últimas matrículas confirmadas';$('lecturas').append(h)}for(let m of d.lecturas){let p=document.createElement('p'),b=document.createElement('span');b.className='plate';b.textContent=m.matricula;
b.style.background=m.color_matricula==='Blanco'?'#ffffff':m.color_matricula==='Amarillo'?'#eacc34':'#94a3b8';p.append(b,` ${m.vehiculo} · ${m.servicio} · OCR ${(m.confianza*100).toFixed(1)}% · Procedencia no disponible`);$('lecturas').append(p)}if(!d.lecturas.length)$('lecturas').textContent='Esperando confirmación (3 coincidencias)'}}catch(e){$('msg').textContent='Sin conexión'}}
async function historial(){let d=await(await fetch('/historial?q='+encodeURIComponent($('q').value))).json();$('filas').replaceChildren();for(let r of d){let tr=document.createElement('tr');for(let v of [r.fecha,r.matricula,r.vehiculo,r.servicio,r.color_matricula,(r.confianza*100).toFixed(1)+'%']){let td=document.createElement('td');td.textContent=v;tr.append(td)}$('filas').append(tr)}}actualizar();setInterval(actualizar,1000);</script></html>'''

if __name__=='__main__':
    iniciar_db()
    a=threading.Thread(target=captura,daemon=True); b=threading.Thread(target=procesar,daemon=True)
    a.start(); b.start()
    try: app.run(host='0.0.0.0',port=5000,threaded=True,debug=False,use_reloader=False)
    finally: stop.set(); a.join(timeout=5); b.join(timeout=15)
