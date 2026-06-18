# BiblioRAPIRO — Checklist de inicio

## Datos clave
| Componente | Valor |
|---|---|
| IP Raspberry Pi | `192.168.0.16` |
| Usuario Pi | `rapiro` / `rapiro` |
| IP Backend AWS | `54.233.200.200` |
| URL iPad | `http://54.233.200.200:5000/ipad` |
| Log Pi | `~/biblirapiro_stream.log` |

---

## Paso 1 — Verificar que el backend AWS está vivo

Abrí un browser y entrá a:
```
http://54.233.200.200:5000/health
```
Tiene que responder: `{"status": "ok"}`

> Si no responde, esperá 1 minuto (tarda ~35s en cargar los modelos de IA).
> Si sigue sin responder, avisame.

---

## Paso 2 — Conectarse a la Raspberry Pi por SSH

Abrí PowerShell y ejecutá:
```powershell
ssh rapiro@192.168.0.16
```
Password: `rapiro`

> Si la IP cambió (poco probable pero posible), buscala con:
> `ping rapiro.local` o revisá el router.

---

## Paso 3 — Arrancar el cliente de streaming

Una vez dentro de la Pi, ejecutá este comando (todo en una línea):
```bash
nohup ~/.venv/bin/python -u ~/cliente_pi_headless.py --url http://54.233.200.200:5000 --device 0 > ~/biblirapiro_stream.log 2>&1 &
```

Después verificá que arrancó bien:
```bash
tail ~/biblirapiro_stream.log
```

Tenés que ver algo así:
```
  Abriendo camara... OK (1280x720)
  LED: AZUL    — STANDBY
  Streaming iniciado. Ctrl+C para detener.
```

Si dice `ERROR` en vez de `OK`, la cámara no está disponible. Verificar con `ls /dev/video*`.

Para detener el cliente en cualquier momento:
```bash
pkill -f cliente_pi_headless
```

---

## Paso 4 — Verificar que los frames llegan al backend

Sin cerrar la SSH, ejecutá:
```bash
curl http://54.233.200.200:5000/stream/estado
```

Tiene que decir `"pi_conectada": true` y `"segundos_sin_frame"` menor a 1.

---

## Paso 5 — Abrir el iPad

En el browser del iPad (o cualquier browser en la red):
```
http://54.233.200.200:5000/ipad
```

Tiene que verse el feed en vivo de la cámara en la pantalla.

---

## Ya está. El sistema está listo para usar.

Flujo normal:
1. Posicionás el libro frente a la cámara
2. Presionás **CAPTURAR** en el iPad
3. Aparece la pantalla de procesando (~10-30 segundos)
4. Aparece el resultado con la categoría y la confianza
5. Presionás **CONFIRMAR**, **CORREGIR** o **DESCARTAR**

---

---

## Monitoreo (Prometheus + Grafana)

Una vez que el sistema esté funcionando, podés acceder al monitoreo:

| Servicio | URL |
|---|---|
| Grafana (dashboard) | `http://54.233.200.200:3000` |
| Prometheus | `http://54.233.200.200:9090` |
| Métricas raw | `http://54.233.200.200:5000/metrics` |

**Login Grafana**: `admin` / `biblirapiro`

El dashboard "BiblioRAPIRO" muestra:
- Frames por minuto que llegan de la Pi
- Clasificaciones por tipo (luz verde / amarilla / roja)
- Confianza promedio por tipo
- Duración del pipeline (p50 y p95)
- Peticiones HTTP al backend

### Si el stack de monitoreo no está levantado

Conectate a la EC2 y ejecutá:
```bash
cd ~/monitoring && sudo docker-compose up -d
```

---

## LEDs de la Raspberry Pi

Los LEDs cambian según el estado:

| Color | Estado |
|---|---|
| Azul | Standby — esperando captura |
| Amarillo parpadeando | Procesando (pipeline en cloud) |
| Verde | Clasificado correctamente (luz verde) |
| Amarillo fijo | Requiere revisión (luz amarilla) |
| Rojo | No reconocido (luz roja) |

Después de mostrar el resultado 8 segundos, el LED vuelve a azul automáticamente.

---

## Si algo falla

**El feed se congela o no carga:**
```bash
# En la Pi:
pkill -f cliente_pi_headless
sleep 2
nohup ~/.venv/bin/python -u ~/cliente_pi_headless.py --url http://54.233.200.200:5000 --device 0 > ~/biblirapiro_stream.log 2>&1 &
```

**Ver errores en tiempo real:**
```bash
# En la Pi:
tail -f ~/biblirapiro_stream.log
```

**El backend no responde:**
```powershell
# En PowerShell:
ssh -i C:\Users\pauli\.ssh\biblirapiro ec2-user@54.233.200.200 "sudo systemctl status biblirapiro"
# Si está caído:
ssh -i C:\Users\pauli\.ssh\biblirapiro ec2-user@54.233.200.200 "sudo systemctl restart biblirapiro"
```
