#!/bin/bash
# ═══════════════════════════════════════════════════════════════════
# BiblioRAPIRO — Script de inicio del EC2
# Se ejecuta automáticamente cuando la instancia arranca por primera vez
# ═══════════════════════════════════════════════════════════════════

set -e
exec > /var/log/biblirapiro-setup.log 2>&1

echo "=== BiblioRAPIRO Setup iniciando ==="
date

# ── Actualizar sistema ────────────────────────────────────────────
dnf update -y
dnf install -y python3.11 python3.11-pip python3.11-devel
dnf install -y git gcc gcc-c++ libGL libGL-devel

# ── Crear usuario de la aplicación ───────────────────────────────
useradd -m -s /bin/bash biblirapiro || true

# ── Crear directorio de la app ────────────────────────────────────
mkdir -p /opt/biblirapiro
chown biblirapiro:biblirapiro /opt/biblirapiro

# ── Instalar dependencias Python ──────────────────────────────────
# Nota: en producción el código se despliega via git clone o scp
# Por ahora instalamos las dependencias base
pip3.11 install --upgrade pip

pip3.11 install \
  flask \
  flask-socketio \
  flask-cors \
  python-engineio \
  python-socketio \
  psycopg2-binary \
  opencv-python-headless \
  numpy \
  tensorflow-cpu \
  ultralytics \
  easyocr \
  scikit-learn \
  pyspellchecker \
  pandas \
  "gunicorn[gthread]" \
  prometheus-flask-exporter \
  boto3

# ── Variables de entorno del backend ─────────────────────────────
cat > /opt/biblirapiro/.env << EOF
DATABASE_URL=${db_url}
S3_BUCKET=${s3_bucket}
SECRET_KEY=${secret_key}
AWS_DEFAULT_REGION=${region}
PORT=5000
DEBUG=false
EOF

chown biblirapiro:biblirapiro /opt/biblirapiro/.env
chmod 600 /opt/biblirapiro/.env

# ── Systemd service para el backend ──────────────────────────────
cat > /etc/systemd/system/biblirapiro.service << EOF
[Unit]
Description=BiblioRAPIRO Backend
After=network.target

[Service]
User=biblirapiro
WorkingDirectory=/opt/biblirapiro/backend
EnvironmentFile=/opt/biblirapiro/.env
ExecStart=/usr/bin/python3.11 app.py
Restart=always
RestartSec=5
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable biblirapiro

echo "=== Setup completado ==="
echo "Desplegá el código con: scp -r ./BiblioRAPIRO ec2-user@<IP>:/opt/biblirapiro"
echo "Luego: sudo systemctl start biblirapiro"
date