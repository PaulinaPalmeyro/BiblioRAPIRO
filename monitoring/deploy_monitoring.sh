#!/bin/bash
# Ejecutar en la EC2 para instalar Docker y levantar el stack de monitoreo
# Uso: ssh -i ~/.ssh/biblirapiro ec2-user@54.233.200.200 'bash -s' < deploy_monitoring.sh

set -e

echo "=== 1. Instalar Docker ==="
if ! command -v docker &>/dev/null; then
    sudo dnf install -y docker
    sudo systemctl enable docker
    sudo systemctl start docker
    sudo usermod -aG docker ec2-user
    echo "Docker instalado. Re-login necesario para usar sin sudo."
else
    echo "Docker ya instalado: $(docker --version)"
fi

echo ""
echo "=== 2. Instalar docker-compose ==="
if ! command -v docker-compose &>/dev/null; then
    COMPOSE_VERSION="v2.27.0"
    sudo curl -SL "https://github.com/docker/compose/releases/download/${COMPOSE_VERSION}/docker-compose-linux-x86_64" \
         -o /usr/local/bin/docker-compose
    sudo chmod +x /usr/local/bin/docker-compose
    echo "docker-compose instalado: $(docker-compose --version)"
else
    echo "docker-compose ya instalado: $(docker-compose --version)"
fi

echo ""
echo "=== 3. Crear directorio de monitoreo ==="
mkdir -p ~/monitoring/grafana/provisioning/datasources
mkdir -p ~/monitoring/grafana/provisioning/dashboards

echo "Copiá los archivos con:"
echo "  scp -i ~/.ssh/biblirapiro -r monitoring/ ec2-user@54.233.200.200:~/"
echo ""
echo "Luego en la EC2:"
echo "  cd ~/monitoring && sudo docker-compose up -d"
echo ""
echo "=== 4. Instalar prometheus-flask-exporter en el backend ==="
VENV=$(ls -d ~/biblirapiro/venv 2>/dev/null || ls -d ~/venv 2>/dev/null || echo "")
if [ -n "$VENV" ]; then
    "$VENV/bin/pip" install prometheus-flask-exporter
    sudo systemctl restart biblirapiro
    echo "Dependencia instalada y servicio reiniciado."
else
    echo "No se encontró venv. Instalalo manualmente con:"
    echo "  pip install prometheus-flask-exporter"
    echo "  sudo systemctl restart biblirapiro"
fi
