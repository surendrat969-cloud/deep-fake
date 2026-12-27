#!/usr/bin/env bash
set -euo pipefail

echo "=== DeepTrust XAI — AWS EC2 One-Command Deploy ==="

if ! command -v docker >/dev/null 2>&1; then
  echo "[1/4] Installing Docker & Compose plugin..."
  sudo apt-get update -y
  sudo apt-get install -y ca-certificates curl
  sudo install -m 0755 -d /etc/apt/keyrings
  curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
  sudo chmod a+r /etc/apt/keyrings/docker.gpg
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "$VERSION_CODENAME") stable" | sudo tee /etc/apt/sources.list.d/docker.list >/dev/null
  sudo apt-get update -y
  sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-compose-plugin
  sudo usermod -aG docker "$USER" || true
fi

# Add 2 GB swap so Docker build + PyTorch never hit OOM on t3.medium (4 GB RAM)
if ! swapon --show | grep -q '/swapfile'; then
  echo "[2/4] Adding 2 GB swap safety buffer..."
  sudo fallocate -l 2G /swapfile
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile
  sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
fi

if [ ! -f .env.aws ]; then
  echo "[3/4] Generating .env.aws with secure random SECRET_KEY..."
  RAND_KEY="$(openssl rand -hex 32)"
  cat > .env.aws <<EOF
APP_ENV=production
DEBUG=false
SECRET_KEY=${RAND_KEY}
ALLOW_GPU=false
CORS_ORIGINS=http://localhost
ADMIN_EMAIL=admin@deeptrust.example.com
ADMIN_PASSWORD=ChangeMeStrong123!
EOF
  echo "Created .env.aws (you can change ADMIN_EMAIL / ADMIN_PASSWORD anytime)."
fi

echo "[4/4] Building & starting DeepTrust XAI (first build downloads CPU PyTorch + 3 AI models)..."
sudo docker compose -f docker-compose.aws.yml up -d --build

PUB_IP="$(curl -fsS --max-time 3 http://169.254.169.254/latest/meta-data/public-ipv4 || echo '<YOUR-EC2-PUBLIC-IP>')"
echo ""
echo "=== DONE! ==="
echo "Open on phone or laptop: http://${PUB_IP}"
echo "API Docs (Swagger):      http://${PUB_IP}/docs"
echo "Health Check:            http://${PUB_IP}/health"
echo "Admin login (change it): admin@deeptrust.example.com / ChangeMeStrong123!"
