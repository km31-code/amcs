# AMCS Oracle Free Tier Deployment (Paper Live)

## 1) VM Bootstrap (Ubuntu)
```bash
sudo apt-get update
sudo apt-get install -y git python3 python3-venv python3-pip build-essential
sudo mkdir -p /opt
cd /opt
sudo git clone <YOUR_REPO_URL> amcs
sudo chown -R "$USER":"$USER" /opt/amcs
cd /opt/amcs
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
```

## 2) Environment Variables
Create `/etc/amcs/amcs.env`:
```bash
sudo mkdir -p /etc/amcs
sudo tee /etc/amcs/amcs.env >/dev/null <<'EOF'
AMCS_ALERTS=none
TELEGRAM_BOT_TOKEN=
TELEGRAM_CHAT_ID=
SMTP_HOST=
SMTP_PORT=587
SMTP_USERNAME=
SMTP_PASSWORD=
SMTP_FROM=
SMTP_TO=
SMTP_STARTTLS=true
EOF
sudo chmod 640 /etc/amcs/amcs.env
```

## 3) Local One-Switch Run (No Artifacts Config Required)
`paper_live` is the default config. You can run without `--config`:
```bash
cd /opt/amcs
source .venv/bin/activate
python -m amcs.cli.run_paper_live_daemon --symbol BTCUSDT --exchange binance --alerts none --dry_run true
```

Explicit config convenience options:
```bash
python -m amcs.cli.run_paper_live_daemon --config_name paper_live --symbol BTCUSDT --dry_run true
python -m amcs.cli.run_paper_live_daemon --config amcs/config/paper_live.yaml --symbol BTCUSDT --dry_run true
```

## 4) Install Service
```bash
cd /opt/amcs
sudo bash deploy/systemd/install.sh
```

## 5) Start / Stop / Restart
```bash
sudo systemctl start amcs-paper-live.service
sudo systemctl stop amcs-paper-live.service
sudo systemctl restart amcs-paper-live.service
```

## 6) Status and Logs
```bash
sudo systemctl status amcs-paper-live.service
sudo journalctl -u amcs-paper-live.service -f
sudo tail -f /var/log/amcs/paper-live.log
sudo tail -f /var/log/amcs/paper-live.err.log
```

## 7) Runtime Paths
- State: `/var/lib/amcs/state/`
- Health JSON: `/var/lib/amcs/state/health.json`
- Artifacts: `/var/lib/amcs/artifacts/paper_live/`
- Logs: `/var/log/amcs/`
- Service config path: `/opt/amcs/amcs/config/paper_live.yaml`

## 8) Safe Code Update
```bash
cd /opt/amcs
git pull
source .venv/bin/activate
pip install -e ".[dev]"
sudo systemctl restart amcs-paper-live.service
sudo systemctl status amcs-paper-live.service
```

## 9) Liveness Verification
Option A (health file):
```bash
cat /var/lib/amcs/state/health.json
```

Option B (logs):
```bash
sudo tail -n 50 /var/log/amcs/paper-live.log
```

Option C (optional localhost health endpoint):
Run daemon with `--health_http --health_port 8000`, then:
```bash
curl -s http://127.0.0.1:8000/health.json
```
