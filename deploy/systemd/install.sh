#!/usr/bin/env bash
set -euo pipefail

SERVICE_NAME="amcs-paper-live.service"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

if [[ "${EUID}" -ne 0 ]]; then
  echo "Run as root: sudo ${0}" >&2
  exit 1
fi

if ! id -u amcs >/dev/null 2>&1; then
  useradd --system --home /var/lib/amcs --create-home --shell /usr/sbin/nologin amcs
fi

mkdir -p /var/lib/amcs/state
mkdir -p /var/lib/amcs/artifacts
mkdir -p /var/log/amcs
mkdir -p /etc/amcs

chown -R amcs:amcs /var/lib/amcs
chown -R amcs:amcs /var/log/amcs

if [[ ! -f /etc/amcs/amcs.env ]]; then
  cat >/etc/amcs/amcs.env <<'ENVEOF'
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
ENVEOF
  chmod 640 /etc/amcs/amcs.env
fi

install -m 644 "${REPO_ROOT}/deploy/systemd/${SERVICE_NAME}" "/etc/systemd/system/${SERVICE_NAME}"
systemctl daemon-reload
systemctl enable "${SERVICE_NAME}"

echo "Installed ${SERVICE_NAME}"
echo "Next steps:"
echo "  1) Edit /etc/amcs/amcs.env"
echo "  2) systemctl restart ${SERVICE_NAME}"
echo "  3) systemctl status ${SERVICE_NAME}"
