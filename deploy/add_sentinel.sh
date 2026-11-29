#!/usr/bin/env bash
# Adds the 10-minute sentinel to a server set up with setup.sh, and (optionally) the Brevo key for email.
# Run as the ubuntu user:  bash /opt/tkiller/deploy/add_sentinel.sh
set -euo pipefail
DIR=/opt/tkiller
cd "$DIR"
git pull -q origin main

echo "== Brevo API key for email (input hidden; press Enter to skip if already added)"
read -rsp "Brevo API key: " K; echo
if [ -n "$K" ]; then
  sed -i '/^BREVO_API_KEY=/d' .env
  echo "BREVO_API_KEY='$K'" >> .env
fi
unset K
echo "== test email"
(set -a; source .env; set +a; .venv/bin/python -m tk.notify) || true

echo "== python packages"
.venv/bin/pip install -q -r requirements-tk.txt

echo "== first training on the live tape (about a minute)"
deploy/run.sh sentinel --train | tail -15

sudo tee /etc/systemd/system/tk-sentinel.service >/dev/null <<UNIT
[Unit]
Description=T-Killer XAUUSDT 10-minute sentinel
[Service]
Type=oneshot
User=$USER
ExecStart=$DIR/deploy/run.sh sentinel
TimeoutStartSec=300
UNIT
sudo tee /etc/systemd/system/tk-sentinel.timer >/dev/null <<UNIT
[Unit]
Description=XAUUSDT sentinel every 10 minutes
[Timer]
OnCalendar=*-*-* *:00/10:40
AccuracySec=5s
Persistent=false
[Install]
WantedBy=timers.target
UNIT
sudo tee /etc/systemd/system/tk-sentinel-train.service >/dev/null <<UNIT
[Unit]
Description=T-Killer sentinel nightly re-fit and walk-forward check
[Service]
Type=oneshot
User=$USER
ExecStart=$DIR/deploy/run.sh sentinel --train
TimeoutStartSec=1800
UNIT
sudo tee /etc/systemd/system/tk-sentinel-train.timer >/dev/null <<UNIT
[Unit]
Description=Sentinel re-fit every night at 22:20 UTC
[Timer]
OnCalendar=*-*-* 22:20:00
Persistent=true
[Install]
WantedBy=timers.target
UNIT
sudo systemctl daemon-reload
sudo systemctl enable --now tk-sentinel.timer tk-sentinel-train.timer
systemctl list-timers 'tk-sentinel*' --no-pager
echo "Done. Sentinel log: $DIR/data/sentinel/latest.md"
