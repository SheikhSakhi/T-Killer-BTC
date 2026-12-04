#!/usr/bin/env bash
# Wrapper used by the systemd timers: sync code, run one job, publish logs back to GitHub.
# usage: deploy/run.sh live|daily|hourly|sentinel [--train]
# The minute timer (live) also runs the 10-minute sentinel at minutes 0,10,..,50, and the nightly job (daily)
# re-trains the sentinel and the hourly tree model, so new models reach the server with a git push alone.
set -uo pipefail
cd "$(dirname "$0")/.."
exec 9>/tmp/tkiller.lock
flock 9
set -a; source .env; set +a
git pull -q --rebase --autostash origin main || echo "git pull failed"
if [ ! -f .venv/.req-stamp ] || [ requirements-tk.txt -nt .venv/.req-stamp ]; then
  .venv/bin/pip install -q -r requirements-tk.txt && touch .venv/.req-stamp
fi
.venv/bin/python -m "tk.$1" "${@:2}"
status=$?
if [ "$1" = live ] && [ $((10#$(date -u +%M) % 10)) -eq 0 ]; then
  .venv/bin/python -m tk.sentinel || echo "sentinel failed"
fi
if [ "$1" = daily ]; then
  .venv/bin/python -m tk.sentinel --train >/dev/null || echo "sentinel training failed"
  .venv/bin/python -m tk.hourly_gbm --train >/dev/null || echo "hourly_gbm training failed"
fi
git add data/live data/plan data/hourly data/hourly_gbm data/sentinel data/xau results LATEST.md 2>/dev/null
if ! git diff --cached --quiet; then
  git -c user.name="t-killer-bot" -c user.email="t-killer-bot@users.noreply.github.com" commit -q -m "$1 $(date -u +%F' '%H:%M)"
  git push -q origin main || { git pull -q --rebase origin main && git push -q origin main; } || echo "git push failed"
fi
exit $status
