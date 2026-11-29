#!/bin/bash
# deploy.sh - run the bot on a Raspberry Pi or any Linux server over SSH, from your own computer.
#
#   ./deploy.sh start     copy code + .env + certs, set up the venv, build the model data, start in tmux
#   ./deploy.sh update    copy updated code and restart (data and bot state on the server are kept)
#   ./deploy.sh stop      stop the bot (and its restart loop)
#   ./deploy.sh restart   stop + start without copying anything
#   ./deploy.sh status    running? + settings + last log lines
#   ./deploy.sh logs      follow the bot log (Ctrl+C to exit)
#   ./deploy.sh session   attach to the tmux session (Ctrl+B then D to detach)
#
# Where to deploy - set these in your shell, or put them in a file called deploy.conf next to this script:
#   DEPLOY_HOST=pi@raspberrypi.local        SSH user@host of the server
#   DEPLOY_DIR=/home/pi/horse_betfair_bot   folder on the server (absolute path)
set -euo pipefail

cd "$(dirname "$0")"
[ -f deploy.conf ] && source deploy.conf
HOST="${DEPLOY_HOST:-pi@raspberrypi.local}"
DIR="${DEPLOY_DIR:-/home/pi/horse_betfair_bot}"
SESSION="horse_betfair_bot"
LOG="$DIR/data/bot/console.log"

G='\033[0;32m'; Y='\033[1;33m'; R='\033[0;31m'; N='\033[0m'
log()  { echo -e "${G}[deploy]${N} $1"; }
warn() { echo -e "${Y}[deploy]${N} $1"; }
die()  { echo -e "${R}[deploy]${N} $1"; exit 1; }

[ -f bot.py ] || die "run this from the project folder"
[ -n "${1:-}" ] || { sed -n '3,14p' "$0"; exit 1; }

ssh_s() { ssh -o ConnectTimeout=10 "$HOST" "$@"; }
check() { ssh_s true 2>/dev/null || die "can't reach $HOST - check DEPLOY_HOST and that SSH works"; }

sync_code() {
    log "Copying code to $HOST:$DIR ..."
    ssh_s "mkdir -p $DIR/racing $DIR/data/bot"
    rsync -az --delete --exclude '__pycache__' racing/ "$HOST:$DIR/racing/"
    rsync -az bot.py horses.py requirements.txt deploy.sh "$HOST:$DIR/"
}

sync_secrets() {
    [ -f .env ] || die "no .env here - copy .env.example to .env and fill it in first"
    ls certs/*.crt certs/*.key >/dev/null 2>&1 || die "no certificate in certs/ - see certs/README.md"
    log "Copying .env and certs (owner-only permissions)..."
    ssh_s "mkdir -p $DIR/certs && chmod 700 $DIR/certs"
    rsync -az .env "$HOST:$DIR/.env"
    rsync -az --exclude 'README.md' certs/ "$HOST:$DIR/certs/"
    ssh_s "chmod 600 $DIR/.env $DIR/certs/*"
}

setup_venv() {
    log "Setting up the Python venv..."
    ssh_s "cd $DIR && { [ -d venv ] || python3 -m venv venv; } && venv/bin/pip install -q --upgrade pip && venv/bin/pip install -q -r requirements.txt && echo 'packages ok'"
}

build_data() {
    log "Downloading results and building predictions (first time: 10-30 minutes)..."
    ssh_s "cd $DIR && venv/bin/python -c 'from racing import pipeline; pipeline.update_results(log=print); pipeline.rebuild()'"
}

start_bot() {
    log "Starting the bot in tmux session '$SESSION'..."
    ssh_s "
        for f in $DIR/data/bot/console.log $DIR/data/bot/bot.log; do   # rotate logs over 10 MB
            if [ -f \$f ] && [ \$(stat -c%s \$f) -gt 10485760 ]; then mv -f \$f.1 \$f.2 2>/dev/null; mv -f \$f \$f.1; fi
        done
        tmux kill-session -t $SESSION 2>/dev/null || true
        tmux new-session -d -s $SESSION -x 200 -y 50
        tmux send-keys -t $SESSION 'cd $DIR && while true; do venv/bin/python bot.py >> $LOG 2>&1; echo \"\$(date): bot exited - restarting in 10s\" >> $LOG; sleep 10; done' Enter
        sleep 1
        tmux has-session -t $SESSION 2>/dev/null && echo 'tmux session running' || { echo 'tmux session failed'; exit 1; }
    "
    # start again automatically after a reboot
    ssh_s "( crontab -l 2>/dev/null | grep -v '# $SESSION' ; echo '@reboot sleep 30 && cd $DIR && ./deploy.sh _boot # $SESSION' ) | crontab -"
}

stop_bot() {
    log "Stopping the bot..."
    ssh_s "
        tmux kill-session -t $SESSION 2>/dev/null || true
        pkill -f '[v]env/bin/python bot.py' 2>/dev/null || true
        sleep 1
        pgrep -f '[v]env/bin/python bot.py' >/dev/null && echo 'WARNING: bot still running' || echo 'stopped'
    "
}

status() {
    ssh_s "
        if pgrep -f '[v]env/bin/python bot.py' >/dev/null; then
            PID=\$(pgrep -f '[v]env/bin/python bot.py' | head -1)
            echo \"✅ running  pid=\$PID  uptime=\$(ps -o etime= -p \$PID | xargs)\"
        else
            echo '❌ not running'
        fi
        [ -f $DIR/data/bot/settings.json ] && echo \"settings: \$(tr -d '\n ' < $DIR/data/bot/settings.json)\"
        echo; echo 'last log lines:'; tail -8 $DIR/data/bot/bot.log 2>/dev/null || true
    "
}

case "$1" in
    start)
        check
        warn "Don't run the bot anywhere else at the same time - two copies would both bet."
        stop_bot; sync_code; sync_secrets; setup_venv; build_data; start_bot; sleep 5; status
        log "Logs: ./deploy.sh logs   ·   Attach: ./deploy.sh session" ;;
    update)  check; stop_bot; sync_code; setup_venv; start_bot; sleep 5; status ;;
    stop)    check; stop_bot ;;
    restart) check; stop_bot; start_bot; sleep 5; status ;;
    status)  check; status ;;
    logs)    check; ssh_s "tail -f $DIR/data/bot/bot.log" ;;
    session) check; ssh -t "$HOST" "tmux attach -t $SESSION" ;;
    _boot)   # run ON the server by cron at boot
        tmux kill-session -t $SESSION 2>/dev/null || true
        tmux new-session -d -s $SESSION -x 200 -y 50
        tmux send-keys -t $SESSION "cd $DIR && while true; do venv/bin/python bot.py >> $LOG 2>&1; sleep 10; done" Enter ;;
    *) sed -n '3,14p' "$0"; exit 1 ;;
esac
