#!/usr/bin/env bash
# Stop the rented box when a pass has finished, so a forgotten instance cannot keep billing.
#
#   bash shutdown-timer.sh remote3                      # detached; stop 30 min after the pass
#                                                       # finishes, or 5 h from now at the latest
#   bash shutdown-timer.sh remote3 --grace-min 30 --max-hours 5 --stop-cmd "<command>"
#   bash shutdown-timer.sh remote3 --cancel             # stop the timer, not the box
#   bash shutdown-timer.sh remote3 --show               # is it running, and what it logged
#
# "Finished" means the marker run.sh writes when every lane has exited: results/ALL_DONE for
# origin remote, results/ALL_DONE.<origin> otherwise. The grace period is the time left to
# collect the rows (collect.ps1). The --max-hours limit counts from the start of the timer and
# applies whether or not the pass finished.
#
# --stop-cmd is run with `bash -c`. The default tries `shutdown -h now`, then `poweroff`. In a
# container without an init system neither stops the machine: pass the command your provider
# documents for stopping an instance from inside it, and check with --test-stop-cmd that it is
# found. Stopping is not destroying: a stopped instance may still bill for storage.
#
# Options: --grace-min N      minutes between the marker appearing and the stop (default 30)
#          --max-hours N      stop this many hours after the timer started (default 5)
#          --stop-cmd "..."   what to run to stop the box
#          --poll-s N         seconds between checks (default 30)
#          --foreground       do not detach
#          --dry-run          log the stop command instead of running it
#          --test-stop-cmd    print whether the first word of the stop command is on PATH; exit
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMPETE="$(dirname "$HERE")"
ORIG_ARGS=("$@")
ORIGIN=""
GRACE_MIN=30
MAX_HOURS=5
STOP_CMD="shutdown -h now || poweroff"
POLL_S=30
FOREGROUND=0
DRY=0
ACTION=run

while [ $# -gt 0 ]; do
  case "$1" in
    --grace-min) GRACE_MIN="$2"; shift ;;
    --max-hours) MAX_HOURS="$2"; shift ;;
    --stop-cmd) STOP_CMD="$2"; shift ;;
    --poll-s) POLL_S="$2"; shift ;;
    --foreground) FOREGROUND=1 ;;
    --dry-run) DRY=1 ;;
    --cancel) ACTION=cancel ;;
    --show) ACTION=show ;;
    --test-stop-cmd) ACTION="test" ;;
    -h|--help) sed -n '2,27p' "$0"; exit 0 ;;
    -*) echo "unknown option: $1" >&2; exit 2 ;;
    *) if [ -z "$ORIGIN" ]; then ORIGIN="$1"; else echo "unexpected argument: $1" >&2; exit 2; fi ;;
  esac
  shift
done
[ -n "$ORIGIN" ] || { echo "usage: shutdown-timer.sh <origin> [options]; see --help" >&2; exit 2; }
case "$ORIGIN" in *[!A-Za-z0-9_-]*) echo "bad origin: $ORIGIN" >&2; exit 2 ;; esac

if [ "$ORIGIN" = remote ]; then MARKER="$COMPETE/results/ALL_DONE"; else MARKER="$COMPETE/results/ALL_DONE.$ORIGIN"; fi
LOGS="$COMPETE/logs/$ORIGIN"
LOG="$LOGS/shutdown-timer.log"
PIDFILE="$LOGS/shutdown-timer.pid"
mkdir -p "$LOGS"
say() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$LOG"; }
# seconds from a decimal number of minutes or hours
secs() { awk -v v="$1" -v f="$2" 'BEGIN { if (v !~ /^[0-9]+(\.[0-9]+)?$/) exit 1; printf "%d", v * f }'; }
alive() { [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE" 2>/dev/null)" 2>/dev/null; }

case "$ACTION" in
  cancel)
    if alive; then kill "$(cat "$PIDFILE")" && say "cancelled by --cancel (pid $(cat "$PIDFILE"))"; rm -f "$PIDFILE"
    else echo "no shutdown timer is running for origin $ORIGIN"; rm -f "$PIDFILE"; fi
    exit 0 ;;
  show)
    if alive; then echo "shutdown timer: running (pid $(cat "$PIDFILE"))"; else echo "shutdown timer: NOT running"; fi
    [ -f "$LOG" ] && tail -n 5 "$LOG"
    exit 0 ;;
  test)
    first="${STOP_CMD%% *}"
    if command -v "$first" >/dev/null 2>&1; then echo "stop command starts with '$first': found at $(command -v "$first")"; exit 0; fi
    echo "stop command starts with '$first': NOT FOUND on PATH; pass --stop-cmd" >&2; exit 1 ;;
esac

GRACE_S="$(secs "$GRACE_MIN" 60)" || { echo "--grace-min needs a number" >&2; exit 2; }
MAX_S="$(secs "$MAX_HOURS" 3600)" || { echo "--max-hours needs a number" >&2; exit 2; }
case "$POLL_S" in ''|0|*[!0-9]*) echo "--poll-s needs a whole number above 0" >&2; exit 2 ;; esac
if alive; then echo "a shutdown timer is already running for origin $ORIGIN (pid $(cat "$PIDFILE")); --cancel it first" >&2; exit 1; fi

if [ "$FOREGROUND" = 0 ]; then
  nohup setsid bash "$0" --foreground ${ORIG_ARGS[@]+"${ORIG_ARGS[@]}"} >> "$LOG.out" 2>&1 < /dev/null &
  echo "shutdown timer started (pid $!): stops the box $GRACE_MIN min after $MARKER appears,"
  echo "or $MAX_HOURS h from now, with: $STOP_CMD"
  echo "check:  bash $0 $ORIGIN --show      cancel:  bash $0 $ORIGIN --cancel"
  exit 0
fi

echo $$ > "$PIDFILE"
START="$(date +%s)"
say "timer started for origin $ORIGIN: grace ${GRACE_S}s after $MARKER, limit ${MAX_S}s, poll ${POLL_S}s, dry_run=$DRY, stop command: $STOP_CMD"
SEEN=""
WHY=""
while :; do
  NOW="$(date +%s)"
  if [ -z "$SEEN" ] && [ -f "$MARKER" ]; then
    SEEN="$NOW"
    say "marker found: the pass finished; stopping in ${GRACE_S}s"
  fi
  if [ -n "$SEEN" ] && [ $((NOW - SEEN)) -ge "$GRACE_S" ]; then WHY="the pass finished and the grace period is over"; break; fi
  if [ $((NOW - START)) -ge "$MAX_S" ]; then WHY="the time limit of $MAX_HOURS h was reached$([ -z "$SEEN" ] && echo ' BEFORE the pass finished')"; break; fi
  sleep "$POLL_S"
done
rm -f "$PIDFILE"
if [ "$DRY" = 1 ]; then
  say "DRY RUN: $WHY; would run: $STOP_CMD"
  exit 0
fi
say "stopping the box: $WHY; running: $STOP_CMD"
sync || true
bash -c "$STOP_CMD" >> "$LOG" 2>&1
RC=$?
say "stop command exited with code $RC; if this line is still being read, the box did not stop"
exit "$RC"
