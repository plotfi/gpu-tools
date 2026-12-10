#!/usr/bin/env bash
# Stop your own SGLang server when Ctrl-C hangs: SIGTERM, then SIGKILL for stragglers after 30 s.
# Lists the processes and asks first; ./stop_server.sh -y skips the question.
# Only touches your processes: "sglang serve" and its renamed workers "sglang::scheduler_TP<n>_EP<n>" etc.
# It stops every sglang server you own, so don't run it "to test it" while a server you want is up.
set -uo pipefail

pids() { pgrep -u "$USER" -f 'sglang serve'; pgrep -u "$USER" '^sglang::'; }

found=$(pids | sort -u | tr '\n' ' ')
if [[ -z ${found// /} ]]; then
  echo "no sglang processes of yours are running"
else
  # shellcheck disable=SC2086
  ps -o pid,etime,cmd -p "$(echo $found | tr ' ' ',')" | cut -c1-150
  if [[ ${1:-} != -y ]]; then
    read -r -p "Stop these processes? [y/N] " answer
    [[ $answer == [yY]* ]] || { echo "left running"; exit 0; }
  fi
  # shellcheck disable=SC2086
  kill $found 2>/dev/null
  for _ in $(seq 30); do [[ -z $(pids) ]] && break; sleep 1; done
  left=$(pids | sort -u | tr '\n' ' ')
  if [[ -n ${left// /} ]]; then
    echo "still running after 30 s, sending SIGKILL: $left"
    # shellcheck disable=SC2086
    kill -9 $left 2>/dev/null
    sleep 5
  fi
fi
echo "GPU memory in use:"
rocm-smi --showmeminfo vram 2>/dev/null | awk '/Used Memory/ {printf "  %s %.1f GB\n", $1, $NF / 1e9}'
