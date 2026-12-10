#!/usr/bin/env bash
# The full-TLX server: ./serve.sh tlx [VAR=VALUE ...] [sglang serve args]
exec "$(dirname "$0")/serve.sh" tlx "$@"
