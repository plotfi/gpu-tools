#!/usr/bin/env bash
# The no-TLX baseline server: ./serve.sh baseline [VAR=VALUE ...] [sglang serve args]
exec "$(dirname "$0")/serve.sh" baseline "$@"
