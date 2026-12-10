# shellcheck shell=bash disable=SC2034
# Shared settings for the scripts in this directory; sourced, not run. Override any of them in the environment.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# The root that setup/reproduce-env.sh builds. Everything lives under it, nothing under this checkout.
MUSE_ROOT="${MUSE_ROOT:-/home/plotfi/tmp-utlx-tests.ofHRpp_part2}"
# The serving tree: venv, sglang-muse-utlx39, aiter-utlx39, serve-sglang-utlx39.sh.
BUNDLE="${BUNDLE:-$MUSE_ROOT/sglang-muse-setup/muse-sglang-mi355x}"
# Traces and benchmark results. Not /tmp: /tmp on the MI355X hosts gets wiped.
PROF_DIR="${PROF_DIR:-$MUSE_ROOT/muse-prof}"
PORT="${PORT:-30000}"
BASE_URL="http://127.0.0.1:$PORT"
# serve.sh writes the admin key here (mode 600); the trace and bench scripts read it. Outside the git checkout.
KEY_FILE="${KEY_FILE:-$MUSE_ROOT/.admin_key}"
PY="$BUNDLE/sglang-utlx39-venv/bin/python"

# The shell's HTTP_PROXY would send even 127.0.0.1 through fwdproxy, which answers 403.
c() { curl --noproxy '*' -s "$@"; }

# admin_key: the key of the running server. The key file serve.sh wrote wins; SGLANG_ADMIN_API_KEY is the fallback
# for servers started by hand (a stale exported key is a common cause of 401/403 from /start_profile).
admin_key() {
  local k
  k="$(cat "$KEY_FILE" 2>/dev/null || true)"
  k="${k:-${SGLANG_ADMIN_API_KEY:-}}"
  [[ -n $k ]] || { echo "error: no admin key; start the server with serve.sh or set SGLANG_ADMIN_API_KEY" >&2; return 1; }
  printf '%s' "$k"
}

wait_healthy() {
  echo "== waiting for $BASE_URL/health (model load takes several minutes)"
  until [[ $(c -o /dev/null -w '%{http_code}' --max-time 5 "$BASE_URL/health") == 200 ]]; do sleep 10; done
}
