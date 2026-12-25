#!/bin/sh
set -eu

quote_arg() {
    case "$1" in
        ""|*[!A-Za-z0-9_./:=,@+-]*)
            escaped="$(printf '%s' "$1" | sed "s/'/'\\\\''/g")"
            printf "'%s'" "$escaped"
            ;;
        *)
            printf '%s' "$1"
            ;;
    esac
}

build_cmd_string() {
    cmd=""
    for arg in "$@"; do
        quoted="$(quote_arg "$arg")"
        if [ -z "$cmd" ]; then
            cmd="$quoted"
        else
            cmd="${cmd} ${quoted}"
        fi
    done
    printf '%s' "$cmd"
}

trim_ws() {
    _tw_val="$1"
    _tw_tab="$(printf '\t')"
    _tw_cr="$(printf '\r')"
    while :; do
        case "$_tw_val" in
            " "*|"${_tw_tab}"*|"${_tw_cr}"*)
                _tw_val="${_tw_val#?}"
                ;;
            *)
                break
                ;;
        esac
    done
    while :; do
        case "$_tw_val" in
            *" "|*"${_tw_tab}"|*"${_tw_cr}")
                _tw_val="${_tw_val%?}"
                ;;
            *)
                break
                ;;
        esac
    done
    printf '%s' "$_tw_val"
}

normalize_endpoint_url() {
    _norm_raw="$(trim_ws "${1:-}")"
    _norm_bucket="$(trim_ws "${2:-}")"
    if [ -z "$_norm_raw" ]; then
        return 0
    fi

    _norm_scheme="https"
    _norm_rest="$_norm_raw"
    _norm_lower="$(printf '%s' "$_norm_rest" | tr '[:upper:]' '[:lower:]')"
    case "$_norm_lower" in
        https://*)
            _norm_scheme="https"
            _norm_rest="${_norm_rest#????????}"
            ;;
        http://*)
            _norm_scheme="http"
            _norm_rest="${_norm_rest#???????}"
            ;;
    esac

    while :; do
        _norm_rest_lower="$(printf '%s' "$_norm_rest" | tr '[:upper:]' '[:lower:]')"
        case "$_norm_rest_lower" in
            https://*)
                _norm_rest="${_norm_rest#????????}"
                ;;
            http://*)
                _norm_rest="${_norm_rest#???????}"
                ;;
            /*)
                _norm_rest="${_norm_rest#/}"
                ;;
            *)
                break
                ;;
        esac
    done

    _norm_no_qf="${_norm_rest%%[?#]*}"
    case "$_norm_no_qf" in
        */*)
            _norm_authority="${_norm_no_qf%%/*}"
            _norm_path="/${_norm_no_qf#*/}"
            ;;
        *)
            _norm_authority="$_norm_no_qf"
            _norm_path=""
            ;;
    esac

    if [ -z "$_norm_authority" ]; then
        return 0
    fi

    while :; do
        case "$_norm_path" in
            */)
                _norm_path="${_norm_path%/}"
                ;;
            *)
                break
                ;;
        esac
    done

    case "$_norm_authority" in
        \[*\]*)
            _norm_host="${_norm_authority%%\]*}]"
            ;;
        *)
            _norm_host="${_norm_authority%%:*}"
            ;;
    esac
    _norm_host_lower="$(printf '%s' "$_norm_host" | tr '[:upper:]' '[:lower:]')"

    case "$_norm_host_lower" in
        *.r2.cloudflarestorage.com)
            _norm_path=""
            ;;
        *)
            if [ -n "$_norm_bucket" ] && [ "$_norm_path" = "/${_norm_bucket}" ]; then
                _norm_path=""
            fi
            ;;
    esac

    printf '%s://%s%s' "$_norm_scheme" "$_norm_authority" "$_norm_path"
}

run_app() {
    if [ "$#" -gt 0 ]; then
        exec "$@"
    fi
    exec uvicorn app.main:app --host 0.0.0.0 --port "$PORT_VALUE" --proxy-headers --forwarded-allow-ips '*'
}

# Resolve database path: explicit DB_PATH wins, then sqlite:/// DATABASE_URL, then default.
RESOLVED_DB_PATH="${DB_PATH:-}"
if [ -z "$RESOLVED_DB_PATH" ] && [ -n "${DATABASE_URL:-}" ]; then
    case "$DATABASE_URL" in
        sqlite:///*)
            RESOLVED_DB_PATH="${DATABASE_URL#sqlite:///}"
            ;;
    esac
fi
if [ -z "$RESOLVED_DB_PATH" ]; then
    RESOLVED_DB_PATH="storage/chatbot.db"
fi
RESOLVED_DB_PATH="${RESOLVED_DB_PATH#./}"
case "$RESOLVED_DB_PATH" in
    /*) ;;
    *) RESOLVED_DB_PATH="/app/${RESOLVED_DB_PATH}" ;;
esac
mkdir -p "$(dirname "$RESOLVED_DB_PATH")"

# Trim Litestream/R2 environment values so whitespace-only values count as unset
# and exported values for litestream.yml are clean.
RAW_LITESTREAM_ENDPOINT="$(trim_ws "${LITESTREAM_ENDPOINT:-}")"
RAW_R2_ACCOUNT_ID="$(trim_ws "${R2_ACCOUNT_ID:-}")"
LITESTREAM_BUCKET="$(trim_ws "${LITESTREAM_BUCKET:-}")"
LITESTREAM_ACCESS_KEY_ID="$(trim_ws "${LITESTREAM_ACCESS_KEY_ID:-}")"
LITESTREAM_SECRET_ACCESS_KEY="$(trim_ws "${LITESTREAM_SECRET_ACCESS_KEY:-}")"
LITESTREAM_PATH="$(trim_ws "${LITESTREAM_PATH:-}")"
LITESTREAM_REGION="$(trim_ws "${LITESTREAM_REGION:-}")"
LITESTREAM_SYNC_INTERVAL="$(trim_ws "${LITESTREAM_SYNC_INTERVAL:-}")"

# Resolve Litestream endpoint (explicit URL/host or Cloudflare R2 account ID).
if [ -n "$RAW_LITESTREAM_ENDPOINT" ]; then
    LITESTREAM_ENDPOINT="$(normalize_endpoint_url "$RAW_LITESTREAM_ENDPOINT" "$LITESTREAM_BUCKET")"
elif [ -n "$RAW_R2_ACCOUNT_ID" ]; then
    case "$RAW_R2_ACCOUNT_ID" in
        *"://"*|*.*|*/*)
            LITESTREAM_ENDPOINT="$(normalize_endpoint_url "$RAW_R2_ACCOUNT_ID" "$LITESTREAM_BUCKET")"
            if [ -n "$LITESTREAM_ENDPOINT" ]; then
                echo "INFO: Normalized R2_ACCOUNT_ID URL/host into Litestream endpoint."
            fi
            ;;
        *)
            LITESTREAM_ENDPOINT="https://${RAW_R2_ACCOUNT_ID}.r2.cloudflarestorage.com"
            ;;
    esac
else
    LITESTREAM_ENDPOINT=""
fi

# Normalize LITESTREAM_ENABLED (default: auto).
RAW_ENABLED="${LITESTREAM_ENABLED:-auto}"
NORMALIZED_ENABLED="$(printf '%s' "$RAW_ENABLED" | tr '[:upper:]' '[:lower:]')"
case "$NORMALIZED_ENABLED" in
    true|1|yes|on)
        LITESTREAM_MODE="true"
        ;;
    false|0|no|off)
        LITESTREAM_MODE="false"
        ;;
    auto|"")
        LITESTREAM_MODE="auto"
        ;;
    *)
        echo "ERROR: Invalid LITESTREAM_ENABLED value '${RAW_ENABLED}'. Expected one of: auto, true, false." >&2
        exit 1
        ;;
esac

# Validate required Litestream env vars (never print secret values).
MISSING_VARS=""
if [ -z "${LITESTREAM_BUCKET:-}" ]; then
    MISSING_VARS="${MISSING_VARS} LITESTREAM_BUCKET"
fi
if [ -z "${LITESTREAM_ENDPOINT:-}" ]; then
    MISSING_VARS="${MISSING_VARS} LITESTREAM_ENDPOINT"
fi
if [ -z "${LITESTREAM_ACCESS_KEY_ID:-}" ]; then
    MISSING_VARS="${MISSING_VARS} LITESTREAM_ACCESS_KEY_ID"
fi
if [ -z "${LITESTREAM_SECRET_ACCESS_KEY:-}" ]; then
    MISSING_VARS="${MISSING_VARS} LITESTREAM_SECRET_ACCESS_KEY"
fi
MISSING_VARS="${MISSING_VARS# }"

PORT_VALUE="${PORT:-8000}"

if [ "$LITESTREAM_MODE" = "false" ]; then
    echo "INFO: Litestream disabled (LITESTREAM_ENABLED=${RAW_ENABLED}). Running with local SQLite at ${RESOLVED_DB_PATH}."
    run_app "$@"
fi

if [ -n "$MISSING_VARS" ]; then
    if [ "$LITESTREAM_MODE" = "true" ]; then
        echo "ERROR: LITESTREAM_ENABLED is enabled, but required environment variables are missing: ${MISSING_VARS}" >&2
        exit 1
    fi
    echo "INFO: Litestream inactive (missing: ${MISSING_VARS}). Running with local/ephemeral SQLite at ${RESOLVED_DB_PATH}."
    run_app "$@"
fi

export LITESTREAM_DB_PATH="$RESOLVED_DB_PATH"
export LITESTREAM_BUCKET
export LITESTREAM_ACCESS_KEY_ID
export LITESTREAM_SECRET_ACCESS_KEY
export LITESTREAM_PATH="${LITESTREAM_PATH:-chatbot.db}"
export LITESTREAM_REGION="${LITESTREAM_REGION:-auto}"
export LITESTREAM_SYNC_INTERVAL="${LITESTREAM_SYNC_INTERVAL:-1s}"
export LITESTREAM_ENDPOINT

if [ "$#" -gt 0 ]; then
    APP_CMD="$(build_cmd_string "$@")"
else
    APP_CMD="uvicorn app.main:app --host 0.0.0.0 --port ${PORT_VALUE} --proxy-headers --forwarded-allow-ips '*'"
fi

echo "INFO: Restoring SQLite database from Litestream replica if not present locally (${LITESTREAM_DB_PATH})."
litestream restore -config /etc/litestream.yml -if-db-not-exists -if-replica-exists "$LITESTREAM_DB_PATH"

echo "INFO: Starting application under Litestream replication (PID 1)."
exec litestream replicate -config /etc/litestream.yml -exec "$APP_CMD"
