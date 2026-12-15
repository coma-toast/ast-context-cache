# dragonfly — manage the Dragonfly MCP server (formerly ast-mcp)
# Installed by: make install
# Paths are filled in at install time via sed.
# Works in both bash and zsh.

dragonfly() {
    local dragonfly_dir="__AST_DIR__"
    local ort_lib="__ORT_LIB__"
    # The server takes its ports from DRAGONFLY_MCP_PORT / AST_MCP_PORT and
    # DRAGONFLY_DASHBOARD_PORT / AST_DASHBOARD_PORT, so status checks follow them.
    local port="${DRAGONFLY_MCP_PORT:-${AST_MCP_PORT:-7821}}"
    local dash="${DRAGONFLY_DASHBOARD_PORT:-${AST_DASHBOARD_PORT:-7830}}"
    local logfile="${HOME:+$HOME/.dragonfly/dragonfly.log}"
    logfile="${logfile:-.dragonfly/dragonfly.log}"

    local stopfile
    stopfile="$(dirname "$logfile")/dragonfly.supervise-stop"

    local bin="$dragonfly_dir/dragonfly"
    local bin_rel="./dragonfly"
    if [[ ! -x "$bin" && -x "$dragonfly_dir/ast-mcp" ]]; then
        bin="$dragonfly_dir/ast-mcp"
        bin_rel="./ast-mcp"
    fi

    _dragonfly_running() {
        lsof -iTCP:${port} -sTCP:LISTEN -P 2>/dev/null | grep -q .
    }

    case "${1:-}" in
        install|uninstall|verify|backups|restore|version|--version|hook)
            # Run the CLI subcommands with the same binary and env as start, from the current
            # directory, keeping their exit codes (the installer uses 2-4) and hook stdin/stdout.
            ONNXRUNTIME_LIB="$ort_lib" "$bin" "$@"
            return $?
            ;;
        start)
            rm -f "$stopfile"
            if _dragonfly_running; then
                echo "dragonfly: already running on port $port"
                return 0
            fi
            echo "Starting dragonfly..."
            mkdir -p "$(dirname "$logfile")"
            (cd "$dragonfly_dir" && ONNXRUNTIME_LIB="$ort_lib" nohup "$bin_rel" > "$logfile" 2>&1 &)
            local waited=0
            while [[ $waited -lt 120 ]]; do
                sleep 3
                waited=$((waited + 3))
                if _dragonfly_running; then
                    echo "dragonfly: started (MCP :$port  Dashboard :$dash)"
                    return 0
                fi
            done
            if _dragonfly_running; then
                echo "dragonfly: started (MCP :$port  Dashboard :$dash)"
            else
                echo "dragonfly: FAILED — check $logfile"
                return 1
            fi
            ;;
        start-safe)
            rm -f "$stopfile"
            if _dragonfly_running; then
                echo "dragonfly: already running on port $port"
                return 0
            fi
            echo "Starting dragonfly with 0 embed workers..."
            mkdir -p "$(dirname "$logfile")"
            (cd "$dragonfly_dir" && AST_EMBED_WORKERS=0 ONNXRUNTIME_LIB="$ort_lib" nohup "$bin_rel" > "$logfile" 2>&1 &)
            sleep 2
            if _dragonfly_running; then
                echo "dragonfly: started safe (0 workers; MCP :$port  Dashboard :$dash)"
            else
                echo "dragonfly: FAILED — check $logfile"
                return 1
            fi
            ;;
        supervise)
            # Keep-alive: start if not listening, wait for exit/crash, restart with backoff (1s→2s→5s).
            # Stop the loop with Ctrl+C, or run `dragonfly stop` from another shell (kills child; supervise exits).
            mkdir -p "$(dirname "$logfile")"
            rm -f "$stopfile"
            echo "dragonfly: supervising (Ctrl+C here, or 'dragonfly stop' from another shell)"
            local backoff=1
            local child_pid=""
            local started_at=0
            _dragonfly_supervise_cleanup() {
                touch "$stopfile"
                if [[ -n "${child_pid:-}" ]] && kill -0 "$child_pid" 2>/dev/null; then
                    kill "$child_pid" 2>/dev/null
                    wait "$child_pid" 2>/dev/null || true
                fi
                echo "dragonfly: supervise stopped"
                exit 0
            }
            trap '_dragonfly_supervise_cleanup' INT TERM
            while true; do
                if [[ -f "$stopfile" ]]; then
                    rm -f "$stopfile"
                    echo "dragonfly: supervise exiting (stop requested)"
                    return 0
                fi
                if _dragonfly_running; then
                    local existing
                    existing=$(lsof -t -iTCP:${port} -sTCP:LISTEN 2>/dev/null | head -1)
                    if [[ -n "$existing" ]]; then
                        echo "dragonfly: already listening (pid $existing); waiting for exit..."
                        while kill -0 "$existing" 2>/dev/null; do
                            if [[ -f "$stopfile" ]]; then
                                rm -f "$stopfile"
                                echo "dragonfly: supervise exiting (stop requested)"
                                return 0
                            fi
                            sleep 1
                        done
                        if [[ -f "$stopfile" ]]; then
                            rm -f "$stopfile"
                            echo "dragonfly: supervise exiting (stop requested)"
                            return 0
                        fi
                        continue
                    fi
                fi
                echo "dragonfly: starting under supervise..."
                (cd "$dragonfly_dir" && ONNXRUNTIME_LIB="$ort_lib" "$bin_rel" >> "$logfile" 2>&1) &
                child_pid=$!
                started_at=$(date +%s)
                wait "$child_pid"
                local ec=$?
                child_pid=""
                if [[ -f "$stopfile" ]]; then
                    rm -f "$stopfile"
                    echo "dragonfly: supervise exiting (stop requested, exit $ec)"
                    return 0
                fi
                # SIGINT=130, SIGTERM=143, SIGKILL=137 (also raw 15/9 on some shells)
                if [[ $ec -eq 130 || $ec -eq 143 || $ec -eq 137 || $ec -eq 15 || $ec -eq 9 ]]; then
                    echo "dragonfly: supervise exiting (child stopped, exit $ec)"
                    return 0
                fi
                local ran=$(( $(date +%s) - started_at ))
                if [[ $ran -ge 30 ]]; then
                    backoff=1
                fi
                echo "dragonfly: exited (code $ec); restarting in ${backoff}s..."
                sleep "$backoff"
                if [[ $backoff -lt 5 ]]; then
                    if [[ $backoff -eq 1 ]]; then
                        backoff=2
                    else
                        backoff=5
                    fi
                fi
            done
            ;;
        stop)
            mkdir -p "$(dirname "$logfile")"
            touch "$stopfile"
            local pid
            pid=$(lsof -t -iTCP:${port} -sTCP:LISTEN 2>/dev/null)
            if [[ -n "$pid" ]]; then
                kill "$pid" 2>/dev/null
                local i
                for i in 1 2 3 4 5; do
                    sleep 1
                    _dragonfly_running || break
                done
                if _dragonfly_running; then
                    kill -9 "$pid" 2>/dev/null
                    echo "dragonfly: force stopped (pid $pid)"
                else
                    echo "dragonfly: stopped (pid $pid)"
                fi
            else
                echo "dragonfly: not running"
            fi
            ;;
        restart)
            dragonfly stop
            sleep 1
            dragonfly start
            ;;
        status)
            if _dragonfly_running; then
                local pid
                pid=$(lsof -t -iTCP:${port} -sTCP:LISTEN 2>/dev/null)
                echo "dragonfly: running (pid $pid)"
                echo "  MCP:       http://localhost:$port/mcp"
                echo "  Dashboard: http://localhost:$dash"
            else
                echo "dragonfly: not running"
            fi
            ;;
        health)
            if ! _dragonfly_running; then
                echo "dragonfly: not running"
                return 1
            fi
            local resp
            resp=$(curl -s -m 2 "http://localhost:$port/health" 2>/dev/null)
            if echo "$resp" | grep -qE '"status":"(healthy|starting)"'; then
                echo "dragonfly: healthy"
                echo "  $resp"
            else
                echo "dragonfly: unhealthy"
                echo "  $resp"
                return 1
            fi
            ;;
        log)
            if [[ -f "$logfile" ]]; then
                tail -f "$logfile"
            else
                echo "No log file at $logfile"
            fi
            ;;
        build)
            echo "Rebuilding dragonfly..."
            make -C "$dragonfly_dir" build
            echo "Done."
            ;;
        dash)
            if command -v open &>/dev/null; then
                open "http://localhost:$dash"
            elif command -v xdg-open &>/dev/null; then
                xdg-open "http://localhost:$dash"
            else
                echo "http://localhost:$dash"
            fi
            ;;
        *)
            echo "Usage: dragonfly <command>  (alias: ast-mcp)"
            echo ""
            echo "Commands:"
            echo "  start       Start the MCP server"
            echo "  start-safe  Start with 0 embed workers (crash recovery)"
            echo "  supervise   Keep-alive loop (restart on crash; Ctrl+C or stop to exit)"
            echo "  stop        Stop the MCP server (also ends a supervise loop)"
            echo "  restart     Restart the MCP server"
            echo "  status      Show server status"
            echo "  health      Check server health endpoint"
            echo "  log         Tail the server log"
            echo "  build       Rebuild the binary"
            echo "  dash        Open the dashboard in a browser"
            echo ""
            echo "Passed through to the dragonfly binary:"
            echo "  install | uninstall | verify | backups | restore   Agent host installer (see docs/INSTALL.md)"
            echo "  version | --version                                Print the binary version"
            echo "  hook <event>                                       Claude Code hook handler"
            return 1
            ;;
    esac
}

ast-mcp() {
    dragonfly "$@"
}
