# dragonfly — manage the Dragonfly MCP server (formerly ast-mcp)
# Installed by: make install
# Paths are filled in at install time via sed.

set -g __dragonfly_dir  "__AST_DIR__"
set -g __dragonfly_ort  "__ORT_LIB__"
# The server takes its ports from DRAGONFLY_MCP_PORT / AST_MCP_PORT and
# DRAGONFLY_DASHBOARD_PORT / AST_DASHBOARD_PORT; dragonfly re-reads them on
# every call so status checks follow the same env.
set -g __dragonfly_port 7821
set -g __dragonfly_dash 7830
set -g __dragonfly_log "$HOME/.dragonfly/dragonfly.log"
set -g __dragonfly_stopfile "$HOME/.dragonfly/dragonfly.supervise-stop"

function __dragonfly_is_running
    lsof -iTCP:$__dragonfly_port -sTCP:LISTEN -P 2>/dev/null | grep -q .
end

function __dragonfly_usage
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
end

function __dragonfly_env_port --argument-names primary legacy default
    if set -q $primary; and string match -qr '^[0-9]+$' -- $$primary
        echo $$primary
    else if set -q $legacy; and string match -qr '^[0-9]+$' -- $$legacy
        echo $$legacy
    else
        echo $default
    end
end

function dragonfly
    if test (count $argv) -eq 0
        __dragonfly_usage
        return 0
    end

    set -g __dragonfly_port (__dragonfly_env_port DRAGONFLY_MCP_PORT AST_MCP_PORT 7821)
    set -g __dragonfly_dash (__dragonfly_env_port DRAGONFLY_DASHBOARD_PORT AST_DASHBOARD_PORT 7830)

    set -l bin "$__dragonfly_dir/dragonfly"
    set -l bin_rel "./dragonfly"
    if not test -x "$bin"; and test -x "$__dragonfly_dir/ast-mcp"
        set bin "$__dragonfly_dir/ast-mcp"
        set bin_rel "./ast-mcp"
    end

    switch $argv[1]
        case install uninstall verify backups restore version --version hook
            # Run the CLI subcommands with the same binary and env as start, from the current
            # directory, keeping their exit codes (the installer uses 2-4) and hook stdin/stdout.
            ONNXRUNTIME_LIB=$__dragonfly_ort $bin $argv
            return $status

        case start
            rm -f $__dragonfly_stopfile
            if __dragonfly_is_running
                echo "dragonfly: already running on port $__dragonfly_port"
                return 0
            end
            echo "Starting dragonfly..."
            mkdir -p (dirname $__dragonfly_log)
            cd $__dragonfly_dir
            set -lx ONNXRUNTIME_LIB $__dragonfly_ort
            nohup $bin_rel > $__dragonfly_log 2>&1 &
            set -l waited 0
            while test $waited -lt 120
                sleep 3
                set waited (math $waited + 3)
                if __dragonfly_is_running
                    echo "dragonfly: started (MCP :$__dragonfly_port  Dashboard :$__dragonfly_dash)"
                    return 0
                end
            end
            if __dragonfly_is_running
                echo "dragonfly: started (MCP :$__dragonfly_port  Dashboard :$__dragonfly_dash)"
            else
                echo "dragonfly: FAILED — check $__dragonfly_log"
                return 1
            end

        case start-safe
            rm -f $__dragonfly_stopfile
            if __dragonfly_is_running
                echo "dragonfly: already running on port $__dragonfly_port"
                return 0
            end
            echo "Starting dragonfly with 0 embed workers..."
            mkdir -p (dirname $__dragonfly_log)
            cd $__dragonfly_dir
            set -lx ONNXRUNTIME_LIB $__dragonfly_ort
            set -lx AST_EMBED_WORKERS 0
            nohup $bin_rel > $__dragonfly_log 2>&1 &
            sleep 2
            if __dragonfly_is_running
                echo "dragonfly: started safe (0 workers; MCP :$__dragonfly_port  Dashboard :$__dragonfly_dash)"
            else
                echo "dragonfly: FAILED — check $__dragonfly_log"
                return 1
            end

        case supervise
            # Keep-alive: start if not listening, wait for exit/crash, restart with backoff (1s→2s→5s).
            # Stop the loop with Ctrl+C, or run `dragonfly stop` from another shell.
            mkdir -p (dirname $__dragonfly_log)
            rm -f $__dragonfly_stopfile
            echo "dragonfly: supervising (Ctrl+C here, or 'dragonfly stop' from another shell)"
            set -l backoff 1
            while true
                if test -f $__dragonfly_stopfile
                    rm -f $__dragonfly_stopfile
                    echo "dragonfly: supervise exiting (stop requested)"
                    return 0
                end
                if __dragonfly_is_running
                    set -l existing (lsof -t -iTCP:$__dragonfly_port -sTCP:LISTEN 2>/dev/null | head -1)
                    if test -n "$existing"
                        echo "dragonfly: already listening (pid $existing); waiting for exit..."
                        while kill -0 $existing 2>/dev/null
                            if test -f $__dragonfly_stopfile
                                rm -f $__dragonfly_stopfile
                                echo "dragonfly: supervise exiting (stop requested)"
                                return 0
                            end
                            sleep 1
                        end
                        if test -f $__dragonfly_stopfile
                            rm -f $__dragonfly_stopfile
                            echo "dragonfly: supervise exiting (stop requested)"
                            return 0
                        end
                        continue
                    end
                end
                echo "dragonfly: starting under supervise..."
                set -l started_at (date +%s)
                cd $__dragonfly_dir
                set -lx ONNXRUNTIME_LIB $__dragonfly_ort
                $bin_rel >> $__dragonfly_log 2>&1
                set -l ec $status
                if test -f $__dragonfly_stopfile
                    rm -f $__dragonfly_stopfile
                    echo "dragonfly: supervise exiting (stop requested, exit $ec)"
                    return 0
                end
                # SIGINT=130, SIGTERM=143, SIGKILL=137 (also raw 15/9)
                if test $ec -eq 130 -o $ec -eq 143 -o $ec -eq 137 -o $ec -eq 15 -o $ec -eq 9
                    echo "dragonfly: supervise exiting (child stopped, exit $ec)"
                    return 0
                end
                set -l ran (math (date +%s) - $started_at)
                if test $ran -ge 30
                    set backoff 1
                end
                echo "dragonfly: exited (code $ec); restarting in "$backoff"s..."
                sleep $backoff
                if test $backoff -lt 5
                    if test $backoff -eq 1
                        set backoff 2
                    else
                        set backoff 5
                    end
                end
            end

        case stop
            mkdir -p (dirname $__dragonfly_log)
            touch $__dragonfly_stopfile
            set -l pid (lsof -t -iTCP:$__dragonfly_port -sTCP:LISTEN 2>/dev/null)
            if test -n "$pid"
                kill $pid 2>/dev/null
                set -l i 0
                while test $i -lt 5
                    sleep 1
                    if not __dragonfly_is_running
                        echo "dragonfly: stopped (pid $pid)"
                        return 0
                    end
                    set i (math $i + 1)
                end
                kill -9 $pid 2>/dev/null
                echo "dragonfly: force stopped (pid $pid)"
            else
                echo "dragonfly: not running"
            end

        case restart
            dragonfly stop
            sleep 1
            dragonfly start

        case status
            if __dragonfly_is_running
                set -l pid (lsof -t -iTCP:$__dragonfly_port -sTCP:LISTEN 2>/dev/null)
                set_color green
                echo "dragonfly: running (pid $pid)"
                set_color normal
                echo "  MCP:       http://localhost:$__dragonfly_port/mcp"
                echo "  Dashboard: http://localhost:$__dragonfly_dash"
            else
                set_color red
                echo "dragonfly: not running"
                set_color normal
            end

        case health
            if not __dragonfly_is_running
                set_color red; echo "dragonfly: not running"; set_color normal
                return 1
            end
            set -l resp (curl -s -m 2 http://localhost:$__dragonfly_port/health 2>/dev/null)
            if echo $resp | grep -qE '"status":"(healthy|starting)"'
                set_color green; echo "dragonfly: healthy"; set_color normal
                echo "  $resp"
            else
                set_color yellow; echo "dragonfly: unhealthy"; set_color normal
                echo "  $resp"
                return 1
            end

        case log
            if test -f $__dragonfly_log
                tail -f $__dragonfly_log
            else
                echo "No log file at $__dragonfly_log"
            end

        case build
            echo "Rebuilding dragonfly..."
            make -C $__dragonfly_dir build
            echo "Done."

        case dash
            open "http://localhost:$__dragonfly_dash" 2>/dev/null \
                || xdg-open "http://localhost:$__dragonfly_dash" 2>/dev/null \
                || echo "http://localhost:$__dragonfly_dash"

        case '*'
            echo "Unknown command: $argv[1]"
            __dragonfly_usage
            return 1
    end
end

function ast-mcp
    dragonfly $argv
end
