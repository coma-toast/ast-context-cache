#!/usr/bin/env bash
# Update an existing Dragonfly (ast-mcp) release binary directly from GitHub
# releases, bypassing the pre-v5.0.44 self-updater's single-redirect limit
# after the coma-toast/ast-context-cache -> coma-toast/dragonfly repo rename.
set -euo pipefail

REPO="coma-toast/dragonfly"
BINARY_NAME="ast-mcp"
ARCHIVE_PREFIX="ast-context-cache"

TARGET="${DRAGONFLY_TARGET:-}"
VERSION="${DRAGONFLY_VERSION:-latest}"
DASHBOARD_URL="${DRAGONFLY_DASHBOARD_URL:-http://127.0.0.1:7830}"
RESTART=0
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: update.sh [options]

Download, SHA-256 verify, and atomically replace a Dragonfly (ast-mcp) release
binary from https://github.com/coma-toast/dragonfly/releases.

Options:
  --target <path>         Path to existing ast-mcp binary (default: $DRAGONFLY_TARGET,
                          command -v ast-mcp, or ./ast-mcp)
  --version <vX.Y.Z|latest>
                          Release tag to install (default: latest)
  --restart               POST to <dashboard-url>/api/restart-now after install
  --dashboard-url <url>   Dashboard base URL for --restart (default: http://127.0.0.1:7830)
  --dry-run               Resolve release and print plan without modifying files
  -h, --help              Show this help
EOF
}

die() {
  echo "error: $*" >&2
  exit 1
}

require_arg() {
  if [[ $# -lt 2 || -z "${2:-}" ]]; then
    die "option $1 requires an argument"
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --target)
      require_arg "$@"
      TARGET="$2"
      shift 2
      ;;
    --version)
      require_arg "$@"
      VERSION="$2"
      shift 2
      ;;
    --dashboard-url)
      require_arg "$@"
      DASHBOARD_URL="$2"
      shift 2
      ;;
    --restart)
      RESTART=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      usage >&2
      die "unknown option: $1"
      ;;
  esac
done

detect_platform() {
  local raw_os raw_arch os arch
  raw_os=$(uname -s)
  raw_arch=$(uname -m)

  case "$raw_os" in
    Darwin) os="darwin" ;;
    Linux)  os="linux" ;;
    *) die "unsupported OS: $raw_os (supported: darwin/arm64, linux/amd64, linux/arm64)" ;;
  esac

  case "$raw_arch" in
    arm64|aarch64) arch="arm64" ;;
    x86_64|amd64)  arch="amd64" ;;
    *) die "unsupported architecture: $raw_arch (supported: darwin/arm64, linux/amd64, linux/arm64)" ;;
  esac

  case "${os}/${arch}" in
    darwin/arm64|linux/amd64|linux/arm64) ;;
    *) die "unsupported platform ${os}/${arch} (prebuilt releases exist for darwin/arm64, linux/amd64, linux/arm64)" ;;
  esac

  printf '%s %s\n' "$os" "$arch"
}

resolve_target() {
  if [[ -n "$TARGET" ]]; then
    return
  fi
  if command -v "$BINARY_NAME" >/dev/null 2>&1; then
    TARGET=$(command -v "$BINARY_NAME")
    return
  fi
  if [[ -x "./$BINARY_NAME" ]]; then
    TARGET="$(pwd)/$BINARY_NAME"
    return
  fi
  usage >&2
  die "could not locate $BINARY_NAME; pass --target <path> or set DRAGONFLY_TARGET"
}

resolve_tag() {
  if [[ "$VERSION" == "latest" ]]; then
    local latest_url="https://github.com/${REPO}/releases/latest"
    local effective_url tag
    effective_url=$(curl -fsSLI -o /dev/null -w '%{url_effective}' "$latest_url") \
      || die "failed to resolve latest release from $latest_url"
    tag="${effective_url##*/}"
    if [[ -z "$tag" || "$tag" == "latest" || "$effective_url" != *"/releases/tag/"* ]]; then
      die "unexpected latest release redirect URL: $effective_url"
    fi
    printf '%s\n' "$tag"
    return
  fi

  case "$VERSION" in
    v*) printf '%s\n' "$VERSION" ;;
    *)  printf 'v%s\n' "$VERSION" ;;
  esac
}

verify_sha256() {
  local asset="$1"
  local sums_file="$2"
  local line
  line=$(awk -v a="$asset" '$2 == a { print; found=1; exit } END { exit !found }' "$sums_file") \
    || die "checksums.txt has no entry for $asset"
  if command -v sha256sum >/dev/null 2>&1; then
    printf '%s\n' "$line" | sha256sum -c -
  elif command -v shasum >/dev/null 2>&1; then
    printf '%s\n' "$line" | shasum -a 256 -c -
  else
    die "neither sha256sum nor shasum is installed; cannot verify release checksum"
  fi
}

file_owner() {
  local path="$1"
  stat -c '%u:%g' "$path" 2>/dev/null || stat -f '%u:%g' "$path" 2>/dev/null || true
}

read -r OS ARCH < <(detect_platform)
resolve_target
TAG=$(resolve_tag)
VER_NUM="${TAG#v}"
ASSET="${ARCHIVE_PREFIX}_${VER_NUM}_${OS}_${ARCH}.tar.gz"
BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"
CHECKSUMS_URL="${BASE_URL}/checksums.txt"
ASSET_URL="${BASE_URL}/${ASSET}"

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "Dry run — no files will be modified:"
  echo "  repo:      ${REPO}"
  echo "  platform:  ${OS}/${ARCH}"
  echo "  tag:       ${TAG}"
  echo "  asset:     ${ASSET}"
  echo "  asset_url: ${ASSET_URL}"
  echo "  checksums: ${CHECKSUMS_URL}"
  echo "  target:    ${TARGET}"
  if [[ "$RESTART" -eq 1 ]]; then
    echo "  restart:   POST ${DASHBOARD_URL%/}/api/restart-now"
  fi
  exit 0
fi

TMP_DIR=$(mktemp -d)
cleanup() {
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT

echo "Downloading ${TAG} (${OS}/${ARCH})..."
curl -fsSL "$CHECKSUMS_URL" -o "$TMP_DIR/checksums.txt"
curl -fsSL "$ASSET_URL" -o "$TMP_DIR/$ASSET"

(cd "$TMP_DIR" && verify_sha256 "$ASSET" "checksums.txt")

tar -xzf "$TMP_DIR/$ASSET" -C "$TMP_DIR" "$BINARY_NAME"
[[ -f "$TMP_DIR/$BINARY_NAME" ]] || die "archive $ASSET did not contain $BINARY_NAME"

TARGET_DIR=$(dirname "$TARGET")
mkdir -p "$TARGET_DIR"

OWNER=""
if [[ "$(id -u)" -eq 0 && -e "$TARGET" ]]; then
  OWNER=$(file_owner "$TARGET")
fi

NEXT_BIN="${TARGET}.next"
PREV_BIN="${TARGET}.prev"

install -m 0755 "$TMP_DIR/$BINARY_NAME" "$NEXT_BIN"
if [[ -n "$OWNER" ]]; then
  chown "$OWNER" "$NEXT_BIN"
fi

if [[ -e "$TARGET" ]]; then
  cp -pf "$TARGET" "$PREV_BIN"
  if [[ -n "$OWNER" ]]; then
    chown "$OWNER" "$PREV_BIN"
  fi
fi

mv -f "$NEXT_BIN" "$TARGET"

echo "Installed: $("$TARGET" --version)"
if [[ -e "$PREV_BIN" ]]; then
  echo "Previous binary saved at: $PREV_BIN"
fi

if [[ "$RESTART" -eq 1 ]]; then
  RESTART_ENDPOINT="${DASHBOARD_URL%/}/api/restart-now"
  echo "Triggering restart via ${RESTART_ENDPOINT}..."
  curl -fsS -X POST "$RESTART_ENDPOINT"
  echo ""
else
  echo "Next: restart your running ast-mcp service (e.g. dashboard 'Restart now', 'mcp-local restart ast-context-cache', or 'systemctl restart ast-context-cache')."
fi
