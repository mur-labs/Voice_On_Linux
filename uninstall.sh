#!/usr/bin/env bash
set -euo pipefail

DATA_HOME="${XDG_DATA_HOME:-$HOME/.local/share}"
PREFIX="$DATA_HOME/voice-on-linux"
COMPONENT_DIR="$DATA_HOME/ibus/component"
MODEL_DIR=""
MODEL_DIR_EXPLICIT=0
KEEP_MODEL=0
RESTART_IBUS=0

usage() {
    cat <<EOF
Kullanım: uninstall.sh [SEÇENEKLER]

Voice On Linux kaldırma betiği.

Seçenekler:
  --prefix DIR          Kurulum dizini (varsayılan: \$XDG_DATA_HOME/voice-on-linux)
  --component-dir DIR   IBus bileşen XML dizini (varsayılan: \$XDG_DATA_HOME/ibus/component)
  --model-dir DIR       Model dizini (varsayılan: <PREFIX>/models/qitv-asr-tr-conformer)
  --keep-model          İndirilen model dosyalarını koru
  --restart-ibus        Kaldırma sonrası ibus-daemon'ı yeniden başlat (varsayılan: KAPALI)
  -h, --help            Bu yardım mesajını göster ve çık
EOF
}

require_value() {
    local flag="$1"
    local val="${2:-}"
    if [[ -z "$val" ]]; then
        echo "Hata: '$flag' seçeneği boş olmayan bir dizin değeri gerektirir." >&2
        exit 2
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --prefix)
            [[ $# -ge 2 ]] || { echo "Hata: --prefix için değer eksik." >&2; exit 2; }
            require_value "--prefix" "$2"
            PREFIX="$2"
            shift 2
            ;;
        --prefix=*)
            val="${1#--prefix=}"
            require_value "--prefix" "$val"
            PREFIX="$val"
            shift
            ;;
        --component-dir)
            [[ $# -ge 2 ]] || { echo "Hata: --component-dir için değer eksik." >&2; exit 2; }
            require_value "--component-dir" "$2"
            COMPONENT_DIR="$2"
            shift 2
            ;;
        --component-dir=*)
            val="${1#--component-dir=}"
            require_value "--component-dir" "$val"
            COMPONENT_DIR="$val"
            shift
            ;;
        --model-dir)
            [[ $# -ge 2 ]] || { echo "Hata: --model-dir için değer eksik." >&2; exit 2; }
            require_value "--model-dir" "$2"
            MODEL_DIR="$2"
            MODEL_DIR_EXPLICIT=1
            shift 2
            ;;
        --model-dir=*)
            val="${1#--model-dir=}"
            require_value "--model-dir" "$val"
            MODEL_DIR="$val"
            MODEL_DIR_EXPLICIT=1
            shift
            ;;
        --keep-model)
            KEEP_MODEL=1
            shift
            ;;
        --restart-ibus)
            RESTART_IBUS=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Hata: Bilinmeyen seçenek: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ "$MODEL_DIR_EXPLICIT" -eq 0 || -z "$MODEL_DIR" ]]; then
    MODEL_DIR="$PREFIX/models/qitv-asr-tr-conformer"
fi

is_dangerous_path() {
    local target="$1"
    if [[ -z "$target" || "$target" == "/" || "$target" == "." || "$target" == ".." ]]; then
        return 0
    fi
    if [[ -n "${HOME:-}" && "$target" == "$HOME" ]]; then
        return 0
    fi
    if [[ -n "${XDG_DATA_HOME:-}" && "$target" == "$XDG_DATA_HOME" ]]; then
        return 0
    fi
    if [[ -z "${XDG_DATA_HOME:-}" && "$target" == "$HOME/.local/share" ]]; then
        return 0
    fi
    if command -v python3 >/dev/null 2>&1; then
        if python3 -c '
import os, sys
target = os.path.realpath(sys.argv[1])
bad = {"/"}
for var in ("HOME", "XDG_DATA_HOME"):
    val = os.environ.get(var, "").strip()
    if val:
        bad.add(os.path.realpath(val))
home = os.environ.get("HOME", "").strip()
if home:
    bad.add(os.path.realpath(os.path.join(home, ".local", "share")))
sys.exit(0 if target in bad else 1)
' "$target"; then
            return 0
        fi
    fi
    return 1
}

if is_dangerous_path "$PREFIX"; then
    echo "Hata: Güvensiz --prefix hedefi reddedildi: $PREFIX" >&2
    exit 2
fi
if is_dangerous_path "$MODEL_DIR"; then
    echo "Hata: Güvensiz --model-dir hedefi reddedildi: $MODEL_DIR" >&2
    exit 2
fi

is_under_dir() {
    local child="$1"
    local parent="$2"
    if command -v python3 >/dev/null 2>&1; then
        python3 -c '
import os, sys
try:
    child = os.path.realpath(sys.argv[1])
    parent = os.path.realpath(sys.argv[2])
    rel = os.path.relpath(child, parent)
    inside = rel == "." or (not rel.startswith("..") and rel != os.curdir)
except ValueError:
    inside = False
sys.exit(0 if inside else 1)
' "$child" "$parent"
        return $?
    fi
    local p="${parent%/}"
    # Fallback without realpath (may produce false positives on symlinks/cross-filesystem)
    [[ "$child" == "$p" || "$child" == "$p/"* ]]
}

# 1. IBus bileşen XML dosyasını kaldır
rm -f "$COMPONENT_DIR/voice-tr.xml"

# 2. Kurulu dosyaları ve .venv dizinini kaldır (kardeş dosya/dizinlere dokunma)
# Always clean the installed prefix; the .git check below is a convenience for
# developers running the script from the source tree, but can be spoofed:
if [[ -e "$PREFIX" ]]; then
    rm -rf \
        "$PREFIX/.venv" \
        "$PREFIX/voice_on_linux" \
        "$PREFIX/ibus" \
        "$PREFIX/run-engine.sh" \
        "$PREFIX/start-ibus.sh" \
        "$PREFIX/uninstall.sh" \
        "$PREFIX/pyproject.toml" \
        "$PREFIX/requirements.txt" \
        "$PREFIX/LICENSE" \
        "$PREFIX/README.md" \
        "$PREFIX/voice_on_linux.egg-info" \
        "$PREFIX/build"
fi
# Source-repo cleanup is no longer offered; running uninstall from the source
# tree is not supported as a workflow.

# 3. --keep-model verilmediyse yalnızca Voice On Linux model dosyalarını ve boşsa dizini kaldır
if [[ "$KEEP_MODEL" -eq 0 && -d "$MODEL_DIR" && ! -L "$MODEL_DIR" && ! -e "$MODEL_DIR/.git" ]]; then
    for mfile in config.json tokens.txt encoder.int8.onnx decoder.int8.onnx joiner.int8.onnx LICENSE NOTICE; do
        rm -f "$MODEL_DIR/$mfile" "$MODEL_DIR/$mfile.part"
    done
    if ! is_under_dir "$PREFIX" "$MODEL_DIR"; then
        rmdir "$MODEL_DIR" 2>/dev/null || true
    fi
fi

# Boşsa models ve prefix dizinlerini kaldır
if [[ -d "$PREFIX/models" ]]; then
    rmdir "$PREFIX/models" 2>/dev/null || true
fi
if [[ -d "$PREFIX" && ! -e "$PREFIX/.git" ]]; then
    rmdir "$PREFIX" 2>/dev/null || true
fi

# 4. İsteğe bağlı IBus yeniden başlatma (varsayılan: KAPALI)
if [[ "$RESTART_IBUS" -eq 1 ]]; then
    if command -v ibus-daemon >/dev/null 2>&1; then
        ibus-daemon -drx
    else
        echo "Uyarı: --restart-ibus verildi ancak ibus-daemon bulunamadı." >&2
    fi
fi

echo "Kaldırma işlemi tamamlandı."
