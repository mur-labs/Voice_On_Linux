#!/usr/bin/env bash
set -euo pipefail

if command -v readlink >/dev/null 2>&1; then
    SCRIPT_PATH="$(readlink -f "${BASH_SOURCE[0]}")"
else
    SCRIPT_PATH="${BASH_SOURCE[0]}"
fi
SCRIPT_DIR="$(cd -P -- "$(dirname -- "$SCRIPT_PATH")" && pwd -P)"

DATA_HOME="${XDG_DATA_HOME:-$HOME/.local/share}"
PREFIX="$DATA_HOME/voice-on-linux"
COMPONENT_DIR="$DATA_HOME/ibus/component"
MODEL_DIR=""
MODEL_DIR_EXPLICIT=0
SKIP_MODEL=0
SKIP_VENV=0
SKIP_PIP=0
RESTART_IBUS=0

usage() {
    cat <<EOF
Kullanım: install.sh [SEÇENEKLER]

Voice On Linux (Türkçe IBus sesle yazma motoru) taşınabilir kurulum betiği.

Seçenekler:
  --prefix DIR          Kurulum dizini (varsayılan: \$XDG_DATA_HOME/voice-on-linux)
  --component-dir DIR   IBus bileşen XML dizini (varsayılan: \$XDG_DATA_HOME/ibus/component)
  --model-dir DIR       Model dosyalarının indirileceği dizin
                        (varsayılan: <PREFIX>/models/qitv-asr-tr-conformer)
  --skip-model          Hugging Face üzerinden model indirmeyi atla
  --skip-venv           .venv sanal ortamı oluşturmayı atla
  --skip-pip            pip ile Python bağımlılıklarını kurmayı atla
  --restart-ibus        Kurulum sonrası ibus-daemon'ı yeniden başlat (varsayılan: KAPALI)
  -h, --help            Bu yardım mesajını göster ve çık

Not:
  Kullanıcı düzeyindeki IBus bileşeni için IBUS_COMPONENT_PATH ortam değişkeninin
  "\$COMPONENT_DIR:/usr/share/ibus/component" değerini içermesi gerekir.
  Etkinleştirmek için kurulum sonrasında <PREFIX>/start-ibus.sh betiğini çalıştırabilirsiniz.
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
        --skip-model)
            SKIP_MODEL=1
            shift
            ;;
        --skip-venv)
            SKIP_VENV=1
            shift
            ;;
        --skip-pip)
            SKIP_PIP=1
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

# Ön koşul kontrolleri (dosya sistemini değiştirmeden önce)
missing=()

if ! command -v python3 >/dev/null 2>&1; then
    missing+=("python3 (Python >= 3.10)")
else
    if ! python3 -c "import gi; gi.require_version('IBus', '1.0'); from gi.repository import IBus" >/dev/null 2>&1; then
        missing+=("python3-gi / gir1.2-ibus-1.0 (PyGObject IBus 1.0 bağlamaları)")
    fi
    if [[ "$SKIP_VENV" -eq 0 ]]; then
        if ! python3 -m venv --help >/dev/null 2>&1; then
            missing+=("python3-venv (python3 -m venv modülü)")
        fi
    fi
fi

if ! command -v parec >/dev/null 2>&1; then
    missing+=("parec (pulseaudio-utils veya pipewire-pulse)")
fi

if ! command -v ibus >/dev/null 2>&1; then
    missing+=("ibus (ibus / ibus-daemon paketi)")
fi

if [[ "${#missing[@]}" -gt 0 ]]; then
    echo "Hata: Eksik sistem gereksinimleri tespit edildi:" >&2
    for item in "${missing[@]}"; do
        echo "  - $item" >&2
    done
    echo "" >&2
    echo "Debian/Ubuntu için örnek kurulum:" >&2
    echo "  sudo apt install ibus python3-gi gir1.2-ibus-1.0 pulseaudio-utils python3-venv" >&2
    exit 1
fi

mkdir -p "$PREFIX"

ABS_SRC="$(cd -P -- "$SCRIPT_DIR" && pwd -P)"
ABS_PREFIX="$(cd -P -- "$PREFIX" && pwd -P)"

if [[ "$ABS_SRC" != "$ABS_PREFIX" ]]; then
    rm -rf "$PREFIX/voice_on_linux" "$PREFIX/ibus"
    cp -R "$ABS_SRC/voice_on_linux" "$PREFIX/voice_on_linux"
    cp -R "$ABS_SRC/ibus" "$PREFIX/ibus"

    for fname in run-engine.sh start-ibus.sh pyproject.toml requirements.txt LICENSE README.md; do
        cp "$ABS_SRC/$fname" "$PREFIX/$fname"
    done
    if [[ -f "$ABS_SRC/uninstall.sh" ]]; then
        cp "$ABS_SRC/uninstall.sh" "$PREFIX/uninstall.sh"
    fi

    python3 -c '
import pathlib, shutil, sys
root = pathlib.Path(sys.argv[1])
for p in root.rglob("__pycache__"):
    shutil.rmtree(p, ignore_errors=True)
' "$PREFIX/voice_on_linux"
fi

chmod +x "$PREFIX/run-engine.sh" "$PREFIX/start-ibus.sh"
if [[ -f "$PREFIX/uninstall.sh" ]]; then
    chmod +x "$PREFIX/uninstall.sh"
fi

if [[ "$SKIP_VENV" -eq 0 ]]; then
    if [[ ! -x "$PREFIX/.venv/bin/python" ]]; then
        python3 -m venv --system-site-packages "$PREFIX/.venv"
    fi
fi

if [[ -x "$PREFIX/.venv/bin/python" ]]; then
    PYTHON_BIN="$PREFIX/.venv/bin/python"
else
    PYTHON_BIN="$(command -v python3)"
fi

if [[ "$SKIP_PIP" -eq 0 ]]; then
    if [[ ! -x "$PREFIX/.venv/bin/python" ]]; then
        echo "Hata: pip kurulumu için '$PREFIX/.venv' gerekli (--skip-venv ile birlikte --skip-pip kullanın)." >&2
        exit 1
    fi
    "$PYTHON_BIN" -m pip install -r "$PREFIX/requirements.txt"
    if "$PYTHON_BIN" -c "import setuptools" >/dev/null 2>&1; then
        "$PYTHON_BIN" -m pip install --no-deps --no-build-isolation -e "$PREFIX"
    else
        "$PYTHON_BIN" -m pip install --no-deps -e "$PREFIX"
    fi
fi

if [[ "$SKIP_MODEL" -eq 0 ]]; then
    PYTHONPATH="$PREFIX${PYTHONPATH:+:$PYTHONPATH}" \
        "$PYTHON_BIN" -m voice_on_linux.downloader --output-dir "$MODEL_DIR"
fi

mkdir -p "$COMPONENT_DIR"
EXEC_CMD="$ABS_PREFIX/run-engine.sh --ibus"
PYTHONPATH="$PREFIX${PYTHONPATH:+:$PYTHONPATH}" \
    "$PYTHON_BIN" -m voice_on_linux.ibus_xml \
    --exec-path "$EXEC_CMD" \
    --output "$COMPONENT_DIR/voice-tr.xml" \
    --validate

if [[ "$RESTART_IBUS" -eq 1 ]]; then
    if command -v ibus-daemon >/dev/null 2>&1; then
        export IBUS_COMPONENT_PATH="$COMPONENT_DIR:${IBUS_COMPONENT_PATH:-/usr/share/ibus/component}"
        ibus-daemon -drx -t refresh
    else
        echo "Uyarı: --restart-ibus verildi ancak ibus-daemon bulunamadı." >&2
    fi
else
    echo ""
    echo "Kurulum tamamlandı:"
    echo "  Kurulum dizini : $PREFIX"
    echo "  IBus XML       : $COMPONENT_DIR/voice-tr.xml"
    echo "  Model dizini   : $MODEL_DIR"
    echo ""
    echo "Not: Çalışan ibus-daemon otomatik olarak yeniden başlatılmadı."
    echo "IBus oturumunu bu bileşenle başlatmak için:"
    echo "  \"$PREFIX/start-ibus.sh\""
    if [[ "$MODEL_DIR" != "$PREFIX/models/qitv-asr-tr-conformer" ]]; then
        echo "Özel model dizini için ortam değişkeni:"
        echo "  export IBUS_VOICE_MODEL_DIR=\"$MODEL_DIR\""
    fi
fi
