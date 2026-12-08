#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    cat <<'EOF'
Kullanım: start-ibus.sh

Kullanıcı IBus bileşen yolunu (IBUS_COMPONENT_PATH) ayarlar, ibus-daemon'ı
yeniden başlatır ve voice-tr motorunu etkinleştirir.
EOF
    exit 0
fi

for cmd in ibus-daemon ibus; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
        echo "Hata: '$cmd' komutu bulunamadı. Lütfen ibus paketini yükleyin." >&2
        exit 1
    fi
done

export IBUS_COMPONENT_PATH="${XDG_DATA_HOME:-$HOME/.local/share}/ibus/component:${IBUS_COMPONENT_PATH:-/usr/share/ibus/component}"

ibus-daemon -drx -t refresh

wait_attempts="${VOICE_IBUS_WAIT_ATTEMPTS:-40}"
wait_interval="${VOICE_IBUS_WAIT_INTERVAL:-0.25}"
daemon_ready=0
engine_ready=0
for _ in $(seq 1 "$wait_attempts"); do
    if engines_out="$(ibus list-engine 2>/dev/null)"; then
        daemon_ready=1
        if printf '%s\n' "$engines_out" | grep -qE '(^|[[:space:]])voice-tr([[:space:]]|$)'; then
            engine_ready=1
            break
        fi
    fi
    sleep "$wait_interval"
done

if [[ "$daemon_ready" -ne 1 ]]; then
    echo "Hata: ibus-daemon zamanında yanıt vermedi." >&2
    exit 1
fi
if [[ "$engine_ready" -ne 1 ]]; then
    echo "Hata: 'voice-tr' motoru IBus motor listesinde bulunamadı." >&2
    exit 1
fi

ibus engine voice-tr
echo "IBus aktif motor: $(ibus engine)"
