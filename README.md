# Voice_On_Linux

**Voice_On_Linux**, `sherpa-onnx` tabanlı, tamamen yerel ve çevrimdışı (offline) çalışan, gerçek zamanlı akışlı (streaming) bir Türkçe IBus sesle yazma motorudur (`voice-tr`). Varsayılan olarak `ozankaraali/qitv-asr-tr-conformer` (cache-aware streaming FastConformer RNN-T) modelini kullanır; ses veriniz cihazınızdan dışarı çıkmaz.

## Özellikler

- **Gerçek zamanlı akışlı dikte:** Konuşurken aktif pencereye altı çizili canlı önizleme (`"🎤 ..."`) yazar.
- **Otomatik cümle sonu algılama (endpoint commit):** Kısa duraklamalarda tanınan metni otomatik olarak onaylar, sonuna boşluk ekler ve dinlemeye devam eder.
- **Arka planda model ön ısıtma (warmup):** Başlangıçta `OnlineRecognizer` arka planda hazırlanır, ilk dikte gecikmesi azalır.
- **Odak kaybı (`focus-out`) koruması:** Başka bir pencereye veya alana geçildiğinde bekleyen önizleme metnini otomatik olarak onaylar.
- **Yapılandırma odaklı mimari:** Örnekleme hızı, çözümleme yöntemi, ışın genişliği, sessizlik süreleri ve kısayol tuşu modelin `config.json` dosyasından ve ortam değişkenlerinden okunur.
- **İsteğe bağlı model indirici:** Model ağırlıkları Git deposunda tutulmaz; kurulumda veya ihtiyaç anında Hugging Face üzerinden SHA256 doğrulama ve kaldığı yerden devam (`Range`) desteğiyle indirilir.

## Sistem Gereksinimleri

- **İşletim Sistemi:** Linux (X11/XIM önerilir; Wayland notu için Sorun Giderme bölümüne bakın)
- **Python:** 3.10 veya üzeri (`python3-venv`)
- **IBus ve PyGObject / GI:** `ibus`, `ibus-daemon`, `python3-gi`, `gir1.2-ibus-1.0`
- **Ses Yakalama (`parec`):** PulseAudio (`pulseaudio-utils`) veya PipeWire PulseAudio uyumluluk katmanı (`pipewire-pulse`)

Debian / Ubuntu tabanlı sistemlerde sistem paketlerini kurmak için:

```bash
sudo apt install ibus python3-gi gir1.2-ibus-1.0 pulseaudio-utils python3-venv
```

Python çalışma zamanı bağımlılıkları (`requirements.txt`):
- `sherpa-onnx>=2.0.0`
- `numpy>=1.24.0`

*(Not: Sanal ortam `.venv`, sistemdeki `python3-gi` ve `gir1.2-ibus-1.0` bağlamalarını kullanabilmek için `--system-site-packages` ile oluşturulur.)*

## Kurulum

Depoyu klonlayın ve tek komutla kurulum betiğini çalıştırın:

```bash
git clone https://github.com/mur-labs/Voice_On_Linux.git
cd Voice_On_Linux
./install.sh
```

`install.sh` sırasıyla şu adımları gerçekleştirir:
1. `python3`, `python3-gi` (`IBus 1.0`), `parec`, `ibus` ve `python3-venv` gereksinimlerini kontrol eder.
2. Uygulama dosyalarını kurulum dizinine kopyalar (varsayılan: `${XDG_DATA_HOME:-$HOME/.local/share}/voice-on-linux`).
3. `--system-site-packages` ile `.venv` oluşturur ve `requirements.txt` bağımlılıklarını kurar.
4. `ozankaraali/qitv-asr-tr-conformer` model dosyalarını (`onnx/*`, `LICENSE`, `NOTICE`, ~136 MiB) hedef model dizinine indirir ve SHA256 ile doğrular.
5. Kurulum yolunu içeren `voice-tr.xml` bileşen tanımını dinamik olarak üretir (varsayılan: `${XDG_DATA_HOME:-$HOME/.local/share}/ibus/component/voice-tr.xml`).

> Çalışan `ibus-daemon` süreci varsayılan olarak yeniden başlatılmaz. Kurulum sonrası motoru etkinleştirmek için:
> ```bash
> "${XDG_DATA_HOME:-$HOME/.local/share}/voice-on-linux/start-ibus.sh"
> ```

### `install.sh` Seçenekleri

- `--prefix DIR`: Kurulum dizini (varsayılan: `$XDG_DATA_HOME/voice-on-linux`)
- `--component-dir DIR`: `voice-tr.xml` dosyasının yazılacağı dizin (varsayılan: `$XDG_DATA_HOME/ibus/component`)
- `--model-dir DIR`: Model dosyalarının indirileceği dizin (varsayılan: `<PREFIX>/models/qitv-asr-tr-conformer`)
- `--skip-model`: Model indirmeyi atla
- `--skip-venv`: `.venv` oluşturmayı atla
- `--skip-pip`: `pip` ile paket kurulumunu atla
- `--restart-ibus`: Kurulum tamamlandıktan sonra `ibus-daemon`'ı yeniden başlat
- `--help`: Yardım metnini göster

## Kaldırma

Kurulu dosyaları, `.venv` ortamını, `voice-tr.xml` bileşenini ve modeli tek komutla kaldırmak için:

```bash
./uninstall.sh
```

İndirilen model dosyalarını koruyarak yalnızca uygulamayı ve IBus kaydını kaldırmak için `--keep-model` bayrağını kullanın:

```bash
./uninstall.sh --keep-model
```

### `uninstall.sh` Seçenekleri

- `--prefix DIR`: Kurulum dizini
- `--component-dir DIR`: IBus bileşen XML dizini
- `--model-dir DIR`: Model dizini
- `--keep-model`: İndirilen model dosyalarını silme
- `--restart-ibus`: Kaldırma sonrası `ibus-daemon`'ı yeniden başlat (varsayılan: kapalı)
- `--help`: Yardım metnini göster

## Kullanım ve Kısayollar

IBus motorunu seçtikten sonra (`ibus engine voice-tr` veya `./start-ibus.sh`) herhangi bir metin alanında dikteyi başlatabilirsiniz:

- **`F9` (varsayılan kısayol):** Dinlemeyi başlatır veya mevcut metni onaylayıp dinlemeyi durdurur. `NumLock` ve `CapsLock` durumları yok sayılır; `Ctrl`, `Alt`, `Shift` ve `Super` kombinasyonları doğrudan uygulamaya iletilir.
- **`Enter` (`Return` / `KP_Enter`):** Dinleme sırasında mevcut metni onaylar (kuyruk sessizliği temizlenir) ve dinlemeyi durdurur.
- **`Esc` (`Escape`):** Aktif dikteyi iptal eder ve altı çizili önizleme metnini temizler.
- **`SIGUSR1` sinyali:** Odaktaki motor örneğini harici bir komutla açıp kapatır (ör. masaüstü kısayolundan `pkill -USR1 -f voice_on_linux.engine`).
- **Odak kaybı (`focus-out`):** Başka pencereye geçildiğinde bekleyen önizleme metni otomatik olarak onaylanır.
- **IBus panel düğmesi (`voice.toggle`):** IBus sistem tepsisi menüsünden sesle yazmayı açıp kapatabilirsiniz.

Motoru doğrudan komut satırından sınamak için `run-engine.sh` sarmalayıcısını kullanabilirsiniz:

```bash
./run-engine.sh --help
```

## Yapılandırma

### Ortam Değişkenleri ve CLI Seçenekleri

| Ortam Değişkeni | CLI Seçeneği | Varsayılan | Açıklama |
|---|---|---|---|
| `IBUS_VOICE_MODEL_DIR` | `--model-dir` | `$XDG_DATA_HOME/voice-on-linux/models/qitv-asr-tr-conformer` | Model dosyalarının bulunduğu dizin |
| `IBUS_VOICE_KEY` | `--toggle-key` | `F9` | Aç/kapat IBus tuş adı (geçersiz değerde `F9` kullanılır) |
| `IBUS_VOICE_THREADS` | `--threads` | `2` | Çıkarım (inference) iş parçacığı sayısı (`>= 1`) |
| `IBUS_COMPONENT_PATH` | — | `$HOME/.local/share/ibus/component:/usr/share/ibus/component` | Kullanıcı düzeyindeki IBus bileşenlerini yüklemek için gerekli arama yolu |

### Model `config.json` Parametreleri

Motor, model dizinindeki `config.json` dosyasını okur; eksik veya hatalı alanlarda güvenli varsayılan değerlere döner:

- `sample_rate`: `16000`
- `normalize_samples`: `false`
- `decoding_method`: `"modified_beam_search"` (`"greedy_search"` veya `"modified_beam_search"`)
- `max_active_paths`: `4`
- `blank_penalty`: `0.5`
- `silence_before_s`: `0.16`
- `silence_after_s`: `3.0`
- `enable_endpoint_detection`: `true`
- `rule1_min_trailing_silence`: `2.4`
- `rule2_min_trailing_silence`: `1.8`
- `rule3_min_utterance_length`: `25.0`
- `chunk_ms`: `160`
- `tokens_file`: `"tokens.txt"`
- `encoder_file`: `"encoder.int8.onnx"`
- `decoder_file`: `"decoder.int8.onnx"`
- `joiner_file`: `"joiner.int8.onnx"`
- `language`: `"tr"`

### Model İndirici CLI (`voice_on_linux.downloader`)

Model dosyalarını bağımsız olarak indirmek veya doğrulamak için:

```bash
python3 -m voice_on_linux.downloader --output-dir /hedef/dizin
python3 -m voice_on_linux.downloader --verify-only --output-dir /hedef/dizin
python3 -m voice_on_linux.downloader --check-urls
python3 -m voice_on_linux.downloader --force --no-verify-sha256
```

## Sorun Giderme

- **`voice-tr` motoru IBus listesinde görünmüyor:**
  Masaüstü oturumları (`im-config`) çoğu dağıtımda `IBUS_COMPONENT_PATH` değişkenini ayarlamadan `ibus-daemon` başlatır ve kullanıcı dizinindeki bileşenler taranmaz. `./start-ibus.sh` betiğini çalıştırın veya oturum ortamınıza şunu ekleyin:
  ```bash
  export IBUS_COMPONENT_PATH="${XDG_DATA_HOME:-$HOME/.local/share}/ibus/component:/usr/share/ibus/component"
  ibus-daemon -drx -t refresh
  ```
- **Mikrofon veya `parec` hatası (`[Hata: Mikrofon açılamadı]`):**
  `parec` aracının kurulu ve ses sunucusuna erişebilir olduğunu doğrulayın:
  ```bash
  parec --format=float32le --rate=16000 --channels=1 --latency-msec=80 | head -c 1024 | wc -c
  ```
  PipeWire kullanıyorsanız `pipewire-pulse` paketinin etkin olduğundan emin olun.
- **Model yüklenemiyor veya indirme yarım kaldı:**
  `python3 -m voice_on_linux.downloader --verify-only` ile dosyaları kontrol edin; eksik/bozuk dosyalar için `python3 -m voice_on_linux.downloader` (veya sıfırdan indirmek için `--force`) komutunu çalıştırın.
- **Günlük (log) dosyası:**
  Çalışma zamanı günlükleri `$XDG_RUNTIME_DIR/ibus-voice-tr.log` (tanımlı değilse `${XDG_STATE_HOME:-$HOME/.local/state}/voice-on-linux/ibus-voice-tr.log`, `0600` izinli döngüsel günlük) konumuna yazılır.
- **X11 / Wayland notu:**
  IBus XIM (`ibus-daemon -drx`) X11 oturumlarında doğrudan çalışır. Wayland oturumlarında uygulamaların IBus giriş yöntemini kullanabilmesi için masaüstü ortamınızın IBus Wayland protokolünü desteklemesi ve `GTK_IM_MODULE=ibus` / `QT_IM_MODULE=ibus` değişkenlerinin uygun şekilde yapılandırılması gerekir.

## Yol Haritası

- `config.json` tabanlı motor ve model manifesti mimarisi üzerine kurulu **çoklu dil ve çoklu model desteği** (ek diller için kolay profil ve model geçişi).
- Önceden tanımlı özel sözcük/noktalama kısayolları ve ek yapılandırma profilleri.

## Lisans ve Atıf

- **Proje Kodu:** [MIT Lisansı](LICENSE) (`Copyright (c) 2026 mur-labs`).
- **Türkçe ASR Modeli (`ozankaraali/qitv-asr-tr-conformer`):**
  Bu proje, kurulum sırasında [Hugging Face](https://huggingface.co/ozankaraali/qitv-asr-tr-conformer) üzerinden **CC BY 4.0** lisanslı **"QiTV ASR Turkish - Ozan Karaali"** modelinin ONNX ağırlıklarını değiştirilmeden (unmodified) indirir.
- **Temel Model (`NVIDIA FastConformer`):**
  Ozan Karaali'nin modeli, NVIDIA tarafından **CC BY 4.0** altında yayımlanan [NVIDIA FastConformer](https://huggingface.co/nvidia/stt_en_fastconformer_hybrid_large_streaming_multi) (`nvidia/stt_en_fastconformer_hybrid_large_streaming_multi`) temel alınarak oluşturulmuştur. Modelin `NOTICE` dosyasında belirtildiği üzere yapılan değişiklikler: 1.024 parçalı büyük/küçük harf duyarlı ve noktalama işaretli Türkçe SentencePiece sözlüğü ile Türkçe konuşma verisi üzerinde eğitimdir.
