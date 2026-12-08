# 🎙️ Voice_On_Linux — Linux için Türkçe Sesle Yazma (Offline Dikte)

> **Konuş, Linux yazsın.** İnternetsiz, bulutsuz, tamamen yerel çalışan; gerçek zamanlı akışlı bir **Türkçe konuşma tanıma (ASR) ve sesle yazma** motoru. IBus üzerinden her uygulamada çalışır.

![Platform: Linux](https://img.shields.io/badge/platform-Linux-informational)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![Engine: sherpa-onnx](https://img.shields.io/badge/engine-sherpa--onnx-green)
![Offline](https://img.shields.io/badge/çevrimdışı-100%25-success)
![Lisans: MIT](https://img.shields.io/badge/lisans-MIT-yellow)

**Voice_On_Linux**, [`sherpa-onnx`](https://github.com/k2-fsa/sherpa-onnx) tabanlı bir **IBus sesle yazma motorudur** (`voice-tr`). Varsayılan olarak `ozankaraali/qitv-asr-tr-conformer` (cache-aware streaming FastConformer RNN-T) modelini kullanır. Mikrofona konuşursunuz; metin, o an odakta olan pencereye canlı olarak yazılır. **Ses veriniz cihazınızdan dışarı çıkmaz.**

---

## 📑 İçindekiler

- [Neden Voice_On_Linux?](#-neden-voice_on_linux)
- [60 Saniyede Başla](#-60-saniyede-başla)
- [Nasıl Çalışır?](#-nasıl-çalışır)
- [Özellikler](#-özellikler)
- [Sistem Gereksinimleri](#-sistem-gereksinimleri)
- [Kurulum](#-kurulum)
- [Kullanım ve Kısayollar](#-kullanım-ve-kısayollar)
- [Yapılandırma](#-yapılandırma)
- [Model İndirici](#-model-i̇ndirici-cli)
- [Kaldırma](#-kaldırma)
- [Sorun Giderme](#-sorun-giderme)
- [Sıkça Sorulan Sorular](#-sıkça-sorulan-sorular)
- [Yol Haritası](#-yol-haritası)
- [Lisans ve Atıf](#-lisans-ve-atıf)
- [English Summary](#-english-summary)

---

## 🤔 Neden Voice_On_Linux?

Linux'ta Türkçe sesle yazmak çoğu zaman ya buluta ses göndermeyi ya da karmaşık kurulumlarla uğraşmayı gerektirir. Voice_On_Linux bunu sadeleştirir:

| İhtiyaç | Voice_On_Linux'ta nasıl? |
|---|---|
| 🔒 Gizlilik | Tanıma tamamen cihazınızda yapılır; ses dışarı çıkmaz |
| ✈️ İnternet bağımsızlığı | Model bir kez indirilir, sonrasında çevrimdışı çalışır |
| ⚡ Hız | Konuşurken canlı önizleme; ilk gecikmeyi azaltan arka plan ön ısıtma |
| 🧩 Uyumluluk | IBus kullandığı için IBus destekleyen metin alanlarında çalışır |
| 🇹🇷 Türkçe | Büyük/küçük harf duyarlı ve noktalama işaretli Türkçe model |

---

## ⚡ 60 Saniyede Başla

```bash
# 1) Sistem paketleri (Debian / Ubuntu)
sudo apt install ibus python3-gi gir1.2-ibus-1.0 pulseaudio-utils python3-venv

# 2) Depoyu indir ve kur
git clone https://github.com/mur-labs/Voice_On_Linux.git
cd Voice_On_Linux
./install.sh

# 3) Motoru etkinleştir
"${XDG_DATA_HOME:-$HOME/.local/share}/voice-on-linux/start-ibus.sh"
```

Şimdi herhangi bir metin alanına tıklayın, **`F9`** tuşuna basın ve konuşmaya başlayın. 🎉
Cümleyi bitirince kısa bir duraklayın; metin otomatik olarak onaylanır. Dikteyi bitirmek için tekrar `F9`.

---

## 🧠 Nasıl Çalışır?

```text
 🎤 Mikrofon
     │   parec (PulseAudio / PipeWire) ile 16 kHz, mono ses yakalama
     ▼
 🧮 sherpa-onnx OnlineRecognizer
     │   akışlı (streaming) Türkçe FastConformer RNN-T modeli
     ▼
 ⌨️ IBus motoru (voice-tr)
     │   konuşurken: altı çizili canlı önizleme  "🎤 ..."
     │   duraklayınca: metni onayla + boşluk ekle
     ▼
 📝 Aktif pencere / metin alanı
```

Kısaca: ses `parec` ile alınır, `sherpa-onnx` ile metne çevrilir ve IBus aracılığıyla odaktaki uygulamaya yazılır. Tanınan metin önce **önizleme** olarak görünür; cümle sonu algılandığında ya da siz onayladığınızda **kalıcı** hale gelir.

---

## ✨ Özellikler

- 🗣️ **Gerçek zamanlı akışlı dikte:** Konuşurken aktif pencereye altı çizili canlı önizleme (`"🎤 ..."`) yazar.
- ✅ **Otomatik cümle sonu algılama (endpoint commit):** Kısa duraklamalarda tanınan metni otomatik olarak onaylar, sonuna boşluk ekler ve dinlemeye devam eder.
- 🔥 **Arka planda model ön ısıtma (warmup):** Başlangıçta `OnlineRecognizer` arka planda hazırlanır, ilk dikte gecikmesi azalır.
- 🛡️ **Odak kaybı (`focus-out`) koruması:** Başka bir pencereye veya alana geçildiğinde bekleyen önizleme metnini otomatik olarak onaylar; yazdığınız şey kaybolmaz.
- ⚙️ **Yapılandırma odaklı mimari:** Örnekleme hızı, çözümleme yöntemi, ışın genişliği, sessizlik süreleri ve kısayol tuşu modelin `config.json` dosyasından ve ortam değişkenlerinden okunur.
- 📦 **İsteğe bağlı model indirici:** Model ağırlıkları Git deposunda tutulmaz; kurulumda veya ihtiyaç anında Hugging Face üzerinden **SHA256 doğrulama** ve kaldığı yerden devam (`Range`) desteğiyle indirilir.

---

## 🧰 Sistem Gereksinimleri

| Bileşen | Gereksinim |
|---|---|
| **İşletim Sistemi** | Linux (X11/XIM önerilir; Wayland için [Sorun Giderme](#-sorun-giderme) bölümüne bakın) |
| **Python** | 3.10 veya üzeri (`python3-venv`) |
| **IBus ve PyGObject / GI** | `ibus`, `ibus-daemon`, `python3-gi`, `gir1.2-ibus-1.0` |
| **Ses yakalama (`parec`)** | PulseAudio (`pulseaudio-utils`) veya PipeWire PulseAudio uyumluluk katmanı (`pipewire-pulse`) |

Debian / Ubuntu tabanlı sistemlerde sistem paketlerini kurmak için:

```bash
sudo apt install ibus python3-gi gir1.2-ibus-1.0 pulseaudio-utils python3-venv
```

Python çalışma zamanı bağımlılıkları (`requirements.txt`):

- `sherpa-onnx>=2.0.0`
- `numpy>=1.24.0`

> 💡 **Not:** Sanal ortam `.venv`, sistemdeki `python3-gi` ve `gir1.2-ibus-1.0` bağlamalarını kullanabilmek için `--system-site-packages` ile oluşturulur.

---

## 🛠️ Kurulum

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

> ℹ️ Çalışan `ibus-daemon` süreci varsayılan olarak yeniden başlatılmaz. Kurulum sonrası motoru etkinleştirmek için:
> ```bash
> "${XDG_DATA_HOME:-$HOME/.local/share}/voice-on-linux/start-ibus.sh"
> ```

### `install.sh` Seçenekleri

| Seçenek | Açıklama |
|---|---|
| `--prefix DIR` | Kurulum dizini (varsayılan: `$XDG_DATA_HOME/voice-on-linux`) |
| `--component-dir DIR` | `voice-tr.xml` dosyasının yazılacağı dizin (varsayılan: `$XDG_DATA_HOME/ibus/component`) |
| `--model-dir DIR` | Model dosyalarının indirileceği dizin (varsayılan: `<PREFIX>/models/qitv-asr-tr-conformer`) |
| `--skip-model` | Model indirmeyi atla |
| `--skip-venv` | `.venv` oluşturmayı atla |
| `--skip-pip` | `pip` ile paket kurulumunu atla |
| `--restart-ibus` | Kurulum tamamlandıktan sonra `ibus-daemon`'ı yeniden başlat |
| `--help` | Yardım metnini göster |

---

## 🎹 Kullanım ve Kısayollar

IBus motorunu seçtikten sonra (`ibus engine voice-tr` veya `./start-ibus.sh`) herhangi bir metin alanında dikteyi başlatabilirsiniz.

| Tuş / Eylem | Ne yapar? |
|---|---|
| **`F9`** (varsayılan) | Dinlemeyi başlatır veya mevcut metni onaylayıp dinlemeyi durdurur. `NumLock` ve `CapsLock` durumları yok sayılır; `Ctrl`, `Alt`, `Shift` ve `Super` kombinasyonları doğrudan uygulamaya iletilir. |
| **`Enter`** (`Return` / `KP_Enter`) | Dinleme sırasında mevcut metni onaylar (kuyruk sessizliği temizlenir) ve dinlemeyi durdurur. |
| **`Esc`** (`Escape`) | Aktif dikteyi iptal eder ve altı çizili önizleme metnini temizler. |
| **`SIGUSR1` sinyali** | Odaktaki motor örneğini harici bir komutla açıp kapatır. Örn. masaüstü kısayolundan: `pkill -USR1 -f voice_on_linux.engine` |
| **Odak kaybı (`focus-out`)** | Başka pencereye geçildiğinde bekleyen önizleme metni otomatik olarak onaylanır. |
| **IBus panel düğmesi (`voice.toggle`)** | IBus sistem tepsisi menüsünden sesle yazmayı açıp kapatabilirsiniz. |

Motoru doğrudan komut satırından sınamak için `run-engine.sh` sarmalayıcısını kullanabilirsiniz:

```bash
./run-engine.sh --help
```

---

## ⚙️ Yapılandırma

### Ortam Değişkenleri ve CLI Seçenekleri

| Ortam Değişkeni | CLI Seçeneği | Varsayılan | Açıklama |
|---|---|---|---|
| `IBUS_VOICE_MODEL_DIR` | `--model-dir` | `$XDG_DATA_HOME/voice-on-linux/models/qitv-asr-tr-conformer` | Model dosyalarının bulunduğu dizin |
| `IBUS_VOICE_KEY` | `--toggle-key` | `F9` | Aç/kapat IBus tuş adı (geçersiz değerde `F9` kullanılır) |
| `IBUS_VOICE_THREADS` | `--threads` | `2` | Çıkarım (inference) iş parçacığı sayısı (`>= 1`) |
| `IBUS_COMPONENT_PATH` | — | `$HOME/.local/share/ibus/component:/usr/share/ibus/component` | Kullanıcı düzeyindeki IBus bileşenlerini yüklemek için gerekli arama yolu |

### Model `config.json` Parametreleri

Motor, model dizinindeki `config.json` dosyasını okur; eksik veya hatalı alanlarda güvenli varsayılan değerlere döner.

| Parametre | Varsayılan | Not |
|---|---|---|
| `sample_rate` | `16000` | Örnekleme hızı |
| `normalize_samples` | `false` | |
| `decoding_method` | `"modified_beam_search"` | `"greedy_search"` veya `"modified_beam_search"` |
| `max_active_paths` | `4` | Işın genişliği |
| `blank_penalty` | `0.5` | |
| `silence_before_s` | `0.16` | |
| `silence_after_s` | `3.0` | |
| `enable_endpoint_detection` | `true` | Otomatik cümle sonu algılama |
| `rule1_min_trailing_silence` | `2.4` | |
| `rule2_min_trailing_silence` | `1.8` | |
| `rule3_min_utterance_length` | `25.0` | |
| `chunk_ms` | `160` | |
| `tokens_file` | `"tokens.txt"` | |
| `encoder_file` | `"encoder.int8.onnx"` | |
| `decoder_file` | `"decoder.int8.onnx"` | |
| `joiner_file` | `"joiner.int8.onnx"` | |
| `language` | `"tr"` | |

---

## 📥 Model İndirici CLI

Model dosyalarını bağımsız olarak indirmek veya doğrulamak için `voice_on_linux.downloader` modülünü kullanın:

```bash
# Modeli indir
python3 -m voice_on_linux.downloader --output-dir /hedef/dizin

# Mevcut dosyaları doğrula
python3 -m voice_on_linux.downloader --verify-only --output-dir /hedef/dizin

# İndirme bağlantılarını kontrol et
python3 -m voice_on_linux.downloader --check-urls

# Sıfırdan indir, SHA256 doğrulamasını atla
python3 -m voice_on_linux.downloader --force --no-verify-sha256
```

---

## 🗑️ Kaldırma

Kurulu dosyaları, `.venv` ortamını, `voice-tr.xml` bileşenini ve modeli tek komutla kaldırmak için:

```bash
./uninstall.sh
```

İndirilen model dosyalarını koruyarak yalnızca uygulamayı ve IBus kaydını kaldırmak için `--keep-model` bayrağını kullanın:

```bash
./uninstall.sh --keep-model
```

### `uninstall.sh` Seçenekleri

| Seçenek | Açıklama |
|---|---|
| `--prefix DIR` | Kurulum dizini |
| `--component-dir DIR` | IBus bileşen XML dizini |
| `--model-dir DIR` | Model dizini |
| `--keep-model` | İndirilen model dosyalarını silme |
| `--restart-ibus` | Kaldırma sonrası `ibus-daemon`'ı yeniden başlat (varsayılan: kapalı) |
| `--help` | Yardım metnini göster |

---

## 🩺 Sorun Giderme

<details>
<summary><b>🔍 <code>voice-tr</code> motoru IBus listesinde görünmüyor</b></summary>

Masaüstü oturumları (`im-config`) çoğu dağıtımda `IBUS_COMPONENT_PATH` değişkenini ayarlamadan `ibus-daemon` başlatır ve kullanıcı dizinindeki bileşenler taranmaz. `./start-ibus.sh` betiğini çalıştırın veya oturum ortamınıza şunu ekleyin:

```bash
export IBUS_COMPONENT_PATH="${XDG_DATA_HOME:-$HOME/.local/share}/ibus/component:/usr/share/ibus/component"
ibus-daemon -drx -t refresh
```
</details>

<details>
<summary><b>🎤 Mikrofon veya <code>parec</code> hatası (<code>[Hata: Mikrofon açılamadı]</code>)</b></summary>

`parec` aracının kurulu ve ses sunucusuna erişebilir olduğunu doğrulayın:

```bash
parec --format=float32le --rate=16000 --channels=1 --latency-msec=80 | head -c 1024 | wc -c
```

PipeWire kullanıyorsanız `pipewire-pulse` paketinin etkin olduğundan emin olun.
</details>

<details>
<summary><b>📦 Model yüklenemiyor veya indirme yarım kaldı</b></summary>

`python3 -m voice_on_linux.downloader --verify-only` ile dosyaları kontrol edin; eksik/bozuk dosyalar için `python3 -m voice_on_linux.downloader` (veya sıfırdan indirmek için `--force`) komutunu çalıştırın.
</details>

<details>
<summary><b>📜 Günlük (log) dosyası nerede?</b></summary>

Çalışma zamanı günlükleri `$XDG_RUNTIME_DIR/ibus-voice-tr.log` konumuna yazılır. `XDG_RUNTIME_DIR` tanımlı değilse `${XDG_STATE_HOME:-$HOME/.local/state}/voice-on-linux/ibus-voice-tr.log` kullanılır (`0600` izinli, döngüsel günlük).
</details>

<details>
<summary><b>🖥️ X11 / Wayland notu</b></summary>

IBus XIM (`ibus-daemon -drx`) X11 oturumlarında doğrudan çalışır. Wayland oturumlarında uygulamaların IBus giriş yöntemini kullanabilmesi için masaüstü ortamınızın IBus Wayland protokolünü desteklemesi ve `GTK_IM_MODULE=ibus` / `QT_IM_MODULE=ibus` değişkenlerinin uygun şekilde yapılandırılması gerekir.
</details>

---

## ❓ Sıkça Sorulan Sorular

**Voice_On_Linux internet olmadan çalışır mı?**
Evet. Model kurulum sırasında (veya ihtiyaç anında) bir kez indirilir; sonrasında tanıma tamamen cihazınızda, çevrimdışı yapılır.

**Sesim bir sunucuya gönderiliyor mu?**
Hayır. Ses yakalama ve tanıma yerel olarak çalışır; ses veriniz cihazınızdan dışarı çıkmaz.

**Hangi dili destekliyor?**
Varsayılan model Türkçe içindir (`language: "tr"`). Çoklu dil ve çoklu model desteği [yol haritasında](#-yol-haritası).

**Model neden depoda yok?**
Model ağırlıkları Git deposunda tutulmaz; kurulumda Hugging Face'ten SHA256 doğrulamalı olarak indirilir (~136 MiB). Böylece depo hafif kalır.

**Kısayol tuşunu değiştirebilir miyim?**
Evet: `IBUS_VOICE_KEY` ortam değişkeni veya `--toggle-key` seçeneğiyle. Geçersiz bir değer verilirse `F9` kullanılır.

**Konuşurken başka pencereye geçersem yazdıklarım kaybolur mu?**
Hayır. `focus-out` korumasıyla bekleyen önizleme metni otomatik olarak onaylanır.

**Yanlış yazılan dikteyi nasıl iptal ederim?**
`Esc` tuşu aktif dikteyi iptal eder ve altı çizili önizleme metnini temizler.

**Hangi masaüstü ortamlarında çalışır?**
IBus kullanan Linux masaüstlerinde. X11/XIM önerilir; Wayland için yukarıdaki nota bakın.

---

## 🗺️ Yol Haritası

- [ ] `config.json` tabanlı motor ve model manifesti mimarisi üzerine kurulu **çoklu dil ve çoklu model desteği** (ek diller için kolay profil ve model geçişi)
- [ ] Önceden tanımlı özel sözcük/noktalama kısayolları ve ek yapılandırma profilleri

Fikirleriniz ve katkılarınız için bir *issue* açmaktan çekinmeyin. ⭐ Proje işinize yaradıysa depoya yıldız vermeyi unutmayın!

---

## 📄 Lisans ve Atıf

- **Proje Kodu:** [MIT Lisansı](LICENSE) (`Copyright (c) 2026 mur-labs`).
- **Türkçe ASR Modeli (`ozankaraali/qitv-asr-tr-conformer`):**
  Bu proje, kurulum sırasında [Hugging Face](https://huggingface.co/ozankaraali/qitv-asr-tr-conformer) üzerinden **CC BY 4.0** lisanslı **"QiTV ASR Turkish - Ozan Karaali"** modelinin ONNX ağırlıklarını değiştirilmeden (unmodified) indirir.
- **Temel Model (`NVIDIA FastConformer`):**
  Ozan Karaali'nin modeli, NVIDIA tarafından **CC BY 4.0** altında yayımlanan [NVIDIA FastConformer](https://huggingface.co/nvidia/stt_en_fastconformer_hybrid_large_streaming_multi) (`nvidia/stt_en_fastconformer_hybrid_large_streaming_multi`) temel alınarak oluşturulmuştur. Modelin `NOTICE` dosyasında belirtildiği üzere yapılan değişiklikler: 1.024 parçalı büyük/küçük harf duyarlı ve noktalama işaretli Türkçe SentencePiece sözlüğü ile Türkçe konuşma verisi üzerinde eğitimdir.

---

## 🌍 English Summary

**Voice_On_Linux** is a fully local, offline, real-time streaming **Turkish voice typing (speech-to-text / dictation) engine for Linux**, built as an **IBus input method** (`voice-tr`) on top of [`sherpa-onnx`](https://github.com/k2-fsa/sherpa-onnx). It uses the `ozankaraali/qitv-asr-tr-conformer` streaming FastConformer RNN-T model, shows a live underlined preview while you speak, auto-commits text at sentence boundaries, and never sends your audio off your machine.

```bash
sudo apt install ibus python3-gi gir1.2-ibus-1.0 pulseaudio-utils python3-venv
git clone https://github.com/mur-labs/Voice_On_Linux.git && cd Voice_On_Linux && ./install.sh
```

Press **F9** in any text field to start or stop dictation.

<sub>**Anahtar kelimeler / Keywords:** Linux Türkçe sesle yazma, Türkçe konuşma tanıma, Türkçe dikte, çevrimdışı ses tanıma, IBus giriş yöntemi, sherpa-onnx, FastConformer, Turkish speech recognition, Turkish ASR, offline speech-to-text, voice typing Linux, dictation Linux, IBus voice input, streaming ASR</sub>
