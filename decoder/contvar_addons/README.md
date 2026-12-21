# ContVAR Auxiliary Features (`decoder/contvar_addons/`)

Mevcut `contvar_decoder_mf_window7` decoder'ı üzerinde **yardımcı (auxiliary) özelliklerin etkisini tek başına ve temiz biçimde ölçebilmek**, her özelliği **katı (fail-fast) açma-kapama kurallarıyla** YAML veya CLI üzerinden kontrol edebilmek ve tüm sonuçları `verify_run.py` ile yeniden doğrulayabilmek için tasarlanmış modüldür.

> **Sıralı Ekip Onayı Kuralı:** Bu dalda yalnızca incelenip test edilen **Grup #1 (`aa_chemistry`, 12 özellik)** aktiftir. Diğer aday gruplar ve onaylanmamış ek modüller codebase'te yer almaz.  
> **Grup #1 Detaylı Formüller, Kapsama ve Ablasyon Sonuçları:** [GROUP1_AA_CHEMISTRY_PRESENTATION.md](GROUP1_AA_CHEMISTRY_PRESENTATION.md)

---

## Temel Garantiler

1. **Saf Baseline Eşdeğerliği (`main` `c0b1ec0`):** `--addons-config` ve eklenti bayrakları verilmediğinde (veya `off_baseline` seçildiğinde) `PairedGODecoder` ve eğitim akışı referans `main` commit `c0b1ec0` ile birebir aynı ağırlıkları, ileri geçiş skorlarını ve eğitim adımını üretir.
2. **Sıfır Sessiz Sihir (Strict Fail-Fast Config):**
   - `aux_fusion: off` iken herhangi bir grup/özellik açılırsa anında `ValueError` verir.
   - `aux_fusion: concat | film` iken 0 özellik seçiliyse anında `ValueError` verir.
   - `enabled: off` ile aynı anda alt özellik `on` verilirse veya bilinmeyen bir anahtar yazılırsa anında `ValueError` verir.
   - `score_difference` ile auxiliary özellikler birlikte seçilirse anında `ValueError` verir.
   - YAML ve CLI aynı kuralla çalışır: YAML'da yalnız `delta_charge: on` yazmak grubu otomatik açar; yalnız `aa_chemistry: {enabled: on}` yazmak 12 özelliğin tamamını açar.
3. **Profil-Bağımsız Özellik Eşlemesi & OS-Bağımsız Parmak İzi:**
   - Tekil özellikler açılıp kapatıldığında ortak özelliklerin ham değeri asla değişmez; kayıtlar `(protein_id|mutations|matched_go_id)` anahtarıyla eşlenir.
   - Asset yolları taşınabilir göreli POSIX yolu (`assets/contvar_addons_aux_keyed.npz`) olarak saklanır ve `fingerprint()` yalnızca mantıksal config + dosya içerik SHA-256 hash'ine bağlıdır (Windows/Linux/macOS arasında birebir aynıdır).
4. **Tam Yeniden Üretilebilirlik & Doğrulama:**
   - Z-score `(mean, std)` istatistikleri yalnızca `train` split'inde öğrenilir ve checkpoint'e (`aux_store_state`) kaydedilir.
   - `resolved_addons_config.yaml` doğrudan `load_addon_config()` ile yeniden yüklenebilir ve `contvar_mf.verify_run` kaydedilen skorları birebir doğrular.

---

## Hazır Config Profilleri (`configs/`)

| Profil | Açıklama | Tüm 32 `joint` Koşu (`parallel` + `multiclass`)? |
|---|---|---|
| `off_baseline.yaml` | Her şey `off` — saf decoder referansı (`main c0b1ec0` eşdeğeri) | Evet (32 koşu) |
| `delta_charge_film.yaml` | **Önerilen Tekil Özellik:** Yalnız `delta_charge` (1 özellik) + `Aux-FiLM` | Evet (32 koşu) |
| `aux_only_film.yaml` | **Tam Grup (FiLM):** `aa_chemistry` (12 özellik) + `Aux-FiLM` | Evet (32 koşu) |
| `aux_only_concat.yaml` | **Tam Grup (Concat):** `aa_chemistry` (12 özellik) + residual `concat` | Evet (32 koşu) |

---

## Çalıştırma Örnekleri (`decoder/new_decoder/contvar_decoder_mf_window7/` içinden)

```bat
:: 1) Saf Baseline (32 joint koşu)
python -m contvar_mf.suite --prepared <PREPARED> --v5-bundle <BUNDLE> --seed 42 --out results/s42_baseline

:: 2) Yalnız delta_charge + Aux-FiLM (32 joint koşu)
python -m contvar_mf.suite --prepared <PREPARED> --v5-bundle <BUNDLE> --seed 42 --out results/s42_delta_charge ^
  --addons-config delta_charge_film

:: 3) Tüm 12 aa_chemistry + Aux-FiLM (veya CLI ile tekil özellik açma/kapama)
python -m contvar_mf.suite --prepared <PREPARED> --v5-bundle <BUNDLE> --seed 42 --out results/s42_aachem_film ^
  --addons-config aux_only_film --aux-feature delta_polarity=off

:: 4) Bağımsız doğrulama
python -m contvar_mf.verify_run --prepared <PREPARED> --v5-bundle <BUNDLE> --results results/s42_delta_charge
```

---

## Test Komutu (Repo Kökünden)

```bat
set PYTHONPATH=decoder\new_decoder\contvar_decoder_mf_window7;decoder
.\.venv\Scripts\python.exe -m pytest decoder\new_decoder\contvar_decoder_mf_window7\tests decoder\contvar_addons\tests -v
```
