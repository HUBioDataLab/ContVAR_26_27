# ContVAR Modular Addons (`decoder/contvar_addons/`)

Ekipçe tüm decoder deneylerinde **kod kopyalamadan**, tek bir standart **YAML config + CLI aç-kapa (`on`/`off`)** sistemiyle biyolojik kısıtları, 43 yardımcı özelliği, GO ontoloji grafını (`MF GO-DAG`), `PubMedBERT` tanım kapısını, ek başlıkları (`X6`, `X2`), val-only kalibrasyonu ve `Late Fusion / HistGBDT` hibritini takıp çıkarabilen ortak modüler eklenti kütüphanesidir.

> **Detaylı sıfırdan anlatım ve satır-satır kod entegrasyonu için:** [user_manual_nihat.md](user_manual_nihat.md)  
> **43 auxiliary özelliğin birebir formülleri, gerçek `first1022` dağılımları, kapsama yüzdeleri ve bilinen sorunları (concerns) için:** [AUX_FEATURES_REFERENCE.md](AUX_FEATURES_REFERENCE.md)

---

## Temel Garanti (Geriye Tam Uyumluluk)
- Mevcut `contvar_decoder_mf_window7` mimarisine ve varsayılan davranışına **hiç dokunulmaz**.
- `--addons-config` ve eklenti bayrakları verilmediğinde (veya `off_baseline.yaml` seçildiğinde) tüm saf decoder deneyleri ve mevcut `32/32 pytest` testleri **bit-bit eskisi gibi** çalışır.
- Gerekli ön-hesaplanmış asset'ler (`assets/*.npz`, ~22 MB toplam) Git'te hazırdır — `git pull` sonrası **ek indirme gerekmez**.

---

## Klasör Haritası

| Dosya / Klasör | Görevi |
|---|---|
| `configs/off_baseline.yaml` | Tüm eklentiler `off` (saf decoder referansı) |
| `configs/fast_offline_biophys.yaml` | 0 dış dosya: yalnız 15 biyofiziksel özellik + Simetri + Val-TS |
| `configs/bio_recommended.yaml` | **Önerilen ana profil:** 39 Aux (`DETANGO off`) + `Aux-FiLM` + `GO-DAG` + Simetri + Val-TS |
| `configs/full_opt123.yaml` | Tam 43 Aux (`DETANGO on`) + `GO-DAG` + `PubMedBERT` + `X6` + Simetri + EMA + Val-TS |
| `assets/contvar_addons_aux_keyed.npz` | `(protein_id\|mutations\|matched_go_id)` anahtarlı 39 split-bağımsız özellik (V5 & `first1022` %100 kapsama) |
| `assets/mf_go_dag.npz` | Resmi 14.001 düğümlü Moleküler Fonksiyon GO-DAG grafı |
| `assets/go_terms_pubmedbert_mf.npz` | 14.001 MF GO teriminin `float16` PubMedBERT tanım vektörleri |
| `config.py` | YAML/JSON yükleyici, katı doğrulayıcı, CLI override, `resolved_addons_config.yaml` kaydı |
| `aux_store.py` | Grup + tekil `on`/`off` dinamik özellik seçici, train-only `DETANGO` & z-score standardizasyon |
| `modules.py` | `AddonKit` (4 satırlık tak-çıkar arayüz), `AuxFiLMInjector`, saf PyTorch `MFGoDagEncoder`, `PubMedBERTGate`, `X6`, `X2`, `CosineHead` |
| `losses.py` | `reverse_consistency`, `identity_neutral`, `class_weights`, `label_smoothing`, `focal`, `logit_adjusted`, `mixup`, `ModelEMA` |
| `calibration.py` & `diagnostics.py` | Val-only Temperature Scaling ($T>0$), `ECE`, `Brier`, `NLL`, `Conf Gap`, `Common/Rare/Unseen GO`, `Multi-GO Kör Oranı` |
| `fusion.py` | Eğitilmiş run klasörlerini val-only kalibreli `1/N Late Fusion` + `HistGBDT` (`75/25` veya `val_tuned`) hibrit ile birleştiren CLI |
| `build_assets.py` | `assets/*.npz` dosyalarını ham cache'lerden yeniden üretme script'i |
| `feature_builders/` | Tüm 43 auxiliary özelliğin, MF GO-DAG'ın ve PubMedBERT GO vektörlerinin ham veriden nasıl üretildiğini gösteren kaynak script'ler (`prepare_*.py`) ve kapsama/sınır belgesi |
| `tests/test_addons.py` | Tüm eklentiler, dinamik `on`/`off`, sızıntısızlık ve `contvar_mf` entegrasyonu için `pytest` paketi |

---

## Hızlı Komut Örnekleri

### 1) Mevcut `contvar_mf.suite` ile Aç-Kapa Çalıştırma
```bat
:: Saf decoder (her şey kapalı — mevcut komutla birebir aynı)
python -m contvar_mf.suite --prepared <PREPARED_DIR> --v5-bundle <BUNDLE_DIR> --seed 42

:: Önerilen biyolojik-kısıtlı profil (39 Aux-FiLM + GO-DAG + Simetri + Val-TS)
python -m contvar_mf.suite --prepared <PREPARED_DIR> --v5-bundle <BUNDLE_DIR> --seed 42 --addons-config bio_recommended

:: Ablasyon: Önerilen profilden sadece AlphaFold grubunu ve GO-DAG'ı kapat
python -m contvar_mf.suite --prepared <PREPARED_DIR> --v5-bundle <BUNDLE_DIR> --seed 42 ^
  --addons-config bio_recommended --aux-group alphafold_3d=off --go-dag off

:: Tekil özellik ablasyonu: Sadece af_rsa_proxy_10A özelliğini kapat
python -m contvar_mf.suite --prepared <PREPARED_DIR> --v5-bundle <BUNDLE_DIR> --seed 42 ^
  --addons-config bio_recommended --aux-feature af_rsa_proxy_10A=off
```

### 2) Eğitilmiş Run'ları `Late Fusion (1/N)` + `HistGBDT` Hibrit ile Birleştirme
```bat
python -m contvar_addons.fusion ^
  --runs runs/model1 runs/model2 runs/model3 ^
  --train-tsv prepared/v5/hard_train.tsv ^
  --val-tsv   prepared/v5/hard_val.tsv ^
  --test-tsv  prepared/v5/hard_test.tsv ^
  --go-anc2vec prepared/go_terms_embeddings_anc2vec.npz ^
  --hybrid on --alpha 0.25 ^
  --out results/fusion_hybrid.json
```

### 3) Testleri Çalıştırma
```bat
:: Yeni eklenti testleri
pytest decoder/contvar_addons/tests -q

:: Mevcut contvar_mf testleri (geriye uyumluluk doğrulaması)
pytest decoder/new_decoder/contvar_decoder_mf_window7/tests -q
```
