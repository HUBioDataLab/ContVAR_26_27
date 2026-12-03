# ContVAR Modüler Eklenti Sistemi — Ekip Kullanım Kılavuzu (`user_manual_nihat.md`)

Bu kılavuz, projedeki eklenti sistemini **ekip arkadaşlarının**:
1. Her modülün ve her bir yardımcı özelliğin **tam olarak ne olduğunu** anlaması,
2. Mevcut `contvar_decoder_mf_window7` deneylerinde **config + terminal komutuyla** istediğini `on`/`off` yapabilmesi,
3. **Kendi yazdığı yeni veya eski bir decoder koduna** (`model.py` + `train.py`) sadece **4–6 satır** ekleyerek bu sistemin tamamını bağlayabilmesi

için adım adım hazırlanmıştır.

---

## BÖLÜM 1 — Bu Sistem Neden Kuruldu ve Nasıl Çalışır?

Önceki aşamalarda yapılan 200+ deney gösterdi ki:
- Yalnızca daha derin/karmaşık sinir ağı kurmak tek başına performansı artırmıyor.
- Performansı ve kalibrasyonu asıl sıçratan şey **biyofiziksel/evrimsel/3D yardımcı özellikler**, **fiziksel simetri kuralları (`WT↔VAR`, `WT=WT`)**, **MF GO ontoloji hiyerarşisi (`GO-DAG`)**, **val-only olasılık kalibrasyonu** ve **farklı modellerin geç birleşimi (`Late Fusion`)**.

Bu eklenti kütüphanesi (`decoder/contvar_addons/`) şu iki prensiple tasarlandı:
1. **Mevcut decoder mimarisine dokunmaz:** Eklentiler kapalıyken (`off_baseline.yaml` veya bayraksız çalıştırma) mevcut `PairedGODecoder` bit-bit aynı çalışır.
2. **Her şey iki katmanda aç-kapa (`on`/`off`):**
   - **YAML config dosyası:** Hangi modüllerin ve 43 yardımcı özellikten hangilerinin `on`/`off` olduğunu satır satır tutar.
   - **Terminal (CLI) bayrakları:** Dosyayı bozmadan o anki deney için istediğin modülü, grubu veya tek bir özelliği anlık olarak açıp kapatır (override).
   - Her koşunun çıktı klasörüne otomatik olarak `resolved_addons_config.yaml` kaydedilir; haftalar sonra bile o skorda tam hangi özelliklerin açık olduğu bellidir.

---

## BÖLÜM 2 — Neyin Ne Olduğu: Tüm Modüller ve 43 Özellik Sözlüğü

### 2.1) Mimari & Eğitim Modülleri (`modules` ve `losses`)

| Config Anahtarı | Seçenekler | Tam Olarak Ne Yapar? | Ne Zaman Açılmalı? |
|---|---|---|---|
| `modules.aux_fusion` | `off` \| `concat` \| `film` \| `dual_film` | Seçili `on` yardımcı özellikleri decoder'ın gizli katmanına (`h`) enjekte eder. `film` (`Aux-FiLM`), `(1 + γ) · h + β` formülüyle gizli temsili ölçekler; `concat` vektörü gizli katmana ekler. | Yardımcı özellikler kullanılacaksa **`film`** önerilir. |
| `modules.go_dag_gnn` | `on` \| `off` | Resmi 14.001 düğümlü Moleküler Fonksiyon Gene Ontology grafında (`is_a` / `part_of` kenarları) 2 katmanlı çift-yönlü Residual GNN çalıştırır (saf PyTorch, PyG gerektirmez). Bol verili üst GO terimlerinden nadir/görülmemiş alt GO terimlerine bilgi aktarır. | Nadir ve görülmemiş GO terimlerini güçlendirmek için **`on`** önerilir. |
| `modules.pubmedbert_gate` | `on` \| `off` | GO terimlerinin biyomedikal metin tanımlarının (PubMedBERT 768-d) vektörünü sıfırdan açılan öğrenilebilir kapıyla (`tanh(gate)`) GO temsiline ekler. Sıfırdan başladığı için sık GO'lara gürültü katmaz. | Görülmemiş GO'larda ek semantik bilgi test ederken `on` yapabilirsin. |
| `modules.window_addon` | `off` \| `x6_center_ctx` | Mutasyon merkez pozisyonundaki farkı (`w_var[3] - w_wt[3]`) + 7-kalıntı pencere üzerinde GO sorgulu çapraz-dikkati (Multi-Head Attention) gizli vektöre artıksal (residual) olarak ekler. | `none`/`mean` pencere kullanan modellerde ekstra merkez bağlamı denemek için. |
| `modules.head_addon` | `off` \| `x2_magdir` \| `cosine` | Decoder'ın varsayılan son katmanı yerine opsiyonel başlık takar: `x2_magdir` önce *etki var mı?*, sonra *LOF mu GOF mu?* diye iki aşamalı karar verir; `cosine` çoğunluk sınıfı ağırlık-norm yanlılığını kaldırır. | Ensemble çeşitliliği veya alternatif karar başlığı testlerinde. |
| `losses.reverse_consistency` | `on` \| `off` | Aynı ağı ters mutasyonla (`VAR → WT`) da çalıştırıp `LOF ↔ GOF` olasılıklarının yer değiştirmesini KL kaybıyla zorlar (`lambda_reverse`). | Fiziksel yön tutarlılığı ve kalibrasyon için **`on`** önerilir. |
| `losses.identity_neutral` | `on` \| `off` | Aynı ağı mutasyonsuz (`WT → WT`) çalıştırıp mutlaka `NEUTRAL` tahmin etmesini zorlar (`lambda_identity`). | Aşırı güvenli yanlış LOF tahminlerini önlemek için **`on`** önerilir. |
| `losses.class_weights` | `on` \| `off` | Yalnız eğitim seti sınıf sayılarından ters-kök ağırlığı (`power=0.5`) hesaplar; nadir GOF (%6.6) sınıfının ezilmesini önler. | Dengesiz LOF/GOF/NEU verisinde **`on`** önerilir. |
| `losses.label_smoothing` | `0.0` .. `0.2` | Hedef etiketleri yumuşatarak aşırı güveni (overconfidence) azaltır (önerilen: `0.05`). | Aşırı güveni azaltmak için `0.05`. |
| `losses.type` | `ce` \| `focal` \| `logit_adjusted` | Ana sınıflandırma kaybı: standart Cross-Entropy (`ce`), zor örneklere odaklanan `focal`, veya eğitim sınıf öncüllerine göre logit kaydıran `logit_adjusted`. | Genellikle `ce` + `class_weights` en kararlısıdır. |
| `losses.mixup` | `on` \| `off` | Eğitim batch'lerinde girdi tensörlerini rastgele oranla harmanlar (veri artırma). | Düzenlileştirme/çeşitlilik deneylerinde opsiyonel. |
| `losses.ema` | `on` \| `off` | Model ağırlıklarının üstel hareketli ortalamasını (`decay=0.992`) tutar; validation'ı daha kararlı ağırlıklarla ölçer. | Gürültülü seed varyansını düşürmek için opsiyonel. |
| `evaluation.temperature_scaling` | `on` \| `off` | Yalnız **validation** setinde NLL'i minimize eden tek bir skaler sıcaklık $T > 0$ bulur; test olasılıklarını `softmax(z / T)` ile kalibre eder (sıfır test sızıntısı). | Güvenilir olasılık ve Late Fusion için **`on`** önerilir. |
| `evaluation.diagnostics` | `on` \| `off` | `ECE`, `Brier`, `NLL`, `Confidence Gap`, `GOF/NEU AUPRC`, `Common/Rare/Unseen GO`, `Clean_Common_GO` ve `Multi-GO Kör Oranı` raporlarını JSON olarak yazar. | Her ciddi deneyde **`on`** önerilir. |

---

### 2.2) 6 Grup ve 43 Auxiliary Özelliğin Özeti (`aux_features`)

> **ÖNEMLİ — Ayrıntılı Teknik Referans, Formüller ve Concern'ler:**  
> Her bir özelliğin **birebir matematiksel formülü, kaynak script satırları, `first1022` (`n = 39.784`) üzerinde ölçülmüş gerçek dağılımları (`NonZero%`, `Min`, `Medyan`, `Ort`, `Max`), eksik veri davranışı ve dürüst risk/sızıntı analizi** için ayrı teknik belgeye bak: **[AUX_FEATURES_REFERENCE.md](AUX_FEATURES_REFERENCE.md)**  
> Ham veriden yeniden üretim script'leri ise **[feature_builders/](feature_builders/README.md)** klasöründedir.

Her grubun başında `enabled: on/off` ana anahtarı, altında ise her özelliğin kendi `on/off` anahtarı vardır. Kapsama özeti (`first1022` MF): `biophysical` **%100**, `esm2_evolutionary` **%100**, `alphafold_3d` **%65.1**, `proteinmpnn_ddg` **%65.1**, `uniprot_3d_domain_go` **%90.6**, `detango` **%65.1** (yalnız train'de fit).

1. **`biophysical` (15 özellik — dış dosya gerektirmez, mutasyon dizisinden anında hesaplanır):**
   - `grantham_dist`: WT→MUT kimyasal uzaklığı (Grantham 1974).
   - `blosum62`: Evrimsel ikame skoru.
   - `delta_charge`, `abs_delta_charge`: Elektrik yükü değişimi ve mutlak değeri.
   - `delta_hydro`, `abs_delta_hydro`: Kyte-Doolittle hidrofobisite değişimi ve mutlak değeri.
   - `delta_volume`, `abs_delta_volume`: Yan zincir hacim değişimi ve mutlak değeri.
   - `delta_polarity`: Polarite değişimi.
   - `is_pro_gly_change`: Prolin/Glisin yapısal kırılma işareti (`0/1`).
   - `is_aromatic_change`: Aromatik halka (`F/W/Y`) değişim işareti (`0/1`).
   - `is_cys_change`: Sistein (`C`, disülfit riski) değişim işareti (`0/1`).
   - `rel_position`: Mutasyonun protein içindeki göreli pozisyonu.
   - `is_alanine`: Alanin taraması (`X→A`) işareti.
   - `log_n_mutations`: Kombinatoryal (çoklu) mutasyon yoğunluğu (`log(1 + k)`).
2. **`esm2_evolutionary` (3 özellik):**
   - `esm2_llr_mean`, `esm2_llr_min`: Hazır ESM-2 650M maskeli kenar log-olasılık oranı (evrimsel nadirlik).
   - `esm2_wt_entropy`: WT pozisyonundaki evrimsel çeşitlilik belirsizliği.
3. **`alphafold_3d` (6 özellik):**
   - `af_plddt`, `af_plddt_win7`: Mutasyon pozisyonunun ve 7-kalıntı penceresinin AlphaFold 3D güven skoru.
   - `af_rsa_proxy_10A`: 10 Å yarıçapta yüzey/çekirdek açıklığı.
   - `af_cn_14A`, `cn_8A_core`: 14 Å ve 8 Å 3D komşu temas yoğunluğu (çekirdek gömülülüğü).
   - `has_af_struct`: Bu protein için AlphaFold 3D yapısı mevcut mu (`0/1`).
4. **`proteinmpnn_ddg` (3 özellik):**
   - `mpnn_ddg_mean`, `mpnn_ddg_min`: Resmi `ProteinMPNN` 3D ters-katlanma kararlılık değişimi ($\Delta\Delta G$).
   - `mpnn_entropy`: 3D omurga pozisyonunun termodinamik belirsizliği.
5. **`uniprot_3d_domain_go` (12 özellik — *Mutagenesis* alanları kesinlikle hariç, sıfır sızıntı):**
   - `in_act_site`, `in_binding_site`, `in_site`, `in_domain`, `in_region`, `in_disulfide`, `in_ptm`: Mutasyonun doğrudan UniProt fonksiyonel bölgelerine isabet edip etmediği (`0/1`).
   - `prox1d_func_site`: En yakın aktif/bağlanma bölgesine 1D dizi yakınlığı.
   - `prox3d_func_site`, `prox3d_ptm`: En yakın aktif/bağlanma bölgesine ve PTM noktasına **3D Ångström** yakınlığı (`exp(-d/8)`).
   - `domain_go_sim`, `domain_go_rel`: Mutasyonun düştüğü protein domain'inin tanımı ile sorgulanan GO terimi arasındaki PubMedBERT benzerliği ve proteinin diğer domain'lerine göre göreli özgüllüğü (Multi-GO etiket çatışmasını kırar).
6. **`detango` (4 özellik — statik saklanmaz; her koşuda YALNIZ eğitim setinde Ridge ile fit edilir):**
   - `detango_func_resid`, `detango_abs_resid`: Evrimsel korunmadan (`esm2_llr`) 3D kararlılık etkisinin ($\Delta\Delta G$) çıkarılmasıyla kalan *saf fonksiyonel artık*.
   - `func_esm_sbi`: Evrimsel korunmuş AMA katlanma kararlı bölge skoru (GOF / aktif bölge).
   - `func_esm_destab`: Evrimsel korunmuş VE katlanma bozucu bölge skoru (LOF).

---

## BÖLÜM 3 — YAML Config Dosyası Nasıl Düzenlenir?

Hazır şablonlar `decoder/contvar_addons/configs/` içindedir:
- `off_baseline.yaml` → Her şey kapalı (saf decoder).
- `fast_offline_biophys.yaml` → Sadece 15 biyofiziksel özellik + Simetri + Val-TS (hiçbir dış dosya gerektirmez).
- `bio_recommended.yaml` → **Önerilen ana profil** (39 aux + `Aux-FiLM` + `GO-DAG` + Simetri + Val-TS).
- `full_opt123.yaml` → Tam 43 aux (`DETANGO` dahil) + `GO-DAG` + `PubMedBERT` + `X6` + EMA + Val-TS.

### Örnek: Sadece 1 AlphaFold Özelliğini Kapatmak İstiyorsun
1. `bio_recommended.yaml` dosyasını kopyalayıp örn. `my_exp.yaml` diye kaydet (veya doğrudan terminal bayrağı kullan).
2. Dosyada ilgili satırı `on` → `off` yap:
   ```yaml
   aux_features:
     alphafold_3d:
       enabled: on
       af_plddt: on
       af_plddt_win7: on
       af_rsa_proxy_10A: off   # <-- Sadece bunu kapattın! Sistem boyutu 39 -> 38 olarak otomatik ayarlar.
       af_cn_14A: on
       cn_8A_core: on
       has_af_struct: on
   ```
3. Tüm AlphaFold grubunu tek seferde kapatmak istersen sadece grubun üstündeki `enabled: off` yazman yeterli (alttaki 6 özelliği tek tek kapatmaya gerek yok!).
4. Yanlış bir özellik adı yazarsan (ör. `af_pldt`) sistem sessizce devam etmez, **0. saniyede** hangi satırda yazım hatası olduğunu söyler.

---

## BÖLÜM 4 — Mevcut `contvar_decoder_mf_window7` Deneylerinde Komutlar

Çalışma dizini: `decoder/new_decoder/contvar_decoder_mf_window7/`

```bat
:: 1) Saf decoder (eklenti yok — eski komutla birebir aynı)
python -m contvar_mf.suite --prepared <PREPARED> --v5-bundle <BUNDLE> --seed 42 --out results/pure_s42

:: 2) Önerilen biyolojik-kısıtlı profil
python -m contvar_mf.suite --prepared <PREPARED> --v5-bundle <BUNDLE> --seed 42 --out results/bio_s42 ^
  --addons-config bio_recommended

:: 3) Kendi düzenlediğin YAML dosyasıyla çalıştırma
python -m contvar_mf.suite --prepared <PREPARED> --v5-bundle <BUNDLE> --seed 42 --out results/my_exp_s42 ^
  --addons-config C:\yol\my_exp.yaml

:: 4) Dosya düzenlemeden terminalden anlık aç-kapa (CLI Override)
python -m contvar_mf.suite --prepared <PREPARED> --v5-bundle <BUNDLE> --seed 42 --out results/no_af_s42 ^
  --addons-config bio_recommended --aux-group alphafold_3d=off --go-dag on --symmetry on

:: 5) Sadece tekil bir özelliği terminalden kapatma + X2 MagDir başlığını açma
python -m contvar_mf.suite --prepared <PREPARED> --v5-bundle <BUNDLE> --seed 42 --out results/x2_test ^
  --addons-config bio_recommended --aux-feature af_rsa_proxy_10A=off --head-addon x2_magdir

:: 6) Eğitilmiş birden fazla run'ı Calibrated Late Fusion (1/N) + HistGBDT Hibrit (75/25) ile birleştirme
python -m contvar_addons.fusion ^
  --runs results/bio_s42/cond1 results/bio_s42/cond2 results/x2_test/cond1 ^
  --train-tsv <PREPARED>/v5/hard_train.tsv ^
  --val-tsv   <PREPARED>/v5/hard_val.tsv ^
  --test-tsv  <PREPARED>/v5/hard_test.tsv ^
  --go-anc2vec <PREPARED>/go_terms_embeddings_anc2vec.npz ^
  --hybrid on --alpha 0.25 ^
  --out results/late_fusion_hybrid.json
```

---

## BÖLÜM 5 — Kendi Decoder Koduna Satır Satır Nasıl Eklersin?

Ekipten biri kendi yepyeni decoder'ını (`MyDecoder`) yazdığında tüm bu 43 özelliği, `Aux-FiLM`'i, `GO-DAG`'ı, `PubMedBERT`'i, `Simetri`'yi ve `Val-TS`'yi koduna **sadece 4 blokta** takabilir. Aşağıda her satırın tam olarak ne işe yaradığı gösterilmiştir.

### Adım 1 — CLI ve Config Yükleme (senin `train.py` dosyanın başına)
```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # decoder/ klasörünü import yoluna ekler

from contvar_addons import (
    add_addon_cli_args,        # --addons-config, --aux-film, --go-dag vb. bayrakları ekler
    addon_config_from_args,    # Gelen bayrak + YAML dosyasını birleştirip doğrular
    AuxFeatureStore,           # Seçili on/off aux özelliklerini sızıntısız hazırlar
    AddonKit,                  # Model içine takılan 4-satırlık eklenti kutusu
    extract_anc2vec_lookup,    # GO-DAG başlangıcı için Anc2Vec tablosunu okur
    compute_class_weights,     # Train etiketlerinden sınıf ağırlığı/öncül üretir
    build_signed_aux_mask,     # Ters mutasyonda işaret değiştiren aux maskesini üretir
    compute_total_loss,        # CE/Focal + Reverse + Identity + Mixup kaybını hesaplar
    fit_temperature,           # Yalnız val logitlerinden T > 0 bulur
    apply_temperature,         # Test logitlerini softmax(z / T) ile kalibre eder
    evaluate_full_diagnostics, # ECE, Brier, Conf Gap, Rare/Unseen GO, Multi-GO raporu
)

# 1. ArgumentParser'ına tek satırla tüm aç-kapa bayraklarını ekle:
add_addon_cli_args(parser)
args = parser.parse_args()

# 2. Config'i yükle (bayrak verilmediyse None döner -> eklentisiz saf çalışma):
addon_cfg = addon_config_from_args(args)
```

### Adım 2 — Veri Hazırlama (Sıfır Sızıntı: `fit_transform_train` yalnız train'de!)
```python
aux_store = AuxFeatureStore(addon_cfg)
aux_train = aux_store.fit_transform_train(train_df)  # [N_train, aux_dim] — DETANGO + z-score YALNIZ train'de fit!
aux_val   = aux_store.transform(val_df)              # [N_val,   aux_dim] — train istatistikleriyle dönüştürür
aux_test  = aux_store.transform(test_df)             # [N_test,  aux_dim] — sıfır test sızıntısı!
```

### Adım 3 — Kendi `model.py` Dosyana 4 Satır Ekleme
```python
class MyCustomDecoder(nn.Module):
    def __init__(self, hidden_dim=128, go_dim=200, addon_cfg=None, anc2vec_table=None):
        super().__init__()
        # ... kendi katmanların ...
        # SATIR A: AddonKit oluştur (config yoksa None -> sıfır ek parametre)
        self.addon_kit = (
            AddonKit(addon_cfg, hidden_dim=hidden_dim, go_dim=go_dim,
                     anc2vec_lookup=extract_anc2vec_lookup(anc2vec_table))
            if (addon_cfg is not None and addon_cfg.uses_model_addons()) else None
        )

    def forward(self, wt, var, go, wt_window=None, var_window=None,
                wt_mask=None, var_mask=None, aux=None, go_ids=None):
        # SATIR B: GO vektörünü GO-DAG ve/veya PubMedBERT ile zenginleştir (kapalıysa no-op!)
        if self.addon_kit is not None:
            go = self.addon_kit.enrich_go(go, go_ids=go_ids)

        # ... kendi encoder/attention/fusion katmanların -> gizli vektör h [B, hidden_dim] ...
        h = self.my_fusion_layers(wt, var, go)

        # SATIR C: Aux-FiLM (veya concat) + opsiyonel X6 pencere eklentisini h'ye uygula (kapalıysa no-op!)
        if self.addon_kit is not None:
            h = self.addon_kit.apply_aux(h, aux, go=go)
            h = self.addon_kit.apply_window(h, wt_window, var_window, wt_mask, var_mask, go)

        logits = self.my_classifier(h)

        # SATIR D: Opsiyonel X2 MagDir / Cosine başlığı açıksa uygula (kapalıysa default logits döner!)
        if self.addon_kit is not None:
            logits = self.addon_kit.apply_head(h, logits)

        return {"logits": logits, "scores": logits.softmax(-1), "prediction": logits.argmax(1)}
```

#### Her Satır Tam Ne İşe Yarar? (Hızlı Tablo)
| Satır | Görevi | Modül `off` ise ne olur? |
|---|---|---|
| **SATIR A (`AddonKit(...)`)** | YAML'da `on` olan modülleri dinamik boyutla (`aux_dim`) otomatik kurar. | Hiç ekstra parametre eklenmez (`None`). |
| **SATIR B (`enrich_go`)** | `go_dag_gnn` ve/veya `pubmedbert_gate` açıksa `go` `[B, 200]` vektörünü günceller. | `go` vektörünü dokunmadan geri döndürür. |
| **SATIR C (`apply_aux` / `apply_window`)** | Seçili `on` aux özelliklerini `Aux-FiLM` `(1+γ)·h + β` ile `h`'ye işler; `x6_center_ctx` açıksa merkez farkı ekler. | `h` vektörünü dokunmadan geri döndürür. |
| **SATIR D (`apply_head`)** | `x2_magdir` veya `cosine` başlığı açıksa yeni 3-sınıflı logit üretir. | Senin kendi `logits` çıktını aynen döndürür. |

### Adım 4 — Eğitim Döngüsünde Kayıp ve Val-Only Kalibrasyon (2 Satır)
```python
# Eğitim başında (bir kez):
cw, priors = compute_class_weights(train_labels, power=addon_cfg.losses["class_weight_power"])
sign_mask  = build_signed_aux_mask(addon_cfg.active_aux_features(), device)

# Her batch'te (eski loss = F.cross_entropy(...) yerine):
loss, out = compute_total_loss(
    model, batch_inputs, labels, addon_cfg,
    class_weights=cw, class_priors=priors, signed_aux_mask=sign_mask,
)

# Eğitim bitince (test etiketine HİÇ dokunmadan val-only kalibrasyon + tam rapor):
T = fit_temperature(val_logits, val_labels)
test_probs_cal = apply_temperature(test_logits, T)
report = evaluate_full_diagnostics(
    test_probs_cal, test_labels, test_df,
    train_frame=train_df, raw_probs=softmax_np(test_logits), temperature=T,
)
```

---

## BÖLÜM 6 — Sık Karşılaşılan Sorular & Sorun Giderme

1. **`Unknown config key` veya `Unknown aux feature` hatası alıyorum:**
   - Config dosyasında veya `--aux-feature` bayrağında yazım hatası vardır. Sistem sessizce geçmek yerine anında uyarır; doğru adlar için `configs/off_baseline.yaml` dosyasına bak.
2. **Mevcut `contvar_mf` testlerim bozulur mu?**
   - Hayır. `--addons-config` ve eklenti bayrakları verilmediğinde `PairedGODecoder`, `fit()`, `evaluate()` ve `plan.json` eski sürümlerle bit-bit aynıdır (`32/32 pytest` geçer).
3. **`parallel` (2 logitli) başlık ile `reverse_consistency` çalışır mı?**
   - Simetri kayıpları (`reverse_consistency`, `identity_neutral`) 3-sınıflı `(LOF, GOF, NEUTRAL)` olasılık vektörü gerektirir; bu nedenle `multiclass` başlıkta (veya `--head-addon x2_magdir`/`cosine` ile) devreye girer, 2-logitli `parallel` başlıkta güvenle atlanır.
4. **Sıfır veri sızıntısı (Zero Leakage) nasıl garanti altına alınır?**
   - UniProt özelliklerinden `Mutagenesis` alanı çıkarılmıştır.
   - `DETANGO` Ridge regresyonu ve tüm aux z-score ortalama/standart sapması **yalnız train** split'inde fit edilir.
   - `Temperature Scaling` ($T > 0$) ve `Late Fusion` sıcaklıkları **yalnız validation** setinde fit edilir.
   - `HistGBDT` için `Anc2Vec PCA-32` **yalnız train** split'inde fit edilir.
