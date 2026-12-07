# ContVAR MF decoder

Güncel GO-conditioned decoder paketi `decoder/contvar_mf/`. Bu paket hem ilk
old/full window‑7 veri akışını hem de V5 encoder paketini destekler.
Baseline karşılaştırmaları `decoder/phase_3_variant_decoder/` altında çalışır.

## Ortam ve hızlı kontrol

Komutları repo kökünden çalıştırın. Aşağıdaki kurulum, orijinal Windows ortamındaki
Python 3.14 ve CUDA 12.8 bağımlılıklarını kullanır. CPU veya başka bir platform
için o ortama uygun PyTorch kurulumu kullanılır.

```powershell
py -3.14 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r decoder/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
& $python -m pytest decoder/tests -q
```

Testler veri paketi gerektirmez. Windows’ta çevrimdışı çalıştırmak için
`& $python -I -S -X utf8 decoder/offline_run.py` sonrasında aşağıdaki modül adı
ve argümanları kullanılabilir. Örneğin `decoder.contvar_mf.suite --help`.

## V5 encoder paketiyle yeni deney

`$bundle` klasörüne orijinal `Drive_V5_Local_Window_ve_Combinatorial-*.zip`
arşivlerini ve iki encoder’a ait çıkarılmış `phase3_seq_phase1_window*.h5`
dosyasını koyun. Kod window dosyalarını H5 metadata’sından ayırır.
`$ontology` ile kullanılan GO Basic sürümünün OBO veya JSON dosyasını verin.
Doğru encoder paketi için `--bundle` ve `--v5-bundle` aynı dizini göstermeli.

```powershell
$bundle = "data/decoder/v5_bundle"
$ontology = "data/decoder/ontology/go-basic.obo"
$prepared = "data/decoder/v5_mf_window7"
$results = "data/decoder/v5_mf_window7_seed42"

& $python -m decoder.contvar_mf.v5 --bundle $bundle --ontology $ontology --out $prepared
& $python -m decoder.contvar_mf.suite --v5-bundle $bundle --prepared $prepared --out $results --seed 42 --device cpu
& $python -m decoder.contvar_mf.report --results $results
& $python -m decoder.contvar_mf.verify_run --prepared $prepared --results $results --v5-bundle $bundle --seed 42
```

Suite önce 48 koşuyu eğitir ve validation Macro-F1 ile checkpoint’leri
kilitler. Ardından test tahminlerini, `summary.json`, `all_runs.csv` ve
eşleştirilmiş encoder karşılaştırmalarını üretir. `report` özeti, `verify_run`
ise `final_qa.json` dosyasını aynı koşu dizinine yazar. QA kaydı doğrulanan
plan, sonuç özeti ve hazırlık manifestinin SHA‑256 değerlerini taşır.

`--out` atlandığında V5 sonucu hazırlanan dizinin yanına `_seed<seed>` ekiyle
yazılır. Üç seed birleştirmesi için 42, 43 ve 44 numaralı doğrulanmış CPU
koşuları gerekir. Yukarıdaki dizin adlarıyla
`python -m decoder.contvar_mf.three_seed_report` sonucu
`data/decoder/v5_three_seed/` altına yazar. Özel koşu dizinleri için
`--seed42`, `--seed43` ve `--seed44` kullanılabilir. Rapor toplam koşu sayısını
girdilerden hesaplar. Koşu kökeni ve sayısal örtüşme kaydı eklemek için isteğe
bağlı `--evidence` dosyasının biçimi [doğrulama belgesinde](../docs/DECODER_DOGRULAMA_DUZELTMELERI.md).

## Old/full window‑7 akışı

Varsayılan kaynak `data/New_Decoder_Data_with_local_Context/` altında
`prepared_old_subset_without_1499_proteins`, `prepared_full_all_proteins`,
orijinal 33 konumlu window, global/local ve GO embedding’leri ile sekans sözlüğü
bulunur. Varsayılan ontoloji ve kaynak kaydı için [ontoloji açıklamasına](ontology/README.md)
bakın. Yerel kaynak dizinini `--data` ile açıkça verebilirsiniz.

```powershell
& $python -m decoder.contvar_mf.prepare
& $python -m decoder.contvar_mf.suite --device cpu
& $python -m decoder.contvar_mf.report
& $python -m decoder.contvar_mf.verify_run
```

Hazırlanan verinin varsayılan yolu `data/decoder/prepared/`. Seed 42
sonuçları `data/decoder/results/seed42/`, raporları onun `reports/` altına
yazılır. Özel rapor konumu için `report --out` ve `verify_run --reports` aynı
dizini göstermeli.

Windows’ta `./decoder/run_all.ps1 -Device cpu` old/full akışını test, eğitim,
rapor, doğrulama ve paketleme dahil yürütür. `-Stage` ile
`prepare`, `check`, `fit`, `evaluate`, `report`, `verify` veya `package`
aşaması seçilebilir. Paket, varsayılan doğrulanmış sonucu
`data/decoder/deliverables/` altına ZIP olarak yazar. `package` adımı old/full
planı, ona ait QA kaydını ve eşleşen hazırlık manifestini gerektirir. Eski QA
kayıtlarını ilgili koşuyla `verify` adımını çalıştırarak yenileyebilirsiniz.
Özel rapor dizini kullanıldıysa `verify_run --reports` ile kaydedilen dosyalar
ZIP’in `reports/` bölümüne girer. Hazırlıkta başka konumdan bir ontoloji
kullanıldıysa `python -m decoder.package_run --ontology <yol>` ile onun
JSON dosyasını seçebilirsiniz. Ayrıntılar
[doğrulama belgesinde](../docs/DECODER_DOGRULAMA_DUZELTMELERI.md).

## Eski deneylere erişim

| Sürüm | Git referansı |
|---|---|
| İlk penceresiz GO-conditioned decoder ve `predict.py` | `0465ce1` |
| Mean-window V1 devir paketi ve ilk old/full window‑7 koşusunun tam kayıtları | `1819ebf` |
| PR #3 ile birleştirilen eski dizin yapısındaki V5 kodu | `ae5d406` |

`git show 1819ebf:decoder/new_decoder/contvar_decoder_mf_window7/README.md`
ilk old/full çalışmasının komutlarını gösterir. Önceki bir koşunun
doğrulaması veya `--resume` işlemi için o koşunun kaynak hash’leriyle
eşleşen checkout, orijinal veri ve koşu çıktıları birlikte gerekir.
Yeni checkout ile yeni bir sonuç dizini kullanın.

[İnceleme devri](../docs/DECODER_REFAKTOR_INCELEME.md) dosya değişikliklerinin
gerekçelerini, beklenen davranışı ve ekipten teyit bekleyen noktaları açıklar.
