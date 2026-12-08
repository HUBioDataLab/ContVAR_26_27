# ContVAR decoder doğrulama düzeltmeleri

Bu belge, `decoder-redundant-file-adjustments` dalındaki `2993dc5` commit'ine
gelen dört bulguyu, `61fb898` sonrasında bulunan iki ZIP sorununu,
`4807532` incelemesinde doğrulanan üç dosya bütünlüğü sorununu,
`fa54f5f` incelemesindeki iki takip bulgusunu ve `db13883` sonrasındaki
eski V5 seed 42 uyumluluk düzeltmesini açıklar.
V5 sonucunu old/full olarak paketleme sorunu, taşıma sırasında ortak
`final_qa.json` yoluyla ortaya çıktı.
Manifest, ontoloji ve üç seed raporu bulguları `c0b1ec0` tabanında da vardı.

## Değişiklikler ve beklenen davranış

| Bulgu | Uygulama ve sonuç |
|---|---|
| Hazırlık manifesti ve koşu eşleşmesi | `verify_run.py`, verilen `manifest.json` dosyasının SHA‑256’sını `plan.json` içindeki `provenance.prepared_manifest_sha256` değeriyle karşılaştırır. Bu kontrol, veri tabloları ve checkpoint’ler açılmadan çalışır. Plan ile manifestin old/full veya V5 biçimleri de eşleşmelidir. |
| Old/full ZIP’e V5 veya başka koşu kaydı girmesi | `package_run.py`, ZIP oluşturmadan önce planın `contvar_mf_window7_suite_v1` türünde olduğunu ve 48 modeli kapsayan başarılı QA’nın aynı plan, sonuç özeti ve manifestle eşleştiğini doğrular. Kontrol edilen kayıtların baytları arşive eklenir. Tamamlanan ZIP, önceki arşivin yerine yazılır. |
| Üç seed raporundaki sabit sayılar | `three_seed_report.py`, `total_runs` ve `runs_by_seed` değerlerini doğrulanan model kayıtlarından çıkarır. `new_runs` ancak üç seed’in kökeni de özet SHA‑256’sıyla eşleşen kayıtta varsa üretilir. Örtüşme sayıları yalnızca ilgili özet ve hazırlık manifestiyle eşleşen denetim kaydından alınır. |
| Ontoloji yan dosyasındaki SHA | `prepare.py`, ontolojiyi ayrıştırdığı baytları hash’ler ve hesaplanan değeri seçilen `.source.json` ile karşılaştırır. Bu kontrol yan dosya ve repo varsayılanı için aynı. Yan dosyada eksik veya farklı SHA varsa hazırlık başlamadan hata döner. Kaynak kayıtlarından gelen açıklamalar hesaplanan kimlik, sürüm ve SHA’nın üstüne yazılmaz. |
| Özel konumda doğrulanan raporun ZIP’te eksik kalması | `verify_run --reports`, seçilen dizini ve rapor dosyalarının SHA‑256 değerlerini `final_qa.json` içindeki `report_artifacts` alanına kaydeder. Paketleyici bu dosyaları ZIP içinde `data/decoder/results/seed42/reports/` altına yerleştirir. Bir dosya eksik veya hash’i farklıysa işlem durur ve önceki ZIP korunur. |
| Özel ontolojinin kaynak kaydının ZIP’te eksik kalması | Paketleyici seçilen ontoloji JSON’unu ve eşleşen `.source.json` dosyasını hazırlık manifestindeki ontoloji hash’iyle denetler. İkisini ZIP’te `data/decoder/ontology/go-basic.json` ve `go-basic.source.json` olarak yan yana saklar. |

## `4807532` incelemesinden sonraki düzeltmeler

| Bulgu | Uygulama ve beklenen davranış |
|---|---|
| QA sonrasında eksilen checkpoint veya değişen hazırlık tablosu sağlam ZIP'in üzerine yazabiliyordu. | `verify_run.py`, okuduğu `selection_before_test.json` dosyasının SHA-256 değerini QA kaydına `selection_lock_sha256` olarak ekler. `package_run.py`, kilidi bu kayda ve checkpoint listesini 48 modellik old/full planına bağlar. Her `best.pt` dosyası seçim kilidiyle, 12 train/validation/test tablosu da hazırlık manifestiyle eşleşmelidir. Hash'ler geçici ZIP'e yazılan baytlardan hesaplanır. Bir girdi eksikse veya hash uyuşmazsa geçici ZIP silinir ve önceki arşiv korunur. |
| Üç seed raporu, QA'dan sonra `summary.json` içinde değişen test skorunu kullanabiliyordu. | `three_seed_report.py` her seed için özet dosyasını bir kez okur. Bu baytların SHA-256 değeri QA'daki `summary_sha256` ile eşleştiğinde, rapor aynı baytları metrikler ve girdi hash'i için kullanır. Alan eksikse veya hash uyuşmazsa komut seed'i ve dosyayı bildirir. Hata rapor çıktıları yazılmadan önce döner. |
| PDF veya grafik eksikken QA geçebiliyordu. Koşu dizini altındaki özel rapor klasöründen QA dışı bir CSV de ZIP'e girebiliyordu. | Old/full QA, yedi CSV'yi, rapor kökenini, PDF/HTML/Markdown dosyalarını ve `report_provenance.json` içinde listelenen figürlerin PNG ve SVG kopyalarını zorunlu tutar. Paketleyici özel rapor dizininden QA'da hash'i bulunan raporları ZIP'in standart `reports/` yoluna alır. Raporlar koşu diziniyle aynı yerdeyse suite'in checkpoint, tahmin, baseline ve kaynak snapshot dosyaları kendi yollarında paketlenir. |

## `fa54f5f` incelemesinden sonraki düzeltmeler

| Bulgu | Uygulama ve beklenen davranış |
|---|---|
| QA sonrasında silinen tahmin dosyası veya değiştirilen baseline ve kaynak snapshot dosyaları sağlam ZIP'in üzerine yazılmasına yol açabiliyordu. | `verify_run.py` her model için `test_predictions.tsv`, `config.json` ve `history.json` dosyalarının ve ortak `baselines.json` kaydının hash'lerini doğruladığı baytlardan hesaplar. QA, bu 145 kaydı `run_artifact_sha256` alanına yazar. Paketleyici bu listenin tamamını ve planda sabitlenen `code_snapshot/` dosyalarını zorunlu tutar. ZIP'e yazılan baytlar kayıtlı değerlerle eşleşmelidir. Bir girdi eksikse veya hash uyuşmazsa geçici ZIP temizlenir ve önceki ZIP korunur. |
| Eski V5 QA kaydı `summary_sha256` alanını taşımadığı için üç seed raporu duruyordu. | `refresh_v5_qa` planla eşleşen snapshot dosyalarını ve tarihsel çalıştırıcının baytlarını kontrol eder. Güncel doğrulama kontrollerini arşivin kendi model ve veri koduyla çalıştırır. Geçerli sonuçta yeni `final_qa.json` atomik olarak yazılır. Hata durumunda önceki QA korunur. `three_seed_report` doğrulanmış özet hash'ini zorunlu tutar. |

## QA kaydını ve ZIP’i yenileme

Başarılı `verify_run`, koşunun dizinindeki `final_qa.json` dosyasına
`run_format`, `plan_sha256`, `summary_sha256`,
`prepared_manifest_sha256`, `selection_lock_sha256` ve `run_artifact_sha256`
alanlarını yazar. Old/full doğrulamasında
`report_artifacts` kaydı, kontrol edilen tabloları, rapor kökenini ve
üretilmiş PDF, HTML, Markdown ve figür dosyalarını paketlemeye bağlar.
Hatalı bir doğrulama çağrısı daha
önce yazılmış QA kaydını değiştirmez. Paketleyici, kaydın kapsamını güncel
girdilerin hash’leriyle yeniden kontrol eder.

Önceki old/full QA dosyasında `selection_lock_sha256`, `run_artifact_sha256`
veya `report_artifacts` bulunmuyorsa ilgili koşunun gerçek `--results` ve `--prepared` dizinleriyle
`verify_run` komutunu yeniden çalıştırın. Eksik bir rapor varsa önce
`report` komutuyla ilgili koşudan raporları üretin. Ardından varsayılan old/full koşusu için
`python -m decoder.package_run` çalıştırılabilir. Komut, sonuçları
`data/decoder/results/seed42/`, hazırlık manifestini
`data/decoder/prepared/` altında arar.

Özel rapor dizini için üretim ve doğrulamada aynı yolu verin.

```powershell
$reports = 'data/decoder/results/seed42/inceleme-raporu'
python -m decoder.contvar_mf.report --out $reports
python -m decoder.contvar_mf.verify_run --reports $reports
python -m decoder.package_run
```

Hazırlıkta farklı bir konumdan ontoloji seçildiyse son komutu
`python -m decoder.package_run --ontology 'yol/go-release.json'` olarak
çalıştırın. Kaynak kaydı JSON’un yanında `go-release.source.json` adıyla
bulunmalıdır. Varsayılan ontoloji için paketleyici önce yan dosyayı, o
bulunmazsa repodaki varsayılan kaynak kaydını kullanır.

ZIP açıldıktan sonra hazırlığı tekrar çalıştırmak için orijinal ham veri ve
embedding dosyalarını `--data` ile verin ve `--out` ile yeni bir hazırlık
dizini seçin. Paketteki ontoloji ve kaynak kaydı varsayılan konumlarından
okunur.

Güncel `verify_run`, planın kaynak hash'lerini koşunun snapshot'ı ve
checkout ile karşılaştırır. `prepare.py` için koşunun snapshot'ını ve
hazırlanmış manifestini doğrular. `suite --resume` için koşunun orijinal
kaynak planıyla eşleşen checkout gerekir.

## Üç seed raporuna köken ve denetim bilgisi ekleme

Raporu oluşturmak için her seed'in `final_qa.json` dosyasında o özetin
`summary_sha256` değeri bulunmalı. Bu alanı içermeyen V5 arşivinin çalışma
kopyasında `python -m decoder.contvar_mf.refresh_v5_qa` komutunu kullanın.
`--results` arşivdeki koşu dizinini, `--prepared` sabitlenmiş hazırlık
dizinini, `--v5-bundle` orijinal encoder girdilerini, `--offline-runner`
tarihsel çalıştırıcı dosyasını gösterir. Seed 42, 43 ve 44 için komut
örnekleri [decoder README'sinde](../decoder/README.md#arşivlenmiş-v5-qa-kaydını-yenileme).

Yenileme, planın SHA-256 değerleriyle eşleşen `code_snapshot/` dosyalarını
geçici bir paketten yükler ve sonuç doğrulamasını CPU'da yapar. Tarihsel
`offline_run.py` dosyasının görevi `provenance.offline_runner_sha256`
değerini doğrulamaktır. LF ve CRLF kopyaları farklı SHA-256 değerleri verir.
Geçerli arşivde yeni eğitim gerekmez ve doğrulanan özetin hash'i yeni QA
kaydına eklenir.

Varsayılan komut üç girdi özetindeki koşuları sayar. Hangi koşuların bu
karşılaştırma için yeni olduğunu ve sayısal örtüşme denetimi sonuçlarını
eklemek için `three_seed_report --evidence <dosya.json>` kullanılabilir.
`runs` ve `overlap_audit` alanlarının ikisi de isteğe bağlıdır.

Örnek kayıt aşağıdaki yapıyı kullanır. Hash’ler ilgili koşunun dosyalarından
hesaplanır ve küçük harfli hex olarak yazılır. Örtüşme değerleri ilgili
denetimden alınır.

```json
{
  "runs": {
    "42": {"summary_sha256": "<seed 42 summary.json SHA-256>", "origin": "reused"},
    "43": {"summary_sha256": "<seed 43 summary.json SHA-256>", "origin": "new"},
    "44": {"summary_sha256": "<seed 44 summary.json SHA-256>", "origin": "new"}
  },
  "overlap_audit": {
    "seed": 42,
    "summary_sha256": "<seed 42 summary.json SHA-256>",
    "prepared_manifest_sha256": "<seed 42 planındaki hazırlık manifesti SHA-256>",
    "easy_test_in_train": 2,
    "hard_test_in_train": 3,
    "hard_test_in_train_or_val": 4
  }
}
```

Bu kayıt biçiminde `origin` değerleri raporlanan karşılaştırmaya göredir.
Her seed 48 koşu içeriyorsa örnekteki kökenlerle 144 toplam ve 96 yeni koşu
yazılır. Üç seed de `new` olarak kayıtlıysa 144 yeni koşu yazılır.
`overlap_audit` içindeki sayılar, sayısal girdisi train veya validation’da
eşleşen test satırlarını ifade eder. Rapor bu denetimi kendisi çalıştırmaz.
Verilen bir kanıtın hash’i uyuşmazsa çıktı üretimi başlamadan hata döner.

## İnceleme ve doğrulama

- İlk düzeltme turunda Windows’ta 48 decoder testi geçti. Sentetik V5 ve old/full girdileriyle
  birer epoch’luk 48 koşuluk CPU denemeleri yapıldı. V5 denemesinde
  `2993dc5`’teki `prepare.py` snapshot’ı kullanıldı. Eski snapshot ile
  yeni QA üretimi ve geçerli old/full ZIP’in içeriği doğrulandı.
- Manifestin sadece ontoloji sürümü değiştirildiğinde doğrulama reddediliyor.
  Önceki QA kaydı kendi bağlandığı girdiler için korunuyor.
- Paketleyici, başarıyla doğrulanmış V5 koşusunu, eski biçimdeki QA’yı ve
  hash’i değişmiş planı, özeti veya manifesti reddediyor. Uyumlu old/full
  kayıtları ZIP’ten tekrar okunabiliyor.
- 144 satırlı üç seed testi, varsayılan toplamı, kanıtla gelen 96 ve 144 yeni
  koşu sayılarını ve ilgisiz denetimin reddedilmesini kapsıyor.
- Özel ontoloji yan dosyası, varsayılan konumdaki yan dosya ve repo içindeki
  varsayılan kaynak kaydı yanlış SHA ile sınandı.

### İlk ZIP düzeltmelerinin doğrulaması

- Windows’ta 59 decoder testi geçti. Değişmiş veya eksik doğrulanmış rapor
  dosyası paketlemeyi durdurdu ve önceki ZIP korundu.
- 48 sentetik old/full koşusunun raporları özel bir klasörde doğrulandı.
  ZIP bu dosyaları standart konuma yerleştirdi ve varsayılan klasördeki
  başka raporu pakete almadı.
- Ayrı konumdan verilen ontoloji ve kaynak kaydı ZIP’ten birebir okundu.
  Arşivden hazırlık yeniden çalıştı ve 12 train, validation ve test tablosu
  ilk hazırlığın dosyalarıyla birebir eşleşti.

### `4807532` sonrası doğrulama

- Windows'ta 73 decoder testi geçti. Test komutu `python -m pytest decoder/tests -q`.
- 48 sentetik old/full koşusu CPU'da birer epoch ile tamamlandı. Rapor,
  QA ve ZIP adımları koşu dizini altındaki özel rapor klasörüyle çalıştı.
  ZIP'teki 48 checkpoint, 12 hazırlık tablosu ve rapor dosyalarının
  SHA-256 değerleri ilgili kayıtlardaki değerlerle eşleşti. QA dışı CSV
  arşive girmedi.
- ZIP testlerinde checkpoint ve hazırlık tablosu ayrı ayrı silindi ve
  değiştirildi. Her durumda paketleme durdu, önceki ZIP'in içeriği korundu
  ve geçici ZIP temizlendi. Checkpoint'i ve kilit kaydını birlikte
  değiştirmek de mevcut QA kaydıyla paketlemeyi durdurdu.
- Üç seed raporunun komut giriş noktası 144 sentetik koşu kaydıyla sınandı.
  Seed 43'ün test Macro-F1 değeri QA'dan sonra değiştirildiğinde ve QA
  kaydındaki özet hash'i kaldırıldığında komut hata verdi. Önceden
  üretilmiş raporun JSON çıktısı korundu.
- Rapor testleri eksik PDF, PNG ve SVG dosyalarını reddetti. Paketlemede
  varsayılan, dışarıdaki ve koşu dizini içindeki rapor konumları sınandı.
- Son kontroller sentetik girdilerle yapıldı. Gerçek V5 seed 42 arşivi ve
  Mac üzerindeki çalışma için ekibin kendi kaynak ve veri kopyaları gerekir.

### `fa54f5f` sonrası doğrulama

- Windows'ta 88 decoder testi geçti. Test komutu `python -m pytest decoder/tests -q`.
- Birer epoch'luk 48 sentetik old/full koşusunun QA ve ZIP akışı tamamlandı.
  ZIP'teki 145 koşu dosyası, altı kaynak snapshot'ı ve 59 rapor dosyası kayıtlı
  hash'lerle eşleşti. Test tahmini, baseline, model snapshot'ı, config ve
  history ayrı ayrı kaldırıldı ve değiştirildi. On denemenin tamamında
  paketleme hata verdi, önceki ZIP birebir korundu ve geçici ZIP temizlendi.
- `c0b1ec0` kaynaklarıyla üretilen 42, 43 ve 44 numaralı üç sentetik V5
  arşivindeki 144 koşu yeniden doğrulandı. `refresh_v5_qa` her eski QA
  kaydını yeniledi. Raporun yedi CSV'si aynı girdilerle `c0b1ec0` kodunun
  ürettiği CSV'lerle birebir eşleşti.
- QA yenilendikten sonra seed 42'nin test Macro-F1 değeri değiştirildi.
  Yenileme değişikliği reddetti ve önceki QA korundu. Rapor da değişen
  özeti reddetti ve önceki rapor dosyaları birebir korundu.
- Ekipteki gerçek seed 42, 43 ve 44 V5 arşivlerine bu Windows
  checkout'unda erişilemedi. Yedi CSV eşleşmesi sentetik arşivlerde
  doğrulandı.

### `db13883` sonrası eski V5 snapshot uyumluluğu

`parse_seed` eklenmeden önce üretilen V5 arşivlerinde `refresh_v5_qa`,
`verify_run.py` dosyasını yüklerken `ImportError` veriyordu. `parse_seed`
artık `verify_run.main()` içinde `--seed` argümanı için yükleniyor.
Arşiv yenilemesi eski snapshot ile `verify_results()` çağrısına ulaşabiliyor.

- `parse_seed` içermeyen sentetik snapshot ile regresyon testi düzeltme
  öncesinde `ImportError` verdi. Düzeltme sonrasında yenileme hazırlık
  manifestinin SHA-256 kontrolüne ulaştı. Değiştirilen manifest reddedildi
  ve önceki `final_qa.json` birebir korundu.
- `verify_run --help` çıktısında `--seed` seçeneği doğrulandı.
  Windows'ta 89 decoder testi geçti.
- Gerçek seed 42 arşivi bu checkout'ta bulunmadığı için yerel kontrol
  sentetik snapshot ile yapıldı.

İncelemede özellikle eski bir koşunun doğru manifestle yeniden
doğrulanmasını, QA hash’lerinin ZIP’e girecek kayıtlarla eşleşmesini ve
rapordaki köken/denetim alanlarının ekibin deney kayıtlarıyla tutarlı olmasını
kontrol edin. Gerçek veri paketleri ve ESIM dalı bu yerel düzeltme çalışmasının
dışında.
