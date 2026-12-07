# ContVAR decoder doğrulama düzeltmeleri

Bu belge, `decoder-redundant-file-adjustments` dalındaki `2993dc5` commit’ine
gelen dört bulgunun nasıl ele alındığını açıklar. V5 sonucunu old/full olarak
paketleme sorunu, taşıma sırasında ortak `final_qa.json` yoluyla ortaya çıktı.
Manifest, ontoloji ve üç seed raporu bulguları `c0b1ec0` tabanında da vardı.

## Değişiklikler ve beklenen davranış

| Bulgu | Uygulama ve sonuç |
|---|---|
| Hazırlık manifesti ve koşu eşleşmesi | `verify_run.py`, verilen `manifest.json` dosyasının SHA‑256’sını `plan.json` içindeki `provenance.prepared_manifest_sha256` değeriyle karşılaştırır. Bu kontrol, veri tabloları ve checkpoint’ler açılmadan çalışır. Plan ile manifestin old/full veya V5 biçimleri de eşleşmelidir. |
| Old/full ZIP’e V5 veya başka koşu kaydı girmesi | `package_run.py`, ZIP oluşturmadan önce planın `contvar_mf_window7_suite_v1` türünde olduğunu ve 48 modeli kapsayan başarılı QA’nın aynı plan, sonuç özeti ve manifestle eşleştiğini doğrular. Kontrol edilen kayıtların baytları arşive eklenir. Tamamlanan ZIP, önceki arşivin yerine yazılır. |
| Üç seed raporundaki sabit sayılar | `three_seed_report.py`, `total_runs` ve `runs_by_seed` değerlerini doğrulanan model kayıtlarından çıkarır. `new_runs` ancak üç seed’in kökeni de özet SHA‑256’sıyla eşleşen kayıtta varsa üretilir. Örtüşme sayıları yalnızca ilgili özet ve hazırlık manifestiyle eşleşen denetim kaydından alınır. |
| Ontoloji yan dosyasındaki SHA | `prepare.py`, ontolojiyi ayrıştırdığı baytları hash’ler ve hesaplanan değeri seçilen `.source.json` ile karşılaştırır. Bu kontrol yan dosya ve repo varsayılanı için aynı. Yan dosyada eksik veya farklı SHA varsa hazırlık başlamadan hata döner. Kaynak kayıtlarından gelen açıklamalar hesaplanan kimlik, sürüm ve SHA’nın üstüne yazılmaz. |

## QA kaydını ve ZIP’i yenileme

Başarılı `verify_run`, koşunun dizinindeki `final_qa.json` dosyasına
`run_format`, `plan_sha256`, `summary_sha256` ve
`prepared_manifest_sha256` alanlarını yazar. Hatalı bir doğrulama çağrısı daha
önce yazılmış QA kaydını değiştirmez. Paketleyici, kaydın kapsamını güncel
girdilerin hash’leriyle yeniden kontrol eder.

Önceki QA dosyasında yeni alanlar bulunmuyorsa ilgili koşunun gerçek
`--results` ve `--prepared` dizinleriyle `verify_run` komutunu yeniden
çalıştırın. Ardından varsayılan old/full koşusu için
`python -m decoder.package_run` çalıştırılabilir. Komut, sonuçları
`data/decoder/results/seed42/`, hazırlık manifestini
`data/decoder/prepared/` altında arar.

Önceki V5 planları `prepare.py` kaynak hash’ini de kaydeder. Doğrulayıcı bu
dosyanın o koşuya ait `code_snapshot/` kopyasını doğrular. Ardından koşunun
sabitlenmiş manifestini okur. Doğrulamada kullanılan diğer kaynakların hem
snapshot hem mevcut checkout hash’leri kontrol edilir. `suite --resume` için
koşunun orijinal kaynak planıyla eşleşen checkout gerekir.

## Üç seed raporuna köken ve denetim bilgisi ekleme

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

- Windows’ta 48 decoder testi geçti. Sentetik V5 ve old/full girdileriyle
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

İncelemede özellikle eski bir koşunun doğru manifestle yeniden
doğrulanmasını, QA hash’lerinin ZIP’e girecek kayıtlarla eşleşmesini ve
rapordaki köken/denetim alanlarının ekibin deney kayıtlarıyla tutarlı olmasını
kontrol edin. Gerçek veri paketleri ve ESIM dalı bu yerel düzeltme çalışmasının
dışında.
