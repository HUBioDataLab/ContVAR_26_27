# ContVAR decoder düzenlemesi ve inceleme devri

Bu belge, decoder klasör düzenlemesini inceleyecek ekip üyesi ve incelemede
kullanacağı yapay zekâ içindir. İnceleme tabanı `c0b1ec0`. Bu commit’in
`decoder/` ağacı, PR #3’ün birleştiği `ae5d406` ile aynı. Addons entegrasyonu
PR #4’te gelmiş ve taban commit’e kadar geri alınmış. Ekipte güncel olarak
kullanılan veri paketi ve repoda takip edilmeyen betikler hakkında teyit bekleyen
noktalar aşağıdaki inceleme bölümünde.

`2993dc5` sonrasındaki manifest, paketleme, üç seed raporu ve ontoloji
düzeltmeleri [ayrı doğrulama belgesinde](DECODER_DOGRULAMA_DUZELTMELERI.md) açıklanıyor.

## Neden bu düzenleme yapıldı?

`decoder/new_decoder/` kökünde ilk penceresiz GO-conditioned decoder vardı.
PR #2 aynı dizine mean-window V1 devir paketini ve MF/window‑7 paketini yan yana
ekledi. PR #3, V5 desteğini MF/window‑7 paketinin içinde geliştirdi. Bu nedenle
`model.py`, `data.py`, `train.py` ve `suite.py` farklı sürümlerde bulunuyordu.

`decoder/contvar_mf/` bu taban commit’teki güncel uygulamanın tek geliştirme
yolu oldu. Baseline deneyleri `decoder/phase_3_variant_decoder/` altında
devam ediyor. Eski sürümler, kendi komutları ve kayıtlarıyla Git geçmişinde
erişilebilir.

## Dosya değişiklikleri

| Dosyalar | Gerekçe ve beklenen davranış |
|---|---|
| `decoder/contvar_mf/model.py`, `train.py`, `data.py`, `v5.py`, `go_embeddings.py` | MF/window‑7 paketinden byte düzeyinde aynı taşındı. Model mimarisi, ağırlık adları, loss, veri filtreleri, split kararları ve metrik hesapları aktarılan kodla aynı. `__init__.py` ve `AGENTS.md` açıklamaları iki protokolü tarif ediyor. |
| `util.py`, `prepare.py`, `suite.py` | Repo, kaynak veri, hazırlanmış veri ve koşu dizinleri yeni konuma bağlandı. Old/full hazırlama için varsayılan ontoloji verisi `data/decoder/ontology/` altında. Orijinal metadata `decoder/ontology/` altında bulunuyor ve varsayılan JSON ile hash’i eşleştiğinde kullanılabiliyor. Özel old/full ontoloji yolunun yanında kendi `.source.json` dosyası bulunmalı. |
| `report.py`, `three_seed_report.py`, `validate_prepared.py`, `review_code.py` | Üretilen kayıtlar `data/decoder/` altında. Old/full raporu koşunun `reports/` altına yazılıyor. V5 özeti koşu dizinine yazılıyor. Üç seed raporu ve ön kontrol, gerektiğinde açıkça verilen yolları kullanıyor. |
| `verify_run.py` | Kaynak ve snapshot hash’leri, checkpoint hash ve geri okuması, test tahminleri, metrikler ve baseline kontrolleri yeni dizinlerden çalışıyor. Her iki akış `final_qa.json` dosyasını kendi koşu dizinine yazıyor. İlk old/full teslimindeki V1 dosya envanteri kontrolünün orijinal hali `1819ebf`’te. Güncel doğrulayıcı yeni koşunun kendi kayıtlarını doğruluyor. |
| `decoder/run_all.ps1`, `offline_run.py`, `requirements.txt`, `package_run.py` | Windows old/full çalıştırıcısı repo kökündeki `.venv`’i kullanıyor. Çevrimdışı Python çalıştırıcısı çağrıldığı sanal ortamdan paketleri, repo kökünden decoder’ı buluyor. Sürümü sabitlenmiş bağımlılık listesi aynı taşındı. ZIP üreticisi yeni varsayılan old/full sonucunu okuyor ve ham embedding/cache ile son ara checkpoint’i hariç tutuyor. |
| `decoder/tests/` | Beş test dosyası yeni paket adını kullanıyor. Eski V1 modeli `fixtures/v1_model.py` içinde byte düzeyinde aynı saklandı. Sekiz penceresiz/mean model kombinasyonunda eski ve yeni model çıktıları karşılaştırılıyor. |
| `reports/mf_window7_seed42/` | İlk old/full deneyinin PDF’i ve yedi CSV tablosu byte düzeyinde aynı taşındı. Bu klasörün `.gitattributes` dosyası Git’in CSV satır sonlarını dönüştürmesini engelliyor. Koşu bazında JSON’lar, doğrulama kayıtları, HTML/figürler ve `code_snapshot/` tam paket olarak `1819ebf`’te. |
| `README.md`, `decoder/README.md`, `data/README.md`, `reports/README.md` | Güncel giriş noktaları, girdi/çıktı yolları ve eski deney referansları belgeleniyor. |
| Eski `decoder/new_decoder/` ağacı | İlk penceresiz uygulama `0465ce1`’den, V1 ve ilk MF/window‑7 paketleri `1819ebf`’ten, önceki yerleşimdeki V5 uygulaması `ae5d406`’dan açılabilir. Eski `predict.py` ve ona bağlı checkpoint varsayımları penceresiz uygulamanın parçası. |

## Nasıl çalışması bekleniyor?

Repo kökünden `decoder.contvar_mf.v5` ile V5 girdisi hazırlanır. Old/full
girdisi için `decoder.contvar_mf.prepare` kullanılır. İki hazırlama yolu aynı
suite’e bağlanır. Suite, manifest biçimine göre veri okuyucusunu seçer.

- **Old/full.** Kaynakta bulunan easy/hard atamalarını korur, MF tekli
  mutasyonları alır ve 33 konumlu ham window’un ortasındaki 7 konumu kullanır.
  Karşılaştırma old/full testlerinin eşleşen kesişiminde hesaplanır.
- **V5.** MF kapsamındaki kullanılabilir kombinatoryal örnekleri ve TSV’nin
  açık WT/VAR özellik anahtarlarını korur. Mean ve distance encoder’ları
  aynı satırlarda karşılaştırır. Window ve maske, encoder’ın sağladığı
  7 konumlu girdiden okunur.
- **Her iki akış.** Mevcut augmentation yalnızca train’de yer alır. Her kaynak
  ve easy/hard ailesi için 12 decoder koşulu bulunur. Checkpoint seçimi
  validation Macro-F1 ile yapılır ve test tahminlerinden önce kilitlenir.
  Bir seed’in koşu planı 48 koşu içerir.

`plan.json` hazırlama manifestinin, kaynakların ve çalıştırıcının hash’lerini
kaydeder. `--resume` bunları birlikte karşılaştırır. Yol düzenlemesi bazı
kaynak hash’lerini değiştirdiği için yeni checkout’ta yeni çıktı dizini
kullanılır. Eski koşuyu sürdürmek için o koşuyla eşleşen kod, veri ve checkpoint
dosyaları gerekir. Yeni komut örnekleri [decoder rehberinde](../decoder/README.md).

## İncelemede özellikle teyit edilmesini istediklerimiz

1. **Ekibin güncel giriş noktası ve girdi paketi.** Son iki haftada kullanılan
   checkout’u, komutları ve H5/TSV paketini karşılaştırın. `ae5d406`’daki
   `contvar_mf` kodunun güncel geliştirme tabanı olduğunu teyit edin. Ekipte
   eski modül adını kullanan notebook veya sunucu betiği varsa yolunu belirtin.
2. **Rapor ve koşu ilişkisi.** `reports/README.md` içindeki `first1022`
   raporu yalnız mean encoder ile 72 fit tarif ediyor. Bu checkout’taki
   `three_seed_report.py`, seed başına 48 mean/distance koşusu bekliyor.
   `first1022` raporunu üreten komutu, manifesti ve commit’i teyit edin.
   Üç seed raporuna köken bilgisi ekleniyorsa hash’lerin ve `--evidence`
   kayıtlarının gerçek koşulara ait olduğunu kontrol edin.
3. **Eski deney ve Addons kullanımı.** Eski `predict.py` veya V1’e günlük
   kullanımda ihtiyaç olup olmadığını kontrol edin. Addons kullanan ekip
   komutları varsa kullandıkları branch ve patch’i paylaşın. Bu düzenleme
   taban commit’teki kodu taşıyor.
4. **Girdi ve çıktı eşleşmesi.** Yeni doğrulamanın gerçek koşudaki hazırlama
   manifestini, H5 metadata’sını, seed’i ve `code_snapshot` dosyalarını
   doğru koşuya bağladığını teyit edin. Sırf devam ettirebilmek için hash
   kontrolünü gevşetmek eski ve yeni sonuçların karışmasına yol açar.

İnceleme çıktısında her bulgu için dosya ve satırı, etkilenen komutu veya
koşuyu, beklenen ve gözlenen davranışı ve mümkünse küçük bir düzeltmeyi yazın.
Repo dışındaki bir bilgiye ihtiyaç varsa gereken commit, komut veya veri
paketini belirtin. Git karşılaştırmasının tabanı `c0b1ec0`. Değişiklikler
commit edilmeden inceleniyorsa eklenen dosyalar `git status --short` ile görünür.

## Yapılan doğrulama

- Güncel MF test setindeki 32 test geçti. V1 çıktı karşılaştırmaları ve küçük
  deterministik CPU eğitimi bu sete dahil.
- Geçici sentetik H5/TSV ve GO girdileriyle V5 ve old/full hazırlama, bir epoch
  eğitim, test, rapor, checkpoint geri okuma, doğrulama ve aynı planla devam
  etme sınandı. Old/full ZIP içeriği ve bütünlüğü de kontrol edildi.
- Eski model referansının, taşınan beş model/veri dosyasının, PDF’in ve yedi
  CSV’nin byte eşitliği kontrol edildi. Çevrimdışı Python çalıştırıcısı
  kendi kontrolünü geçti. PowerShell betiğinin sözdizimi doğrulandı.
- Baseline testlerinde 88 test geçti. t-SNE raporlama testi, tabandaki encoder
  kodunun kurulu Matplotlib 3.11.2’de bulunmayan `matplotlib.cm.get_cmap`
  çağrısı nedeniyle hata verdi. Baseline ve encoder kaynakları aynı kaldı.
- Gerçek V5/old-full veri paketleri ve tam ölçekli CPU/GPU eğitimleri bu
  doğrulamanın dışındaydı. `run_all.ps1`’in gerçek veriyle tüm aşamalarını
  yeni kurulmuş repo sanal ortamında çalıştırma, ekip ortamında teyit edilecek.
