# Auxiliary Features — Eksiksiz Teknik Referans ve Veri Denetim Belgesi (43 Özellik)

Bu belge, `decoder/contvar_addons/` içindeki **6 grup / 43 yardımcı (auxiliary) özelliğin** tamamını **yüzeysel özetle değil**, doğrudan kaynak kodundaki **birebir formülü, veri kaynağı, `first1022` MF (`n = 39.784` HARD satır) üzerinde ölçülmüş gerçek dağılımı, eksik değer davranışı ve bilinen risk/sızıntı notlarıyla** belgeler.

> **Önemli Not:** Bu 43 özelliğin tamamını aynı anda kullanmak **zorunlu değildir** ve hiçbiri "mükemmel" değildir. Her grup ve her tekil özellik YAML config veya CLI ile bağımsız `on`/`off` yapılabilir. Aşağıdaki gerçek istatistik ve concern'ler, ekibin hangi özellikleri tutup hangilerini eleyeceğine veriye bakarak karar vermesi için çıkarılmıştır.

---

## Ortak İşleme Kuralları (Tüm 43 Özellik İçin)

1. **NaN / Inf Kontrolü:** `first1022` HARD (`n = 39.784`) ve EASY (`n = 39.273`) satırlarının tamamında **0 NaN / 0 Inf** doğrulandı.
2. **Eğitim İçi Standardizasyon (Sıfır Sızıntı):** `AuxFeatureStore.fit_transform_train()` seçili `on` özelliklerin ortalama ($\mu$) ve standart sapmasını ($\sigma$) **yalnızca train split'inde** hesaplar; val ve test aynı $(\mu, \sigma)$ ile dönüştürülür ve uç değer patlamasını önlemek için `[-8.0, +8.0]` aralığına kırpılır.
3. **Ters Mutasyon (`WT ↔ VAR`) İşaret Kuralı:** `reverse_consistency` açıkken, yönlü fark taşıyan 9 özellik (`delta_charge`, `delta_hydro`, `delta_volume`, `delta_polarity`, `esm2_llr_mean`, `esm2_llr_min`, `mpnn_ddg_mean`, `mpnn_ddg_min`, `detango_func_resid`) ters geçişte `-1` ile çarpılır; `identity_neutral` (`WT = WT`) geçişinde tüm aux vektörü sıfırlanır (`losses.py`).
4. **Kombinatoryal (Çoklu) Mutasyonlar:** Bir satırda birden fazla amino asit değişimi varsa (ör. `R25W;K30E`), sürekli özellikler mutasyonlar üzerinden **aritmetik ortalama** (ayrıca en şiddetli mutasyonu yakalamak için `esm2_llr_min` ve `mpnn_ddg_min` minimum), ikili (binary) işaretler ise **herhangi biri (`OR`)** kuralıyla toplanır.

---

## GRUP 1 — Biyofiziksel Dizi Özellikleri (`biophysical`, 15 özellik)

- **Kaynak Kod:** `feature_builders/prepare_auxiliary_caches.py` (`L42–202`) ve çevrimdışı yedek `aux_store.py` (`compute_biophysical_row`)
- **Dış Bağımlılık:** **Yok (0 dış model, 0 internet/cache).** Yalnızca mutasyon metninden (`WT`, `pos`, `MUT`) ve protein uzunluğundan hesaplanır.
- **Kapsama (`first1022` HARD):** **%100.0**

### Birebir Formüller ve Gerçek Dağılım (`n = 39.784`)

| Özellik | Kaynak / Tam Formül | Biyolojik Anlamı | NonZero% | Min | Medyan | Ort. | Max |
|---|---|---|---:|---:|---:|---:|---:|
| `grantham_dist` | Grantham (1974): $\sqrt{1.833\Delta c^2 + 0.1018\Delta p^2 + 0.000399\Delta v^2} / 215$ | WT ve MUT amino asitleri arasındaki bileşik kimyasal uzaklık (0: benzer, ~1: çok zıt) | 100.0% | 0.023 | 0.461 | 0.430 | 0.997 |
| `blosum62` | Standart BLOSUM62 matrisi: $\mathrm{BLOSUM62}[\text{wt}, \text{mut}] / 10$ | Evrimsel ikame olabilirliği (negatif: evrimde nadir/sert değişim, pozitif: sık/yumuşak) | 84.3% | -0.400 | -0.100 | -0.073 | 0.300 |
| `delta_charge` | $\text{charge}(\text{mut}) - \text{charge}(\text{wt})$ (`R,K=+1; H=+0.1; D,E=-1; diğer=0`) | Net elektrostatik yük değişimi (tuz köprüsü / DNA-ATP bağlanması kırılması) | 49.9% | -2.000 | 0.000 | -0.066 | 2.000 |
| `abs_delta_charge` | $\lvert \text{charge}(\text{mut}) - \text{charge}(\text{wt}) \rvert$ | Yük değişiminin yönünden bağımsız büyüklüğü | 50.2% | 0.000 | 0.100 | 0.478 | 2.000 |
| `delta_hydro` | $(\text{KD}(\text{mut}) - \text{KD}(\text{wt})) / 9$ (Kyte-Doolittle hidrofobisite) | Hidrofobik çekirdeğe polar amino asit girmesi (veya tam tersi) | 94.3% | -1.000 | 0.244 | 0.169 | 1.000 |
| `abs_delta_hydro` | $\lvert \Delta\text{KD} \rvert / 9$ | Hidrofobisite kaymasının büyüklüğü | 94.3% | 0.000 | 0.344 | 0.360 | 1.000 |
| `delta_volume` | $(\text{vol}(\text{mut}) - \text{vol}(\text{wt})) / 170$ (Zamyatnin hacmi, Å³) | Yan zincir büyümesi (sterik çakışma) veya küçülmesi (boşluk/kavite) | 99.8% | -0.986 | -0.132 | -0.147 | 0.986 |
| `abs_delta_volume` | $\lvert \Delta\text{vol} \rvert / 170$ | Hacim farkının büyüklüğü | 99.9% | 0.000 | 0.178 | 0.265 | 0.986 |
| `delta_polarity` | $(\text{pol}(\text{mut}) - \text{pol}(\text{wt})) / 8$ (Grantham polarite tablosu) | Yan zincir polarite değişimi | 98.5% | -1.013 | -0.100 | -0.057 | 1.013 |
| `is_pro_gly_change` | `1` if `wt in {P,G}` veya `mut in {P,G}` else `0` | Prolin (heliks kırıcı) veya Glisin (aşırı esnek) değişimi → omurga bozulması | 10.5% | 0.000 | 0.000 | 0.105 | 1.000 |
| `is_aromatic_change` | `1` if `(wt in {F,W,Y}) != (mut in {F,W,Y})` else `0` | Aromatik halka kazanımı veya kaybı ($\pi$-stacking / çekirdek paketleme) | 14.4% | 0.000 | 0.000 | 0.144 | 1.000 |
| `is_cys_change` | `1` if `wt == 'C'` veya `mut == 'C'` else `0` | Sistein kaybı/kazanımı (disülfit bağı kırılması veya yanlış çapraz bağ) | 9.6% | 0.000 | 0.000 | 0.096 | 1.000 |
| `rel_position` | $\min(1.0,\ \text{pos} / L_{\text{protein}})$ | Mutasyonun N-ucu (`0`) ile C-ucu (`1`) arasındaki göreli konumu | 100.0% | 0.001 | 0.492 | 0.495 | 1.000 |
| `is_alanine` | `1` if tüm mutasyonlar `X→A` (veya TSV `is_alanine=True`) else `0` | Alanin taraması (alanine-scanning mutagenesis) kaydı mı? | 43.8% | 0.000 | 0.000 | 0.438 | 1.000 |
| `log_n_mutations` | $\ln(1 + k)$ ($k$: satırdaki toplam mutasyon sayısı) | Tekli (`0.693`) vs çoklu/kombinatoryal (`1.099`..`1.792`) mutasyon işareti | 100.0% | 0.693 | 0.693 | 0.730 | 1.792 |

### Bilinen Sorunlar / Concern'ler (Grup 1)
- **`is_alanine` (%43.8) bir veri seti deney-tipi işaretidir:** Veri setinin neredeyse yarısı laboratuvar alanin taramalarından gelir. Alanin taramalarının sınıf dağılımı doğal klinik mutasyonlardan farklı olduğu için model bu işaretten faydalanır; ancak alanin taraması içermeyen yepyeni bir klinik veri setinde bu özellik hep `0` olacağı için ablasyonla (`--aux-feature is_alanine=off`) etkisini ölçmek faydalıdır.
- **Bağlam-bağımsızlık:** Bu 15 özellik mutasyonun proteinin yüzeyinde mi çekirdeğinde mi olduğunu bilmez; yalnız kimyasal değişimi verir.
- **Sızıntı riski:** **Sıfır.** Tamamen deterministik fiziksel/kimyasal tablolardır.

---

## GRUP 2 — ESM-2 650M Evrimsel Korunma (`esm2_evolutionary`, 3 özellik)

- **Kaynak Kod:** `feature_builders/prepare_auxiliary_caches.py` (`L208–315` ve `L455–461`)
- **Dış Bağımlılık:** Meta'nın hazır, fine-tune **edilmemiş** `facebook/esm2_t33_650M_UR50D` maskeli dil modeli (`data/auxiliary/esm2_llr_cache.json`).
- **Kapsama (`first1022` HARD):** **%100.0**

### Birebir Formüller ve Gerçek Dağılım (`n = 39.784`)

| Özellik | Tam Formül | Biyolojik Anlamı | NonZero% | Min | Medyan | Ort. | Max |
|---|---|---|---:|---:|---:|---:|---:|
| `esm2_llr_mean` | $\frac{1}{10} \cdot \mathrm{mean}_j\big[\log P(\text{mut}_j \mid x_{\text{wt}}) - \log P(\text{wt}_j \mid x_{\text{wt}})\big]$ | Evrimsel korunma skoru (wild-type marginal LLR). Güçlü negatif değer (ör. `-1.2` → ham `-12`) o pozisyonun evrimde çok sıkı korunduğunu ve mutasyonun muhtemelen zararlı olduğunu gösterir. | 100.0% | -2.008 | -0.900 | -0.839 | 1.128 |
| `esm2_llr_min` | $\frac{1}{10} \cdot \min_j\big[\log P(\text{mut}_j \mid x_{\text{wt}}) - \log P(\text{wt}_j \mid x_{\text{wt}})\big]$ | Kombinatoryal varyantlarda ortalama ile gizlenebilecek **en şiddetli tekil mutasyonun** LLR skoru (tekli mutasyonda `mean` ile eşittir). | 100.0% | -2.008 | -0.913 | -0.849 | 1.128 |
| `esm2_wt_entropy` | $-\sum_{a=1}^{20} P(a \mid x_{\text{wt}}) \log P(a \mid x_{\text{wt}}) / \ln 20$ | WT pozisyonunun evrimsel serbestliği (0: o pozisyonda evrimde hep tek amino asit görülür, ~1: her amino asit tolere edilir). | 100.0% | 0.000 | 0.014 | 0.135 | 0.972 |

### Bilinen Sorunlar / Concern'ler (Grup 2)
- **Dış pretrained model sinyali:** ContVAR'ın kendi Phase-1 ESM-2 encoder'ı DMS üzerinde fine-tune edildiği için ham dil modeli (LM head) olasılıklarını dışarı vermez; bu 3 özellik ham `esm2_t33_650M_UR50D` LM başlığından gelir. Yalnızca kendi fine-tune encoder'ınızın gücünü ölçmek istiyorsanız bu grubu `off` yapmalısınız.
- **Wild-type marginal vs Masked marginal:** Hız için her pozisyon ayrı ayrı maskelenmek yerine wild-type dizisi üzerinden tek ileri geçişle (wild-type marginal, Meier et al. 2021) hesaplanmıştır.
- **GOF vs LOF ayrımı yapamaz:** Evrimsel korunma hem LOF hem de birçok GOF pozisyonunda negatiftir; tek başına yön ayırmaz, büyüklük (etkili vs etkisiz) sinyali verir.
- **Sızıntı riski:** **Sıfır** (yalnızca UniRef50 ön-eğitimli ESM-2 ağırlıkları, hiçbir ContVAR etiketi görülmez).

---

## GRUP 3 — AlphaFold 3D Yapısal Geometri (`alphafold_3d`, 6 özellik)

- **Kaynak Kod:** `feature_builders/prepare_round3_3d_cache.py` (`L322–355`, `compute_geom_cache`)
- **Dış Bağımlılık:** AlphaFold DB insan proteomu toplu arşivi (`data/auxiliary/af_backbones/*.npz`, 5.885 protein).
- **Kapsama (`first1022` HARD):** **%65.1** (`%34.9` satırda AlphaFold 3D yapısı yoktur!)

### Birebir Formüller ve Gerçek Dağılım (`n = 39.784`)

| Özellik | Tam Formül ($d_{ij} = \lVert C_{\alpha,i} - C_{\alpha,j} \rVert_2$) | Biyolojik Anlamı | NonZero% | Min | Medyan | Ort. | Max |
|---|---|---|---:|---:|---:|---:|---:|
| `af_plddt` | $\mathrm{pLDDT}_i / 100$ | AlphaFold'un o kalıntıdaki 3D katlanma güveni (`>0.9`: rijit katlanmış çekirdek, `<0.5`: düzensiz/IDR bölge). | 65.1% | 0.000 | 0.852 | 0.569 | 0.990 |
| `af_plddt_win7` | $\frac{1}{\lvert \mathcal{W} \rvert} \sum_{k=i-3}^{i+3} \mathrm{pLDDT}_k / 100$ | Mutasyon çevresindeki 7-kalıntılık yerel yapı güveni. | 65.1% | 0.000 | 0.850 | 0.569 | 0.990 |
| `af_rsa_proxy_10A` | $\mathrm{clip}(1 - \mathrm{CN}_{10\text{Å}} / 22,\ 0,\ 1)$ | 10 Å komşu sayısından türetilen göreceli yüzey açıklığı (0: derin çekirdek, ~1: tam yüzey). *Not: `47.0%` nonzero olmasının sebebi eksik veri değil, derin çekirdekteki %18.1 satırın `0.0`'a kırpılmasıdır.* | 47.0% | 0.000 | 0.000 | 0.161 | 0.909 |
| `af_cn_14A` | $\max(0,\ \lvert \{j: d_{ij} < 14\text{Å}\} \rvert - 1) / 50$ | 14 Å yarıçapındaki 3D atomik paketleme yoğunluğu (yüksek değer = gömülü çekirdek). | 65.1% | 0.000 | 0.574 | 0.557 | 1.920 |
| `cn_8A_core` | $\max(0,\ \lvert \{j: d_{ij} < 8\text{Å}\} \rvert - 1) / 15$ | 8 Å sıkı fiziksel temas yoğunluğu (sterik sıkışıklık göstergesi). | 65.1% | 0.000 | 0.467 | 0.415 | 1.467 |
| `has_af_struct` | `1.0` if AlphaFold 3D yapısı mevcut else `0.0` | **Eksik-veri maskesi:** Modelin *"gerçek `0` (gömülü)"* ile *"3D yapısı yok (`0`)"* durumunu ayırmasını sağlar. | 65.1% | 0.000 | 1.000 | 0.651 | 1.000 |

### Bilinen Sorunlar / Concern'ler (Grup 3)
- **%34.9 Eksik Kapsama (En Büyük Concern):** AlphaFold insan proteomu arşivinden çekildiği için insan dışı türler (maya, bakteri, fare vb.) veya >2700 kalıntılı dev proteinlerin bir kısmında 3D yapı yoktur. Bu satırlarda tüm 3D özellikleri `0.0` ve `has_af_struct = 0.0` olarak girer. **Önemli:** Bu gruptaki diğer özellikleri açıp `has_af_struct`'ı kapatmak önerilmez; modelin eksik yapıyı tanıması için `has_af_struct` birlikte açık durmalıdır.
- **Monomer (Tek Zincir) Sınırı:** AlphaFold DB yapıları tek protein zinciridir; protein–protein etkileşim arayüzündeki (kompleks) bir mutasyon tek zincirde "yüzeyde (`rsa` yüksek)" gibi görünür.
- **RSA Proxy Yaklaşımı:** `af_rsa_proxy_10A` gerçek DSSP solvent-accessible surface area değil, 10 Å $C_\alpha$ komşu sayısından hızlı geometrik yaklaşımdır.

---

## GRUP 4 — ProteinMPNN 3D Katlanma Kararlılığı (`proteinmpnn_ddg`, 3 özellik)

- **Kaynak Kod:** `feature_builders/prepare_round3_3d_cache.py` (`L246–319`)
- **Dış Bağımlılık:** Resmi `ProteinMPNN (v_48_020.pt)` ters-katlanma (inverse folding) modeli (`data/auxiliary/proteinmpnn_ddg_cache.json`), AlphaFold `N, CA, C, O` omurga koordinatları üzerinde 4 rastgele decoding sırası ortalaması.
- **Kapsama (`first1022` HARD):** **%65.1** (AlphaFold 3D yapısı bulunan satırlarla birebir aynı)

### Birebir Formüller ve Gerçek Dağılım (`n = 39.784`)

| Özellik | Tam Formül | Biyolojik Anlamı | NonZero% | Min | Medyan | Ort. | Max |
|---|---|---|---:|---:|---:|---:|---:|
| `mpnn_ddg_mean` | $\mathrm{mean}_j\big[\log P_{\text{MPNN}}(\text{mut}_j \mid X_{\text{3D}}) - \log P_{\text{MPNN}}(\text{wt}_j \mid X_{\text{3D}})\big]$ | Yalnızca 3D atomik omurgadan tahmin edilen katlanma kararlılığı değişimi ($\Delta\Delta G$ proxy). Güçlü negatif değer (ör. `-4.5`) mutasyonun 3D katlanmayı bozduğunu (güçlü LOF mekanizması) gösterir. | 65.1% | -7.559 | -0.002 | -1.140 | 5.332 |
| `mpnn_ddg_min` | $\min_j\big[\log P_{\text{MPNN}}(\text{mut}_j \mid X_{\text{3D}}) - \log P_{\text{MPNN}}(\text{wt}_j \mid X_{\text{3D}})\big]$ | Kombinatoryal varyantlarda en çok katlanma bozan tekil mutasyonun $\Delta\Delta G$ skoru. | 65.1% | -7.559 | -0.054 | -1.185 | 5.332 |
| `mpnn_entropy` | $-\sum_{a=1}^{20} P_{\text{MPNN}}(a \mid X_{\text{3D}}) \log P_{\text{MPNN}}(a \mid X_{\text{3D}})$ | 3D geometrinin o pozisyonda kaç farklı amino asidi tolere ettiği (0: sadece tek bir amino asit sığar, ~3: yüzey/serbest). | 65.1% | 0.000 | 1.384 | 1.287 | 2.926 |

### Bilinen Sorunlar / Concern'ler (Grup 4)
- **%34.9 Eksik Kapsama:** AlphaFold yapısı olmayan satırlarda hesaplanamaz (`0.0` girer).
- **Sabit Omurga (Fixed-Backbone) Varsayımı:** ProteinMPNN mutantın yeni yan zinciriyle omurganın hafifçe gevşemesini simüle etmez; bu yüzden büyük sterik değişikliklerde aşırı negatif skor verebilir.
- **Yalnızca Kararlılık, Aktif Bölge Değil:** Katlanmayı hiç bozmayan (`mpnn_ddg ≈ 0`) ama katalitik aktif bölgeyi bozan bir mutasyonu tek başına yakalayamaz — zaten Grup 5 (UniProt 3D) bu boşluğu doldurmak için eklendi.

---

## GRUP 5 — UniProt 3D Fonksiyonel Bölgeler + Domain–GO Eşleşmesi (`uniprot_3d_domain_go`, 12 özellik)

- **Kaynak Kod:** `feature_builders/prepare_round6_features.py` (`L61–370`)
- **Dış Bağımlılık:** UniProtKB REST API (`data/auxiliary/uniprot_sites_cache.json`) + PubMedBERT GO vektörleri (`assets/go_terms_pubmedbert_mf.npz`) + AlphaFold $C_\alpha$ koordinatları (`af_backbones/`).
- **Sızıntı Önlemi (KRİTİK):** UniProt sorgusu **yalnızca şu 7 wild-type alanını** çeker: `ft_act_site`, `ft_binding`, `ft_site`, `ft_domain`, `ft_region`, `ft_disulfid`, `ft_mod_res`. **`ft_mutagen` (Mutagenesis) ve `ft_variant` alanları kesinlikle çekilmez** (sıfır test etiketi sızıntısı).
- **Kapsama (`first1022` HARD):** En az bir özelliği dolu satır oranı **%90.6** (ancak her alt özelliğin kendi doluluğu aşağıda ayrı gösterilmiştir).

### Birebir Formüller ve Gerçek Dağılım (`n = 39.784`)

| Özellik | Tam Formül | Biyolojik Anlamı | NonZero% | Min | Medyan | Ort. | Max |
|---|---|---|---:|---:|---:|---:|---:|
| `in_act_site` | `1` if mutasyon pozisyonu UniProt `Active site` aralığındaysa | Doğrudan enzimatik katalitik merkeze vuruş | 4.8% | 0.000 | 0.000 | 0.048 | 1.000 |
| `in_binding_site` | `1` if `Binding site` aralığındaysa | Substrat / ATP / iyon / ligand bağlanma noktasına vuruş | 16.9% | 0.000 | 0.000 | 0.169 | 1.000 |
| `in_site` | `1` if `Site` aralığındaysa | Diğer fonksiyonel kritik nokta (kesim noktası vb.) | 4.7% | 0.000 | 0.000 | 0.047 | 1.000 |
| `in_domain` | `1` if tanımlı bir `Domain` (ör. *Protein kinase*) içindeyse | Çok-domain'li proteinde yapısal-fonksiyonel modül içi | 27.7% | 0.000 | 0.000 | 0.277 | 1.000 |
| `in_region` | `1` if fonksiyonel `Region` içindeyse | Etkileşim / düzenleyici bölge içi | 21.2% | 0.000 | 0.000 | 0.212 | 1.000 |
| `in_disulfide` | `1` if `Disulfide bond` sisteinlerinden birindeyse | Yapısal disülfit köprüsünün doğrudan kırılması | 1.2% | 0.000 | 0.000 | 0.012 | 1.000 |
| `in_ptm` | `1` if `Modified residue` (fosforilasyon vb.) noktasındaysa | Düzenleyici PTM açma/kapama anahtarının bozulması | 5.9% | 0.000 | 0.000 | 0.059 | 1.000 |
| `prox1d_func_site` | $\exp(-\min_k \lvert \text{pos} - s_k \rvert / 10)$ ($s_k \in \text{act} \cup \text{bind} \cup \text{site}$) | Aktif/bağlanma bölgesine 1D dizi yakınlığı (`1.0`: tam üstünde, `0.37`: 10 kalıntı uzakta) | 73.9% | 0.000 | 0.045 | 0.371 | 1.000 |
| `prox3d_func_site` | $\exp(-\min_k \lVert C_{\alpha,\text{pos}} - C_{\alpha,s_k} \rVert_2 / 8\text{Å})$ | Dizi sırasında 100 kalıntı uzak olsa bile 3D katlanmada aktif cebe dokunan mutasyonu yakalar (`0` if AF/site yok) | 47.4% | 0.000 | 0.000 | 0.214 | 1.000 |
| `prox3d_ptm` | $\exp(-\min_k \lVert C_{\alpha,\text{pos}} - C_{\alpha,\text{ptm}_k} \rVert_2 / 8\text{Å})$ | PTM düzenleme noktasına 3D Ångström yakınlığı | 37.0% | 0.000 | 0.000 | 0.072 | 1.000 |
| `domain_go_sim` | $\max_{d \in \text{hit\_descs}} \cos\big(\text{PubMedBERT}(d),\ \text{PubMedBERT}(\text{GO})\big)$ | Mutasyonun düştüğü domain/bölge tanımı ile sorgulanan GO teriminin semantik uyumu | 57.9% | 0.000 | 0.911 | 0.542 | 0.988 |
| `domain_go_rel` | $\text{domain\_go\_sim} - \mathrm{mean}_{d \in \text{all\_protein\_descs}} \cos(\text{PubMedBERT}(d), \text{GO})$ | **Özgüllük skoru:** Mutasyonun vurduğu domain, o proteinin *diğer* domain'lerine kıyasla sorgulanan GO'ya daha mı yakın? (Multi-GO etiket çatışmasını kırmak için tasarlandı.) | 53.6% | -0.055 | 0.000 | 0.003 | 0.087 |

### Bilinen Sorunlar / Concern'ler (Grup 5)
- **Seyreklik ve İki-Aşamalı Kesişim:** `in_disulfide` (%1.2), `in_act_site` (%4.8), `in_site` (%4.7) çok seyrektir. `prox3d_func_site` (%47.4) ise hem AlphaFold 3D yapısının hem de UniProt aktif/bağlanma anotasyonunun **aynı anda** mevcut olmasını gerektirir.
- **`domain_go_sim` Anizotropisi (`0.88–0.98` bandı):** PubMedBERT kosinüs benzerlikleri dar bir yüksek bantta toplandığı için ham `domain_go_sim` tek başına ayırt ediciliği düşüktür; asıl ayrımı yapan `domain_go_rel` de `[-0.055, +0.087]` gibi küçük bir aralıkta oynar (bu yüzden train-only z-score standardizasyonu kritik önemdedir).
- **UniProt Anotasyon Eksikliği:** İyi çalışılmamış proteinlerde UniProt aktif/domain kayıtları eksik olabilir; bu proteinlerde değerler `0` olur (yani `0` = *"aktif bölge değil"* değil, *"kayıtlı aktif bölge yok"* anlamına da gelebilir).

---

## GRUP 6 — DETANGO Fonksiyonel Artığı (`detango`, 4 özellik — Varsayılan `OFF`)

- **Kaynak Kod:** `aux_store.py` (`_fit_detango`, `_transform_detango`) ve `feature_builders/prepare_round6_features.py` (`compute_detango_4`)
- **Önemli Fark:** Bu 4 özellik `.npz` içinde **statik olarak saklanmaz**. `detango.enabled: on` yapıldığında, **yalnızca o deneyin `train` split'indeki** (AlphaFold + MPNN kapsamlı) satırlar üzerinde 2. derece polinom Ridge regresyonu ($\alpha = 10.0$) fit edilerek val ve test'e uygulanır (sıfır sızıntı).
- **Kapsama (`first1022` HARD):** **%65.1** (yalnızca AlphaFold + MPNN mevcut satırlarda)

### Birebir Formüller ve Gerçek Dağılım (`n = 39.784`)

7 kararlılık özelliği $s = [\text{plddt}, \text{rsa}_{10}, \text{cn}_{14}, \Delta\Delta G_{\text{mean}}, \Delta\Delta G_{\text{min}}, H_{\text{MPNN}}, \text{cn}_8]$ üzerinden train'de $\hat{y}_{\text{LLR}} = \text{Ridge}(\text{Poly}_2(s))$ fit edilir:

| Özellik | Tam Formül | Biyolojik Anlamı | NonZero% | Min | Medyan | Ort. | Max |
|---|---|---|---:|---:|---:|---:|---:|
| `detango_func_resid` | $\text{esm2\_llr\_mean} - \hat{y}_{\text{LLR}}$ | **Saf fonksiyonel artık:** Evrimsel korunmanın 3D katlanma kararlılığıyla açıklanamayan kısmı (katlanma sağlam ama evrimde aşırı korunmuş → aktif/allosterik bölge). | 65.1% | -1.140 | 0.000 | -0.004 | 1.719 |
| `detango_abs_resid` | $\lvert \text{detango\_func\_resid} \rvert$ | Kararlılık-evrim ayrışmasının büyüklüğü. | 65.1% | 0.000 | 0.107 | 0.178 | 1.719 |
| `func_esm_sbi` | $\max(0,\ -\text{llr} - 0.5) \cdot \exp(-\max(0,\ -\Delta\Delta G)/2)$ | FunC-ESMs (2024) ilhamlı *Stable-But-Inactive (SBI)* skoru: evrimde korunmuş **AMA** 3D katlanmayı bozmayan (aktif bölge / GOF adayı) çeyrek. | 50.6% | 0.000 | 0.006 | 0.116 | 1.263 |
| `func_esm_destab` | $\max(0,\ -\text{llr} - 0.5) \cdot \max(0,\ -\Delta\Delta G)$ | Evrimde korunmuş **VE** 3D katlanmayı bozan (klasik yapısal LOF) çeyrek. | 41.4% | 0.000 | 0.000 | 0.636 | 7.200 |

### Bilinen Sorunlar / Concern'ler (Grup 6)
- **Doğrusal Olmayan Yedeklilik (Redundancy):** `Aux-FiLM` sinir ağı zaten `esm2_llr_mean` ve `mpnn_ddg_mean` özelliklerini birlikte gördüğü için aralarındaki etkileşimi kısmen kendisi öğrenebiliyor. Nitekim deneylerde `DETANGO` tek başına ekstra sıçrama vermediği için `bio_recommended.yaml`'da **default `off`** bırakılmıştır.
- **Eşik Sabitleri (`-0.5`, `/2.0`):** `func_esm_sbi` ve `func_esm_destab` içindeki sabitler literatür sezgisiyle seçilmiş heuristik eşiklerdir; klasik ağaç modellerinde (`HistGBDT`) faydalı olsa da derin ağlarda şart değildir.

---

## Ekip İçin Aşamalı Denetim ve Eleme Önerisi

43 özelliğin tamamını tek seferde açmak yerine şu 3 aşamalı ablasyon sırası önerilir:
1. **Aşama A (Sıfır Dış Model):** Yalnızca `biophysical` (15) → `fast_offline_biophys.yaml` (kimyasal farkların tek başına katkısı).
2. **Aşama B (Evrim + 3D Kararlılık):** `+ esm2_evolutionary` (3) → `+ alphafold_3d` (6) → `+ proteinmpnn_ddg` (3) (özellikle `%65.1` 3D kapsamlı dilimde ve genel sette katkıyı ölç).
3. **Aşama C (Fonksiyonel Bölge & İsteğe Bağlı):** `+ uniprot_3d_domain_go` (12) (Multi-GO kör oranındaki düşüşü doğrula); `detango` (4) yalnızca ablasyon kontrolü olarak test edilip katkı vermiyorsa `off` bırakılabilir.
