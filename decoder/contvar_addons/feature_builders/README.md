# Raw Feature Builders (Kaynak ve Yeniden Üretim Kodları)

Bu klasör, `decoder/contvar_addons/assets/*.npz` içindeki tüm auxiliary özelliklerin, MF GO-DAG grafının ve PubMedBERT GO vektörlerinin **ham veriden satır satır nasıl üretildiğini** gösteren kaynak script'leri içerir.

Ekip içinde her özelliğin kaynağını, formülünü, kapsamını ve olası sızıntı/eksik-veri risklerini doğrudan koddan denetlemek için buraya eklendi.

## Üretim Sırası (Sıfırdan Yeniden Üretmek İstersen)

| Sıra | Script | Ne Üretir? | Kaynak & Dış Bağımlılık | Gerçek Kapsama (`first1022` MF) & Bilinen Sınırlar |
|---|---|---|---|---|
| 1 | `prepare_auxiliary_caches.py` | 15 Biyofiziksel + 3 ESM-2 LLR (`esm2_llr_cache.json`) + ilk AlphaFold çekimi → `data/auxiliary/mf_auxiliary_bundle.npz` | Amino asit tabloları (Grantham 1974, BLOSUM62, Kyte-Doolittle) + hazır `esm2_t33_650M_UR50D` (wild-type marginal LLR) | Biyofiziksel **%100**, ESM-2 LLR **%100**. *Not: ESM-2 650M dış pretrained dil modelidir; saf encoder kıyasında `off` tutulmalıdır.* |
| 2 | `prepare_round3_3d_cache.py` | AlphaFold 3D omurga önbelleği (`af_backbones/`) + 6 AlphaFold geometri özelliği + 3 resmi `ProteinMPNN` $\Delta\Delta G$/entropi (`proteinmpnn_ddg_cache.json`) → `mf_auxiliary_bundle_r3.npz` | AlphaFold DB insan proteomu + resmi `ProteinMPNN (v_48_020.pt)` | **%65.1** (`first1022` genelinde; HARD testte %68.2). Geri kalan **~%35** (insan dışı veya çok uzun proteinler) için 3D yoktur; `0` + `has_af_struct=0` maskesiyle girer. |
| 3 | `prepare_pubmedbert_go.py` | 14.001 MF GO teriminin `name + definition + synonyms` metin vektörleri → `data/embeddings/go_terms_pubmedbert_mf.npz` | `data/go-basic.json.gz` + `BiomedNLP-BiomedBERT-base` | **%100** (MF). *Not: Sık GO terimlerine düz concat edildiğinde gürültü katabildiği için `bio_recommended.yaml`'da default `off` durur.* |
| 4 | `prepare_round6_features.py` | 12 UniProt 3D fonksiyonel bölge + Domain–GO özelliği (`uniprot_sites_cache.json`), 4 DETANGO artığı (`mf_auxiliary_bundle_r6.npz`) ve resmi MF GO-DAG grafı (`mf_go_dag.npz`) | UniProtKB REST API (`ft_act_site`, `ft_binding`, `ft_site`, `ft_domain`, `ft_region`, `ft_disulfid`, `ft_mod_res` — **`Mutagenesis` kesinlikle hariç!**) + `go-basic.json.gz` | UniProt **%90.6** (geri kalan ~%9.4'te UniProt anotasyonu yok). GO-DAG **%100** (yalnız MF; BP/CC henüz yok). *Not: DETANGO tek başına yedekli olduğu için default `off` durur; açıkken statik değil yalnız `train`'de fit edilir.* |
| 5 | `../build_assets.py` | Yukarıdaki çıktıları satır kayması olmayacak şekilde `(protein_id\|mutations\|matched_go_id)` anahtarlı `assets/*.npz` paketine sıkıştırır. | `data/auxiliary/*` | V5 & `first1022` MF satırlarının **%100.00'ü** anahtarlı eşleşir (`max_dup_diff = 0.0`). |

## Ham Cache Dosyaları (`data/auxiliary/`)
`data/*` klasörü repo `.gitignore` kuralıyla Git dışındadır (ekip içi Drive / WhatsApp paylaşımı). Modeli çalıştırmak için `data/auxiliary/` gerekmez — sıkıştırılmış son `.npz` dosyaları `decoder/contvar_addons/assets/` altında `main`'de hazırdır. `data/auxiliary/` yalnızca ham kaynak JSON'larını (`esm2_llr_cache.json`, `proteinmpnn_ddg_cache.json`, `uniprot_sites_cache.json`, `alphafold_struct_cache.json`, `af_backbones/`) incelemek veya sıfırdan `build_assets.py` koşmak isteyenler içindir.
