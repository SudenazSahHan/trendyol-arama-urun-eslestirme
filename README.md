# Arama Terimi–Ürün Eşleştirme — TEKNOFEST 2026 E-Ticaret Yarışması (Trendyol)

Trendyol'un arama verisiyle, bir arama terimi ile bir ürünün **alakalı (1)** ya da **alakasız (0)** olduğunu tahmin eden ikili sınıflandırma modeli. Yarışmanın Kaggle aşaması 26 Haziran – 17 Temmuz 2026 arasında yapıldı; metrik **macro F1**.

**Takım:** Sudenaz Şahan, İrem Demir

**En iyi gönderim:** public 0.8355 / private 0.8400 (fine-tuned e5 + BERTurk cross-encoder ensemble + kural katmanı)

## Problem

- Veri: ürün kataloğu (başlık, kategori zinciri, marka, cinsiyet, yaş grubu, özellikler), arama terimleri ve terim–ürün çiftleri.
- Asıl zorluk: **eğitim verisinin tamamı pozitif** (label = 1). Test kümesinde ise alakasız çiftler de var. Negatif örnekleri kendimiz üretmek zorundaydık.
- Test kümesi: 3,36 milyon çift.

## Çözümün yapısı

```
arama terimi + ürün metni (başlık + kategori + materyal/renk/desen)
        │
        ├─► e5 bi-encoder (fine-tuned)   ─► benzerlik skoru ─┐
        │                                                    ├─► normalize + %50–%50 ensemble ─► eşik 0.44
        └─► BERTurk cross-encoder        ─► alaka skoru    ─┘                                  │
                                                                                               ▼
                                         kural katmanı: renk / materyal / cinsiyet çelişkisi
                                         (sadece ensemble skoru 0.35–0.65 arasındaysa)
                                                                                               │
                                                                                               ▼
                                                                                         0 / 1 tahmin
```

## Skor geçmişi

| Adım | Ne yaptık | Public macro F1 |
|---|---|---|
| Başlangıç | Arama ile ürün başlığı arasındaki kelime örtüşmesi | 0.63 |
| XGBoost | Elle çıkarılan kelime özellikleri + ürettiğimiz negatifler | 0.77 |
| e5 (hazır) | Arama ve ürünü ayrı ayrı vektöre çevirip benzerliğe bakma | 0.78 |
| e5 (fine-tuned) | Kendi verimizle yeniden eğitilmiş bi-encoder | 0.828 |
| BERTurk cross-encoder | Arama ve ürünü tek girdi olarak birlikte okuyan Türkçe BERT | 0.817 |
| Ensemble | İki modelin skorlarının birleşimi | 0.8346 |
| Kural katmanı | Çelişki kuralları, sadece modelin kararsız olduğu bölgede | **0.8355** |

Kelime örtüşmesi, XGBoost ve hazır e5 adımları ilk denemelerdi; kodları bu repoda yok.

## Notebook'lar

### Ana çözüm (`notebooks/1_ana_cozum`)

| Notebook | İçerik | Skor |
|---|---|---|
| `01_e5_bi_encoder_finetune` | `multilingual-e5-base`, MultipleNegativesRankingLoss, 3 epoch, batch 128; tüm vektörlerin çıkarılması | 0.828 |
| `02_cross_encoder_ve_ensemble` | Negatif üretimi, BERTurk cross-encoder, ağırlık ve eşik denemeleri | 0.8346 |
| `03_kural_katmani` | Renk/materyal/cinsiyet çelişkisi, dört farklı uygulama stratejisi | 0.8355 / 0.8400 |

### Denemeler (`notebooks/2_denemeler`)

| Notebook | İçerik | Sonuç |
|---|---|---|
| `04_hard_negative_denemesi` | Bi-encoder'a göre en yakın ama eşi olmayan ürünleri negatif yapmak | 0.63'e düştü |
| `05_llm_prompt_v1_v2_testi` | gpt-4o-mini ile 50 kararsız çiftte iki prompt | — |
| `06_llm_veri_uretimi` | 15.000 çiftin paralel etiketlenmesi | Rate limit yüzünden 1.106 çift |
| `07_kanit_turu` | LLM verisiyle ve verisi olmadan eğitilen cross-encoder'ların karşılaştırması | Doğrulamada +0.014 |
| `08_llm_guvenilirlik_testi` | LLM'in gerçek pozitiflerin kaçına 1 dediği | v2 %83.4 → v3 %98.4 |
| `09_llm_verisiyle_submit` | LLM verisiyle cross-encoder eğitimi ve tahmin | 0.821, ensemble'ı geçemedi |

## Negatif örnek üretimi

Her pozitif çift için bir negatif ürettik:

- %40 rastgele ürün
- %30 aynı kategoriden başka bir ürün
- %30 arama terimindeki bir kelimeyi başlığında taşıyan başka bir ürün

## Öğrendiklerim

- **Yerel doğrulama gerçeği yansıtmayabilir.** Kendi ürettiğimiz negatiflerle cross-encoder doğrulamada 0.866, leaderboard'da 0.817 aldı. Ürettiğimiz negatifler test verisindeki alakasız çiftlerden kolaydı.
- **Negatifi zorlaştırmanın da sınırı var.** Embedding'e çok yakın ürünleri negatif yapınca skor 0.63'e düştü, çünkü bunların bir kısmı aslında alakalıydı.
- **Kuralları her yere uygulamamak gerekiyor.** Çelişki kuralı her çifte uygulanınca skor düştü; sadece modelin kararsız olduğu bölgede işe yaradı.
- **LLM etiketi tek başına güvenilir değil.** Prompt'u görülmemiş bir kümede ayrıca test etmek ve embedding ile çelişen etiketleri elemek gerekti. Doğrulamadaki artış da leaderboard'a yansımadı.
- **Altyapı:** İki T4 GPU'da DataParallel cross-encoder'ı çökertti (tek GPU'ya geçtik), P100 (sm_60) yeni PyTorch'la uyumsuzdu, Kaggle oturumu sıfırlanınca çıktılar kayboluyordu. Her adımın sonunda skorları ve vektörleri Kaggle dataset'i olarak kaydetmeye başladık.

## Çalıştırma

Notebook'lar Kaggle ortamı için yazıldı ve sırayla birbirinin çıktısını kullanıyor:

1. Yarışma verisini input olarak ekle (veri yarışma kuralları gereği bu repoda yok).
2. `01` → `trendyol-e5-ft-v2-vektorler` dataset'ini üretir.
3. `02` → bu vektörleri kullanır, `ce_scores.npy` üretir (`trendyol-ensemble-subs`).
4. `03` → iki dataset'i de kullanır, son tahminleri üretir.
5. LLM notebook'ları için Kaggle Secrets'a `OPENAI_API_KEY` ekle ve Internet'i aç.

GPU: tek GPU (T4 ya da P100). Kullanılan kütüphaneler: `requirements.txt`
