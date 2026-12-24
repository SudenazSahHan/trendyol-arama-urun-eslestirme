# Arama Terimi–Ürün Eşleştirme — TEKNOFEST 2026 E-Ticaret Yarışması (Trendyol)

Trendyol'un arama verisiyle, bir arama terimi ile bir ürünün **alakalı (1)** ya da **alakasız (0)** olduğunu tahmin eden ikili sınıflandırma modeli. Yarışmanın Kaggle aşaması 26 Haziran – 17 Temmuz 2026 arasında yapıldı; metrik **macro F1**.

**Takım:** Sudenaz Şahan, İrem Demir

## Problem

- Veri: ürün kataloğu (başlık, kategori zinciri, marka, cinsiyet, yaş grubu, özellikler), arama terimleri ve terim–ürün çiftleri.
- Asıl zorluk: **eğitim verisinin tamamı pozitif** (label = 1). Test kümesinde ise alakasız çiftler de var. Negatif örnekleri kendimiz üretmek zorundaydık.
- Test kümesi: 3,36 milyon çift.

## Yaklaşım ve skor geçmişi

| Adım | Ne yaptık | Skor (public macro F1) |
|---|---|---|
| Başlangıç | Arama ile ürün başlığı arasındaki kelime örtüşmesi | 0.63 |
| XGBoost | Elle çıkarılan kelime özellikleri + ürettiğimiz negatifler | 0.77 |
| e5 (hazır) | Arama ve ürünü ayrı ayrı vektöre çevirip benzerliğe bakma (bi-encoder) | 0.78 |
| e5 (fine-tuned) | Kendi verimizle yeniden eğitilmiş bi-encoder | 0.828 |
| BERTurk cross-encoder | Arama ve ürünü tek girdi olarak birlikte okuyan Türkçe BERT | 0.817 |
| Ensemble | Bi-encoder ve cross-encoder skorlarının ağırlıklı birleşimi | 0.834 |
| Kural katmanı | Renk / cinsiyet / materyal çelişkisi, sadece modelin kararsız kaldığı bölgede (skor 0.35–0.65) | **0.835** |

En iyi gönderimimiz: public 0.8355, private 0.8400.

### Negatif örnek üretimi

Her pozitif çift için bir negatif ürettik:

- %40 rastgele ürün
- %30 aynı kategoriden başka bir ürün
- %30 arama terimindeki bir kelimeyi başlığında taşıyan başka bir ürün

Embedding'e göre çok yakın ürünleri negatif yapmayı da denedik. Bu negatiflerin bir kısmı aslında alakalı çıktığı için skor 0.63'e düştü.

## LLM ile etiketli veri denemesi (bu repodaki notebook'lar)

Fikir: modelin kararsız kaldığı çiftleri gpt-4o-mini'ye etiketletip daha kaliteli eğitim verisi üretmek.

| Notebook | İçerik |
|---|---|
| `01_llm_prompt_v1_v2_testi` | 50 kararsız çiftte iki prompt'un karşılaştırılması |
| `02_llm_veri_uretimi` | 15.000 çiftin paralel etiketlenmesi (rate limit yüzünden 1.106 çift kaldı) |
| `03_kanit_turu` | LLM verisiyle ve verisi olmadan eğitilen iki cross-encoder'ın aynı doğrulama kümesinde karşılaştırması |
| `04_llm_guvenilirlik_testi` | LLM'in gerçek pozitiflerin kaçına 1 dediği (v2 %83.4 → v3 %98.4) ve embedding–LLM filtresi |
| `05_llm_verisiyle_submit` | Kendi negatiflerimiz + LLM verisiyle cross-encoder eğitimi ve 3,36M çiftlik tahmin |

**Sonuç:** Doğrulamada +0.014 artış gördük, ama gerçek gönderim 0.821'de kaldı ve ensemble'ı geçemedi. 40–50 bin çifte ölçeklemek istedik; OpenAI Tier 1 rate limit'i buna izin vermedi.

## Öğrendiklerim

- **Yerel doğrulama gerçeği yansıtmayabilir.** Kendi ürettiğimiz negatiflerle ölçtüğümüz skor, leaderboard'dan yaklaşık 0.05 yüksek çıktı. Çünkü ürettiğimiz negatifler test verisindeki alakasız çiftlere benzemiyordu.
- **Kuralları her yere uygulamamak gerekiyor.** Renk/cinsiyet kuralı her çifte uygulanınca skor düştü; sadece modelin kararsız olduğu bölgede işe yaradı.
- **LLM etiketi tek başına güvenilir değil.** Prompt'u görülmemiş bir kümede ayrıca test etmek ve embedding ile çelişen etiketleri elemek gerekti.
- Altyapı: iki T4 GPU'da DataParallel cross-encoder'ı çökertti (tek GPU'ya geçtik), P100 (sm_60) yeni PyTorch'la uyumsuzdu, Kaggle oturumu sıfırlanınca çıktılar kayboluyordu; her adımın sonunda veriyi Kaggle dataset'i olarak kaydetmeye başladık.

## Çalıştırma

Notebook'lar Kaggle ortamı için yazıldı:

1. Yarışma verisini input olarak ekle (veri yarışma kuralları gereği bu repoda yok).
2. LLM kullanan notebook'lar için Kaggle Secrets'a `OPENAI_API_KEY` ekle ve Internet'i aç.
3. Fine-tuned e5 vektörleri (`trendyol-e5-ft-v2-vektorler`) ve LLM etiketli veri (`trendyol-llm-veri`) bizim oluşturduğumuz Kaggle dataset'leri; notebook'lar bunları input olarak bekliyor.

Kullanılan kütüphaneler: `requirements.txt`
