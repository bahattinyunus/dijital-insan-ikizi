# 04. Hesaplama Duvarını Aşmak: Vekil Yapay Zekâ Modelleri (Neural Surrogates)

![Vekil Yapay Zekâ Ölçek Köprüsü](gorseller/vekil_yapay_zeka_koprusu.jpg)

## 1. Hesaplama Duvarı Problemi

Yetişkin bir insan vücudu ortalama $3.7 \times 10^{13}$ hücre içerir. Her bir hücrenin içinde ise $10^9$ mertebesinde protein etkileşimi gerçekleşir.
- Katman 1 (Moleküler Dinamik) zaman adımı: $\sim 2\text{ fs}$ ($2 \times 10^{-15}\text{ s}$).
- Katman 7 (Klinik / Organizma) gözlem süresi: günler–yıllar ($10^{5} - 10^{8}\text{ s}$).

Bu iki katmanı aynı anda atomik doğrulukla doğrudan çözmek **imkânsızdır**. Çözüm, ağır fizik çözücülerinin yerine geçen **Vekil Modeller (Surrogate Models)** kullanmaktır.

---

## 2. Üç Aşamalı Vekil Modelleme Stratejisi

### Aşama 1: Çevrimdışı Parametre Uzayı Taraması (Offline Sampling)
Katman 1, 2 ve 3 çözücüleri; ilaç konsantrasyonu, bağlanma afinitesi ($\text{IC}_{50}$), mitokondriyal $\text{EC}_{50}$ ve klirens hızı ($k_{\text{cl}}$) gibi kontrol parametreleri üzerinde taranarak girdi-çıktı çiftleri üretilir.

### Aşama 2: Vekil Model Eğitimi (RBF / PINN / Neural ODE)
- **Başlangıç Katmanı (Mevcut Çalışan Prototip):** `kopruler/olcek_koprusu.py` içindeki `BasitVekilModel`, `scipy.interpolate.RBFInterpolator` kullanarak tam diferansiyel denklem çözümünü (pik QTc ve hepatik hasar indeksi) milisaniye altı çıkarım süresine sıkıştırır.
- **İleri Faz (PINN & Neural ODE):** JAX veya PyTorch tabanlı Fizik Bilgili Sinir Ağları (Physics-Informed Neural Networks), kayıp fonksiyonuna doğrudan kütle korunumu ve difüzyon PDE kalıntılarını (*PDE residual*) ekleyerek fizik dışı tahminleri engeller.

### Aşama 3: Üst Katmana Enjeksiyon ve Hata Sınırı Kontrolü
1. Vekil model yalnızca eğitim uzayının (*convex hull*) içinde doğrudan kullanılır.
2. Belirsizliğin yükseldiği sınır dışı durumlarda sistem otomatik olarak tam fizik çözücüsüne (`solve_ivp`) geri düşer (*fallback*).
3. Her yeni tam çözüm, vekil modelin yeniden kalibrasyonu için önbelleğe eklenir.
