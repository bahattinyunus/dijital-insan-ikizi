# 02. 7 Katmanlı Çok Ölçekli Fizik ve Sınır Koşulları Mimarisi

![7 Katmanlı Çok Ölçekli Mimari](gorseller/yedi_katmanli_mimari.jpg)

İnsan organizmasını baştan sona modellemek, uzayda **10 mertebe** ($10^{-10}\text{ m} \rightarrow 10^{0}\text{ m}$) ve zamanda **20 mertebe** ($10^{-12}\text{ s} \rightarrow 10^{8}\text{ s}$) aralığını kapsar. Tek bir diferansiyel denklem seti bu zaman-uzay ölçeklerini doğrudan çözemeyeceği için **`dijital-insan-ikizi`** hiyerarşik sınır koşulu aktarımı (*scale bridging*) uygular.

---

## 1. Katmanlar Arası Matematiksel Çerçeve

| Katman | Uzamsal / Zamansal Ölçek | Yönetici Denklemler | Üst Katmana Aktarılan Sınır Koşulu |
| :--- | :--- | :--- | :--- |
| **1. Moleküler** | $\sim 1\text{ nm}$ / $\text{fs} - \mu\text{s}$ | Hill bağlanması, $\Delta G = R T \ln K_d$, kuvvet-hız motor kinetiği | İyon kanalı blokaj fraksiyonu $f_b$, motor hızı $v(F)$ |
| **2. Organel** | $\sim 100\text{ nm}$ / $\mu\text{s} - \text{s}$ | Proton itici güç ($\Delta p$), ATP sentaz rotasyonu, ROS birikim ODE'si | Hücre içi ATP üretim hızı, oksidatif stres indeksi |
| **3. Hücre** | $\sim 10\,\mu\text{m}$ / $\text{s} - \text{saat}$ | Hill genetik mantık kapıları, $\text{APD}_{90}$ repolarizasyonu, CYP450 klirensi | Aksiyon potansiyeli süresi, metabolik yıkım hızı $k_{\text{cl}}$ |
| **4. Doku / Malzeme** | $\sim 1\text{ mm}$ / $\text{saat} - \text{gün}$ | 2B/3B Reaksiyon-Difüzyon PDE ($\partial C/\partial t = D\nabla^2 C - \gamma C$) | Doku içi ilaç/oksijen gradyanı, yerel stres-yoğunluk alanı |
| **5. Organ / Donanım** | $\sim 10\text{ cm}$ / $\text{ms} - \text{gün}$ | FitzHugh-Nagumo uyarılabilir ortam ODE, 2-elemanlı Windkessel hemodynamiği | Organ debisi, arteriyel basınç dalgası, QTc aralığı |
| **6. Sistem Ağları** | $\sim 1\text{ m}$ / $\text{s} - \text{hafta}$ | Baroreseptör kapalı döngü geri bildirimi, otonom kalp hızı kontrolü | Sistemik kalp hızı (BPM), ortalama arteriyel basınç (MAP) |
| **7. Tüm Organizma** | $\sim 1.7\text{ m}$ / $\text{gün} - \text{yıl}$ | Çok bölmeli PBPK ODE sistemi ($V_i \frac{dC_i}{dt} = Q_i(C_{\text{plazma}} - C_i/K_{p,i}) - \text{Cl}_i C_i$) | Plazma AUC, pik organ konsantrasyonu, popülasyon risk oranları |

---

## 2. Sayısal Kararlılık ve Ölçekleme Kuralları

### 2.1. Doku Difüzyonunda CFL Koşulu (Katman 4)
2 boyutlu açık sonlu farklar (*explicit finite-difference*) reaksiyon-difüzyon çözücüsünde sayısal patlamaları önlemek için zaman adımı Courant-Friedrichs-Lewy (CFL) sınırının altında tutulur:

$$\Delta t \le \frac{\Delta x^2}{4 D}$$

`cekirdek_simulasyon/katman_4_doku_malzeme/doku_difuzyon_ve_onarim.py` modülü verilen difüzyon katsayısı $D$ ve ızgara adımı $\Delta x$ için kararlı $\Delta t$ değerini otomatik olarak sınırlar.

### 2.2. Çoklu Ölçek ODE Birleştirme (Katman 1–7)
Katmanlar arası zaman sabiti farkı (*stiffness*) nedeniyle tümleşik sistemik entegrasyonda uyarlanabilir adım aralıklı `scipy.integrate.solve_ivp` çözücüsü kullanılır.

---

## 3. Veri Değişim Standartları ve Dış Motor Entegrasyonu

İlerleyen fazlarda dış açık kaynak motorlarla tam uyumluluk için şu açık standartlar hedeflenir:
- **SBML (Systems Biology Markup Language):** Hücresel yolaklar ve metabolik ağlar (`llnl/wcs`, `COBRApy`, `libSBML`).
- **CellML:** Organ ve fizyolojik sistem diferansiyel-cebir denklemleri (`OpenCOR`, `libCellML`).
- **BioFVM:** Çok hücreli doku mikroçevresinde 3B difüzyon vektör alanları (`MathCancer/PhysiCell`).
- **HL7 FHIR:** Kişiselleştirilmiş dijital ikiz kalibrasyonu için klinik laboratuvar verisi eşlemesi.
