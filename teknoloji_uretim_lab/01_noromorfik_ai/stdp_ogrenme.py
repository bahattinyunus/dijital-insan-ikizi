"""
01. Nöromorfik Yapay Zekâ: Sızdıran Bütünleştir-ve-Ateşle (LIF) Nöronları ve
Geri Yayılım (Backpropagation) Gerektirmeyen Yerel STDP Öğrenmesi.
"""

from __future__ import annotations

import numpy as np


class NoromorfikSTDPKatmani:
    """
    20 Watt ile çalışan insan beyninin olay-güdümlü (event-driven) sinaptik plastisitesini
    modelleyen LIF + Spike-Timing-Dependent Plasticity (STDP) ağı.
    """

    def __init__(
        self,
        giris_sayisi: int,
        noron_sayisi: int,
        esik_voltaj: float = 1.0,
        sizinti_tau_ms: float = 20.0,
        a_arti: float = 0.04,
        a_eksi: float = 0.03,
        tohum: int | None = 42,
    ) -> None:
        if giris_sayisi <= 0 or noron_sayisi <= 0:
            raise ValueError("Giriş ve nöron sayıları pozitif olmalıdır.")
        self.giris_sayisi = giris_sayisi
        self.noron_sayisi = noron_sayisi
        self.esik_voltaj = esik_voltaj
        self.sizinti_tau_ms = sizinti_tau_ms
        self.a_arti = a_arti
        self.a_eksi = a_eksi

        rng = np.random.default_rng(tohum)
        self.agirliklar = rng.uniform(0.2, 0.5, size=(noron_sayisi, giris_sayisi))
        self.zar_potansiyeli = np.zeros(noron_sayisi, dtype=float)
        self.son_giris_atesleme = np.full(giris_sayisi, -1e6, dtype=float)
        self.son_cikis_atesleme = np.full(noron_sayisi, -1e6, dtype=float)
        self.toplam_sinaptik_olay = 0

    def adim_calistir(
        self,
        giris_spikelari: np.ndarray,
        zaman_ms: float,
        dt_ms: float = 1.0,
        tau_stdp_ms: float = 15.0,
    ) -> np.ndarray:
        """
        Tek bir zaman adımında LIF zar entegrasyonunu ve yerel STDP ağırlık
        güncellemesini uygular; ateşleyen çıkış nöronlarını bool vektör olarak döndürür.
        """
        giris = np.asarray(giris_spikelari, dtype=float)
        if giris.shape != (self.giris_sayisi,):
            raise ValueError(f"Beklenen giriş boyutu ({self.giris_sayisi},), gelen {giris.shape}")

        # Sızıntı ve sinaptik giriş akımı entegrasyonu
        sizinti = np.exp(-dt_ms / self.sizinti_tau_ms)
        giris_akimi = self.agirliklar @ giris
        self.zar_potansiyeli = self.zar_potansiyeli * sizinti + giris_akimi
        self.toplam_sinaptik_olay += int(np.sum(giris > 0) * self.noron_sayisi)

        cikis_spikelari = self.zar_potansiyeli >= self.esik_voltaj
        self.zar_potansiyeli[cikis_spikelari] = 0.0

        # Pre-sinaptik ateşleme zamanlarını güncelle ve LTD uygula (post önce, pre sonra -> zayıflatma)
        aktif_girisler = giris > 0
        self.son_giris_atesleme[aktif_girisler] = zaman_ms
        if np.any(aktif_girisler):
            for j in np.where(aktif_girisler)[0]:
                fark = zaman_ms - self.son_cikis_atesleme
                maske = (fark > 0.0) & (fark < 5.0 * tau_stdp_ms)
                self.agirliklar[maske, j] -= self.a_eksi * np.exp(-fark[maske] / tau_stdp_ms)

        # Post-sinaptik ateşleme zamanlarını güncelle ve LTP uygula (pre önce, post sonra -> güçlendirme)
        aktif_cikislar = np.where(cikis_spikelari)[0]
        if aktif_cikislar.size > 0:
            self.son_cikis_atesleme[aktif_cikislar] = zaman_ms
            fark_ltp = zaman_ms - self.son_giris_atesleme
            gecerli_pre = (fark_ltp >= 0.0) & (fark_ltp < 5.0 * tau_stdp_ms)
            ltp_ek = self.a_arti * np.exp(-fark_ltp[gecerli_pre] / tau_stdp_ms)
            for i in aktif_cikislar:
                self.agirliklar[i, gecerli_pre] += ltp_ek

        self.agirliklar = np.clip(self.agirliklar, 0.0, 1.0)
        return cikis_spikelari

    def egit_sekans(self, spike_dizisi: np.ndarray, dt_ms: float = 1.0) -> dict[str, float]:
        """Zaman adımları boyunca spike matrisini (T, giris_sayisi) işler ve enerji raporu döndürür."""
        toplam_cikis_spike = 0
        for t_idx in range(spike_dizisi.shape[0]):
            sp = self.adim_calistir(spike_dizisi[t_idx], zaman_ms=t_idx * dt_ms, dt_ms=dt_ms)
            toplam_cikis_spike += int(np.sum(sp))

        # Tipik nöromorfik çip sinaptik olay enerjisi: ~20 pJ (pikoJoule)
        tahmini_enerji_pj = self.toplam_sinaptik_olay * 20.0
        return {
            "toplam_cikis_spike": float(toplam_cikis_spike),
            "ortalama_agirlik": float(np.mean(self.agirliklar)),
            "tahmini_enerji_nJ": float(tahmini_enerji_pj / 1000.0),
        }


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    katman = NoromorfikSTDPKatmani(giris_sayisi=8, noron_sayisi=4)
    baslangic_ort = float(np.mean(katman.agirliklar))

    # İlk 4 giriş nöronunun uyumlu şekilde erken ateşlediği bir desen
    giris_akisi = (rng.random((120, 8)) < 0.15).astype(float)
    giris_akisi[::5, :4] = 1.0

    rapor = katman.egit_sekans(giris_akisi)
    print(f"Başlangıç ort. ağırlık : {baslangic_ort:.3f}")
    print(f"STDP sonrası ort. ağırlık: {rapor['ortalama_agirlik']:.3f}")
    print(f"Üretilen çıkış spike   : {int(rapor['toplam_cikis_spike'])}")
    print(f"Tahmini nöromorfik güç : {rapor['tahmini_enerji_nJ']:.2f} nJ")
