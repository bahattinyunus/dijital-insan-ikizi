"""
05. Yumuşak Robotik Aktüatör: İskelet Kası Sarkomer Mekaniği (Hill Kuvvet-Hız
ve Kuvvet-Uzunluk Eğrileri) Tabanlı Uyumlu Aktüatör Modeli.
"""

from __future__ import annotations

import numpy as np


class SarkomerYumusakAktuator:
    """
    Sert dişliler yerine esnek, darbe emici ve yüksek güç/ağırlık oranlı
    yumuşak robotik aktüatörler için Hill tipi kas sarkomeri modellemesi.
    """

    def __init__(
        self,
        maks_izometrik_kuvvet_N: float = 120.0,
        optimal_uzunluk_m: float = 0.25,
        maks_kisalma_hizi_l0_s: float = 4.0,
        hill_sekil_sabiti: float = 0.25,
    ) -> None:
        if maks_izometrik_kuvvet_N <= 0.0 or optimal_uzunluk_m <= 0.0:
            raise ValueError("Kuvvet ve optimal uzunluk pozitif olmalıdır.")
        self.f_max = maks_izometrik_kuvvet_N
        self.l_opt = optimal_uzunluk_m
        self.v_max = maks_kisalma_hizi_l0_s * optimal_uzunluk_m
        self.a_f0 = hill_sekil_sabiti

    def kuvvet_uzunluk_carpani(self, uzunluk_m: float) -> float:
        """Aktin-miyozin filament örtüşmesine bağlı aktif kuvvet çarpanını [0, 1] verir."""
        norm_l = uzunluk_m / self.l_opt
        return float(np.exp(-((norm_l - 1.0) / 0.45) ** 2))

    def kuvvet_hiz_carpani(self, kisalma_hizi_m_s: float) -> float:
        """Hill hiperbolik kuvvet-hız bağıntısını [0, 1] aralığında hesaplar."""
        if kisalma_hizi_m_s <= 0.0:
            return 1.0
        if kisalma_hizi_m_s >= self.v_max:
            return 0.0
        oran = kisalma_hizi_m_s / self.v_max
        return float((1.0 - oran) / (1.0 + oran / self.a_f0))

    def aktuator_cikisi(
        self,
        aktivasyon: float,
        uzunluk_m: float,
        kisalma_hizi_m_s: float,
    ) -> dict[str, float]:
        """Aktüatör kuvvetini (N), mekanik gücünü (W) ve termodinamik verimini döndürür."""
        if not 0.0 <= aktivasyon <= 1.0:
            raise ValueError("Aktivasyon [0, 1] aralığında olmalıdır.")
        f_l = self.kuvvet_uzunluk_carpani(uzunluk_m)
        f_v = self.kuvvet_hiz_carpani(kisalma_hizi_m_s)
        kuvvet_N = self.f_max * aktivasyon * f_l * f_v
        guc_W = max(0.0, kuvvet_N * kisalma_hizi_m_s)
        # Metabolik giriş (izometrik bazal ısı + mekanik iş) üzerinden yaklaşık verim
        giris_gucu_W = max(1e-6, guc_W + 0.35 * self.f_max * aktivasyon * self.v_max * 0.25)
        verim = float(guc_W / giris_gucu_W)
        return {"kuvvet_N": float(kuvvet_N), "guc_W": float(guc_W), "verim": verim}


if __name__ == "__main__":
    aktuator = SarkomerYumusakAktuator()
    for hiz in [0.0, 0.2, 0.4, 0.8]:
        cikti = aktuator.aktuator_cikisi(aktivasyon=0.9, uzunluk_m=0.25, kisalma_hizi_m_s=hiz)
        print(
            f"Hız={hiz:.1f} m/s -> Kuvvet={cikti['kuvvet_N']:.1f} N | "
            f"Güç={cikti['guc_W']:.1f} W | Verim=%{cikti['verim'] * 100:.1f}"
        )
