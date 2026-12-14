"""
Hesaplamalı Tıp ve Sanal Klinik Deney Hattı:
Moleküler hERG blokajı ve mitokondriyal stresten sanal hasta popülasyonu
üzerinde aritmi ve hepatotoksisite risk tahmini.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

_KOK_DIZIN = str(Path(__file__).resolve().parents[1])
if _KOK_DIZIN not in sys.path:
    sys.path.insert(0, _KOK_DIZIN)

from cekirdek_simulasyon.katman_1_molekuler import iyon_kanali_blokaji
from cekirdek_simulasyon.katman_2_organel import MitokondriEnerjiModeli
from cekirdek_simulasyon.katman_3_hucre import KardiyomiyositVeHepatositModeli


class SanalKlinikDeneyHatti:
    """
    Katman 1 (Molekül) -> Katman 2 (Organel) -> Katman 3 (Hücre) ->
    Katman 5-7 (Organ/Sistem/Popülasyon) birleşik sanal klinik deney simülatörü.
    """

    def __init__(
        self,
        ilac_adi: str,
        ic50_herg_uM: float,
        mitokondri_ec50_uM: float,
    ) -> None:
        if ic50_herg_uM <= 0.0 or mitokondri_ec50_uM <= 0.0:
            raise ValueError("IC50 ve EC50 pozitif olmalıdır.")
        self.ilac_adi = ilac_adi
        self.ic50_herg = ic50_herg_uM
        self.mito_ec50 = mitokondri_ec50_uM
        self.mitokondri = MitokondriEnerjiModeli(toksisite_ec50_uM=mitokondri_ec50_uM)
        self.hucre = KardiyomiyositVeHepatositModeli()

    def sistemik_dinamikler(
        self,
        _t: float,
        y: list[float],
        klirens_hizi: float,
    ) -> list[float]:
        ilac_kons, qtc_ms, kalp_hizi_bpm, karaciger_hasar = y
        ilac_kons = max(0.0, ilac_kons)

        # Katman 7 (PBPK): Kandan ilacın temizlenmesi
        d_ilac = -klirens_hizi * ilac_kons

        # Katman 1 & 2: Moleküler kanal blokajı ve mitokondriyal ATP kaybı
        kanal_blokaji = iyon_kanali_blokaji(ilac_kons, self.ic50_herg)
        atp_kaybi = self.mitokondri.atp_kaybi_orani(ilac_kons)

        # Katman 3 -> 5 -> 6: APD90 uzaması, kalp QTc ve otonom telafi
        apd90 = self.hucre.apd90_hesapla(kanal_blokaji)
        hedef_qtc = apd90 * (400.0 / 280.0)
        d_qtc = 0.6 * (hedef_qtc - qtc_ms)
        d_kalp_hizi = 0.15 * (72.0 - kalp_hizi_bpm) - 0.03 * (qtc_ms - 400.0)
        d_karaciger = 0.25 * atp_kaybi - 0.05 * karaciger_hasar

        return [d_ilac, d_qtc, d_kalp_hizi, d_karaciger]

    def sanal_klinik_deney(
        self,
        hasta_sayisi: int = 250,
        doz_uM: float = 3.5,
        tohum: int = 42,
    ) -> dict[str, float]:
        """Genetik CYP450 varyasyonuna sahip sanal hasta kohortunda risk oranlarını hesaplar."""
        if hasta_sayisi <= 0 or doz_uM < 0.0:
            raise ValueError("Hasta sayısı pozitif, doz negatif olmamalıdır.")

        rng = np.random.default_rng(tohum)
        klirensler = rng.lognormal(mean=-2.2, sigma=0.45, size=hasta_sayisi)

        aritmi_riski = 0
        kc_riski = 0
        pik_qtcler: list[float] = []
        pik_kc_hasarlari: list[float] = []

        for k in klirensler:
            sol = solve_ivp(
                self.sistemik_dinamikler,
                [0.0, 48.0],
                [doz_uM, 400.0, 72.0, 0.0],
                args=(float(k),),
                max_step=0.5,
            )
            maks_qtc = float(np.max(sol.y[1]))
            maks_kc = float(np.max(sol.y[3]))
            pik_qtcler.append(maks_qtc)
            pik_kc_hasarlari.append(maks_kc)

            if maks_qtc > 450.0:
                aritmi_riski += 1
            if maks_kc > 0.35:
                kc_riski += 1

        return {
            "hasta_sayisi": float(hasta_sayisi),
            "aritmi_riski_yuzde": float(aritmi_riski / hasta_sayisi * 100.0),
            "hepatotoksisite_riski_yuzde": float(kc_riski / hasta_sayisi * 100.0),
            "ortalama_pik_qtc_ms": float(np.mean(pik_qtcler)),
            "ortalama_pik_kc_hasari": float(np.mean(pik_kc_hasarlari)),
        }


# README uyumluluğu için takma ad
DijitalInsanKopruSimulasyonu = SanalKlinikDeneyHatti


if __name__ == "__main__":
    hat = SanalKlinikDeneyHatti(
        ilac_adi="ARAT-BIO-01",
        ic50_herg_uM=2.8,
        mitokondri_ec50_uM=5.5,
    )
    rapor = hat.sanal_klinik_deney(hasta_sayisi=250, doz_uM=3.5)
    print(f"=== SANAL KLİNİK DENEY RAPORU: {hat.ilac_adi} ===")
    print(f"Sanal Popülasyon        : {int(rapor['hasta_sayisi'])} dijital ikiz")
    print(f"Kardiyak Aritmi Riski   : %{rapor['aritmi_riski_yuzde']:.1f}")
    print(f"Hepatotoksisite Riski   : %{rapor['hepatotoksisite_riski_yuzde']:.1f}")
    print(f"Ortalama Pik QTc        : {rapor['ortalama_pik_qtc_ms']:.1f} ms")
