"""Katman 1: Moleküler düzeyde iyon kanalı blokajı, bağlanma enerjisi ve Kinesin motor kinetiği."""

from __future__ import annotations

import math

GAZ_SABITI_KJ_MOL_K = 8.314462618e-3


def iyon_kanali_blokaji(
    konsantrasyon_uM: float,
    ic50_uM: float,
    hill_katsayisi: float = 1.0,
) -> float:
    """Hill denklemi ile iyon kanalı (ör. hERG) blokaj fraksiyonunu [0, 1] aralığında hesaplar."""
    if konsantrasyon_uM < 0.0:
        raise ValueError("Konsantrasyon negatif olamaz.")
    if ic50_uM <= 0.0 or hill_katsayisi <= 0.0:
        raise ValueError("IC50 ve Hill katsayısı pozitif olmalıdır.")
    if konsantrasyon_uM == 0.0:
        return 0.0

    c_n = konsantrasyon_uM ** hill_katsayisi
    k_n = ic50_uM ** hill_katsayisi
    return float(c_n / (c_n + k_n))


def baglanma_serbest_enerjisi(kd_M: float, sicaklik_K: float = 310.15) -> float:
    """Ayrışma sabiti K_d (Molar) değerinden standart Gibbs bağlanma enerjisini (kJ/mol) hesaplar."""
    if kd_M <= 0.0 or sicaklik_K <= 0.0:
        raise ValueError("K_d ve sıcaklık pozitif olmalıdır.")
    return float(GAZ_SABITI_KJ_MOL_K * sicaklik_K * math.log(kd_M))


class KinesinMolekulerMotor:
    """
    Hücre içi mikrotübül üzerinde yük taşıyan Kinesin-1 moleküler motorunun
    karşıt yük kuvveti altındaki adım hızını ve mekanik verimliliğini modeller.
    """

    def __init__(
        self,
        maks_hiz_nm_s: float = 800.0,
        durma_kuvveti_pN: float = 7.0,
        adim_boyu_nm: float = 8.0,
        atp_enerjisi_pN_nm: float = 83.0,
    ) -> None:
        if maks_hiz_nm_s <= 0.0 or durma_kuvveti_pN <= 0.0:
            raise ValueError("Maksimum hız ve durma kuvveti pozitif olmalıdır.")
        self.maks_hiz_nm_s = maks_hiz_nm_s
        self.durma_kuvveti_pN = durma_kuvveti_pN
        self.adim_boyu_nm = adim_boyu_nm
        self.atp_enerjisi_pN_nm = atp_enerjisi_pN_nm

    def hiz_hesapla(self, karsi_kuvvet_pN: float) -> float:
        """Doğrusal olmayan kuvvet-hız ilişkisiyle motor yürüme hızını (nm/s) döndürür."""
        if karsi_kuvvet_pN < 0.0:
            raise ValueError("Karşı kuvvet negatif olamaz.")
        if karsi_kuvvet_pN >= self.durma_kuvveti_pN:
            return 0.0
        oran = karsi_kuvvet_pN / self.durma_kuvveti_pN
        return float(self.maks_hiz_nm_s * (1.0 - oran ** 1.5))

    def mekanik_verimlilik(self, karsi_kuvvet_pN: float) -> float:
        """Adım başına yapılan mekanik işin ATP hidroliz enerjisine oranını [0, 1] döndürür."""
        if karsi_kuvvet_pN <= 0.0 or karsi_kuvvet_pN >= self.durma_kuvveti_pN:
            return 0.0
        mekanik_is = karsi_kuvvet_pN * self.adim_boyu_nm
        return float(min(1.0, mekanik_is / self.atp_enerjisi_pN_nm))


if __name__ == "__main__":
    blokaj = iyon_kanali_blokaji(konsantrasyon_uM=3.5, ic50_uM=1.2)
    delta_g = baglanma_serbest_enerjisi(kd_M=1.2e-6)
    motor = KinesinMolekulerMotor()
    print(f"hERG kanal blokajı: %{blokaj * 100:.1f}")
    print(f"Bağlanma serbest enerjisi (ΔG): {delta_g:.2f} kJ/mol")
    print(f"4.0 pN yük altında Kinesin hızı: {motor.hiz_hesapla(4.0):.1f} nm/s "
          f"(verim: %{motor.mekanik_verimlilik(4.0) * 100:.1f})")
