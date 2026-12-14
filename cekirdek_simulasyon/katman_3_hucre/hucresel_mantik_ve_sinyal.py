"""Katman 3: Hücre içi genetik mantık kapıları, kardiyomiyosit APD90 ve hepatosit CYP450 modeli."""

from __future__ import annotations


class GenetikMantikKapisi:
    """
    Hücre içi transkripsiyon faktörlerinin Hill fonksiyonu temelli
    biyolojik VE (AND) ve DEĞİL (NOT) mantık kapısı davranışını modeller.
    """

    def __init__(self, esik: float = 0.5, hill_n: float = 4.0) -> None:
        if esik <= 0.0 or hill_n <= 0.0:
            raise ValueError("Eşik ve Hill katsayısı pozitif olmalıdır.")
        self.esik = esik
        self.hill_n = hill_n

    def aktivasyon(self, sinyal: float) -> float:
        s = max(0.0, sinyal)
        return float((s ** self.hill_n) / (s ** self.hill_n + self.esik ** self.hill_n))

    def ve_kapisi(self, girdi_a: float, girdi_b: float) -> float:
        """Her iki transkripsiyon sinyali yüksek olduğunda gen ifadesini aktive eder."""
        return float(self.aktivasyon(girdi_a) * self.aktivasyon(girdi_b))

    def degil_kapisi(self, baskilayici: float) -> float:
        """Baskılayıcı protein arttığında hedef gen çıkışını susturur."""
        return float(1.0 - self.aktivasyon(baskilayici))


class KardiyomiyositVeHepatositModeli:
    """
    Katman 1-2 çıktılarından kardiyomiyosit repolarizasyon süresini (APD90)
    ve hepatosit CYP450 enzimatik yıkım hızını hesaplar.
    """

    def __init__(
        self,
        bazal_apd90_ms: float = 280.0,
        apd_uzama_katsayisi: float = 0.42,
        bazal_cyp450_vmax: float = 0.25,
        cyp_km_uM: float = 2.0,
    ) -> None:
        self.bazal_apd90_ms = bazal_apd90_ms
        self.apd_uzama_katsayisi = apd_uzama_katsayisi
        self.bazal_cyp450_vmax = bazal_cyp450_vmax
        self.cyp_km_uM = cyp_km_uM

    def apd90_hesapla(self, herg_blokaj_orani: float) -> float:
        """hERG potasyum kanalı blokajına göre hücresel APD90 süresini (ms) döndürür."""
        if not 0.0 <= herg_blokaj_orani <= 1.0:
            raise ValueError("Blokaj oranı [0, 1] aralığında olmalıdır.")
        return float(self.bazal_apd90_ms * (1.0 + self.apd_uzama_katsayisi * herg_blokaj_orani))

    def cyp450_yikim_hizi(self, ilac_kons_uM: float, atp_kaybi: float = 0.0) -> float:
        """Michaelis-Menten kinetiği ve mitokondriyal ATP kaybıyla karaciğer metabolizma hızını verir."""
        if ilac_kons_uM < 0.0 or not 0.0 <= atp_kaybi <= 1.0:
            raise ValueError("Geçersiz konsantrasyon veya ATP kaybı değeri.")
        etkin_vmax = self.bazal_cyp450_vmax * (1.0 - 0.5 * atp_kaybi)
        return float(etkin_vmax * ilac_kons_uM / (self.cyp_km_uM + ilac_kons_uM))


if __name__ == "__main__":
    kapi = GenetikMantikKapisi()
    hucre = KardiyomiyositVeHepatositModeli()
    print(f"Genetik VE(0.9, 0.85) çıkışı: {kapi.ve_kapisi(0.9, 0.85):.3f}")
    print(f"%60 hERG blokajında APD90   : {hucre.apd90_hesapla(0.60):.1f} ms")
    print(f"Hepatosit CYP450 yıkım hızı : {hucre.cyp450_yikim_hizi(3.5, 0.2):.4f} uM/saat")
