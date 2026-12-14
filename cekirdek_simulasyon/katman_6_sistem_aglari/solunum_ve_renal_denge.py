"""Katman 6: Solunum Gaz Değişimi (PaO2/PaCO2/pH/SpO2) ve Renal Elektrolit (GFR/K+) Dengesi."""

from __future__ import annotations

import math


class SolunumVeKanGazlariModeli:
    """
    Alveoler oksijen basıncı, hemoglobin oksijen satürasyonu (SpO2 Hill eğrisi),
    karbondioksit ventilasyonu, arteriyel kan pH'ı ve solunum hızı (RR) tepkisini hesaplar.
    """

    def __init__(self, bazal_solunum_hizi_dk: float = 14.0, p50_mmHg: float = 26.8) -> None:
        self.bazal_rr = bazal_solunum_hizi_dk
        self.p50 = p50_mmHg

    def hesapla(
        self,
        oksijen_orani: float = 1.0,
        egzersiz_siddeti: float = 0.0,
        enflamasyon_yuku: float = 0.0,
    ) -> dict[str, float]:
        """Verilen fizyolojik yük altında PaO2, SpO2, PaCO2, kan pH ve solunum hızını döndürür."""
        o2 = max(0.2, min(1.0, oksijen_orani))
        # Hipoksik ve metabolik uyarı ile kemoreseptör solunum hızı artışı
        rr = self.bazal_rr * (1.0 + 1.45 * egzersiz_siddeti + 0.65 * (1.0 - o2) + 0.40 * enflamasyon_yuku)
        rr = float(max(8.0, min(42.0, rr)))

        # Alveoler-arteriyel O2 (normal ~95 mmHg)
        pao2 = 96.0 * o2 - 12.0 * enflamasyon_yuku - 4.0 * egzersiz_siddeti
        pao2 = float(max(28.0, min(105.0, pao2)))

        # Hemoglobin-O2 ayrışma eğrisi (Hill n=2.7)
        n_hill = 2.7
        spo2 = 100.0 * (pao2 ** n_hill) / ((pao2 ** n_hill) + (self.p50 ** n_hill))

        # PaCO2 (normal ~40 mmHg): egzersiz/enflamasyonda ventilasyonla dengelenir, ağır stres hafif tutabilir
        paco2 = 40.0 + 6.0 * egzersiz_siddeti * (1.0 - 0.65 * min(1.0, (rr - self.bazal_rr) / 15.0)) + 5.5 * enflamasyon_yuku
        paco2 = float(max(26.0, min(62.0, paco2)))

        # Henderson-Hasselbalch (HCO3- = 24 mEq/L metabolik asidoz/laktat düzeltmeli)
        hco3 = max(14.0, 24.0 - 4.0 * max(0.0, 0.85 - o2) - 2.5 * egzersiz_siddeti - 3.0 * enflamasyon_yuku)
        kan_ph = 6.1 + math.log10(hco3 / (0.03 * paco2))

        return {
            "pao2_mmHg": float(pao2),
            "spo2_yuzde": float(spo2),
            "paco2_mmHg": float(paco2),
            "kan_ph": float(kan_ph),
            "solunum_hizi_dk": float(rr),
        }


class RenalElektrolitDengesi:
    """
    Böbrek glomerüler filtrasyon hızı (GFR) ve serum potasyum (K+) dengesini modeller.
    Serum potasyumundaki düşüş veya GFR azalması kardiyak hERG repolarizasyon riskini artırır.
    """

    def __init__(self, bazal_gfr_ml_dk: float = 95.0, bazal_potasyum_mEq_L: float = 4.2) -> None:
        if bazal_gfr_ml_dk <= 0.0 or bazal_potasyum_mEq_L <= 0.0:
            raise ValueError("Bazal GFR ve potasyum pozitif olmalıdır.")
        self.bazal_gfr = bazal_gfr_ml_dk
        self.bazal_k = bazal_potasyum_mEq_L

    def hesapla(
        self,
        map_mmHg: float = 93.0,
        atp_kaybi: float = 0.0,
        enflamasyon_yuku: float = 0.0,
    ) -> dict[str, float]:
        """MAP ve hücresel stres altında etkin GFR, potasyum ve QTc duyarlılık çarpanını verir."""
        basinc_faktoru = max(0.35, min(1.25, map_mmHg / 93.0))
        etkin_gfr = self.bazal_gfr * basinc_faktoru * (1.0 - 0.30 * enflamasyon_yuku - 0.20 * atp_kaybi)
        etkin_gfr = float(max(12.0, etkin_gfr))

        # Hücre lizisi/asidoz potasyumu hafif yükseltirken stres kaynaklı sapma oluşur
        potasyum = self.bazal_k + 0.55 * atp_kaybi + 0.35 * max(0.0, 1.0 - etkin_gfr / self.bazal_gfr)
        potasyum = float(max(2.6, min(6.8, potasyum)))

        # Hipokalemi (<3.5) hERG repolarizasyon rezervini düşürerek QTc uzamasını artırır
        qtc_elektrolit_carpani = 1.0 + max(0.0, (3.8 - potasyum) * 0.08)

        return {
            "gfr_ml_dk": etkin_gfr,
            "potasyum_mEq_L": potasyum,
            "renal_klirens_carpani": float(etkin_gfr / 95.0),
            "qtc_elektrolit_carpani": float(qtc_elektrolit_carpani),
        }


if __name__ == "__main__":
    sol = SolunumVeKanGazlariModeli().hesapla(oksijen_orani=0.55, egzersiz_siddeti=0.2)
    ren = RenalElektrolitDengesi().hesapla(map_mmHg=78.0, atp_kaybi=0.3)
    print(f"SpO2: %{sol['spo2_yuzde']:.1f} | PaO2: {sol['pao2_mmHg']:.1f} mmHg | pH: {sol['kan_ph']:.2f} | RR: {sol['solunum_hizi_dk']:.1f}/dk")
    print(f"GFR : {ren['gfr_ml_dk']:.1f} mL/dk | K+: {ren['potasyum_mEq_L']:.2f} mEq/L")
