"""
Kişiselleştirilmiş Dijital İkiz Fenotip Karşılaştırması ve
Otomatik Klinik + Biyomimetik Teknoloji Raporu Üreteci.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_KOK_DIZIN = str(Path(__file__).resolve().parents[1])
if _KOK_DIZIN not in sys.path:
    sys.path.insert(0, _KOK_DIZIN)

from tum_insan_motoru import HastaProfili, SenaryoAyarlari, TumInsanDijitalIkizi


def varsayilan_fenotipler() -> list[HastaProfili]:
    """Klinik karar desteği için 4 farklı genetik ve fizyolojik hasta fenotipi döndürür."""
    return [
        HastaProfili(
            ad="Sağlıklı Referans (Normal CYP450)",
            yas=30,
            kutle_kg=72.0,
            cyp450_carpani=1.0,
            bazal_kalp_hizi_bpm=70.0,
            mitokondri_rezervi=1.0,
            bazal_gfr_ml_dk=100.0,
            bazal_potasyum_mEq_L=4.2,
        ),
        HastaProfili(
            ad="Yavaş CYP450 Metabolizörü",
            yas=45,
            kutle_kg=68.0,
            cyp450_carpani=0.45,
            bazal_kalp_hizi_bpm=74.0,
            mitokondri_rezervi=0.95,
            bazal_gfr_ml_dk=90.0,
            bazal_potasyum_mEq_L=4.0,
        ),
        HastaProfili(
            ad="Kronik Böbrek Yetmezliği + Hipokalemi",
            yas=62,
            kutle_kg=65.0,
            cyp450_carpani=0.80,
            bazal_kalp_hizi_bpm=78.0,
            mitokondri_rezervi=0.82,
            bazal_gfr_ml_dk=35.0,
            bazal_potasyum_mEq_L=3.2,
        ),
        HastaProfili(
            ad="Yüksek Performanslı Sporcu",
            yas=24,
            kutle_kg=78.0,
            cyp450_carpani=1.30,
            bazal_kalp_hizi_bpm=56.0,
            mitokondri_rezervi=1.25,
            bazal_gfr_ml_dk=115.0,
            bazal_potasyum_mEq_L=4.4,
        ),
    ]


class KarsilastirmaliDijitalIkizAnalizi:
    """Aynı senaryoyu veya ilacı birden fazla hasta fenotipi üzerinde kıyaslar."""

    def __init__(self, kok_dizin: str | Path | None = None) -> None:
        self.motor = TumInsanDijitalIkizi(kok_dizin)

    def fenotipleri_kiyasla(
        self,
        senaryo: SenaryoAyarlari,
        fenotipler: list[HastaProfili] | None = None,
    ) -> list[dict[str, Any]]:
        """Her fenotip için temel klinik ve sistemik metrik satırlarını döndürür."""
        profiller = fenotipler or varsayilan_fenotipler()
        satirlar: list[dict[str, Any]] = []
        for profil in profiller:
            sonuc = self.motor.simule_et(hasta=profil, senaryo=senaryo)
            risk = sonuc["klinik_riskler"]
            sis = sonuc["katman_ozetleri"]["katman_6_sistem"]
            satirlar.append(
                {
                    "fenotip": profil.ad,
                    "homeostazi_skoru": round(risk["homeostazi_skoru"], 1),
                    "pik_qtc_ms": round(risk["pik_qtc_ms"], 1),
                    "aritmi_riski": risk["aritmi_riski"],
                    "min_atp": round(risk["min_atp"], 3),
                    "spo2_yuzde": round(risk["spo2_yuzde"], 1),
                    "son_nabiz_bpm": round(sis["son_kalp_hizi_bpm"], 1),
                    "son_gfr_ml_dk": round(sis["son_gfr_ml_dk"], 1),
                }
            )
        return satirlar


def rapor_olustur_markdown(sonuc: dict[str, Any]) -> str:
    """Bir `TumInsanDijitalIkizi.simule_et()` çıktısından Markdown raporu oluşturur."""
    hasta: HastaProfili = sonuc["hasta"]
    senaryo: SenaryoAyarlari = sonuc["senaryo"]
    risk = sonuc["klinik_riskler"]
    sis = sonuc["katman_ozetleri"]["katman_6_sistem"]
    biyo = sonuc["biyomimetik_cikarimlar"]

    satirlar = [
        f"# Dijital İnsan İkizi Simülasyon Raporu — {hasta.ad}",
        "",
        f"- **Senaryo:** `{senaryo.senaryo_tipi}` | **Süre:** {senaryo.sure_saat:.1f} saat | **İlaç Dozu:** {senaryo.ilac_dozu_umol:.1f} µmol",
        f"- **Profil:** Yaş {hasta.yas}, Kütle {hasta.kutle_kg:.1f} kg, CYP450 x{hasta.cyp450_carpani:.2f}, Bazal GFR {hasta.bazal_gfr_ml_dk:.1f} mL/dk",
        "",
        "## Klinik Risk ve Sistemik Homeostazi Özeti",
        f"- **Homeostazi Skoru:** {risk['homeostazi_skoru']:.1f} / 100",
        f"- **Pik QTc Aralığı:** {risk['pik_qtc_ms']:.1f} ms ({'KRİTİK RİSK (>450 ms)' if risk['aritmi_riski'] else 'Normal'})",
        f"- **SpO2 / Kan pH / Solunum:** %{sis['spo2_yuzde']:.1f} | pH {sis['kan_ph']:.2f} | {sis['solunum_hizi_dk']:.1f} nefes/dk",
        f"- **Minimum Hücresel ATP / Maks ROS:** {risk['min_atp']:.3f} / {risk['maks_ros']:.3f}",
        f"- **Son Kalp Hızı / MAP / GFR:** {sis['son_kalp_hizi_bpm']:.1f} bpm | {sis['son_map_mmHg']:.1f} mmHg | {sis['son_gfr_ml_dk']:.1f} mL/dk",
        "",
        "## Biyomimetik Mühendislik Çıkarımları",
        f"- **ATP Sentaz Termodinamik Verimi:** %{biyo['atp_sentaz_verim_orani'] * 100:.1f}",
        f"- **Kinesin Nanomotor Hızı:** {biyo['kinesin_hizi_nm_s']:.1f} nm/s",
        f"- **Otonom Kontrol Adaptasyon Tepkisi:** {biyo['otonom_adaptasyon_tepki_bpm']:+.1f} bpm",
        "",
    ]
    return "\n".join(satirlar)


if __name__ == "__main__":
    analiz = KarsilastirmaliDijitalIkizAnalizi()
    tablo = analiz.fenotipleri_kiyasla(SenaryoAyarlari.hazir_senaryo("ilac_toksisitesi"))
    print("=== FENOTİP KARŞILAŞTIRMASI (İlaç Toksisitesi Senaryosu) ===")
    for s in tablo:
        print(
            f"{s['fenotip']:<38} | Skor: {s['homeostazi_skoru']:5.1f} | "
            f"QTc: {s['pik_qtc_ms']:5.1f} ms | Risk: {str(s['aritmi_riski']):<5} | GFR: {s['son_gfr_ml_dk']:4.1f}"
        )
