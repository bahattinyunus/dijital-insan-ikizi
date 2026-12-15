"""
Otonom Kapalı-Döngü Klinik Tedavi Ajanı (OpenHumSim-RL 333-Değişkenli Motor Üzerinde):
Ağır hipoksi + hiperglisemi krizine giren bir dijital ikizi müdahalesiz senaryo ile
kıyaslayarak, anlık SpO2, glikoz ve MAP telemetrisine göre FiO2, insülin ve IV salin
dozajını otonom olarak yönetip hastayı stabilize eder.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_KOK_DIZIN = Path(__file__).resolve().parents[1]
_OPENHUMSIM_SRC = _KOK_DIZIN / "ekosistem_repolari" / "katman_7_tum_insan" / "openhumsim_rl" / "src"

for _p in (str(_KOK_DIZIN), str(_OPENHUMSIM_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


class OtonomKlinikTedaviAjani:
    """
    OpenHumSim-RL 333-değişkenli fizyoloji motorunda kapalı-döngü (closed-loop)
    otonom yoğun bakım tedavi kontrolcüsü.
    """

    def __init__(self) -> None:
        from openhumsim_rl.physiology import HumanConfig, HumanPhysiology, HumanState, Intervention

        self._HumanConfig = HumanConfig
        self._HumanPhysiology = HumanPhysiology
        self._HumanState = HumanState
        self._Intervention = Intervention

    def kriz_ve_kurtarma_kiyasla(self, sure_dk: float = 40.0, adim_dk: float = 5.0) -> dict[str, Any]:
        """
        Aynı kriz başlangıcını (yüksek glikoz yükü + düşük başlangıç oksijeni)
        1) Müdahalesiz ve 2) Otonom Klinik Ajan kontrolünde koşup farkı raporlar.
        """
        adimlar = max(2, int(round(sure_dk / adim_dk)))

        def _kostur(ajan_aktif: bool) -> dict[str, list[float]]:
            sim = self._HumanPhysiology(self._HumanConfig())
            durum = sim.initialize_state(self._HumanState())
            iz = {
                "zaman_dk": [0.0],
                "spo2_yuzde": [float(durum.spo2_pct)],
                "glikoz_mg_dl": [float(durum.glucose_mg_dl)],
                "kalp_hizi_bpm": [float(durum.heart_rate_bpm)],
                "map_mmHg": [float(durum.map_mmHg)],
                "fio2_uygulanan": [0.21],
                "insulin_uygulanan": [0.0],
            }

            for adim in range(1, adimlar + 1):
                # Kriz ortamı: düşük ortam oksijeni (FiO2=0.14) ve 1. adımda 90g glikoz yükü + egzersiz stresi
                baz_fio2 = 0.14
                baz_karb = 90.0 if adim == 1 else 0.0
                insulin = 0.0
                salin = 0.0

                if ajan_aktif:
                    # Kapalı-döngü otonom karar mekanizması
                    if float(durum.spo2_pct) < 94.0:
                        baz_fio2 = min(0.55, 0.21 + 0.025 * (96.0 - float(durum.spo2_pct)))
                    else:
                        baz_fio2 = 0.24
                    if float(durum.glucose_mg_dl) > 135.0:
                        insulin = min(4.0, (float(durum.glucose_mg_dl) - 120.0) * 0.03)
                    if float(durum.map_mmHg) < 75.0:
                        salin = 150.0

                mudahale = self._Intervention(
                    fio2=baz_fio2,
                    oral_carbs_g=baz_karb,
                    insulin_model_units=insulin,
                    saline_ml=salin,
                    exercise_intensity=0.25,
                )
                durum = sim.integrate(durum, mudahale, duration_min=adim_dk)
                iz["zaman_dk"].append(adim * adim_dk)
                iz["spo2_yuzde"].append(float(durum.spo2_pct))
                iz["glikoz_mg_dl"].append(float(durum.glucose_mg_dl))
                iz["kalp_hizi_bpm"].append(float(durum.heart_rate_bpm))
                iz["map_mmHg"].append(float(durum.map_mmHg))
                iz["fio2_uygulanan"].append(baz_fio2)
                iz["insulin_uygulanan"].append(insulin)
            return iz

        mudahalesiz = _kostur(ajan_aktif=False)
        ajanli = _kostur(ajan_aktif=True)

        return {
            "mudahalesiz": mudahalesiz,
            "otonom_ajan": ajanli,
            "ozet": {
                "mudahalesiz_min_spo2": float(min(mudahalesiz["spo2_yuzde"])),
                "ajan_min_spo2": float(min(ajanli["spo2_yuzde"])),
                "mudahalesiz_pik_glikoz": float(max(mudahalesiz["glikoz_mg_dl"])),
                "ajan_pik_glikoz": float(max(ajanli["glikoz_mg_dl"])),
                "spo2_kazanci_puan": float(ajanli["spo2_yuzde"][-1] - mudahalesiz["spo2_yuzde"][-1]),
                "glikoz_dususu_mg_dl": float(mudahalesiz["glikoz_mg_dl"][-1] - ajanli["glikoz_mg_dl"][-1]),
            },
        }


if __name__ == "__main__":
    sonuc = OtonomKlinikTedaviAjani().kriz_ve_kurtarma_kiyasla(sure_dk=30.0, adim_dk=5.0)
    oz = sonuc["ozet"]
    print("=== OTONOM KLİNİK TEDAVİ AJANI KIYASLAMASI (OpenHumSim-RL) ===")
    print(f"Müdahalesiz Min SpO2  : %{oz['mudahalesiz_min_spo2']:.1f}  -> Ajanlı: %{oz['ajan_min_spo2']:.1f}")
    print(f"Müdahalesiz Pik Glikoz: {oz['mudahalesiz_pik_glikoz']:.1f} -> Ajanlı: {oz['ajan_pik_glikoz']:.1f} mg/dL")
    print(f"Son SpO2 Kazancı      : +{oz['spo2_kazanci_puan']:.1f} puan | Glikoz Düşüşü: {oz['glikoz_dususu_mg_dl']:.1f} mg/dL")
