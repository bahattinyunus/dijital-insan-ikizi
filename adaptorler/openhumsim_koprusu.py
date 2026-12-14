"""
Gerçek Submodule Kod Entegrasyonu:
`ekosistem_repolari/katman_7_tum_insan/openhumsim_rl/src` içindeki 333 değişkenli
`HumanPhysiology` motorunu doğrudan içe aktarır ve çıktılarını (PBPK plazma/karaciğer
konsantrasyonu, potasyum, SpO2, MAP, kalp hızı) Katman 1-5 çekirdek modellerimizle
(hERG blokajı, Mitokondri ATP/ROS, Kardiyomiyosit APD90, 2B Doku Difüzyonu, P-QRS-T EKG)
uçtan uca birleştirir.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

_KOK_DIZIN = Path(__file__).resolve().parents[1]
_OPENHUMSIM_SRC = _KOK_DIZIN / "ekosistem_repolari" / "katman_7_tum_insan" / "openhumsim_rl" / "src"

for _p in (str(_KOK_DIZIN), str(_OPENHUMSIM_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cekirdek_simulasyon.katman_1_molekuler import iyon_kanali_blokaji
from cekirdek_simulasyon.katman_2_organel import MitokondriEnerjiModeli
from cekirdek_simulasyon.katman_3_hucre import KardiyomiyositVeHepatositModeli
from cekirdek_simulasyon.katman_4_doku_malzeme import DokuDifuzyonSimulasyonu
from cekirdek_simulasyon.katman_5_organ_donanim import ekg_dalgasi_uret


def openhumsim_hazir_mi() -> bool:
    """Çekilen OpenHumSim-RL submodule kaynak kodunun doğrudan içe aktarılabildiğini kontrol eder."""
    try:
        import openhumsim_rl.physiology  # noqa: F401
        return True
    except Exception:
        return False


class OpenHumSimBirlesikUrun:
    """
    Çekilen OpenHumSim-RL (333 fizyolojik durum değişkeni) motoru ile
    Katman 1-5 moleküler/organel/hücre/doku/EKG çözücülerini tek bir canlı
    Dijital İnsan İkizi ürününde birleştirir.
    """

    def __init__(self) -> None:
        if not openhumsim_hazir_mi():
            raise RuntimeError(
                "OpenHumSim-RL alt modülü bulunamadı. "
                "Lütfen `git submodule update --init --recursive` çalıştırın."
            )
        from openhumsim_rl.physiology import HumanConfig, HumanPhysiology, HumanState, Intervention

        self._HumanConfig = HumanConfig
        self._HumanPhysiology = HumanPhysiology
        self._HumanState = HumanState
        self._Intervention = Intervention

    def simule_et(
        self,
        sure_dk: float = 60.0,
        adim_dk: float = 5.0,
        egzersiz_siddeti: float = 0.0,
        oral_karbonhidrat_g: float = 0.0,
        insülin_unite: float = 0.0,
        oral_ilac_mg: float = 100.0,
        fio2: float = 0.21,
        serum_salin_ml: float = 0.0,
        ic50_herg_mg_l: float = 1.5,
        mitokondri_ec50_mg_l: float = 3.0,
    ) -> dict[str, Any]:
        """
        Gerçek OpenHumSim-RL 333-değişkenli fizyoloji motorunu adım adım entegre eder ve
        her adımda Katman 1-5 moleküler/hücresel/EKG çıktılarıyla birleştirir.
        """
        sim = self._HumanPhysiology(self._HumanConfig())
        durum = sim.initialize_state(self._HumanState())

        adim_sayisi = max(1, int(round(sure_dk / adim_dk)))
        mitokondri = MitokondriEnerjiModeli(toksisite_ec50_uM=mitokondri_ec50_mg_l)
        hucre = KardiyomiyositVeHepatositModeli()

        zamanlar: list[float] = [0.0]
        seriler: dict[str, list[float]] = {
            "kalp_hizi_bpm": [float(durum.heart_rate_bpm)],
            "sistolik_mmHg": [float(durum.systolic_pressure_mmHg)],
            "diyastolik_mmHg": [float(durum.diastolic_pressure_mmHg)],
            "map_mmHg": [float(durum.map_mmHg)],
            "kalp_debisi_L_dk": [float(durum.cardiac_output_l_min)],
            "spo2_yuzde": [float(durum.spo2_pct)],
            "pao2_mmHg": [float(durum.pao2_mmHg)],
            "paco2_mmHg": [float(durum.paco2_mmHg)],
            "kan_ph": [float(durum.ph_arterial)],
            "solunum_hizi_dk": [float(durum.respiratory_rate_bpm)],
            "glikoz_mg_dl": [float(durum.glucose_mg_dl)],
            "insulin_uU_ml": [float(durum.insulin_uU_ml)],
            "laktat_mmol_l": [float(durum.lactate_mmol_l)],
            "gfr_ml_dk": [float(durum.gfr_ml_min)],
            "potasyum_mmol_l": [float(durum.potassium_mmol_l)],
            "sodyum_mmol_l": [float(durum.sodium_mmol_l)],
            "pbpk_plazma_mg_l": [float(durum.probe_plasma_mg_l)],
            "pbpk_karaciger_mg_l": [float(durum.probe_liver_mg_l)],
            "herg_blokaj_yuzde": [0.0],
            "atp_seviyesi": [1.0],
            "qtc_ms": [400.0],
        }

        for adim in range(1, adim_sayisi + 1):
            # İlk adımda oral öğün, insülin, oral ilaç ve salin bolusu uygulanır; sürekli müdahaleler sürer
            mudahale = self._Intervention(
                exercise_intensity=float(egzersiz_siddeti),
                fio2=float(fio2),
                oral_carbs_g=float(oral_karbonhidrat_g) if adim == 1 else 0.0,
                insulin_model_units=float(insülin_unite) if adim == 1 else 0.0,
                oral_probe_mg=float(oral_ilac_mg) if adim == 1 else 0.0,
                saline_ml=float(serum_salin_ml) if adim == 1 else 0.0,
            )
            durum = sim.integrate(durum, mudahale, duration_min=float(adim_dk))
            zamanlar.append(adim * adim_dk)

            # OpenHumSim-RL (Katman 7) -> Katman 1-3 köprüsü
            plazma_kons = max(0.0, float(durum.probe_plasma_mg_l))
            kc_kons = max(0.0, float(durum.probe_liver_mg_l))
            herg_blokaj = iyon_kanali_blokaji(plazma_kons, ic50_herg_mg_l)
            atp_kaybi = mitokondri.atp_kaybi_orani(kc_kons)
            o2_orani = float(np.clip(float(durum.spo2_pct) / 98.0, 0.35, 1.0))
            anlik_atp = float(np.clip(o2_orani * (1.0 - atp_kaybi), 0.1, 1.0))

            # Hipokalemi QTc çarpanı (OpenHumSim-RL gerçek serum potasyumundan)
            k_mmol = float(durum.potassium_mmol_l)
            k_carpani = 1.0 + max(0.0, (3.8 - k_mmol) * 0.08)
            apd90 = hucre.apd90_hesapla(herg_blokaj)
            qtc_ms = apd90 * (400.0 / 280.0) * k_carpani

            seriler["kalp_hizi_bpm"].append(float(durum.heart_rate_bpm))
            seriler["sistolik_mmHg"].append(float(durum.systolic_pressure_mmHg))
            seriler["diyastolik_mmHg"].append(float(durum.diastolic_pressure_mmHg))
            seriler["map_mmHg"].append(float(durum.map_mmHg))
            seriler["kalp_debisi_L_dk"].append(float(durum.cardiac_output_l_min))
            seriler["spo2_yuzde"].append(float(durum.spo2_pct))
            seriler["pao2_mmHg"].append(float(durum.pao2_mmHg))
            seriler["paco2_mmHg"].append(float(durum.paco2_mmHg))
            seriler["kan_ph"].append(float(durum.ph_arterial))
            seriler["solunum_hizi_dk"].append(float(durum.respiratory_rate_bpm))
            seriler["glikoz_mg_dl"].append(float(durum.glucose_mg_dl))
            seriler["insulin_uU_ml"].append(float(durum.insulin_uU_ml))
            seriler["laktat_mmol_l"].append(float(durum.lactate_mmol_l))
            seriler["gfr_ml_dk"].append(float(durum.gfr_ml_min))
            seriler["potasyum_mmol_l"].append(k_mmol)
            seriler["sodyum_mmol_l"].append(float(durum.sodium_mmol_l))
            seriler["pbpk_plazma_mg_l"].append(plazma_kons)
            seriler["pbpk_karaciger_mg_l"].append(kc_kons)
            seriler["herg_blokaj_yuzde"].append(herg_blokaj * 100.0)
            seriler["atp_seviyesi"].append(anlik_atp)
            seriler["qtc_ms"].append(qtc_ms)

        # Katman 4 (2B Doku Difüzyon Haritası) & Katman 5 (Sentetik P-QRS-T EKG)
        doku = DokuDifuzyonSimulasyonu(izgara_boyutu=(19, 19))
        doku.merkez_kaynak_ekle(10.0 * (float(durum.spo2_pct) / 100.0) + 2.0 * max(seriler["pbpk_plazma_mg_l"]))
        doku_haritasi = doku.adim_at(adim_sayisi=60)

        pik_qtc = float(max(seriler["qtc_ms"]))
        son_hr = float(seriler["kalp_hizi_bpm"][-1])
        ekg = ekg_dalgasi_uret(kalp_hizi_bpm=son_hr, qtc_ms=pik_qtc, sure_s=3.0)

        return {
            "motor": "OpenHumSim-RL (333 degisken) + Katman 1-5 Cekirdek Fizik",
            "toplam_durum_degiskeni": len(self._HumanState.__dataclass_fields__),
            "zaman_dk": np.array(zamanlar, dtype=float),
            "seriler": {k: np.array(v, dtype=float) for k, v in seriler.items()},
            "doku_haritasi": doku_haritasi,
            "ekg_sinyali": ekg,
            "son_ozet": {
                "kalp_hizi_bpm": son_hr,
                "tansiyon_mmHg": f"{seriler['sistolik_mmHg'][-1]:.0f}/{seriler['diyastolik_mmHg'][-1]:.0f}",
                "map_mmHg": float(seriler["map_mmHg"][-1]),
                "kalp_debisi_L_dk": float(seriler["kalp_debisi_L_dk"][-1]),
                "spo2_yuzde": float(seriler["spo2_yuzde"][-1]),
                "kan_ph": float(seriler["kan_ph"][-1]),
                "glikoz_mg_dl": float(seriler["glikoz_mg_dl"][-1]),
                "insulin_uU_ml": float(seriler["insulin_uU_ml"][-1]),
                "laktat_mmol_l": float(seriler["laktat_mmol_l"][-1]),
                "gfr_ml_dk": float(seriler["gfr_ml_dk"][-1]),
                "potasyum_mmol_l": float(seriler["potasyum_mmol_l"][-1]),
                "pik_pbpk_plazma_mg_l": float(max(seriler["pbpk_plazma_mg_l"])),
                "pik_qtc_ms": pik_qtc,
                "min_atp": float(min(seriler["atp_seviyesi"])),
            },
        }


if __name__ == "__main__":
    urun = OpenHumSimBirlesikUrun()
    sonuc = urun.simule_et(
        sure_dk=45.0,
        adim_dk=5.0,
        egzersiz_siddeti=0.45,
        oral_karbonhidrat_g=50.0,
        oral_ilac_mg=120.0,
    )
    oz = sonuc["son_ozet"]
    print(f"=== CANLI BİRLEŞİK ÜRÜN: {sonuc['motor']} ===")
    print(f"Toplam Fizyolojik Durum : {sonuc['toplam_durum_degiskeni']} değişken")
    print(f"Nabız / Tansiyon / Debi : {oz['kalp_hizi_bpm']:.1f} bpm | {oz['tansiyon_mmHg']} mmHg | {oz['kalp_debisi_L_dk']:.2f} L/dk")
    print(f"SpO2 / Kan pH / Laktat  : %{oz['spo2_yuzde']:.1f} | pH {oz['kan_ph']:.2f} | {oz['laktat_mmol_l']:.2f} mmol/L")
    print(f"Glikoz / İnsülin / GFR  : {oz['glikoz_mg_dl']:.1f} mg/dL | {oz['insulin_uU_ml']:.1f} uU/mL | {oz['gfr_ml_dk']:.1f} mL/dk")
    print(f"PBPK Pik / Pik QTc / ATP: {oz['pik_pbpk_plazma_mg_l']:.3f} mg/L | {oz['pik_qtc_ms']:.1f} ms | Min ATP {oz['min_atp']:.2f}")
