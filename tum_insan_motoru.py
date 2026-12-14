"""
Birleşik Dijital İnsan İkizi Motoru (Katman 1 - 7):
Açık kaynak ekosistem adaptörlerini (OpenMM, VCell, Cells/COBRApy, PhysiCell,
openCARP/NEURON, OpenCOR/libCellML, Pulse/OpenHumSim) tek bir kapalı-döngü
insan fizyolojisi ve farmakokinetik simülatöründe birleştirir.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.integrate import solve_ivp

_KOK_DIZIN = str(Path(__file__).resolve().parent)
if _KOK_DIZIN not in sys.path:
    sys.path.insert(0, _KOK_DIZIN)

from adaptorler.motor_adaptorleri import EkosistemOrkestratoru
from cekirdek_simulasyon.katman_1_molekuler import iyon_kanali_blokaji
from cekirdek_simulasyon.katman_2_organel import MitokondriEnerjiModeli
from cekirdek_simulasyon.katman_3_hucre import (
    GenetikMantikKapisi,
    KardiyomiyositVeHepatositModeli,
)
from cekirdek_simulasyon.katman_4_doku_malzeme import DokuDifuzyonSimulasyonu

SenaryoTipi = Literal["dinlenme", "egzersiz", "ilac_toksisitesi", "hipoksi", "enflamasyon"]


@dataclass
class HastaProfili:
    """Bireyselleştirilmiş dijital ikiz fizyolojik parametreleri."""

    ad: str = "Standart Referans İkiz"
    yas: int = 32
    kutle_kg: float = 70.0
    cyp450_carpani: float = 1.0
    bazal_kalp_hizi_bpm: float = 72.0
    mitokondri_rezervi: float = 1.0


@dataclass
class SenaryoAyarlari:
    """Tüm insan simülasyonu senaryo ve çevresel stres ayarları."""

    senaryo_tipi: SenaryoTipi = "dinlenme"
    sure_saat: float = 24.0
    ilac_dozu_umol: float = 40.0
    ic50_herg_uM: float = 2.8
    mitokondri_ec50_uM: float = 5.5
    egzersiz_siddeti: float = 0.0
    oksijen_orani: float = 1.0
    enflamasyon_yuku: float = 0.0

    @classmethod
    def hazir_senaryo(cls, tip: SenaryoTipi) -> "SenaryoAyarlari":
        """Hazır klinik ve fizyolojik test senaryoları üretir."""
        if tip == "dinlenme":
            return cls(senaryo_tipi="dinlenme", ilac_dozu_umol=0.0)
        if tip == "egzersiz":
            return cls(
                senaryo_tipi="egzersiz",
                sure_saat=6.0,
                ilac_dozu_umol=0.0,
                egzersiz_siddeti=0.80,
                oksijen_orani=0.95,
            )
        if tip == "ilac_toksisitesi":
            return cls(
                senaryo_tipi="ilac_toksisitesi",
                sure_saat=24.0,
                ilac_dozu_umol=110.0,
                ic50_herg_uM=2.2,
                mitokondri_ec50_uM=4.2,
            )
        if tip == "hipoksi":
            return cls(
                senaryo_tipi="hipoksi",
                sure_saat=12.0,
                ilac_dozu_umol=0.0,
                oksijen_orani=0.45,
            )
        if tip == "enflamasyon":
            return cls(
                senaryo_tipi="enflamasyon",
                sure_saat=24.0,
                ilac_dozu_umol=30.0,
                enflamasyon_yuku=0.85,
            )
        raise ValueError(f"Bilinmeyen senaryo tipi: {tip}")


class TumInsanDijitalIkizi:
    """
    Molekülden tüm organizmaya 7 katmanı eşzamanlı ve kapalı-döngü olarak
    simüle eden birleşik Dijital İnsan İkizi motoru.
    """

    def __init__(self, kok_dizin: str | Path | None = None) -> None:
        self.orkestrator = EkosistemOrkestratoru(kok_dizin)

    def simule_et(
        self,
        hasta: HastaProfili | None = None,
        senaryo: SenaryoAyarlari | None = None,
    ) -> dict[str, Any]:
        """7 katman boyunca bütünleşik sistemik zaman serilerini ve biyomimetik çıkarımları hesaplar."""
        hasta = hasta or HastaProfili()
        senaryo = senaryo or SenaryoAyarlari()

        kutle_carpani = max(0.5, hasta.kutle_kg / 70.0)
        etkin_klirens = 12.0 * hasta.cyp450_carpani * (1.0 - 0.25 * senaryo.enflamasyon_yuku)
        pbpk_doz = senaryo.ilac_dozu_umol / kutle_carpani

        # Katman 7 adaptörü (PBPK zaman serisi)
        katman7 = self.orkestrator.tum_insan.calistir(
            doz_umol=pbpk_doz,
            karaciger_klirens_L_h=max(1.0, etkin_klirens),
        )
        t_grid = np.linspace(0.0, senaryo.sure_saat, 160)
        pbpk_ts = katman7["zaman_serisi"]
        kalp_kons_serisi = np.interp(t_grid, pbpk_ts["zaman_saat"], pbpk_ts["kalp_uM"])
        kc_kons_serisi = np.interp(t_grid, pbpk_ts["zaman_saat"], pbpk_ts["karaciger_uM"])

        mitokondri = MitokondriEnerjiModeli(toksisite_ec50_uM=senaryo.mitokondri_ec50_uM)
        hucre = KardiyomiyositVeHepatositModeli()
        gen_kapi = GenetikMantikKapisi()

        # Birleşik sistemik durum ODE'si: [atp, ros, qtc_ms, kalp_hizi_bpm, map_mmHg]
        def birlesik_ode(t: float, y: list[float]) -> list[float]:
            atp, ros, qtc, hr, map_p = y
            c_kalp = float(np.interp(t, t_grid, kalp_kons_serisi))
            c_kc = float(np.interp(t, t_grid, kc_kons_serisi))

            # Katman 1 -> 2: Moleküler blokaj ve mitokondriyal stres
            blokaj = iyon_kanali_blokaji(c_kalp, senaryo.ic50_herg_uM)
            ilac_atp_kaybi = mitokondri.atp_kaybi_orani(c_kc)

            # Oksijen + egzersiz talebi + ilaç toksisitesi altında ATP / ROS dengesi
            o2_faktoru = float(np.clip(senaryo.oksijen_orani, 0.2, 1.0))
            atp_uretim = 0.90 * hasta.mitokondri_rezervi * o2_faktoru * (1.0 - ilac_atp_kaybi)
            atp_tuketim = 0.85 * (1.0 + 0.35 * senaryo.egzersiz_siddeti + 0.15 * senaryo.enflamasyon_yuku)
            d_atp = atp_uretim - atp_tuketim * atp
            d_ros = (
                0.45 * ilac_atp_kaybi
                + 0.35 * (1.0 - o2_faktoru)
                + 0.25 * senaryo.enflamasyon_yuku
                - 0.30 * ros
            )

            # Katman 3 -> 5: Hücresel APD90 ve QTc dinamiği
            apd90 = hucre.apd90_hesapla(blokaj)
            hedef_qtc = apd90 * (400.0 / 280.0)
            d_qtc = 0.7 * (hedef_qtc - qtc)

            # Katman 6: Otonom baroreseptör + egzersiz sempatik uyarımı + enflamasyon
            hedef_map = 93.0 - 16.0 * senaryo.enflamasyon_yuku + 12.0 * senaryo.egzersiz_siddeti
            sempatik_artis = 55.0 * senaryo.egzersiz_siddeti + 18.0 * senaryo.enflamasyon_yuku + 12.0 * (1.0 - o2_faktoru)
            qtc_freni = 0.04 * max(0.0, qtc - 410.0)
            baro_telafi = 0.35 * (hedef_map - map_p)
            hedef_hr = float(np.clip(hasta.bazal_kalp_hizi_bpm + sempatik_artis + baro_telafi - qtc_freni, 45.0, 175.0))
            d_hr = 1.2 * (hedef_hr - hr)
            d_map = 0.5 * (hedef_map * (hr / hasta.bazal_kalp_hizi_bpm) ** 0.2 - map_p)

            return [d_atp, d_ros, d_qtc, d_hr, d_map]

        y0 = [1.0, 0.05, 400.0, hasta.bazal_kalp_hizi_bpm, 93.0]
        sol = solve_ivp(birlesik_ode, [0.0, senaryo.sure_saat], y0, t_eval=t_grid, max_step=0.25)

        # Katman bazlı anlık adaptör çıktıları (pik/son durum)
        pik_kalp = float(np.max(kalp_kons_serisi))
        pik_kc = float(np.max(kc_kons_serisi))
        katman1 = self.orkestrator.molekuler.calistir(pik_kalp, senaryo.ic50_herg_uM)
        katman2 = self.orkestrator.organel.calistir(pik_kc, senaryo.mitokondri_ec50_uM)
        katman3 = self.orkestrator.hucre.calistir(pik_kc, katman1["herg_blokaj"], katman2["atp_kaybi"])

        # Katman 4: Doku difüzyon haritası
        doku_sim = DokuDifuzyonSimulasyonu(izgara_boyutu=(19, 19))
        doku_sim.merkez_kaynak_ekle(10.0 * senaryo.oksijen_orani + 0.05 * pbpk_doz)
        doku_haritasi = doku_sim.adim_at(adim_sayisi=60)

        # Katman 5: Organ uyarılabilirlik ve damar basıncı
        son_hr = float(sol.y[3][-1])
        katman5 = self.orkestrator.organ.calistir(
            uyari_akimi=0.5 * senaryo.oksijen_orani,
            kalp_hizi_bpm=son_hr,
        )

        # Genetik immün / inflamatuar anahtar (Katman 3)
        immun_yanit = gen_kapi.ve_kapisi(senaryo.enflamasyon_yuku + 0.1, float(np.max(sol.y[1])))

        # Bütüncül sağlık/homeostazi skoru [0, 100]
        pik_qtc = float(np.max(sol.y[2]))
        min_atp = float(np.min(sol.y[0]))
        maks_ros = float(np.max(sol.y[1]))
        ceza_qtc = max(0.0, (pik_qtc - 440.0) * 0.45)
        ceza_atp = max(0.0, (0.75 - min_atp) * 55.0)
        ceza_ros = max(0.0, (maks_ros - 0.35) * 35.0)
        homeostazi_skoru = float(np.clip(100.0 - ceza_qtc - ceza_atp - ceza_ros, 0.0, 100.0))

        return {
            "hasta": hasta,
            "senaryo": senaryo,
            "zaman_serileri": {
                "zaman_saat": sol.t,
                "atp_seviyesi": sol.y[0],
                "ros_seviyesi": sol.y[1],
                "qtc_ms": sol.y[2],
                "kalp_hizi_bpm": sol.y[3],
                "map_mmHg": sol.y[4],
                "kalp_kons_uM": kalp_kons_serisi,
                "karaciger_kons_uM": kc_kons_serisi,
            },
            "doku_haritasi": doku_haritasi,
            "katman_ozetleri": {
                "katman_1_molekuler": katman1,
                "katman_2_organel": katman2,
                "katman_3_hucre": {**katman3, "immun_gen_aktivasyonu": immun_yanit},
                "katman_4_doku": {
                    "arka_uc": self.orkestrator.doku.arka_uc_durumu()["aktif_arka_uc"],
                    "ortalama_doku_kons": float(np.mean(doku_haritasi)),
                },
                "katman_5_organ": katman5,
                "katman_6_sistem": {
                    "arka_uc": self.orkestrator.sistem.arka_uc_durumu()["aktif_arka_uc"],
                    "son_kalp_hizi_bpm": son_hr,
                    "son_map_mmHg": float(sol.y[4][-1]),
                },
                "katman_7_tum_insan": {
                    "arka_uc": katman7["arka_uc"],
                    "pik_kalp_uM": pik_kalp,
                    "pik_karaciger_uM": pik_kc,
                    "plazma_auc": katman7["plazma_auc"],
                },
            },
            "klinik_riskler": {
                "pik_qtc_ms": pik_qtc,
                "aritmi_riski": pik_qtc > 450.0,
                "min_atp": min_atp,
                "maks_ros": maks_ros,
                "homeostazi_skoru": homeostazi_skoru,
            },
            "biyomimetik_cikarimlar": {
                "atp_sentaz_verim_orani": katman2["atp_sentaz_verimi"],
                "kinesin_hizi_nm_s": katman1["kinesin_hizi_nm_s"],
                "otonom_adaptasyon_tepki_bpm": float(np.max(sol.y[3]) - hasta.bazal_kalp_hizi_bpm),
            },
            "arka_uc_durumlari": self.orkestrator.katman_durumlari(),
        }


if __name__ == "__main__":
    ikiz = TumInsanDijitalIkizi()
    for senaryo_adi in ("dinlenme", "egzersiz", "ilac_toksisitesi", "hipoksi", "enflamasyon"):
        sonuc = ikiz.simule_et(senaryo=SenaryoAyarlari.hazir_senaryo(senaryo_adi))
        risk = sonuc["klinik_riskler"]
        sis = sonuc["katman_ozetleri"]["katman_6_sistem"]
        print(
            f"[{senaryo_adi:<16}] Homeostazi: {risk['homeostazi_skoru']:5.1f}/100 | "
            f"Pik QTc: {risk['pik_qtc_ms']:5.1f} ms | "
            f"Min ATP: {risk['min_atp']:.2f} | "
            f"Son Nabız: {sis['son_kalp_hizi_bpm']:5.1f} bpm"
        )
