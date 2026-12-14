"""
7 katmanlı açık kaynak motorlar için birleşik adaptör katmanı.
Ortamda kurulu harici bir motor (ör. openmm, cobra, neuron, pulse) varsa algılar;
yoksa kesintisiz olarak `cekirdek_simulasyon` fizik çözücülerine düşer (graceful fallback).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np

_KOK_DIZIN = str(Path(__file__).resolve().parents[1])
if _KOK_DIZIN not in sys.path:
    sys.path.insert(0, _KOK_DIZIN)

from cekirdek_simulasyon.katman_1_molekuler import (
    KinesinMolekulerMotor,
    baglanma_serbest_enerjisi,
    iyon_kanali_blokaji,
)
from cekirdek_simulasyon.katman_2_organel import MitokondriEnerjiModeli
from cekirdek_simulasyon.katman_3_hucre import KardiyomiyositVeHepatositModeli
from cekirdek_simulasyon.katman_4_doku_malzeme import DokuDifuzyonSimulasyonu
from cekirdek_simulasyon.katman_5_organ_donanim import (
    FitzHughNagumoKalpVeNoron,
    WindkesselDamarPompasi,
)
from cekirdek_simulasyon.katman_6_sistem_aglari import BaroreseptorOtonomKontrol
from cekirdek_simulasyon.katman_7_tum_organizma import CokBolmeliPBPKModeli


class TemelMotorAdaptoru:
    """Tüm katman adaptörleri için ortak durum ve arka uç çözümleme arayüzü."""

    katman_no: int = 0
    ad: str = "Temel"
    aday_paketler: tuple[str, ...] = ()
    submodule_yollari: tuple[str, ...] = ()

    def __init__(self, kok_dizin: str | Path | None = None) -> None:
        self.kok_dizin = Path(kok_dizin) if kok_dizin is not None else Path(__file__).resolve().parents[1]

    def arka_uc_durumu(self) -> dict[str, Any]:
        """Aktif Python paketi ve yerel submodule kaynaklarının durumunu döndürür."""
        kurulu_paketler = [p for p in self.aday_paketler if importlib.util.find_spec(p) is not None]
        mevcut_submoduller = [
            yol for yol in self.submodule_yollari
            if (self.kok_dizin / yol).is_dir() and any((self.kok_dizin / yol).iterdir())
        ]
        if kurulu_paketler:
            aktif = f"harici:{kurulu_paketler[0]}"
        elif mevcut_submoduller:
            aktif = "submodule_kaynak+cekirdek_fizik"
        else:
            aktif = "cekirdek_fizik"
        return {
            "katman": self.katman_no,
            "adaptor": self.ad,
            "aktif_arka_uc": aktif,
            "kurulu_paketler": kurulu_paketler,
            "mevcut_submoduller": mevcut_submoduller,
        }


class MolekulerMotorAdaptoru(TemelMotorAdaptoru):
    katman_no = 1
    ad = "OpenMM / Boltz Adaptörü"
    aday_paketler = ("openmm", "boltz")
    submodule_yollari = (
        "ekosistem_repolari/katman_1_molekuler/openmm",
        "ekosistem_repolari/katman_1_molekuler/boltz",
    )

    def calistir(
        self,
        plazma_kons_uM: float,
        ic50_herg_uM: float,
        yuk_kuvveti_pN: float = 2.5,
    ) -> dict[str, Any]:
        blokaj = iyon_kanali_blokaji(plazma_kons_uM, ic50_herg_uM)
        delta_g = baglanma_serbest_enerjisi(max(ic50_herg_uM, 1e-6) * 1e-6)
        motor = KinesinMolekulerMotor()
        return {
            "arka_uc": self.arka_uc_durumu()["aktif_arka_uc"],
            "herg_blokaj": blokaj,
            "baglanma_delta_g_kJ_mol": delta_g,
            "kinesin_hizi_nm_s": motor.hiz_hesapla(yuk_kuvveti_pN),
        }


class OrganelMotorAdaptoru(TemelMotorAdaptoru):
    katman_no = 2
    ad = "Tellurium / MCell Adaptörü"
    aday_paketler = ("tellurium", "mcell")
    submodule_yollari = (
        "ekosistem_repolari/katman_2_organel/tellurium",
        "ekosistem_repolari/katman_2_organel/mcell",
    )

    def calistir(self, ilac_kons_uM: float, toksisite_ec50_uM: float = 5.5, proton_mv: float = 180.0) -> dict[str, Any]:
        mito = MitokondriEnerjiModeli(toksisite_ec50_uM=toksisite_ec50_uM)
        atp_kaybi = mito.atp_kaybi_orani(ilac_kons_uM)
        dinamik = mito.ros_ve_atp_dinamigi_simule_et(ilac_kons_uM, sure_saat=12.0)
        return {
            "arka_uc": self.arka_uc_durumu()["aktif_arka_uc"],
            "atp_kaybi": atp_kaybi,
            "atp_sentaz_verimi": mito.atp_sentaz_verimi(proton_mv * (1.0 - 0.35 * atp_kaybi)),
            "son_atp_seviyesi": float(dinamik["atp_seviyesi"][-1]),
            "son_ros_seviyesi": float(dinamik["ros_seviyesi"][-1]),
        }


class HucreMotorAdaptoru(TemelMotorAdaptoru):
    katman_no = 3
    ad = "Eidosoma Cells / COBRApy Adaptörü"
    aday_paketler = ("cobra", "cells")
    submodule_yollari = (
        "ekosistem_repolari/katman_3_hucre/cells",
        "ekosistem_repolari/katman_3_hucre/cobrapy",
    )

    def calistir(self, ilac_kons_uM: float, herg_blokaj: float, atp_kaybi: float) -> dict[str, Any]:
        hucre = KardiyomiyositVeHepatositModeli()
        return {
            "arka_uc": self.arka_uc_durumu()["aktif_arka_uc"],
            "apd90_ms": hucre.apd90_hesapla(herg_blokaj),
            "cyp450_yikim_hizi": hucre.cyp450_yikim_hizi(ilac_kons_uM, atp_kaybi),
        }


class DokuMotorAdaptoru(TemelMotorAdaptoru):
    katman_no = 4
    ad = "PhysiCell / CompuCell3D Adaptörü"
    aday_paketler = ("pyphysicell", "cc3d")
    submodule_yollari = (
        "ekosistem_repolari/katman_4_doku/physicell",
        "ekosistem_repolari/katman_4_doku/compucell3d",
    )

    def calistir(self, baslangic_kaynak: float = 10.0, adim_sayisi: int = 60) -> dict[str, Any]:
        doku = DokuDifuzyonSimulasyonu(izgara_boyutu=(19, 19))
        doku.merkez_kaynak_ekle(baslangic_kaynak)
        alan = doku.adim_at(adim_sayisi=adim_sayisi)
        return {
            "arka_uc": self.arka_uc_durumu()["aktif_arka_uc"],
            "ortalama_konsantrasyon": float(np.mean(alan)),
            "merkez_konsantrasyon": float(alan[9, 9]),
            "doku_haritasi": alan,
        }


class OrganMotorAdaptoru(TemelMotorAdaptoru):
    katman_no = 5
    ad = "openCARP / NEURON Adaptörü"
    aday_paketler = ("carputils", "neuron")
    submodule_yollari = (
        "ekosistem_repolari/katman_5_organ/opencarp",
        "ekosistem_repolari/katman_5_organ/neuron",
    )

    def calistir(self, uyari_akimi: float = 0.5, kalp_hizi_bpm: float = 72.0) -> dict[str, Any]:
        fhn = FitzHughNagumoKalpVeNoron().simule_et(uyari_akimi=uyari_akimi, sure_ms=80.0)
        pompa = WindkesselDamarPompasi(kalp_hizi_bpm=kalp_hizi_bpm).simule_et(sure_s=3.0)
        p = pompa["arteriyel_basinc_mmHg"]
        return {
            "arka_uc": self.arka_uc_durumu()["aktif_arka_uc"],
            "pik_aksiyon_potansiyeli": float(np.max(fhn["zar_potansiyeli"])),
            "sistolik_basinc_mmHg": float(np.max(p[-80:])),
            "diyastolik_basinc_mmHg": float(np.min(p[-80:])),
        }


class SistemMotorAdaptoru(TemelMotorAdaptoru):
    katman_no = 6
    ad = "OpenCOR / libCellML Adaptörü"
    aday_paketler = ("libcellml",)
    submodule_yollari = (
        "ekosistem_repolari/katman_6_sistem/opencor",
        "ekosistem_repolari/katman_6_sistem/libcellml",
    )

    def calistir(self, qtc_ms: float = 400.0, basinc_bozucu: float = 0.0) -> dict[str, Any]:
        otonom = BaroreseptorOtonomKontrol().simule_et(
            qtc_araligi_ms=qtc_ms,
            basinc_bozucu_etki=basinc_bozucu,
            sure_saat=10.0,
        )
        return {
            "arka_uc": self.arka_uc_durumu()["aktif_arka_uc"],
            "kalp_hizi_bpm": float(otonom["kalp_hizi_bpm"][-1]),
            "map_mmHg": float(otonom["map_mmHg"][-1]),
        }


class TumInsanMotorAdaptoru(TemelMotorAdaptoru):
    katman_no = 7
    ad = "Pulse Physiology Engine / OpenHumSim Adaptörü"
    aday_paketler = ("pulse", "openhumsim_rl")
    submodule_yollari = (
        "ekosistem_repolari/katman_7_tum_insan/pulse_engine",
        "ekosistem_repolari/katman_7_tum_insan/openhumsim_rl",
    )

    def arka_uc_durumu(self) -> dict[str, Any]:
        durum = super().arka_uc_durumu()
        from adaptorler.openhumsim_koprusu import openhumsim_hazir_mi

        if openhumsim_hazir_mi():
            durum["aktif_arka_uc"] = "canli_submodule:openhumsim_rl+cekirdek_fizik"
        return durum

    def calistir(self, doz_umol: float = 80.0, karaciger_klirens_L_h: float = 12.0) -> dict[str, Any]:
        pbpk = CokBolmeliPBPKModeli(karaciger_klirens_L_h=karaciger_klirens_L_h).simule_et(
            doz_umol=doz_umol,
            sure_saat=24.0,
        )
        return {
            "arka_uc": self.arka_uc_durumu()["aktif_arka_uc"],
            "pik_kalp_uM": float(np.max(pbpk["kalp_uM"])),
            "pik_karaciger_uM": float(np.max(pbpk["karaciger_uM"])),
            "plazma_auc": float(pbpk["plazma_auc"][0]),
            "zaman_serisi": pbpk,
        }


class EkosistemOrkestratoru:
    """7 katman adaptörünün tamamını tek bir orkestrasyon arayüzünde toplar."""

    def __init__(self, kok_dizin: str | Path | None = None) -> None:
        self.molekuler = MolekulerMotorAdaptoru(kok_dizin)
        self.organel = OrganelMotorAdaptoru(kok_dizin)
        self.hucre = HucreMotorAdaptoru(kok_dizin)
        self.doku = DokuMotorAdaptoru(kok_dizin)
        self.organ = OrganMotorAdaptoru(kok_dizin)
        self.sistem = SistemMotorAdaptoru(kok_dizin)
        self.tum_insan = TumInsanMotorAdaptoru(kok_dizin)

    def katman_durumlari(self) -> list[dict[str, Any]]:
        """Tüm 7 katman adaptörünün çalışma durumu listesini döndürür."""
        return [
            a.arka_uc_durumu()
            for a in (
                self.molekuler,
                self.organel,
                self.hucre,
                self.doku,
                self.organ,
                self.sistem,
                self.tum_insan,
            )
        ]


if __name__ == "__main__":
    ork = EkosistemOrkestratoru()
    for d in ork.katman_durumlari():
        print(f"Katman {d['katman']} ({d['adaptor']}): {d['aktif_arka_uc']}")
