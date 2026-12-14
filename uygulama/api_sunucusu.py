"""
Dijital İnsan İkizi FastAPI REST API Sunucusu.
Çalıştırmak için: uvicorn uygulama.api_sunucusu:app --reload
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

_KOK_DIZIN = str(Path(__file__).resolve().parents[1])
if _KOK_DIZIN not in sys.path:
    sys.path.insert(0, _KOK_DIZIN)

from adaptorler.ekosistem_envanteri import envanter_tara
from adaptorler.standart_okuyucular import ekosistem_modellerini_tara
from tip_ve_klinik_uygulama.karsilastirmali_analiz import (
    KarsilastirmaliDijitalIkizAnalizi,
    rapor_olustur_markdown,
)
from tum_insan_motoru import (
    HastaProfili,
    SenaryoAyarlari,
    SenaryoTipi,
    TumInsanDijitalIkizi,
)

app = FastAPI(
    title="Dijital İnsan İkizi API",
    description="7 katmanlı çok ölçekli insan simülasyonu ve biyomimetik teknoloji platformu API'si.",
    version="1.0.0",
)


class SimulasyonIstegi(BaseModel):
    hasta_adi: str = "API Dijital İkizi"
    yas: int = Field(default=32, ge=1, le=120)
    kutle_kg: float = Field(default=70.0, gt=20.0, le=250.0)
    cyp450_carpani: float = Field(default=1.0, gt=0.1, le=5.0)
    bazal_kalp_hizi_bpm: float = Field(default=72.0, gt=30.0, le=160.0)
    mitokondri_rezervi: float = Field(default=1.0, gt=0.2, le=2.0)
    bazal_gfr_ml_dk: float = Field(default=95.0, gt=5.0, le=180.0)
    bazal_potasyum_mEq_L: float = Field(default=4.2, gt=2.0, le=7.0)
    senaryo_tipi: SenaryoTipi = "ilac_toksisitesi"
    sure_saat: float = Field(default=24.0, gt=0.5, le=168.0)
    ilac_dozu_umol: float = Field(default=60.0, ge=0.0, le=500.0)
    ic50_herg_uM: float = Field(default=2.8, gt=0.05, le=100.0)
    mitokondri_ec50_uM: float = Field(default=5.5, gt=0.05, le=100.0)
    egzersiz_siddeti: float = Field(default=0.0, ge=0.0, le=1.0)
    oksijen_orani: float = Field(default=1.0, ge=0.2, le=1.0)
    enflamasyon_yuku: float = Field(default=0.0, ge=0.0, le=1.0)


def _istekten_nesnelere(istek: SimulasyonIstegi) -> tuple[HastaProfili, SenaryoAyarlari]:
    hasta = HastaProfili(
        ad=istek.hasta_adi,
        yas=istek.yas,
        kutle_kg=istek.kutle_kg,
        cyp450_carpani=istek.cyp450_carpani,
        bazal_kalp_hizi_bpm=istek.bazal_kalp_hizi_bpm,
        mitokondri_rezervi=istek.mitokondri_rezervi,
        bazal_gfr_ml_dk=istek.bazal_gfr_ml_dk,
        bazal_potasyum_mEq_L=istek.bazal_potasyum_mEq_L,
    )
    senaryo = SenaryoAyarlari(
        senaryo_tipi=istek.senaryo_tipi,
        sure_saat=istek.sure_saat,
        ilac_dozu_umol=istek.ilac_dozu_umol,
        ic50_herg_uM=istek.ic50_herg_uM,
        mitokondri_ec50_uM=istek.mitokondri_ec50_uM,
        egzersiz_siddeti=istek.egzersiz_siddeti,
        oksijen_orani=istek.oksijen_orani,
        enflamasyon_yuku=istek.enflamasyon_yuku,
    )
    return hasta, senaryo


@app.get("/saglik")
def saglik_kontrolu() -> dict[str, str]:
    return {"durum": "hazir", "platform": "dijital-insan-ikizi"}


@app.get("/ekosistem")
def ekosistem_envanteri() -> dict[str, Any]:
    kayitlar = envanter_tara()
    return {"toplam": len(kayitlar), "alt_moduller": kayitlar}


@app.get("/modeller/standart")
def standart_modeller(limit: int = 15) -> dict[str, Any]:
    modeller = ekosistem_modellerini_tara(limit=limit)
    return {"toplam": len(modeller), "modeller": modeller}


@app.post("/simule-et")
def simule_et(istek: SimulasyonIstegi) -> dict[str, Any]:
    hasta, senaryo = _istekten_nesnelere(istek)
    sonuc = TumInsanDijitalIkizi().simule_et(hasta=hasta, senaryo=senaryo)
    return {
        "klinik_riskler": sonuc["klinik_riskler"],
        "kan_gazlari": sonuc["kan_gazlari"],
        "katman_ozetleri": sonuc["katman_ozetleri"],
        "biyomimetik_cikarimlar": sonuc["biyomimetik_cikarimlar"],
        "rapor_markdown": rapor_olustur_markdown(sonuc),
    }


@app.post("/klinik-karsilastir")
def klinik_karsilastir(istek: SimulasyonIstegi) -> dict[str, Any]:
    _, senaryo = _istekten_nesnelere(istek)
    satirlar = KarsilastirmaliDijitalIkizAnalizi().fenotipleri_kiyasla(senaryo=senaryo)
    return {"senaryo": istek.senaryo_tipi, "fenotipler": satirlar}
