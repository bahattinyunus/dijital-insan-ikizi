"""
Dijital İnsan İkizi FastAPI REST API & Yeni Nesil Komuta Merkezi Sunucusu.
Çalıştırmak için: python -m uvicorn uygulama.api_sunucusu:app --port 8000
Tarayıcıda açın:  http://localhost:8000
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

_KOK_DIZIN = Path(__file__).resolve().parents[1]
if str(_KOK_DIZIN) not in sys.path:
    sys.path.insert(0, str(_KOK_DIZIN))

from adaptorler.ekosistem_envanteri import envanter_tara
from adaptorler.openhumsim_koprusu import OpenHumSimBirlesikUrun, openhumsim_hazir_mi
from adaptorler.standart_okuyucular import ekosistem_modellerini_tara
from cekirdek_simulasyon.katman_3_hucre.iyon_kanali_ve_fba import (
    HodgkinHuxleyNoron,
    InsanMetabolikFBA,
    Noble1962KalpHucresi,
)
from cekirdek_simulasyon.katman_4_doku_malzeme.ajan_tabanli_doku import (
    AjanTabanliDokuSimulasyonu,
)
from tip_ve_klinik_uygulama.karsilastirmali_analiz import (
    KarsilastirmaliDijitalIkizAnalizi,
    rapor_olustur_markdown,
)
from tip_ve_klinik_uygulama.otonom_tedavi_ajani import OtonomKlinikTedaviAjani
from tum_insan_motoru import (
    HastaProfili,
    SenaryoAyarlari,
    SenaryoTipi,
    TumInsanDijitalIkizi,
)

app = FastAPI(
    title="Dijital İnsan İkizi Komuta Merkezi API",
    description="14 açık kaynak alt modül, 333-değişkenli OpenHumSim-RL, Hodgkin-Huxley/Noble 1962, LP-FBA ve ABM tümör-immün platformu.",
    version="2.0.0",
)

_KOMUTA_HTML_YOLU = Path(__file__).resolve().parent / "komuta_merkezi.html"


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


class CanliUrunIstegi(BaseModel):
    sure_dk: float = Field(default=30.0, ge=10.0, le=120.0)
    egzersiz_siddeti: float = Field(default=0.35, ge=0.0, le=1.0)
    oral_karbonhidrat_g: float = Field(default=50.0, ge=0.0, le=150.0)
    insulin_unite: float = Field(default=0.0, ge=0.0, le=20.0)
    oral_ilac_mg: float = Field(default=120.0, ge=0.0, le=400.0)
    fio2: float = Field(default=0.21, ge=0.12, le=0.60)
    serum_salin_ml: float = Field(default=0.0, ge=0.0, le=1000.0)
    herg_ek_blokaj: float = Field(default=0.25, ge=0.0, le=0.80)
    immun_aktivasyon: float = Field(default=0.85, ge=0.1, le=1.0)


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


@app.get("/", response_class=HTMLResponse)
def komuta_merkezi_arayuzu() -> HTMLResponse:
    """Yeni nesil interaktif Dijital İnsan İkizi Komuta Merkezi web arayüzünü sunar."""
    if _KOMUTA_HTML_YOLU.is_file():
        return HTMLResponse(content=_KOMUTA_HTML_YOLU.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>Dijital İnsan İkizi API Hazır</h1><p>/docs adresine gidin.</p>")


@app.get("/saglik")
def saglik_kontrolu() -> dict[str, Any]:
    return {
        "durum": "hazir",
        "platform": "dijital-insan-ikizi",
        "openhumsim_canli": openhumsim_hazir_mi(),
    }


@app.get("/ekosistem")
def ekosistem_envanteri() -> dict[str, Any]:
    kayitlar = envanter_tara()
    return {"toplam": len(kayitlar), "alt_moduller": kayitlar}


@app.get("/modeller/standart")
def standart_modeller(limit: int = 12) -> dict[str, Any]:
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


@app.post("/api/canli-urun")
def canli_birlesik_urun(istek: CanliUrunIstegi) -> dict[str, Any]:
    """
    Tüm 7 katmanı tek çağrıda birleştirir:
    OpenHumSim-RL (333 değişken) + Hodgkin-Huxley 1952 + Denis Noble 1962 +
    LP-FBA Metabolizma + PhysiCell ABM Tümör-İmmün + Sentetik EKG.
    """
    urun = OpenHumSimBirlesikUrun()
    ana = urun.simule_et(
        sure_dk=istek.sure_dk,
        adim_dk=5.0,
        egzersiz_siddeti=istek.egzersiz_siddeti,
        oral_karbonhidrat_g=istek.oral_karbonhidrat_g,
        insülin_unite=istek.insulin_unite,
        oral_ilac_mg=istek.oral_ilac_mg,
        fio2=istek.fio2,
        serum_salin_ml=istek.serum_salin_ml,
    )
    oz = ana["son_ozet"]

    # Katman 3: OpenHumSim-RL serum K+ ve SpO2'sini gerçek Noble 1962, Hodgkin-Huxley ve FBA'ya besle
    noble = Noble1962KalpHucresi().simule_et(
        herg_blokaji=istek.herg_ek_blokaj,
        serum_potasyum_mmol_l=oz["potasyum_mmol_l"],
        sure_ms=650.0,
    )
    hh = HodgkinHuxleyNoron().simule_et(
        uyari_akimi_uA_cm2=8.0 + 10.0 * istek.egzersiz_siddeti,
        sure_ms=35.0,
    )
    fba = InsanMetabolikFBA().coz(
        maks_glikoz_akisi=max(2.0, oz["glikoz_mg_dl"] / 10.0),
        maks_oksijen_akisi=max(3.0, (oz["spo2_yuzde"] / 100.0) * 55.0),
        mitokondri_verimi=max(0.25, oz["min_atp"]),
    )

    # Katman 4: Ajan tabanlı 2B tümör-bağışıklık savaşı
    abm = AjanTabanliDokuSimulasyonu().simule_et(
        adim_sayisi=35,
        ilac_konsantrasyonu=min(1.0, istek.oral_ilac_mg / 250.0),
        oksijen_seviyesi=oz["spo2_yuzde"] / 100.0,
        immun_aktivasyon=istek.immun_aktivasyon,
    )

    return {
        "motor": ana["motor"],
        "toplam_durum_degiskeni": ana["toplam_durum_degiskeni"],
        "zaman_dk": ana["zaman_dk"].tolist(),
        "son_ozet": oz,
        "seriler": {k: v.tolist() for k, v in ana["seriler"].items()},
        "ekg_mV": ana["ekg_sinyali"]["ekg_mV"][:350].tolist(),
        "noble_1962": {
            "zaman_ms": noble["zaman_ms"][::2].tolist(),
            "voltaj_mV": noble["zar_potansiyeli_mV"][::2].tolist(),
            "apd90_ms": noble["apd90_ms"],
            "e_k_mV": noble["e_k_mV"],
        },
        "hodgkin_huxley": {
            "zaman_ms": hh["zaman_ms"][::2].tolist(),
            "voltaj_mV": hh["zar_potansiyeli_mV"][::2].tolist(),
            "frekans_hz": hh["frekans_hz"],
            "atesleme_sayisi": hh["atesleme_sayisi"],
        },
        "fba_metabolizma": fba,
        "abm_doku": abm,
    }


@app.post("/api/otonom-ajan")
def otonom_klinik_ajan() -> dict[str, Any]:
    """OpenHumSim-RL 333-değişkenli hastada otonom yoğun bakım kurtarma kıyaslamasını çalıştırır."""
    return OtonomKlinikTedaviAjani().kriz_ve_kurtarma_kiyasla(sure_dk=30.0, adim_dk=5.0)
