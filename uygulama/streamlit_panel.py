"""
Dijital İnsan İkizi - İnteraktif Streamlit Simülasyon, Klinik Analiz ve
Biyomimetik Tersine Mühendislik Kontrol Paneli.
Çalıştırmak için: streamlit run uygulama/streamlit_panel.py
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import streamlit as st

_KOK_DIZIN = str(Path(__file__).resolve().parents[1])
if _KOK_DIZIN not in sys.path:
    sys.path.insert(0, _KOK_DIZIN)

from adaptorler.ekosistem_envanteri import envanter_tara
from adaptorler.openhumsim_koprusu import OpenHumSimBirlesikUrun, openhumsim_hazir_mi
from adaptorler.standart_okuyucular import ekosistem_modellerini_tara
from kopruler.pytorch_surrogate import DijitalIkizPyTorchVekili
from tip_ve_klinik_uygulama.karsilastirmali_analiz import (
    KarsilastirmaliDijitalIkizAnalizi,
    rapor_olustur_markdown,
)
from tum_insan_motoru import HastaProfili, SenaryoAyarlari, TumInsanDijitalIkizi


def _lab_modulu_yukle(goreli_yol: str, ad: str):
    spec = importlib.util.spec_from_file_location(ad, Path(_KOK_DIZIN) / goreli_yol)
    assert spec is not None and spec.loader is not None
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    return modul


st.set_page_config(
    page_title="Dijital İnsan İkizi | 7 Katmanlı Simülasyon",
    page_icon="🧬",
    layout="wide",
)

st.title("🧬 Dijital İnsan İkizi (`dijital-insan-ikizi`)")
st.caption(
    "Atomik düzeyden tüm insan organizmasına uzanan 7 katmanlı açık kaynak simülasyon "
    "ekosistemi, sentetik EKG/solunum/renal fizyoloji, PyTorch Neural Surrogate ve Biyomimetik Ar-Ge Laboratuvarı."
)

# Yan menü: Hasta ve Senaryo Kontrolleri
with st.sidebar:
    st.header("👤 Dijital İkiz Profili")
    hasta_adi = st.text_input("Profil Adı", value="Referans Dijital İkiz")
    yas = st.slider("Yaş", 18, 85, 32)
    kutle_kg = st.slider("Vücut Kütlesi (kg)", 45.0, 120.0, 70.0, 1.0)
    cyp450_carpani = st.slider("CYP450 Metabolizma Hızı", 0.4, 2.0, 1.0, 0.05)
    bazal_hr = st.slider("Bazal Kalp Hızı (bpm)", 50.0, 100.0, 72.0, 1.0)
    mito_rezerv = st.slider("Mitokondriyal Rezerv", 0.5, 1.4, 1.0, 0.05)
    bazal_gfr = st.slider("Bazal Böbrek GFR (mL/dk)", 20.0, 130.0, 95.0, 5.0)
    bazal_k = st.slider("Serum Potasyum K+ (mEq/L)", 2.8, 5.8, 4.2, 0.1)

    st.divider()
    st.header("🧪 Simülasyon Senaryosu")
    senaryo_tipi = st.selectbox(
        "Hazır Senaryo",
        options=["dinlenme", "egzersiz", "ilac_toksisitesi", "hipoksi", "enflamasyon"],
        index=2,
    )
    varsayilan = SenaryoAyarlari.hazir_senaryo(senaryo_tipi)
    ilac_dozu = st.slider("İlaç Dozu (µmol)", 0.0, 180.0, float(varsayilan.ilac_dozu_umol), 5.0)
    ic50_herg = st.slider("hERG IC50 (µM)", 0.5, 10.0, float(varsayilan.ic50_herg_uM), 0.1)
    egzersiz_siddeti = st.slider("Egzersiz Şiddeti", 0.0, 1.0, float(varsayilan.egzersiz_siddeti), 0.05)
    oksijen_orani = st.slider("Oksijen Doygunluğu Oranı", 0.3, 1.0, float(varsayilan.oksijen_orani), 0.05)
    enflamasyon = st.slider("Enflamasyon Yükü", 0.0, 1.0, float(varsayilan.enflamasyon_yuku), 0.05)

hasta = HastaProfili(
    ad=hasta_adi,
    yas=yas,
    kutle_kg=kutle_kg,
    cyp450_carpani=cyp450_carpani,
    bazal_kalp_hizi_bpm=bazal_hr,
    mitokondri_rezervi=mito_rezerv,
    bazal_gfr_ml_dk=bazal_gfr,
    bazal_potasyum_mEq_L=bazal_k,
)
senaryo = SenaryoAyarlari(
    senaryo_tipi=senaryo_tipi,
    sure_saat=varsayilan.sure_saat,
    ilac_dozu_umol=ilac_dozu,
    ic50_herg_uM=ic50_herg,
    mitokondri_ec50_uM=varsayilan.mitokondri_ec50_uM,
    egzersiz_siddeti=egzersiz_siddeti,
    oksijen_orani=oksijen_orani,
    enflamasyon_yuku=enflamasyon,
)

motor = TumInsanDijitalIkizi()
sonuc = motor.simule_et(hasta=hasta, senaryo=senaryo)
risk = sonuc["klinik_riskler"]
ts = sonuc["zaman_serileri"]
sis = sonuc["katman_ozetleri"]["katman_6_sistem"]

sekme_canli, sekme_sim, sekme_kiyas, sekme_ekosistem, sekme_vekil, sekme_lab = st.tabs([
    "🚀 333-Değişkenli Canlı Ürün (OpenHumSim-RL + 7 Katman)",
    "🫀 Hızlı 7 Katman & EKG",
    "👥 Fenotip Kıyaslama",
    "🧩 Alt Modüller & CellML/SBML",
    "⚡ PyTorch Surrogate",
    "🔬 Biyomimetik Lab",
])

with sekme_canli:
    st.subheader("Birleşik Canlı Dijital İnsan İkizi (Çekilen OpenHumSim-RL + Katman 1–5 Motoru)")
    if not openhumsim_hazir_mi():
        st.warning("OpenHumSim-RL alt modülü bulunamadı. `git submodule update --init --recursive` çalıştırın.")
    else:
        col_i1, col_i2, col_i3, col_i4 = st.columns(4)
        with col_i1:
            canli_sure = st.slider("Simülasyon Süresi (dk)", 15, 120, 45, 5, key="canli_sure")
            canli_egzersiz = st.slider("Egzersiz Şiddeti", 0.0, 1.0, 0.35, 0.05, key="canli_egz")
        with col_i2:
            canli_karb = st.slider("Oral Karbonhidrat Öğünü (g)", 0.0, 120.0, 50.0, 5.0, key="canli_karb")
            canli_insulin = st.slider("İnsülin Dozu (ünite)", 0.0, 15.0, 0.0, 0.5, key="canli_ins")
        with col_i3:
            canli_ilac = st.slider("Oral İlaç Dozu (mg)", 0.0, 300.0, 100.0, 10.0, key="canli_ilac")
            canli_fio2 = st.slider("Solunan Oksijen (FiO2)", 0.14, 0.60, 0.21, 0.01, key="canli_fio2")
        with col_i4:
            canli_salin = st.slider("IV Serum Fizyolojik (mL)", 0.0, 1000.0, 0.0, 50.0, key="canli_salin")
            st.caption("Çekirdek: OpenHumSim-RL (333 fizyolojik değişken) + Katman 1–5 hERG/ATP/EKG/Doku")

        canli_urun = OpenHumSimBirlesikUrun()
        canli_sonuc = canli_urun.simule_et(
            sure_dk=float(canli_sure),
            adim_dk=5.0,
            egzersiz_siddeti=canli_egzersiz,
            oral_karbonhidrat_g=canli_karb,
            insülin_unite=canli_insulin,
            oral_ilac_mg=canli_ilac,
            fio2=canli_fio2,
            serum_salin_ml=canli_salin,
        )
        oz = canli_sonuc["son_ozet"]
        cs = canli_sonuc["seriler"]

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Nabız / Tansiyon", f"{oz['kalp_hizi_bpm']:.1f} bpm", delta=f"{oz['tansiyon_mmHg']} mmHg")
        m2.metric("SpO2 / Kan pH", f"%{oz['spo2_yuzde']:.1f}", delta=f"pH {oz['kan_ph']:.2f}")
        m3.metric("Glikoz / İnsülin", f"{oz['glikoz_mg_dl']:.1f} mg/dL", delta=f"{oz['insulin_uU_ml']:.1f} uU/mL")
        m4.metric("GFR / Potasyum", f"{oz['gfr_ml_dk']:.1f} mL/dk", delta=f"K+ {oz['potasyum_mmol_l']:.2f}")
        m5.metric("Pik QTc / Min ATP", f"{oz['pik_qtc_ms']:.1f} ms", delta=f"ATP {oz['min_atp']:.2f}")

        st.subheader("Canlı P-QRS-T EKG Dalga Formu (OpenHumSim-RL PBPK + K+ → Katman 1–5)")
        st.line_chart({"EKG (mV)": canli_sonuc["ekg_sinyali"]["ekg_mV"]})

        g1, g2 = st.columns(2)
        with g1:
            st.subheader("Kardiyovasküler & Asit-Baz (OpenHumSim-RL)")
            st.line_chart({
                "Kalp Hızı (bpm)": cs["kalp_hizi_bpm"],
                "MAP (mmHg)": cs["map_mmHg"],
                "SpO2 (%)": cs["spo2_yuzde"],
            })
        with g2:
            st.subheader("Dalla Man Glikoz–İnsülin–Laktat & PBPK")
            st.line_chart({
                "Glikoz (mg/dL)": cs["glikoz_mg_dl"],
                "İnsülin (uU/mL)": cs["insulin_uU_ml"],
                "Laktat (mmol/L)": cs["laktat_mmol_l"],
                "hERG Blokajı (%)": cs["herg_blokaj_yuzde"],
            })

with sekme_sim:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Homeostazi Skoru", f"{risk['homeostazi_skoru']:.1f} / 100")
    c2.metric("Pik QTc Aralığı", f"{risk['pik_qtc_ms']:.1f} ms", delta="Riskli (>450)" if risk["aritmi_riski"] else "Normal")
    c3.metric("SpO2 / Kan pH", f"%{sis['spo2_yuzde']:.1f} | {sis['kan_ph']:.2f}")
    c4.metric("Nabız / GFR", f"{sis['son_kalp_hizi_bpm']:.1f} bpm | {sis['son_gfr_ml_dk']:.0f} mL/dk")

    st.subheader("Sentetik P-QRS-T EKG Dalga Formu (Katman 3 → 5)")
    st.line_chart({"EKG (mV)": sonuc["ekg_sinyali"]["ekg_mV"]})

    col_sol, col_sag = st.columns(2)
    with col_sol:
        st.subheader("Kardiyovasküler & Elektrofizyoloji (Katman 5–6)")
        st.line_chart({
            "QTc (ms)": ts["qtc_ms"],
            "Kalp Hızı (bpm)": ts["kalp_hizi_bpm"],
            "MAP (mmHg)": ts["map_mmHg"],
        })
    with col_sag:
        st.subheader("Organel Enerjisi, Renal & PBPK (Katman 2, 6, 7)")
        st.line_chart({
            "ATP Seviyesi": ts["atp_seviyesi"],
            "ROS Stresi": ts["ros_seviyesi"],
            "Kalp Kons. (µM)": ts["kalp_kons_uM"],
            "K+ (mEq/L)": ts["potasyum_mEq_L"],
        })

    st.subheader("Katman 4: 2B Doku Mikroçevresi Difüzyon Haritası")
    st.dataframe(np.round(sonuc["doku_haritasi"], 3), width="stretch")

    rapor_md = rapor_olustur_markdown(sonuc)
    st.download_button(
        label="📄 Klinik & Biyomimetik Raporu İndir (.md)",
        data=rapor_md,
        file_name=f"dijital_ikiz_raporu_{senaryo_tipi}.md",
        mime="text/markdown",
    )

with sekme_kiyas:
    st.subheader("4 Genetik & Klinik Fenotipte Karşılaştırmalı Analiz")
    tablo = KarsilastirmaliDijitalIkizAnalizi().fenotipleri_kiyasla(senaryo=senaryo)
    st.dataframe(tablo, width="stretch")

with sekme_ekosistem:
    st.subheader("14 Açık Kaynak Ekosistem Alt Modülü")
    st.dataframe(envanter_tara(), width="stretch")

    st.subheader("Alt Modüllerden Canlı Ayrıştırılan CellML & SBML Modelleri")
    standart_modeller = ekosistem_modellerini_tara(limit=10)
    st.dataframe(
        [
            {
                "Format": m["format"],
                "Model Adı": m["model_adi"],
                "Yol": m["goreli_yol"],
                "Bileşen / Tür": m.get("bilesen_sayisi", m.get("tur_sayisi", 0)),
                "Değişken / Reaksiyon": m.get("degisken_sayisi", m.get("reaksiyon_sayisi", 0)),
            }
            for m in standart_modeller
        ],
        width="stretch",
    )

with sekme_vekil:
    st.subheader("PyTorch Fizik-Kısıtlı Vekil Sinir Ağı")
    st.write(
        "Ağır diferansiyel denklem çözücüsünü milisaniye altı çıkarıma damıtan "
        "PyTorch MLP vekil modelini canlı olarak eğitin ve kıyaslayın."
    )
    if st.button("PyTorch Vekil Modeli Eğit ve Kıyasla"):
        with st.spinner("Fizik verileri üretiliyor ve sinir ağı eğitiliyor..."):
            vekil = DijitalIkizPyTorchVekili()
            egitim = vekil.egit(ornek_sayisi=80, epoch_sayisi=200)
            kiyas = vekil.hiz_ve_dogruluk_kiyasla(test_sayisi=15)
            guvenli_doz = vekil.guvenli_doz_bul(ic50_herg, senaryo.mitokondri_ec50_uM, 12.0 * cyp450_carpani)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("QTc MAE", f"{kiyas['qtc_mae_ms']:.2f} ms")
        k2.metric("ATP Kaybı MAE", f"{kiyas['atp_mae']:.4f}")
        k3.metric("Hızlanma", f"{kiyas['hizlanma_kati']:.1f}x")
        k4.metric("Önerilen Güvenli Doz", f"{guvenli_doz:.1f} µmol")
        st.caption(f"Son eğitim kaybı: {egitim['son_egitim_kaybi']:.5f}")

with sekme_lab:
    st.subheader("Doğadan İlhamla Teknoloji Üretim Laboratuvarı")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**1. Kemik Dokusundan İlhamla Kendini Onaran Kafes (Wolff Yasası)**")
        kafes_mod = _lab_modulu_yukle("teknoloji_uretim_lab/03_kendini_onaran_aglar_malzeme/adaptif_kafes.py", "adaptif_kafes")
        kafes = kafes_mod.AdaptifBiyomimetikKafes(boyut=(6, 6))
        yuk = np.ones((6, 6)) * 0.6
        yuk[2:4, 2:4] = 1.4
        kafes.hasar_uygula(3, 3)
        for _ in range(15):
            kafes.otonom_onarim_adimi(yuk)
        st.dataframe(np.round(kafes.yogunluk, 2), width="stretch")

    with col_b:
        st.markdown("**2. Timüs Negatif Seçilim ile Zero-Day Siber Savunma**")
        sav_mod = _lab_modulu_yukle("teknoloji_uretim_lab/02_otonom_siber_savunma/negatif_secilim.py", "negatif_secilim")
        rng = np.random.default_rng(42)
        normal = np.clip(rng.normal(0.5, 0.04, (120, 4)), 0.0, 1.0)
        sav = sav_mod.TimusNegatifSecilimSavunmasi(dedektor_sayisi=30, esik=0.22, tohum=42)
        sav.egit(normal)
        anomali_sonuc = sav.tehdit_algila(np.array([0.95, 0.08, 0.91, 0.12]))
        normal_sonuc = sav.tehdit_algila(np.array([0.50, 0.51, 0.49, 0.50]))
        st.write(f"Zero-Day Saldırı Tespiti: `{anomali_sonuc}` | Normal Trafik Alarmı: `{normal_sonuc}`")
