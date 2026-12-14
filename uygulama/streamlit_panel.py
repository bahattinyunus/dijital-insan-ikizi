"""
Dijital İnsan İkizi - İnteraktif Streamlit Simülasyon ve Tersine Mühendislik Paneli.
Çalıştırmak için: streamlit run uygulama/streamlit_panel.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import streamlit as st

_KOK_DIZIN = str(Path(__file__).resolve().parents[1])
if _KOK_DIZIN not in sys.path:
    sys.path.insert(0, _KOK_DIZIN)

from adaptorler.ekosistem_envanteri import envanter_tara
from kopruler.pytorch_surrogate import DijitalIkizPyTorchVekili
from tum_insan_motoru import HastaProfili, SenaryoAyarlari, TumInsanDijitalIkizi

st.set_page_config(
    page_title="Dijital İnsan İkizi | 7 Katmanlı Simülasyon",
    page_icon="🧬",
    layout="wide",
)

st.title("🧬 Dijital İnsan İkizi (`dijital-insan-ikizi`)")
st.caption(
    "Atomik düzeyden tüm insan organizmasına uzanan 7 katmanlı açık kaynak simülasyon "
    "ekosistemi, PyTorch Neural Surrogate motoru ve Biyomimetik Teknoloji Laboratuvarı."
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

sekme_sim, sekme_ekosistem, sekme_vekil = st.tabs([
    "🫀 7 Katmanlı İnsan Simülasyonu",
    "🧩 Açık Kaynak Ekosistem & Submodule'ler",
    "⚡ PyTorch Neural Surrogate",
])

with sekme_sim:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Homeostazi Skoru", f"{risk['homeostazi_skoru']:.1f} / 100")
    c2.metric("Pik QTc Aralığı", f"{risk['pik_qtc_ms']:.1f} ms", delta="Riskli (>450)" if risk["aritmi_riski"] else "Normal")
    c3.metric("Minimum Hücresel ATP", f"{risk['min_atp']:.2f}")
    c4.metric("Son Kalp Hızı", f"{sonuc['katman_ozetleri']['katman_6_sistem']['son_kalp_hizi_bpm']:.1f} bpm")

    col_sol, col_sag = st.columns(2)
    with col_sol:
        st.subheader("Kardiyovasküler & Elektrofizyoloji (Katman 5–6)")
        st.line_chart(
            {
                "QTc (ms)": ts["qtc_ms"],
                "Kalp Hızı (bpm)": ts["kalp_hizi_bpm"],
                "MAP (mmHg)": ts["map_mmHg"],
            }
        )
    with col_sag:
        st.subheader("Organel Enerjisi & PBPK Maruziyeti (Katman 2 & 7)")
        st.line_chart(
            {
                "ATP Seviyesi": ts["atp_seviyesi"],
                "ROS Stresi": ts["ros_seviyesi"],
                "Kalp Kons. (µM)": ts["kalp_kons_uM"],
            }
        )

    st.subheader("Katman 4: 2B Doku Mikroçevresi Difüzyon Haritası")
    st.dataframe(np.round(sonuc["doku_haritasi"], 3), width="stretch")

with sekme_ekosistem:
    st.subheader("7 Katmanlı Açık Kaynak Ekosistem Envanteri")
    envanter = envanter_tara()
    st.dataframe(envanter, width="stretch")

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
