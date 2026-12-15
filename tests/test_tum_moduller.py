"""Dijital İnsan İkizi tüm katmanları, biyomimetik prototipleri ve köprüleri doğrulayan test paketi."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

KOK_DIZIN = Path(__file__).resolve().parents[1]
if str(KOK_DIZIN) not in sys.path:
    sys.path.insert(0, str(KOK_DIZIN))

from adaptorler.ekosistem_envanteri import EKOSISTEM_REPOLARI, envanter_tara
from adaptorler.motor_adaptorleri import EkosistemOrkestratoru
from adaptorler.openhumsim_koprusu import OpenHumSimBirlesikUrun, openhumsim_hazir_mi
from adaptorler.standart_okuyucular import ekosistem_modellerini_tara
from cekirdek_simulasyon.katman_1_molekuler import (
    KinesinMolekulerMotor,
    baglanma_serbest_enerjisi,
    iyon_kanali_blokaji,
)
from cekirdek_simulasyon.katman_2_organel import MitokondriEnerjiModeli
from cekirdek_simulasyon.katman_3_hucre import (
    GenetikMantikKapisi,
    KardiyomiyositVeHepatositModeli,
)
from cekirdek_simulasyon.katman_4_doku_malzeme import DokuDifuzyonSimulasyonu
from cekirdek_simulasyon.katman_5_organ_donanim import (
    FitzHughNagumoKalpVeNoron,
    WindkesselDamarPompasi,
    ekg_dalgasi_uret,
)
from cekirdek_simulasyon.katman_6_sistem_aglari import (
    BaroreseptorOtonomKontrol,
    RenalElektrolitDengesi,
    SolunumVeKanGazlariModeli,
)
from cekirdek_simulasyon.katman_7_tum_organizma import CokBolmeliPBPKModeli
from kopruler.olcek_koprusu import OlcekKoprusu, vekil_model_kiyasla
from kopruler.pytorch_surrogate import DijitalIkizPyTorchVekili
from tip_ve_klinik_uygulama.karsilastirmali_analiz import (
    KarsilastirmaliDijitalIkizAnalizi,
    rapor_olustur_markdown,
)
from tip_ve_klinik_uygulama.sanal_ilac_ve_tedavi_testi import SanalKlinikDeneyHatti
from tum_insan_motoru import HastaProfili, SenaryoAyarlari, TumInsanDijitalIkizi


def _modul_yukle(goreli_yol: str, modul_adi: str):
    tam_yol = KOK_DIZIN / goreli_yol
    spec = importlib.util.spec_from_file_location(modul_adi, tam_yol)
    assert spec is not None and spec.loader is not None
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    return modul


class TestCekirdekSimulasyon(unittest.TestCase):
    """Katman 1 - 7 çekirdek simülasyon modüllerinin fiziksel doğrulama testleri."""

    def test_katman_1_molekuler(self) -> None:
        self.assertEqual(iyon_kanali_blokaji(0.0, 2.0), 0.0)
        self.assertAlmostEqual(iyon_kanali_blokaji(2.0, 2.0), 0.5)
        self.assertGreater(iyon_kanali_blokaji(5.0, 2.0), iyon_kanali_blokaji(1.0, 2.0))
        self.assertLess(baglanma_serbest_enerjisi(1e-6), 0.0)

        motor = KinesinMolekulerMotor()
        self.assertGreater(motor.hiz_hesapla(1.0), motor.hiz_hesapla(5.0))
        self.assertEqual(motor.hiz_hesapla(10.0), 0.0)
        self.assertGreater(motor.mekanik_verimlilik(3.0), 0.0)

    def test_katman_2_organel(self) -> None:
        mito = MitokondriEnerjiModeli()
        self.assertGreater(mito.atp_kaybi_orani(6.0), mito.atp_kaybi_orani(1.0))
        self.assertGreater(mito.atp_sentaz_verimi(180.0), 0.7)

        dusuk_doz = mito.ros_ve_atp_dinamigi_simule_et(0.5)
        yuksek_doz = mito.ros_ve_atp_dinamigi_simule_et(10.0)
        self.assertGreater(dusuk_doz["atp_seviyesi"][-1], yuksek_doz["atp_seviyesi"][-1])
        self.assertGreater(yuksek_doz["ros_seviyesi"][-1], dusuk_doz["ros_seviyesi"][-1])

    def test_katman_3_hucre(self) -> None:
        kapi = GenetikMantikKapisi()
        self.assertGreater(kapi.ve_kapisi(0.9, 0.9), kapi.ve_kapisi(0.9, 0.1))
        self.assertGreater(kapi.degil_kapisi(0.1), kapi.degil_kapisi(0.9))

        hucre = KardiyomiyositVeHepatositModeli()
        self.assertGreater(hucre.apd90_hesapla(0.8), hucre.apd90_hesapla(0.1))
        self.assertGreater(hucre.cyp450_yikim_hizi(3.0, 0.0), hucre.cyp450_yikim_hizi(3.0, 0.8))

    def test_katman_4_doku(self) -> None:
        doku = DokuDifuzyonSimulasyonu(izgara_boyutu=(15, 15))
        doku.merkez_kaynak_ekle(5.0)
        alan = doku.adim_at(adim_sayisi=40)
        self.assertTrue(np.all(np.isfinite(alan)))
        self.assertTrue(np.all(alan >= 0.0))
        self.assertGreater(alan[7, 7], alan[0, 0])
        with self.assertRaises(ValueError):
            doku.adim_at(adim_sayisi=1, dt=doku.maks_kararli_dt * 2.0)

    def test_katman_5_organ(self) -> None:
        fhn = FitzHughNagumoKalpVeNoron().simule_et(uyari_akimi=0.5, sure_ms=80.0)
        self.assertTrue(np.all(np.isfinite(fhn["zar_potansiyeli"])))
        self.assertGreater(np.ptp(fhn["zar_potansiyeli"]), 0.5)

        windkessel = WindkesselDamarPompasi().simule_et(sure_s=3.0)
        basinc = windkessel["arteriyel_basinc_mmHg"]
        self.assertTrue(np.all(np.isfinite(basinc)))
        self.assertTrue(np.all(basinc > 20.0))

    def test_katman_6_sistem(self) -> None:
        otonom = BaroreseptorOtonomKontrol()
        sonuc = otonom.simule_et(qtc_araligi_ms=460.0, sure_saat=8.0)
        self.assertTrue(np.all(np.isfinite(sonuc["kalp_hizi_bpm"])))
        self.assertTrue(np.all(np.isfinite(sonuc["map_mmHg"])))

    def test_katman_7_tum_organizma(self) -> None:
        pbpk = CokBolmeliPBPKModeli()
        dusuk = pbpk.simule_et(doz_umol=50.0)
        yuksek = pbpk.simule_et(doz_umol=150.0)
        self.assertTrue(np.all(np.isfinite(yuksek["plazma_uM"])))
        self.assertGreater(yuksek["plazma_auc"][0], dusuk["plazma_auc"][0])


class TestTeknolojiUretimLab(unittest.TestCase):
    """Biyomimetik teknoloji laboratuvarı prototiplerinin doğrulama testleri."""

    def test_01_noromorfik_stdp(self) -> None:
        mod = _modul_yukle("teknoloji_uretim_lab/01_noromorfik_ai/stdp_ogrenme.py", "stdp_ogrenme")
        katman = mod.NoromorfikSTDPKatmani(giris_sayisi=6, noron_sayisi=3)
        rng = np.random.default_rng(1)
        giris = (rng.random((60, 6)) < 0.25).astype(float)
        rapor = katman.egit_sekans(giris)
        self.assertGreater(rapor["tahmini_enerji_nJ"], 0.0)
        self.assertTrue(np.all((katman.agirliklar >= 0.0) & (katman.agirliklar <= 1.0)))

    def test_02_otonom_siber_savunma(self) -> None:
        mod = _modul_yukle("teknoloji_uretim_lab/02_otonom_siber_savunma/negatif_secilim.py", "negatif_secilim")
        rng = np.random.default_rng(10)
        normal = np.clip(rng.normal(0.5, 0.03, (150, 4)), 0.0, 1.0)
        savunma = mod.TimusNegatifSecilimSavunmasi(dedektor_sayisi=30, esik=0.22, tohum=10)
        savunma.egit(normal)
        anomali = np.array([0.95, 0.05, 0.92, 0.08])
        self.assertTrue(savunma.tehdit_algila(anomali))
        self.assertFalse(savunma.tehdit_algila(np.array([0.5, 0.5, 0.5, 0.5])))

    def test_03_adaptif_kafes(self) -> None:
        mod = _modul_yukle("teknoloji_uretim_lab/03_kendini_onaran_aglar_malzeme/adaptif_kafes.py", "adaptif_kafes")
        kafes = mod.AdaptifBiyomimetikKafes(boyut=(5, 5))
        yuk = np.ones((5, 5)) * 0.8
        kafes.hasar_uygula(2, 2, yeni_yogunluk=0.05)
        ilk = float(kafes.yogunluk[2, 2])
        for _ in range(15):
            kafes.otonom_onarim_adimi(yuk)
        self.assertGreater(kafes.yogunluk[2, 2], ilk)

    def test_04_biyo_enerji_mikro_sebeke(self) -> None:
        mod = _modul_yukle("teknoloji_uretim_lab/04_biyo_enerji_verimliligi/mikro_sebeke_metabolizma.py", "mikro_sebeke")
        sebeke = mod.BiyoEnerjiMikroSebeke(dugum_sayisi=4)
        sebeke.atp_doluluk = np.array([0.95, 0.25, 0.90, 0.30])
        ilk_std = float(np.std(sebeke.atp_doluluk))
        sonuc = sebeke.adim_dengele(np.zeros(4), np.zeros(4))
        self.assertLess(sonuc["dengesizlik_std"], ilk_std)

    def test_05_sarkomer_aktuator(self) -> None:
        mod = _modul_yukle("teknoloji_uretim_lab/05_yumusak_robotik_aktuator/sarkomer_aktuator.py", "sarkomer_aktuator")
        akt = mod.SarkomerYumusakAktuator()
        yavas = akt.aktuator_cikisi(aktivasyon=1.0, uzunluk_m=0.25, kisalma_hizi_m_s=0.1)
        hizli = akt.aktuator_cikisi(aktivasyon=1.0, uzunluk_m=0.25, kisalma_hizi_m_s=0.7)
        self.assertGreater(yavas["kuvvet_N"], hizli["kuvvet_N"])
        self.assertGreater(yavas["guc_W"], 0.0)


class TestKlinikVeKopruler(unittest.TestCase):
    """Klinik deney hattı ve çok ölçekli köprü/vekil model testleri."""

    def test_sanal_klinik_deney_monotonluk(self) -> None:
        hat = SanalKlinikDeneyHatti("TEST-DRUG", ic50_herg_uM=2.5, mitokondri_ec50_uM=4.5)
        dusuk = hat.sanal_klinik_deney(hasta_sayisi=30, doz_uM=1.0, tohum=42)
        yuksek = hat.sanal_klinik_deney(hasta_sayisi=30, doz_uM=6.0, tohum=42)
        self.assertGreater(yuksek["ortalama_pik_qtc_ms"], dusuk["ortalama_pik_qtc_ms"])
        self.assertGreater(yuksek["ortalama_pik_kc_hasari"], dusuk["ortalama_pik_kc_hasari"])

    def test_olcek_koprusu_ve_vekil_model(self) -> None:
        kopru = OlcekKoprusu()
        sonuc = kopru.tam_boru_hatti_calistir(doz_umol=80.0)
        self.assertGreater(sonuc["tahmini_qtc_ms"], 400.0)
        self.assertGreater(sonuc["plazma_auc"], 0.0)

        kiyas = vekil_model_kiyasla()
        self.assertLess(kiyas["qtc_mae_ms"], 5.0)
        self.assertLess(kiyas["atp_mae"], 0.05)


class TestBirlesikTumInsanVeEkosistem(unittest.TestCase):
    """Ekosistem adaptörleri, PyTorch vekil ağı ve 7 katmanlı birleşik insan motoru testleri."""

    def test_ekosistem_envanteri_ve_adaptorler(self) -> None:
        kayitlar = envanter_tara()
        self.assertEqual(len(kayitlar), len(EKOSISTEM_REPOLARI))
        self.assertEqual(len(kayitlar), 14)

        ork = EkosistemOrkestratoru()
        durumlar = ork.katman_durumlari()
        self.assertEqual(len(durumlar), 7)

    def test_tum_insan_senaryolari_fiziksel_tutarlilik(self) -> None:
        ikiz = TumInsanDijitalIkizi()
        hasta = HastaProfili()

        dinlenme = ikiz.simule_et(hasta, SenaryoAyarlari.hazir_senaryo("dinlenme"))
        egzersiz = ikiz.simule_et(hasta, SenaryoAyarlari.hazir_senaryo("egzersiz"))
        toksik = ikiz.simule_et(hasta, SenaryoAyarlari.hazir_senaryo("ilac_toksisitesi"))
        hipoksi = ikiz.simule_et(hasta, SenaryoAyarlari.hazir_senaryo("hipoksi"))
        enflamasyon = ikiz.simule_et(hasta, SenaryoAyarlari.hazir_senaryo("enflamasyon"))

        # Egzersizde kalp hızı dinlenmeden yüksek olmalıdır
        self.assertGreater(
            egzersiz["katman_ozetleri"]["katman_6_sistem"]["son_kalp_hizi_bpm"],
            dinlenme["katman_ozetleri"]["katman_6_sistem"]["son_kalp_hizi_bpm"],
        )
        # İlaç toksisitesinde pik QTc dinlenmeden yüksek olmalıdır
        self.assertGreater(
            toksik["klinik_riskler"]["pik_qtc_ms"],
            dinlenme["klinik_riskler"]["pik_qtc_ms"],
        )
        # Hipokside minimum ATP dinlenmeden düşük olmalıdır
        self.assertLess(
            hipoksi["klinik_riskler"]["min_atp"],
            dinlenme["klinik_riskler"]["min_atp"],
        )
        # Enflamasyonda immün gen aktivasyonu dinlenmeden yüksek olmalıdır
        self.assertGreater(
            enflamasyon["katman_ozetleri"]["katman_3_hucre"]["immun_gen_aktivasyonu"],
            dinlenme["katman_ozetleri"]["katman_3_hucre"]["immun_gen_aktivasyonu"],
        )

    def test_pytorch_neural_surrogate(self) -> None:
        vekil = DijitalIkizPyTorchVekili(tohum=42)
        egitim = vekil.egit(ornek_sayisi=60, epoch_sayisi=180)
        self.assertLess(egitim["son_egitim_kaybi"], 0.25)

        kiyas = vekil.hiz_ve_dogruluk_kiyasla(test_sayisi=10)
        self.assertLess(kiyas["qtc_mae_ms"], 10.0)
        self.assertLess(kiyas["atp_mae"], 0.1)
        guvenli_doz = vekil.guvenli_doz_bul(ic50_herg_uM=2.8, mitokondri_ec50_uM=5.5, karaciger_klirens_L_h=12.0)
        self.assertGreater(guvenli_doz, 15.0)
        self.assertLessEqual(guvenli_doz, 160.0)

    def test_ekg_solunum_renal_ve_standart_okuyucular(self) -> None:
        ekg_normal = ekg_dalgasi_uret(kalp_hizi_bpm=72.0, qtc_ms=400.0)
        ekg_uzun = ekg_dalgasi_uret(kalp_hizi_bpm=72.0, qtc_ms=485.0)
        self.assertTrue(np.all(np.isfinite(ekg_normal["ekg_mV"])))
        self.assertGreater(ekg_uzun["qt_suresi_ms"][0], ekg_normal["qt_suresi_ms"][0])

        sol_norm = SolunumVeKanGazlariModeli().hesapla(oksijen_orani=1.0)
        sol_hip = SolunumVeKanGazlariModeli().hesapla(oksijen_orani=0.45)
        self.assertLess(sol_hip["spo2_yuzde"], sol_norm["spo2_yuzde"])
        self.assertGreater(sol_hip["solunum_hizi_dk"], sol_norm["solunum_hizi_dk"])

        ren_norm = RenalElektrolitDengesi().hesapla(map_mmHg=93.0)
        ren_hipo = RenalElektrolitDengesi(bazal_potasyum_mEq_L=3.1).hesapla(map_mmHg=72.0)
        self.assertLess(ren_hipo["gfr_ml_dk"], ren_norm["gfr_ml_dk"])
        self.assertGreater(ren_hipo["qtc_elektrolit_carpani"], 1.0)

        modeller = ekosistem_modellerini_tara(limit=6)
        self.assertGreaterEqual(len(modeller), 2)
        formatlar = {m["format"] for m in modeller}
        self.assertIn("CellML", formatlar)

    def test_karsilastirmali_analiz_rapor_ve_api(self) -> None:
        from fastapi.testclient import TestClient
        from uygulama.api_sunucusu import app

        senaryo = SenaryoAyarlari.hazir_senaryo("ilac_toksisitesi")
        tablo = KarsilastirmaliDijitalIkizAnalizi().fenotipleri_kiyasla(senaryo)
        self.assertEqual(len(tablo), 4)

        sonuc = TumInsanDijitalIkizi().simule_et(senaryo=senaryo)
        rapor = rapor_olustur_markdown(sonuc)
        self.assertIn("Dijital İnsan İkizi Simülasyon Raporu", rapor)

        client = TestClient(app)
        r_saglik = client.get("/saglik")
        self.assertEqual(r_saglik.status_code, 200)
        self.assertEqual(r_saglik.json()["durum"], "hazir")

        r_sim = client.post("/simule-et", json={"senaryo_tipi": "egzersiz", "egzersiz_siddeti": 0.7})
        self.assertEqual(r_sim.status_code, 200)
        self.assertIn("klinik_riskler", r_sim.json())

        r_kiyas = client.post("/klinik-karsilastir", json={"senaryo_tipi": "ilac_toksisitesi"})
        self.assertEqual(r_kiyas.status_code, 200)
        self.assertEqual(len(r_kiyas.json()["fenotipler"]), 4)

    def test_openhumsim_canli_submodule_entegrasyonu(self) -> None:
        self.assertTrue(openhumsim_hazir_mi())
        urun = OpenHumSimBirlesikUrun()
        sonuc = urun.simule_et(sure_dk=15.0, adim_dk=5.0, egzersiz_siddeti=0.4, oral_karbonhidrat_g=40.0, oral_ilac_mg=100.0)
        self.assertGreaterEqual(sonuc["toplam_durum_degiskeni"], 300)
        self.assertGreater(sonuc["son_ozet"]["kalp_hizi_bpm"], 60.0)
        self.assertGreater(sonuc["son_ozet"]["spo2_yuzde"], 85.0)
        self.assertTrue(np.all(np.isfinite(sonuc["ekg_sinyali"]["ekg_mV"])))

    def test_ileri_biyofizik_abm_otonom_ajan_ve_komuta_api(self) -> None:
        from fastapi.testclient import TestClient

        from cekirdek_simulasyon.katman_3_hucre.iyon_kanali_ve_fba import (
            HodgkinHuxleyNoron,
            InsanMetabolikFBA,
            Noble1962KalpHucresi,
        )
        from cekirdek_simulasyon.katman_4_doku_malzeme.ajan_tabanli_doku import (
            AjanTabanliDokuSimulasyonu,
        )
        from tip_ve_klinik_uygulama.otonom_tedavi_ajani import OtonomKlinikTedaviAjani
        from uygulama.api_sunucusu import app

        hh = HodgkinHuxleyNoron().simule_et(uyari_akimi_uA_cm2=12.0)
        self.assertGreaterEqual(hh["atesleme_sayisi"], 1)

        noble_norm = Noble1962KalpHucresi().simule_et(herg_blokaji=0.0)
        noble_blok = Noble1962KalpHucresi().simule_et(herg_blokaji=0.5)
        self.assertGreater(noble_blok["apd90_ms"], noble_norm["apd90_ms"])

        fba_norm = InsanMetabolikFBA().coz(maks_glikoz_akisi=10.0, maks_oksijen_akisi=60.0)
        fba_hip = InsanMetabolikFBA().coz(maks_glikoz_akisi=10.0, maks_oksijen_akisi=5.0)
        self.assertGreater(fba_norm["atp_akisi_mmol_g_saat"], fba_hip["atp_akisi_mmol_g_saat"])
        self.assertGreater(fba_hip["laktat_akisi"], fba_norm["laktat_akisi"])

        abm = AjanTabanliDokuSimulasyonu().simule_et(adim_sayisi=25, ilac_konsantrasyonu=0.5)
        self.assertGreater(abm["oldurulen_toplam"], 0)

        ajan = OtonomKlinikTedaviAjani().kriz_ve_kurtarma_kiyasla(sure_dk=15.0, adim_dk=5.0)
        self.assertGreater(ajan["ozet"]["ajan_min_spo2"], ajan["ozet"]["mudahalesiz_min_spo2"])

        client = TestClient(app)
        self.assertEqual(client.get("/").status_code, 200)
        r_canli = client.post("/api/canli-urun", json={"sure_dk": 15.0, "egzersiz_siddeti": 0.3})
        self.assertEqual(r_canli.status_code, 200)
        veri = r_canli.json()
        self.assertIn("noble_1962", veri)
        self.assertIn("hodgkin_huxley", veri)
        self.assertIn("fba_metabolizma", veri)
        self.assertIn("abm_doku", veri)


if __name__ == "__main__":
    unittest.main()
