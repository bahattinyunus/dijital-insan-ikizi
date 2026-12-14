"""
Ölçekler Arası Köprü ve Vekil Model (Surrogate AI) Boru Hattı:
Katman 1 (Moleküler) -> Katman 2 (Organel) -> Katman 3 (Hücre) ->
Katman 6 (Sistem) -> Katman 7 (PBPK Organizma) otomatik veri aktarımı
ve RBF tabanlı hızlı vekil model sıkıştırması.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import RBFInterpolator

_KOK_DIZIN = str(Path(__file__).resolve().parents[1])
if _KOK_DIZIN not in sys.path:
    sys.path.insert(0, _KOK_DIZIN)

from cekirdek_simulasyon.katman_1_molekuler import iyon_kanali_blokaji
from cekirdek_simulasyon.katman_2_organel import MitokondriEnerjiModeli
from cekirdek_simulasyon.katman_3_hucre import KardiyomiyositVeHepatositModeli
from cekirdek_simulasyon.katman_6_sistem_aglari import BaroreseptorOtonomKontrol
from cekirdek_simulasyon.katman_7_tum_organizma import CokBolmeliPBPKModeli


class OlcekKoprusu:
    """
    7 katmanlı mimari boyunca parametreleri aşağıdan yukarıya (bottom-up)
    aktararak bir ilacın moleküler özelliklerinden sistemik organ çıktısını üretir.
    """

    def __init__(
        self,
        ic50_herg_uM: float = 2.8,
        mitokondri_ec50_uM: float = 5.5,
        karaciger_klirens_L_h: float = 12.0,
    ) -> None:
        self.ic50_herg_uM = ic50_herg_uM
        self.mitokondri = MitokondriEnerjiModeli(toksisite_ec50_uM=mitokondri_ec50_uM)
        self.hucre = KardiyomiyositVeHepatositModeli()
        self.otonom = BaroreseptorOtonomKontrol()
        self.pbpk = CokBolmeliPBPKModeli(karaciger_klirens_L_h=karaciger_klirens_L_h)

    def tam_boru_hatti_calistir(self, doz_umol: float = 80.0, sure_saat: float = 24.0) -> dict[str, float]:
        """Katman 7 PBPK ile pik organ maruziyetini bulur, alt katmanlardan QTc ve ATP kaybını çözer."""
        pbpk_sonuc = self.pbpk.simule_et(doz_umol=doz_umol, sure_saat=sure_saat)
        pik_kalp_uM = float(np.max(pbpk_sonuc["kalp_uM"]))
        pik_kc_uM = float(np.max(pbpk_sonuc["karaciger_uM"]))

        # Katman 1 -> 2 -> 3
        herg_blokaj = iyon_kanali_blokaji(pik_kalp_uM, self.ic50_herg_uM)
        atp_kaybi = self.mitokondri.atp_kaybi_orani(pik_kc_uM)
        apd90_ms = self.hucre.apd90_hesapla(herg_blokaj)
        cyp_hizi = self.hucre.cyp450_yikim_hizi(pik_kc_uM, atp_kaybi)

        # Katman 3 -> 5 -> 6
        qtc_ms = apd90_ms * (400.0 / 280.0)
        otonom_sonuc = self.otonom.simule_et(qtc_araligi_ms=qtc_ms, sure_saat=12.0)

        return {
            "pik_kalp_uM": pik_kalp_uM,
            "pik_karaciger_uM": pik_kc_uM,
            "herg_blokaj": herg_blokaj,
            "atp_kaybi": atp_kaybi,
            "apd90_ms": apd90_ms,
            "cyp450_hizi": cyp_hizi,
            "tahmini_qtc_ms": qtc_ms,
            "son_kalp_hizi_bpm": float(otonom_sonuc["kalp_hizi_bpm"][-1]),
            "plazma_auc": float(pbpk_sonuc["plazma_auc"][0]),
        }


class BasitVekilModel:
    """
    Ağır diferansiyel denklem (PBPK + Otonom) çözücülerini milisaniye altı çıkarıma
    indiren Radyal Tabanlı Fonksiyon (RBF) tabanlı vekil model prototipi.
    """

    def __init__(self) -> None:
        self._interpolator: RBFInterpolator | None = None
        self._girdi_olcegi: np.ndarray | None = None

    def egit(self, ornek_parametreler: np.ndarray, hedefler: np.ndarray) -> None:
        """Çevrimdışı fizik çözümlerinden (doz, ic50, klirens -> [qtc_ms, atp_kaybi]) eğitilir."""
        x = np.asarray(ornek_parametreler, dtype=float)
        y = np.asarray(hedefler, dtype=float)
        self._girdi_olcegi = np.maximum(np.std(x, axis=0), 1e-6)
        self._interpolator = RBFInterpolator(x / self._girdi_olcegi, y, kernel="thin_plate_spline")

    def tahmin_et(self, parametreler: np.ndarray) -> np.ndarray:
        """Eğitilmiş vekil ağ üzerinden hızlı çıkarım yapar."""
        if self._interpolator is None or self._girdi_olcegi is None:
            raise RuntimeError("Vekil model henüz eğitilmedi.")
        x = np.atleast_2d(np.asarray(parametreler, dtype=float))
        return self._interpolator(x / self._girdi_olcegi)


def vekil_model_kiyasla() -> dict[str, float]:
    """Tam fizik çözücüsü ile RBF vekil modelin hız ve doğruluk kıyaslamasını çalıştırır."""
    rng = np.random.default_rng(42)
    egitim_x = np.column_stack([
        rng.uniform(20.0, 150.0, 40),   # doz_umol
        rng.uniform(1.0, 6.0, 40),      # ic50_herg_uM
        rng.uniform(5.0, 20.0, 40),     # karaciger_klirens_L_h
    ])
    egitim_y = []
    for doz, ic50, cl in egitim_x:
        cikti = OlcekKoprusu(ic50_herg_uM=float(ic50), karaciger_klirens_L_h=float(cl)).tam_boru_hatti_calistir(
            doz_umol=float(doz)
        )
        egitim_y.append([cikti["tahmini_qtc_ms"], cikti["atp_kaybi"]])
    egitim_y_arr = np.array(egitim_y)

    vekil = BasitVekilModel()
    vekil.egit(egitim_x, egitim_y_arr)

    test_x = np.column_stack([
        rng.uniform(30.0, 130.0, 12),
        rng.uniform(1.5, 5.5, 12),
        rng.uniform(6.0, 18.0, 12),
    ])

    t0 = time.perf_counter()
    gercek_y = np.array([
        [
            (c := OlcekKoprusu(ic50_herg_uM=float(ic50), karaciger_klirens_L_h=float(cl))
             .tam_boru_hatti_calistir(doz_umol=float(doz)))["tahmini_qtc_ms"],
            c["atp_kaybi"],
        ]
        for doz, ic50, cl in test_x
    ])
    fizik_sure = time.perf_counter() - t0

    t1 = time.perf_counter()
    tahmin_y = vekil.tahmin_et(test_x)
    vekil_sure = max(time.perf_counter() - t1, 1e-9)

    qtc_mae = float(np.mean(np.abs(gercek_y[:, 0] - tahmin_y[:, 0])))
    atp_mae = float(np.mean(np.abs(gercek_y[:, 1] - tahmin_y[:, 1])))
    return {
        "qtc_mae_ms": qtc_mae,
        "atp_mae": atp_mae,
        "hizlanma_kati": float(fizik_sure / vekil_sure),
    }


if __name__ == "__main__":
    kopru = OlcekKoprusu()
    sonuc = kopru.tam_boru_hatti_calistir(doz_umol=80.0)
    print("=== 7 KATMANLI ÖLÇEK KÖPRÜSÜ ÇIKTISI ===")
    print(f"Katman 7 (PBPK) Pik Kalp Kons. : {sonuc['pik_kalp_uM']:.2f} uM")
    print(f"Katman 1 hERG Kanal Blokajı    : %{sonuc['herg_blokaj'] * 100:.1f}")
    print(f"Katman 2 Mitokondri ATP Kaybı  : %{sonuc['atp_kaybi'] * 100:.1f}")
    print(f"Katman 3 Kardiyomiyosit APD90  : {sonuc['apd90_ms']:.1f} ms")
    print(f"Katman 5-6 Tahmini QTc / Nabız : {sonuc['tahmini_qtc_ms']:.1f} ms / {sonuc['son_kalp_hizi_bpm']:.1f} bpm")

    kiyas = vekil_model_kiyasla()
    print("\n=== VEKİL MODEL (SURROGATE) KIYASI ===")
    print(f"QTc Ortalama Mutlak Hata (MAE) : {kiyas['qtc_mae_ms']:.2f} ms")
    print(f"ATP Kaybı MAE                  : {kiyas['atp_mae']:.4f}")
    print(f"Hesaplama Hızlanması           : {kiyas['hizlanma_kati']:.1f}x")
