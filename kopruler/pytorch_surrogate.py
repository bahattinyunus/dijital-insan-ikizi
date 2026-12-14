"""
PyTorch Tabanlı Fizik-Kısıtlı Vekil Sinir Ağı (Neural Surrogate):
7 katmanlı çok ölçekli ODE/PDE simülasyonunu milisaniye altı çıkarıma damıtır
ve gradyan tabanlı güvenli maksimum doz optimizasyonunu destekler.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

_KOK_DIZIN = str(Path(__file__).resolve().parents[1])
if _KOK_DIZIN not in sys.path:
    sys.path.insert(0, _KOK_DIZIN)

from kopruler.olcek_koprusu import OlcekKoprusu


class _VekilMLP(nn.Module):
    def __init__(self, girdi_boyutu: int = 4, cikti_boyutu: int = 3) -> None:
        super().__init__()
        self.ag = nn.Sequential(
            nn.Linear(girdi_boyutu, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, cikti_boyutu),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ag(x)


class DijitalIkizPyTorchVekili:
    """
    Girdiler: [doz_umol, ic50_herg_uM, mitokondri_ec50_uM, karaciger_klirens_L_h]
    Çıktılar: [tahmini_qtc_ms, atp_kaybi, son_kalp_hizi_bpm]
    """

    def __init__(self, tohum: int = 42) -> None:
        torch.manual_seed(tohum)
        self.model = _VekilMLP(girdi_boyutu=4, cikti_boyutu=3)
        self._x_ort: np.ndarray | None = None
        self._x_std: np.ndarray | None = None
        self._y_ort: np.ndarray | None = None
        self._y_std: np.ndarray | None = None

    @staticmethod
    def _veri_uret(ornek_sayisi: int, tohum: int) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(tohum)
        girdiler = np.column_stack([
            rng.uniform(15.0, 160.0, ornek_sayisi),
            rng.uniform(1.0, 6.5, ornek_sayisi),
            rng.uniform(2.0, 9.0, ornek_sayisi),
            rng.uniform(5.0, 20.0, ornek_sayisi),
        ])
        hedefler = []
        for doz, ic50, ec50, cl in girdiler:
            cikti = OlcekKoprusu(
                ic50_herg_uM=float(ic50),
                mitokondri_ec50_uM=float(ec50),
                karaciger_klirens_L_h=float(cl),
            ).tam_boru_hatti_calistir(doz_umol=float(doz))
            hedefler.append([
                cikti["tahmini_qtc_ms"],
                cikti["atp_kaybi"],
                cikti["son_kalp_hizi_bpm"],
            ])
        return girdiler, np.array(hedefler, dtype=float)

    def egit(
        self,
        ornek_sayisi: int = 120,
        epoch_sayisi: int = 250,
        ogrenme_hizi: float = 3e-3,
        tohum: int = 42,
    ) -> dict[str, float]:
        """Çevrimdışı fizik örneklerinden vekil sinir ağını eğitir."""
        x, y = self._veri_uret(ornek_sayisi=ornek_sayisi, tohum=tohum)
        self._x_ort = np.mean(x, axis=0)
        self._x_std = np.maximum(np.std(x, axis=0), 1e-6)
        self._y_ort = np.mean(y, axis=0)
        self._y_std = np.maximum(np.std(y, axis=0), 1e-6)

        x_t = torch.tensor((x - self._x_ort) / self._x_std, dtype=torch.float32)
        y_t = torch.tensor((y - self._y_ort) / self._y_std, dtype=torch.float32)

        opt = torch.optim.Adam(self.model.parameters(), lr=ogrenme_hizi)
        kayip_fn = nn.MSELoss()

        self.model.train()
        son_kayip = 0.0
        for _ in range(epoch_sayisi):
            opt.zero_grad()
            tahmin = self.model(x_t)
            # Fiziksel sınırlama cezası: atp_kaybi (index 1) geri ölçeklendiğinde [0, 1] dışına taşmamalı
            atp_tahmin = tahmin[:, 1] * float(self._y_std[1]) + float(self._y_ort[1])
            sinir_cezasi = torch.mean(torch.relu(-atp_tahmin) ** 2 + torch.relu(atp_tahmin - 1.0) ** 2)
            kayip = kayip_fn(tahmin, y_t) + 0.5 * sinir_cezasi
            kayip.backward()
            opt.step()
            son_kayip = float(kayip.item())

        return {"son_egitim_kaybi": son_kayip, "egitim_ornegi": float(ornek_sayisi)}

    def tahmin_et(self, parametreler: np.ndarray) -> np.ndarray:
        """Eğitilmiş PyTorch vekil modeliyle hızlı toplu tahmin yapar."""
        if self._x_ort is None or self._x_std is None or self._y_ort is None or self._y_std is None:
            raise RuntimeError("PyTorch vekil modeli henüz eğitilmedi.")
        x = np.atleast_2d(np.asarray(parametreler, dtype=float))
        x_norm = (x - self._x_ort) / self._x_std
        self.model.eval()
        with torch.no_grad():
            y_norm = self.model(torch.tensor(x_norm, dtype=torch.float32)).numpy()
        cikti = y_norm * self._y_std + self._y_ort
        cikti[:, 1] = np.clip(cikti[:, 1], 0.0, 1.0)
        return cikti

    def guvenli_doz_bul(
        self,
        ic50_herg_uM: float,
        mitokondri_ec50_uM: float,
        karaciger_klirens_L_h: float,
        maks_qtc_ms: float = 445.0,
    ) -> float:
        """Eğitilmiş vekil ağ üzerinde ikili arama ile güvenli maksimum dozu (µmol) bulur."""
        alt, ust = 15.0, 160.0
        for _ in range(20):
            orta = 0.5 * (alt + ust)
            tahmin = self.tahmin_et(np.array([[orta, ic50_herg_uM, mitokondri_ec50_uM, karaciger_klirens_L_h]]))[0]
            if tahmin[0] <= maks_qtc_ms:
                alt = orta
            else:
                ust = orta
        return float(alt)

    def hiz_ve_dogruluk_kiyasla(self, test_sayisi: int = 20) -> dict[str, float]:
        """Tam fizik simülasyonu ile PyTorch vekil ağını hız ve MAE bakımından kıyaslar."""
        test_x, gercek_y = self._veri_uret(ornek_sayisi=test_sayisi, tohum=999)

        t0 = time.perf_counter()
        for doz, ic50, ec50, cl in test_x:
            OlcekKoprusu(
                ic50_herg_uM=float(ic50),
                mitokondri_ec50_uM=float(ec50),
                karaciger_klirens_L_h=float(cl),
            ).tam_boru_hatti_calistir(doz_umol=float(doz))
        fizik_sure = time.perf_counter() - t0

        t1 = time.perf_counter()
        tahmin_y = self.tahmin_et(test_x)
        vekil_sure = max(time.perf_counter() - t1, 1e-9)

        return {
            "qtc_mae_ms": float(np.mean(np.abs(gercek_y[:, 0] - tahmin_y[:, 0]))),
            "atp_mae": float(np.mean(np.abs(gercek_y[:, 1] - tahmin_y[:, 1]))),
            "kalp_hizi_mae_bpm": float(np.mean(np.abs(gercek_y[:, 2] - tahmin_y[:, 2]))),
            "hizlanma_kati": float(fizik_sure / vekil_sure),
        }


if __name__ == "__main__":
    vekil = DijitalIkizPyTorchVekili()
    egitim = vekil.egit(ornek_sayisi=100, epoch_sayisi=250)
    kiyas = vekil.hiz_ve_dogruluk_kiyasla(test_sayisi=20)
    guvenli_doz = vekil.guvenli_doz_bul(ic50_herg_uM=2.8, mitokondri_ec50_uM=5.5, karaciger_klirens_L_h=12.0)
    print(f"Eğitim Son Kaybı      : {egitim['son_egitim_kaybi']:.5f}")
    print(f"QTc MAE               : {kiyas['qtc_mae_ms']:.2f} ms")
    print(f"ATP Kaybı MAE         : {kiyas['atp_mae']:.4f}")
    print(f"Kalp Hızı MAE         : {kiyas['kalp_hizi_mae_bpm']:.2f} bpm")
    print(f"Hızlanma Katı         : {kiyas['hizlanma_kati']:.1f}x")
    print(f"Önerilen Güvenli Doz  : {guvenli_doz:.1f} umol")
