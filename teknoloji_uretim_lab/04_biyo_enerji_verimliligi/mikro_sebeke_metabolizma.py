"""
04. Biyo-Enerji Verimliliği: Mitokondriyal Proton Gradyanı ve Hücresel ATP/ADP
Homeostazisi İlhamlı Dağıtık Mikro-Şebeke Yük Dengeleme Algoritması.
"""

from __future__ import annotations

import numpy as np


class BiyoEnerjiMikroSebeke:
    """
    Hücre içi ATP/ADP enerji tamponlamasından esinlenerek güneş/rüzgâr gibi
    dalgalı mikro-şebeke düğümlerinde yerel proton-gradyanı (depolama) dengesini korur.
    """

    def __init__(
        self,
        dugum_sayisi: int = 5,
        kapasite_kwh: float = 100.0,
        hedef_doluluk: float = 0.70,
        komsu_iletkenlik: float = 0.25,
    ) -> None:
        if dugum_sayisi <= 0 or kapasite_kwh <= 0.0:
            raise ValueError("Düğüm sayısı ve kapasite pozitif olmalıdır.")
        self.dugum_sayisi = dugum_sayisi
        self.kapasite_kwh = kapasite_kwh
        self.hedef_doluluk = hedef_doluluk
        self.komsu_iletkenlik = komsu_iletkenlik
        # Düğümlerin normalize ATP (enerji tamponu) seviyeleri [0, 1]
        self.atp_doluluk = np.full(dugum_sayisi, hedef_doluluk, dtype=float)

    def adim_dengele(self, uretim_kw: np.ndarray, tuketim_kw: np.ndarray, dt_saat: float = 0.25) -> dict[str, np.ndarray | float]:
        """
        Net yerel enerji açığını/fazlasını komşu düğümler arası gradyan akışıyla
        dengeleyerek şebeke kararlılığını (ATP homeostazisi) sağlar.
        """
        uretim = np.asarray(uretim_kw, dtype=float)
        tuketim = np.asarray(tuketim_kw, dtype=float)
        net_guc = uretim - tuketim

        # Yerel tampon değişimi
        self.atp_doluluk = np.clip(
            self.atp_doluluk + (net_guc * dt_saat) / self.kapasite_kwh,
            0.05,
            1.0,
        )

        # Mitokondriyal ağ içi difüzyon: komşu düğümler arası gradyan dengelemesi
        sol_komsu = np.roll(self.atp_doluluk, 1)
        sag_komsu = np.roll(self.atp_doluluk, -1)
        transfer = self.komsu_iletkenlik * (0.5 * (sol_komsu + sag_komsu) - self.atp_doluluk)
        self.atp_doluluk = np.clip(self.atp_doluluk + transfer, 0.05, 1.0)

        dengesizlik_std = float(np.std(self.atp_doluluk))
        return {
            "atp_doluluk": self.atp_doluluk.copy(),
            "dengesizlik_std": dengesizlik_std,
            "ortalama_doluluk": float(np.mean(self.atp_doluluk)),
        }


if __name__ == "__main__":
    sebeke = BiyoEnerjiMikroSebeke(dugum_sayisi=6)
    uretim = np.array([18.0, 2.0, 15.0, 3.0, 20.0, 4.0])
    tuketim = np.array([6.0, 16.0, 8.0, 14.0, 7.0, 12.0])

    for adim in range(12):
        sonuc = sebeke.adim_dengele(uretim, tuketim)
    print(f"Son düğüm dolulukları : {np.round(sonuc['atp_doluluk'], 3)}")
    print(f"Ağ dengesizlik (std)  : {sonuc['dengesizlik_std']:.4f}")
