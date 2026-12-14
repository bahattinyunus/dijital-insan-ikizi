"""Katman 2: Organel ve hücre içi enerji/stres simülasyon modülleri."""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp


class MitokondriEnerjiModeli:
    """
    Mitokondri iç zarındaki proton gradyanı (Δp), F0F1-ATP sentaz rotasyon verimi
    ve toksik stres altında ATP kaybı ile reaktif oksijen türleri (ROS) birikimini modeller.
    """

    def __init__(
        self,
        referans_proton_potansiyeli_mV: float = 180.0,
        toksisite_ec50_uM: float = 5.5,
        hill_katsayisi: float = 1.5,
    ) -> None:
        if referans_proton_potansiyeli_mV <= 0.0 or toksisite_ec50_uM <= 0.0:
            raise ValueError("Potansiyel ve EC50 pozitif olmalıdır.")
        self.referans_proton_potansiyeli_mV = referans_proton_potansiyeli_mV
        self.toksisite_ec50_uM = toksisite_ec50_uM
        self.hill_katsayisi = hill_katsayisi

    def atp_kaybi_orani(self, ilac_kons_uM: float) -> float:
        """Stres konsantrasyonuna bağlı ATP üretim düşüş oranını [0, 1] hesaplar."""
        if ilac_kons_uM < 0.0:
            raise ValueError("İlaç konsantrasyonu negatif olamaz.")
        if ilac_kons_uM == 0.0:
            return 0.0
        c_n = ilac_kons_uM ** self.hill_katsayisi
        e_n = self.toksisite_ec50_uM ** self.hill_katsayisi
        return float(c_n / (c_n + e_n))

    def atp_sentaz_verimi(self, aktif_proton_potansiyeli_mV: float) -> float:
        """Proton itici gücüne bağlı ATP sentaz termodinamik dönüşüm verimini [0, 0.95] döndürür."""
        if aktif_proton_potansiyeli_mV <= 0.0:
            return 0.0
        oran = aktif_proton_potansiyeli_mV / self.referans_proton_potansiyeli_mV
        return float(np.clip(0.92 * (oran / (0.15 + oran)) / (1.0 / 1.15), 0.0, 0.95))

    def ros_ve_atp_dinamigi_simule_et(
        self,
        ilac_kons_uM: float,
        sure_saat: float = 24.0,
    ) -> dict[str, np.ndarray]:
        """Zaman içinde hücre içi normalize ATP seviyesi ve ROS birikimini çözer."""
        kayip = self.atp_kaybi_orani(ilac_kons_uM)

        def ode(_t: float, y: list[float]) -> list[float]:
            atp, ros = y
            uretim = 0.8 * (1.0 - kayip)
            d_atp = uretim - 0.8 * atp
            d_ros = 0.45 * kayip - 0.25 * ros
            return [d_atp, d_ros]

        t_eval = np.linspace(0.0, sure_saat, 100)
        sol = solve_ivp(ode, [0.0, sure_saat], [1.0, 0.05], t_eval=t_eval)
        return {
            "zaman_saat": sol.t,
            "atp_seviyesi": sol.y[0],
            "ros_seviyesi": sol.y[1],
        }


if __name__ == "__main__":
    model = MitokondriEnerjiModeli()
    sonuc = model.ros_ve_atp_dinamigi_simule_et(ilac_kons_uM=4.0, sure_saat=24.0)
    print(f"24. saat sonu normalize ATP: {sonuc['atp_seviyesi'][-1]:.3f}")
    print(f"24. saat sonu ROS birikimi : {sonuc['ros_seviyesi'][-1]:.3f}")
    print(f"Normal Δp verimliliği      : %{model.atp_sentaz_verimi(180.0) * 100:.1f}")
