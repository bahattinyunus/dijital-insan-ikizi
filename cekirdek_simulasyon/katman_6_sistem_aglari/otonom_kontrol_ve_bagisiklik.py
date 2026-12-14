"""Katman 6: Otonom sinir sistemi baroreseptör refleksi ve kardiyovasküler homeostazi."""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp


class BaroreseptorOtonomKontrol:
    """
    Ortalama arteriyel basınç (MAP) düşüşüne ve elektrofizyolojik QTc sapmalarına karşı
    otonom sempatik/parasempatik kalp hızı ve damar direnci telafisini modeller.
    """

    def __init__(
        self,
        hedef_map_mmHg: float = 93.0,
        bazal_kalp_hizi_bpm: float = 72.0,
        refleks_kazanci: float = 0.35,
    ) -> None:
        self.hedef_map_mmHg = hedef_map_mmHg
        self.bazal_kalp_hizi_bpm = bazal_kalp_hizi_bpm
        self.refleks_kazanci = refleks_kazanci

    def simule_et(
        self,
        qtc_araligi_ms: float = 400.0,
        basinc_bozucu_etki: float = 0.0,
        sure_saat: float = 12.0,
    ) -> dict[str, np.ndarray]:
        """QTc sapması ve hemodinamik stres altında otonom kalp hızı ve MAP dengesini çözer."""

        def ode(_t: float, y: list[float]) -> list[float]:
            kalp_hizi, map_mmHg = y
            basinc_hatasi = self.hedef_map_mmHg - map_mmHg
            qtc_freni = 0.03 * (qtc_araligi_ms - 400.0)
            hedef_hr = self.bazal_kalp_hizi_bpm + self.refleks_kazanci * basinc_hatasi - qtc_freni
            hedef_hr = float(np.clip(hedef_hr, 40.0, 160.0))

            d_hr = 0.8 * (hedef_hr - kalp_hizi)
            # Kalp hızı arttıkça debi üzerinden ortalama basınç dengelenir
            d_map = 0.25 * ((kalp_hizi / self.bazal_kalp_hizi_bpm) * self.hedef_map_mmHg - map_mmHg) + basinc_bozucu_etki
            return [d_hr, d_map]

        t_eval = np.linspace(0.0, sure_saat, 80)
        sol = solve_ivp(
            ode,
            [0.0, sure_saat],
            [self.bazal_kalp_hizi_bpm, self.hedef_map_mmHg],
            t_eval=t_eval,
        )
        return {
            "zaman_saat": sol.t,
            "kalp_hizi_bpm": sol.y[0],
            "map_mmHg": sol.y[1],
        }


if __name__ == "__main__":
    otonom = BaroreseptorOtonomKontrol()
    sonuc = otonom.simule_et(qtc_araligi_ms=465.0, basinc_bozucu_etki=-2.0, sure_saat=12.0)
    print(f"12. saat sonu kalp hızı: {sonuc['kalp_hizi_bpm'][-1]:.1f} atım/dk")
    print(f"12. saat sonu MAP       : {sonuc['map_mmHg'][-1]:.1f} mmHg")
