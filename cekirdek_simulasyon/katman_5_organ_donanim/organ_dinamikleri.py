"""Katman 5: FitzHugh-Nagumo uyarılabilir organ zarı ve 2-elemanlı Windkessel damar pompası."""

from __future__ import annotations

import math

import numpy as np
from scipy.integrate import solve_ivp


class FitzHughNagumoKalpVeNoron:
    """
    Kardiyomiyosit veya nöron zarı uyarılabilirliğini (aksiyon potansiyeli ve toparlanma)
    FitzHugh-Nagumo diferansiyel denklem sistemi ile çözer.
    """

    def __init__(self, a: float = 0.7, b: float = 0.8, tau: float = 12.5) -> None:
        self.a = a
        self.b = b
        self.tau = tau

    def simule_et(
        self,
        uyari_akimi: float = 0.5,
        sure_ms: float = 100.0,
    ) -> dict[str, np.ndarray]:
        """Verilen dış uyarı akımı altında zar potansiyeli (v) ve toparlanma (w) eğrisini çözer."""

        def ode(_t: float, y: list[float]) -> list[float]:
            v, w = y
            dv = v - (v ** 3) / 3.0 - w + uyari_akimi
            dw = (v + self.a - self.b * w) / self.tau
            return [dv, dw]

        t_eval = np.linspace(0.0, sure_ms, 400)
        sol = solve_ivp(ode, [0.0, sure_ms], [-1.2, -0.6], t_eval=t_eval, rtol=1e-6)
        return {"zaman_ms": sol.t, "zar_potansiyeli": sol.y[0], "toparlanma": sol.y[1]}


class WindkesselDamarPompasi:
    """
    2-elemanlı Windkessel modeli ile kalp debisinin elastik arteriyel sistemde
    oluşturduğu kan basıncı dalga formunu modeller.
    """

    def __init__(
        self,
        damar_uyumu_C: float = 1.5,
        cevresel_direnc_R: float = 1.0,
        kalp_hizi_bpm: float = 72.0,
    ) -> None:
        if damar_uyumu_C <= 0.0 or cevresel_direnc_R <= 0.0 or kalp_hizi_bpm <= 0.0:
            raise ValueError("Damar uyumu, direnç ve kalp hızı pozitif olmalıdır.")
        self.C = damar_uyumu_C
        self.R = cevresel_direnc_R
        self.kalp_hizi_bpm = kalp_hizi_bpm

    def giris_debisi(self, t_s: float) -> float:
        """Sistolik atım fazında darbeli kan akışı (mL/s benzeri ölçekli) üretir."""
        periyot = 60.0 / self.kalp_hizi_bpm
        faz = (t_s % periyot) / periyot
        if faz < 0.35:
            return 250.0 * math.sin(math.pi * faz / 0.35)
        return 0.0

    def simule_et(self, sure_s: float = 5.0) -> dict[str, np.ndarray]:
        """Arteriyel basınç dalgasını çözer."""

        def ode(t: float, y: list[float]) -> list[float]:
            basinc = y[0]
            q_in = self.giris_debisi(t)
            dp = (q_in - basinc / self.R) / self.C
            return [dp]

        t_eval = np.linspace(0.0, sure_s, 300)
        sol = solve_ivp(ode, [0.0, sure_s], [80.0], t_eval=t_eval, max_step=0.02)
        return {"zaman_s": sol.t, "arteriyel_basinc_mmHg": sol.y[0]}


if __name__ == "__main__":
    fhn = FitzHughNagumoKalpVeNoron()
    fhn_sonuc = fhn.simule_et(uyari_akimi=0.5, sure_ms=100.0)
    print(f"FHN pik zar potansiyeli: {np.max(fhn_sonuc['zar_potansiyeli']):.3f}")

    pompa = WindkesselDamarPompasi()
    basinc_sonuc = pompa.simule_et(sure_s=4.0)
    p = basinc_sonuc["arteriyel_basinc_mmHg"]
    print(f"Arteriyel basınç aralığı (son döngü): {np.min(p[-100:]):.1f} - {np.max(p[-100:]):.1f} mmHg")
