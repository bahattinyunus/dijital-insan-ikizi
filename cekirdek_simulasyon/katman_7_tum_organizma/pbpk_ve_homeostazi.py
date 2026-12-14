"""Katman 7: 5 bölmeli (Plazma, Karaciğer, Kalp, Böbrek, Çevre Doku) tam vücut PBPK modeli."""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp


class CokBolmeliPBPKModeli:
    """
    İlacın insan vücudundaki emilim, organlara dağılım, hepatik metabolizma
    ve renal atılımını 5 fizyolojik bölme (kompartman) üzerinden çözer.
    """

    def __init__(
        self,
        karaciger_klirens_L_h: float = 12.0,
        bobrek_klirens_L_h: float = 4.5,
    ) -> None:
        if karaciger_klirens_L_h < 0.0 or bobrek_klirens_L_h < 0.0:
            raise ValueError("Klirens hızları negatif olamaz.")
        self.cl_hep = karaciger_klirens_L_h
        self.cl_ren = bobrek_klirens_L_h

        # Fizyolojik bölme hacimleri (Litre) - 70 kg referans insan
        self.hacimler = {
            "plazma": 3.0,
            "karaciger": 1.8,
            "kalp": 0.35,
            "bobrek": 0.31,
            "cevre": 40.0,
        }
        # Bölgesel kan akışı hızları (Litre/saat)
        self.debiler = {
            "karaciger": 85.0,
            "kalp": 15.0,
            "bobrek": 65.0,
            "cevre": 140.0,
        }
        # Doku/plazma bölüşüm katsayıları (Kp)
        self.kp = {
            "karaciger": 2.2,
            "kalp": 1.4,
            "bobrek": 1.8,
            "cevre": 0.9,
        }

    def simule_et(self, doz_umol: float = 100.0, sure_saat: float = 24.0) -> dict[str, np.ndarray]:
        """İntravenöz bolus sonrası tüm bölmelerdeki konsantrasyon (µM) ve plazma AUC hesaplar."""
        if doz_umol < 0.0 or sure_saat <= 0.0:
            raise ValueError("Doz negatif olamaz ve süre pozitif olmalıdır.")

        v_p = self.hacimler["plazma"]
        v_h = self.hacimler["karaciger"]
        v_c = self.hacimler["kalp"]
        v_r = self.hacimler["bobrek"]
        v_t = self.hacimler["cevre"]

        q_h = self.debiler["karaciger"]
        q_c = self.debiler["kalp"]
        q_r = self.debiler["bobrek"]
        q_t = self.debiler["cevre"]

        def ode(_t: float, y: list[float]) -> list[float]:
            c_p, c_h, c_c, c_r, c_t = y
            akis_h = q_h * (c_p - c_h / self.kp["karaciger"])
            akis_c = q_c * (c_p - c_c / self.kp["kalp"])
            akis_r = q_r * (c_p - c_r / self.kp["bobrek"])
            akis_t = q_t * (c_p - c_t / self.kp["cevre"])

            d_cp = -(akis_h + akis_c + akis_r + akis_t) / v_p
            d_ch = (akis_h - self.cl_hep * c_h) / v_h
            d_cc = akis_c / v_c
            d_cr = (akis_r - self.cl_ren * c_r) / v_r
            d_ct = akis_t / v_t
            return [d_cp, d_ch, d_cc, d_cr, d_ct]

        y0 = [doz_umol / v_p, 0.0, 0.0, 0.0, 0.0]
        t_eval = np.linspace(0.0, sure_saat, 200)
        sol = solve_ivp(ode, [0.0, sure_saat], y0, t_eval=t_eval, method="BDF", rtol=1e-6)
        plazma_auc = float(np.trapz(sol.y[0], sol.t))
        return {
            "zaman_saat": sol.t,
            "plazma_uM": sol.y[0],
            "karaciger_uM": sol.y[1],
            "kalp_uM": sol.y[2],
            "bobrek_uM": sol.y[3],
            "cevre_uM": sol.y[4],
            "plazma_auc": np.array([plazma_auc]),
        }


if __name__ == "__main__":
    pbpk = CokBolmeliPBPKModeli()
    sonuc = pbpk.simule_et(doz_umol=100.0, sure_saat=24.0)
    print(f"Pik Kalp Konsantrasyonu     : {np.max(sonuc['kalp_uM']):.2f} uM")
    print(f"Pik Karaciğer Konsantrasyonu: {np.max(sonuc['karaciger_uM']):.2f} uM")
    print(f"24 saatlik Plazma AUC       : {sonuc['plazma_auc'][0]:.2f} uM*saat")
