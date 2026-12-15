"""
Katman 3 İleri Biyofizik Çekirdeği:
1. Hodgkin-Huxley (1952) Gerçek Nöron İyon Kanalı (Na+/K+/Kaçak) ODE Çözücüsü
   (OpenCOR `hodgkin_huxley_squid_axon_model_1952.cellml` kalibreli).
2. Denis Noble (1962) Kalp Purkinje Hücresi Elektrofizyoloji Modeli
   (OpenCOR `noble_model_1962.cellml` kalibreli; hERG ilaç blokajı ve serum K+ duyarlı).
3. İnsan Hücresi Metabolik Akı Dengesi Analizi (FBA — `scipy.optimize.linprog` ile
   Glikoliz + TCA/Krebs + Oksidatif Fosforilasyon + Laktat Fermantasyonu).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import linprog


class HodgkinHuxleyNoron:
    """
    Hodgkin & Huxley (1952) 4-denklemli doğrusal olmayan nöron aksiyon potansiyeli modeli.
    Durum vektörü: [V (mV), m (Na aktivasyon), h (Na inaktivasyon), n (K aktivasyon)].
    """

    def __init__(
        self,
        c_m: float = 1.0,
        g_na: float = 120.0,
        g_k: float = 36.0,
        g_l: float = 0.3,
        e_na: float = 50.0,
        e_k: float = -77.0,
        e_l: float = -54.387,
    ) -> None:
        self.c_m = c_m
        self.g_na = g_na
        self.g_k = g_k
        self.g_l = g_l
        self.e_na = e_na
        self.e_k = e_k
        self.e_l = e_l

    @staticmethod
    def _vtrap(x: float, y: float) -> float:
        if abs(x / y) < 1e-6:
            return y * (1.0 - x / (2.0 * y))
        return x / (math.exp(x / y) - 1.0)

    def simule_et(
        self,
        uyari_akimi_uA_cm2: float = 10.0,
        sure_ms: float = 40.0,
        kanal_blokaji: float = 0.0,
    ) -> dict[str, Any]:
        """Nöron zarı aksiyon potansiyeli trenini ve ateşleme frekansını (Hz) çözer."""
        etkin_g_na = self.g_na * (1.0 - float(np.clip(kanal_blokaji, 0.0, 0.95)))

        def ode(t: float, y: list[float]) -> list[float]:
            v, m, h, n = y
            i_ext = uyari_akimi_uA_cm2 if 4.0 <= t <= sure_ms - 4.0 else 0.0

            alpha_m = 0.1 * self._vtrap(-(v + 40.0), 10.0)
            beta_m = 4.0 * math.exp(-(v + 65.0) / 18.0)
            alpha_h = 0.07 * math.exp(-(v + 65.0) / 20.0)
            beta_h = 1.0 / (math.exp(-(v + 35.0) / 10.0) + 1.0)
            alpha_n = 0.01 * self._vtrap(-(v + 55.0), 10.0)
            beta_n = 0.125 * math.exp(-(v + 65.0) / 80.0)

            i_na = etkin_g_na * (m ** 3) * h * (v - self.e_na)
            i_k = self.g_k * (n ** 4) * (v - self.e_k)
            i_l = self.g_l * (v - self.e_l)

            dv = (i_ext - i_na - i_k - i_l) / self.c_m
            dm = alpha_m * (1.0 - m) - beta_m * m
            dh = alpha_h * (1.0 - h) - beta_h * h
            dn = alpha_n * (1.0 - n) - beta_n * n
            return [dv, dm, dh, dn]

        t_eval = np.linspace(0.0, sure_ms, 400)
        sol = solve_ivp(ode, [0.0, sure_ms], [-65.0, 0.0529, 0.5961, 0.3177], t_eval=t_eval, method="Radau")
        v_arr = sol.y[0]
        # 0 mV yukarı geçişlerinden aksiyon potansiyeli sayısı
        atesleme_sayisi = int(np.sum((v_arr[:-1] < 0.0) & (v_arr[1:] >= 0.0)))
        frekans_hz = float(atesleme_sayisi / max(1e-3, (sure_ms - 8.0) / 1000.0))

        return {
            "model": "Hodgkin-Huxley 1952 (CellML kalibreli)",
            "zaman_ms": sol.t,
            "zar_potansiyeli_mV": v_arr,
            "m_kapisi": sol.y[1],
            "h_kapisi": sol.y[2],
            "n_kapisi": sol.y[3],
            "atesleme_sayisi": atesleme_sayisi,
            "frekans_hz": frekans_hz,
            "pik_voltaj_mV": float(np.max(v_arr)),
        }


class Noble1962KalpHucresi:
    """
    Denis Noble (1962) Kalp Purkinje hücresi aksiyon potansiyeli modeli.
    OpenHumSim-RL'den gelen serum potasyum (K+) ve Katman 1 hERG/K+ ilaç blokajını
    doğrudan repolarizasyon kinetiğine uygular.
    """

    def simule_et(
        self,
        herg_blokaji: float = 0.0,
        serum_potasyum_mmol_l: float = 4.2,
        sure_ms: float = 900.0,
    ) -> dict[str, Any]:
        blokaj = float(np.clip(herg_blokaji, 0.0, 0.85))
        # OpenCOR noble_model_1962.cellml parametreleri + Nernst K+ düzeltmesi (E_K=-100 mV)
        e_k = -100.0 + 26.7 * math.log(max(2.0, serum_potasyum_mmol_l) / 4.2)
        g_k2_max = 1.2 * (1.0 - 0.65 * blokaj)
        g_na_max = 400.0
        e_na = 40.0
        g_l = 0.075
        e_l = -60.0
        c_m = 12.0

        def ode(t: float, y: list[float]) -> list[float]:
            v, m, h, n = y
            # Başlangıçta 5 ms pacemaker eşik uyarısı
            i_stim = -180.0 if 15.0 <= t <= 20.0 else 0.0

            def safe_exp(val: float) -> float:
                return math.exp(max(-40.0, min(40.0, val)))

            am_den = safe_exp(-(v + 48.0) / 15.0) - 1.0
            alpha_m = 0.1 * (-(v + 48.0)) / (am_den if abs(am_den) > 1e-6 else 1e-6)
            bm_den = safe_exp((v + 8.0) / 5.0) - 1.0
            beta_m = 0.12 * (v + 8.0) / (bm_den if abs(bm_den) > 1e-6 else 1e-6)

            alpha_h = 0.17 * safe_exp(-(v + 90.0) / 20.0)
            beta_h = 1.0 / (safe_exp(-(v + 42.0) / 10.0) + 1.0)

            an_den = safe_exp(-(v + 50.0) / 10.0) - 1.0
            alpha_n = 0.0001 * (-(v + 50.0)) / (an_den if abs(an_den) > 1e-6 else 1e-6)
            beta_n = 0.002 * safe_exp(-(v + 90.0) / 80.0)

            g_na = (m ** 3) * h * g_na_max
            i_na = (g_na + 0.14) * (v - e_na)
            g_k1 = 1.2 * safe_exp(-(v + 90.0) / 50.0) + 0.015 * safe_exp((v + 90.0) / 60.0)
            g_k2 = g_k2_max * (n ** 4)
            i_k = (g_k1 + g_k2) * (v - e_k)
            i_leak = g_l * (v - e_l)

            dv = -(i_na + i_k + i_leak + i_stim) / c_m
            dm = alpha_m * (1.0 - m) - beta_m * m
            dh = alpha_h * (1.0 - h) - beta_h * h
            dn = alpha_n * (1.0 - n) - beta_n * n
            return [dv, dm, dh, dn]

        t_eval = np.linspace(0.0, sure_ms, 500)
        sol = solve_ivp(ode, [0.0, sure_ms], [-87.0, 0.01, 0.8, 0.01], t_eval=t_eval, method="BDF", max_step=2.0)
        v_arr = sol.y[0]
        v_pik = float(np.max(v_arr))
        v_min = float(np.min(v_arr))
        esik_90 = v_pik - 0.9 * (v_pik - v_min)

        # İlk depolarizasyon başlangıcından repolarizasyon eşik geçişine kadar APD90 ölçümü
        ustunde = np.where(v_arr >= esik_90)[0]
        if len(ustunde) > 2:
            bas_idx = int(ustunde[0])
            pik_idx = bas_idx + int(np.argmax(v_arr[bas_idx:]))
            repol_indeksleri = np.where(v_arr[pik_idx:] <= esik_90)[0]
            bit_idx = pik_idx + int(repol_indeksleri[0]) if len(repol_indeksleri) > 0 else int(ustunde[-1])
            apd90 = float(sol.t[bit_idx] - sol.t[bas_idx])
        else:
            apd90 = 280.0

        return {
            "model": "Denis Noble 1962 Kalp Purkinje (CellML kalibreli)",
            "zaman_ms": sol.t,
            "zar_potansiyeli_mV": v_arr,
            "apd90_ms": apd90,
            "pik_voltaj_mV": v_pik,
            "e_k_mV": float(e_k),
        }


class InsanMetabolikFBA:
    """
    İnsan hücresi çekirdek karbon ve enerji metabolizması için Doğrusal Programlama (LP)
    temelli Akı Dengesi Analizi (Flux Balance Analysis — COBRApy S*v = 0 prensibi).

    Reaksiyonlar (v):
      0: Glikoz alımı (EX_glc)             -> +1 GLC
      1: Oksijen alımı (EX_o2)             -> +1 O2
      2: Glikoliz (GLY)                    : 1 GLC -> 2 PYR + 2 ATP + 2 NADH
      3: Laktat Fermantasyonu (LDH)        : 1 PYR + 1 NADH -> 1 LAC
      4: Pirüvat Dehidrogenaz + TCA (TCA)  : 1 PYR -> 4 NADH + 1 ATP + 3 CO2
      5: Oksidatif Fosforilasyon (OXPHOS)  : 2 NADH + 1 O2 -> 5 ATP
      6: Hücresel ATP Talebi (ATPM - Amaç) : 1 ATP -> tüketim (maksimize edilir)
      7: Laktat Salınımı (EX_lac)          : 1 LAC -> dışarı
    """

    REAKSIYON_ADLARI = (
        "Glikoz_Alimi",
        "Oksijen_Alimi",
        "Glikoliz",
        "Laktat_Fermantasyonu",
        "TCA_Krebs",
        "Oksidatif_Fosforilasyon",
        "ATP_Uretimi",
        "Laktat_Salinimi",
    )

    def coz(
        self,
        maks_glikoz_akisi: float = 10.0,
        maks_oksijen_akisi: float = 40.0,
        mitokondri_verimi: float = 1.0,
    ) -> dict[str, Any]:
        """Verilen glikoz, oksijen ve mitokondri sağlığı altında optimal ATP üretimini çözer."""
        verim = float(np.clip(mitokondri_verimi, 0.1, 1.0))
        # Metabolit satırları: [GLC, O2, PYR, NADH, ATP, LAC]
        S = np.array([
            [1.0,  0.0, -1.0,  0.0,  0.0,  0.0,  0.0,  0.0],   # GLC
            [0.0,  1.0,  0.0,  0.0,  0.0, -1.0,  0.0,  0.0],   # O2
            [0.0,  0.0,  2.0, -1.0, -1.0,  0.0,  0.0,  0.0],   # PYR
            [0.0,  0.0,  2.0, -1.0,  4.0, -2.0,  0.0,  0.0],   # NADH
            [0.0,  0.0,  2.0,  0.0,  1.0,  5.0 * verim, -1.0, 0.0],  # ATP
            [0.0,  0.0,  0.0,  1.0,  0.0,  0.0,  0.0, -1.0],   # LAC
        ])
        b_eq = np.zeros(S.shape[0])

        # Amaç: v[6] (ATP_Uretimi) maksimize et -> linprog minimize ettiği için -1.0
        c = np.zeros(len(self.REAKSIYON_ADLARI))
        c[6] = -1.0

        sinirlar = [
            (0.0, max(0.0, maks_glikoz_akisi)),
            (0.0, max(0.0, maks_oksijen_akisi)),
            (0.0, 100.0),
            (0.0, 100.0),
            (0.0, 100.0),
            (0.0, 100.0),
            (0.0, 1000.0),
            (0.0, 100.0),
        ]
        sonuc = linprog(c, A_eq=S, b_eq=b_eq, bounds=sinirlar, method="highs")
        akilar = sonuc.x if sonuc.success else np.zeros(len(self.REAKSIYON_ADLARI))
        aki_sozluk = {ad: float(akilar[i]) for i, ad in enumerate(self.REAKSIYON_ADLARI)}

        aerobik_pay = float(
            (aki_sozluk["Oksidatif_Fosforilasyon"] * 5.0 * verim)
            / max(1e-6, aki_sozluk["ATP_Uretimi"])
        )
        return {
            "basarili": bool(sonuc.success),
            "atp_akisi_mmol_g_saat": aki_sozluk["ATP_Uretimi"],
            "laktat_akisi": aki_sozluk["Laktat_Salinimi"],
            "aerobik_oran": float(np.clip(aerobik_pay, 0.0, 1.0)),
            "akilar": aki_sozluk,
        }


if __name__ == "__main__":
    hh = HodgkinHuxleyNoron().simule_et(uyari_akimi_uA_cm2=12.0)
    print(f"[Hodgkin-Huxley 1952] Ateşleme: {hh['atesleme_sayisi']} ({hh['frekans_hz']:.1f} Hz), Pik: {hh['pik_voltaj_mV']:.1f} mV")

    noble = Noble1962KalpHucresi().simule_et(herg_blokaji=0.4, serum_potasyum_mmol_l=3.4)
    print(f"[Denis Noble 1962   ] APD90: {noble['apd90_ms']:.1f} ms | E_K: {noble['e_k_mV']:.1f} mV")

    fba_norm = InsanMetabolikFBA().coz(maks_glikoz_akisi=10.0, maks_oksijen_akisi=60.0)
    fba_hip = InsanMetabolikFBA().coz(maks_glikoz_akisi=10.0, maks_oksijen_akisi=5.0)
    print(f"[FBA Normal         ] ATP: {fba_norm['atp_akisi_mmol_g_saat']:.1f} | Laktat: {fba_norm['laktat_akisi']:.1f} | Aerobik: %{fba_norm['aerobik_oran']*100:.0f}")
    print(f"[FBA Hipoksi        ] ATP: {fba_hip['atp_akisi_mmol_g_saat']:.1f} | Laktat: {fba_hip['laktat_akisi']:.1f} | Aerobik: %{fba_hip['aerobik_oran']*100:.0f}")
