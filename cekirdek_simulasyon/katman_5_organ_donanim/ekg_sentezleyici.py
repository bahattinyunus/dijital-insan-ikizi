"""Katman 5: Kalp hızı ve QTc aralığına duyarlı sentetik P-QRS-T EKG dalga formu üreteci."""

from __future__ import annotations

import numpy as np


def ekg_dalgasi_uret(
    kalp_hizi_bpm: float = 72.0,
    qtc_ms: float = 400.0,
    sure_s: float = 3.0,
    ornekleme_hz: int = 250,
) -> dict[str, np.ndarray]:
    """
    Verilen kalp hızı (BPM) ve QTc süresine (ms) göre fizyolojik P-QRS-T
    EKG sinyali (mV) üretir. QTc uzadıkça T dalgası gecikir ve genişler;
    >450 ms kritik eşikte repolarizasyon çentiği (bifazik/Torsades riski) belirginleşir.
    """
    if kalp_hizi_bpm <= 0.0 or qtc_ms <= 0.0 or sure_s <= 0.0:
        raise ValueError("Kalp hızı, QTc ve süre pozitif olmalıdır.")

    rr_s = 60.0 / kalp_hizi_bpm
    # Bazett ilişkisi: QT = QTc * sqrt(RR)
    qt_s = (qtc_ms / 1000.0) * float(np.sqrt(rr_s))
    qt_s = float(np.clip(qt_s, 0.22, rr_s * 0.85))

    t = np.linspace(0.0, sure_s, int(sure_s * ornekleme_hz), endpoint=False)
    faz = (t % rr_s) / rr_s
    qtc_orani = np.clip((qtc_ms - 400.0) / 100.0, 0.0, 1.5)

    # Normalleştirilmiş kalp döngüsü fazında P, Q, R, S, T tepeleri
    r_merkez = 0.28
    p_merkez = r_merkez - 0.14 * min(1.0, 0.8 / rr_s)
    q_merkez = r_merkez - 0.028
    s_merkez = r_merkez + 0.028
    t_merkez = min(0.88, q_merkez + (qt_s / rr_s) * 0.82)

    def gauss(x: np.ndarray, mu: float, sigma: float, amp: float) -> np.ndarray:
        return amp * np.exp(-0.5 * ((x - mu) / sigma) ** 2)

    sinyal = (
        gauss(faz, p_merkez, 0.022, 0.14)
        + gauss(faz, q_merkez, 0.008, -0.16)
        + gauss(faz, r_merkez, 0.011, 1.15)
        + gauss(faz, s_merkez, 0.010, -0.28)
        + gauss(faz, t_merkez, 0.042 * (1.0 + 0.45 * qtc_orani), 0.30 * (1.0 - 0.25 * qtc_orani))
    )

    # Uzun QTc (>450 ms) durumunda T-dalgası sonrası erken art-depolarizasyon (EAD) çentiği
    if qtc_ms > 450.0:
        ead_amp = 0.10 * min(1.0, (qtc_ms - 450.0) / 60.0)
        sinyal += gauss(faz, min(0.95, t_merkez + 0.07), 0.020, ead_amp)

    return {
        "zaman_s": t,
        "ekg_mV": sinyal,
        "rr_araligi_s": np.array([rr_s]),
        "qt_suresi_ms": np.array([qt_s * 1000.0]),
    }


if __name__ == "__main__":
    normal = ekg_dalgasi_uret(kalp_hizi_bpm=72.0, qtc_ms=400.0)
    uzun_qt = ekg_dalgasi_uret(kalp_hizi_bpm=68.0, qtc_ms=485.0)
    print(f"Normal QT süresi : {normal['qt_suresi_ms'][0]:.1f} ms | R-piki: {np.max(normal['ekg_mV']):.2f} mV")
    print(f"Uzun QT süresi   : {uzun_qt['qt_suresi_ms'][0]:.1f} ms | R-piki: {np.max(uzun_qt['ekg_mV']):.2f} mV")
