"""
03. Kendi Kendini Onaran Ağlar ve Akıllı Malzeme: Kemik Dokusu Wolff Yasası
(Mechanotransduction) İlhamlı Adaptif Kafes Yapısı.
"""

from __future__ import annotations

import numpy as np


class AdaptifBiyomimetikKafes:
    """
    Kemik dokusundaki mekanik stres algılama (mechanotransduction) ve
    otonom yeniden yapılanma (remodeling) prensibinden ilham alan
    kendi kendini onaran akıllı yapı simülasyonu.
    """

    def __init__(self, boyut: tuple[int, int] = (10, 10), hedef_stres: float = 1.0) -> None:
        if boyut[0] <= 0 or boyut[1] <= 0 or hedef_stres <= 0.0:
            raise ValueError("Kafes boyutu ve hedef stres pozitif olmalıdır.")
        self.yogunluk = np.ones(boyut, dtype=float) * 0.5
        self.hedef_stres = hedef_stres

    def hasar_uygula(self, x: int, y: int, yeni_yogunluk: float = 0.05) -> None:
        """Yapının belirli bir düğümünde çatlak / ani yoğunluk kaybı oluşturur."""
        self.yogunluk[x, y] = yeni_yogunluk

    def otonom_onarim_adimi(self, uygulanan_yuk: np.ndarray, ogrenme_hizi: float = 0.15) -> np.ndarray:
        """
        Stresin yüksek olduğu ve hasar gören düğümlere malzeme/enerji yönlendirir,
        yük taşımayan atıl bölgeleri hafifleterek toplam ağırlığı optimize eder.
        """
        yuk = np.asarray(uygulanan_yuk, dtype=float)
        if yuk.shape != self.yogunluk.shape:
            raise ValueError("Yük haritası kafes boyutuyla eşleşmelidir.")
        yerel_stres = yuk / (self.yogunluk + 1e-5)
        stres_hatasi = yerel_stres - self.hedef_stres
        self.yogunluk = np.clip(self.yogunluk + ogrenme_hizi * stres_hatasi, 0.1, 1.0)
        return self.yogunluk

    def stres_haritasi(self, uygulanan_yuk: np.ndarray) -> np.ndarray:
        """Mevcut malzeme dağılımı altındaki yerel mekanik stresi döndürür."""
        return np.asarray(uygulanan_yuk, dtype=float) / (self.yogunluk + 1e-5)


if __name__ == "__main__":
    kafes = AdaptifBiyomimetikKafes(boyut=(6, 6), hedef_stres=1.0)
    yuk_haritasi = np.ones((6, 6)) * 0.6
    yuk_haritasi[2:4, 2:4] = 1.4

    kafes.hasar_uygula(3, 3)
    hasar_sonrasi = float(kafes.yogunluk[3, 3])
    for _ in range(20):
        kafes.otonom_onarim_adimi(yuk_haritasi)

    print(f"Hasar anında (3, 3) yoğunluğu       : {hasar_sonrasi:.3f}")
    print(f"Onarım sonrası (3, 3) yoğunluğu     : {kafes.yogunluk[3, 3]:.3f}")
    print(f"Ortalama yapısal yoğunluk (ağırlık) : {np.mean(kafes.yogunluk):.3f}")
