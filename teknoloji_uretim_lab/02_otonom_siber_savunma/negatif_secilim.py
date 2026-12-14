"""
02. Otonom Siber Savunma: İnsan Bağışıklık Sistemi Timüs Negatif Seçilim
Algoritması ile Sıfırıncı Gün (Zero-Day) Anomali Tespiti.
"""

from __future__ import annotations

import numpy as np


class TimusNegatifSecilimSavunmasi:
    """
    İnsan bağışıklık sisteminin 'Self' (kendinden olan) ve 'Non-Self' (yabancı)
    ayrımını kullanarak bilinmeyen tehditleri tespit eden otonom güvenlik motoru.
    """

    def __init__(
        self,
        dedektor_sayisi: int = 60,
        esik: float = 0.22,
        tohum: int | None = 42,
    ) -> None:
        if dedektor_sayisi <= 0 or esik <= 0.0:
            raise ValueError("Dedektör sayısı ve eşik pozitif olmalıdır.")
        self.dedektor_sayisi = dedektor_sayisi
        self.esik = esik
        self.rng = np.random.default_rng(tohum)
        self.dedektorler = np.empty((0, 0), dtype=float)

    def egit(self, normal_sistem_verisi: np.ndarray, maks_deneme: int = 50000) -> None:
        """
        Normal sistem davranışına ('Self') yakın düşen aday dedektörleri
        otoimmün risk nedeniyle eler; yalnızca 'Non-Self' dedektörleri saklar.
        """
        veriler = np.asarray(normal_sistem_verisi, dtype=float)
        if veriler.ndim != 2 or veriler.shape[0] == 0:
            raise ValueError("normal_sistem_verisi 2 boyutlu ve boş olmayan bir dizi olmalıdır.")

        boyut = veriler.shape[1]
        secilenler: list[np.ndarray] = []
        deneme = 0
        while len(secilenler) < self.dedektor_sayisi and deneme < maks_deneme:
            deneme += 1
            aday = self.rng.uniform(0.0, 1.0, boyut)
            if np.min(np.linalg.norm(veriler - aday, axis=1)) > self.esik:
                secilenler.append(aday)

        if len(secilenler) < self.dedektor_sayisi:
            raise RuntimeError(
                f"{maks_deneme} denemede yalnızca {len(secilenler)}/{self.dedektor_sayisi} "
                "dedektör üretildi; eşik değerini küçültün."
            )
        self.dedektorler = np.array(secilenler, dtype=float)

    def tehdit_algila(self, gelen_sinyal: np.ndarray) -> bool:
        """Gelen sinyalin olgun dedektörlerden birine eşik mesafe içinde olup olmadığını döndürür."""
        if self.dedektorler.size == 0:
            raise RuntimeError("Dedektörler henüz eğitilmedi. Önce egit() çağırın.")
        sinyal = np.asarray(gelen_sinyal, dtype=float)
        return bool(np.min(np.linalg.norm(self.dedektorler - sinyal, axis=1)) <= self.esik)


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    normal_akis = np.clip(rng.normal(0.5, 0.04, (250, 5)), 0.0, 1.0)
    savunma = TimusNegatifSecilimSavunmasi(dedektor_sayisi=60, esik=0.22, tohum=42)
    savunma.egit(normal_akis)

    test_normal = np.clip(rng.normal(0.5, 0.04, (50, 5)), 0.0, 1.0)
    yanlis_alarm = sum(savunma.tehdit_algila(x) for x in test_normal)

    anomali = np.array([0.95, 0.08, 0.91, 0.12, 0.87])
    print("Bilinmeyen Zero-Day Tehdit Yakalandı mı?:", savunma.tehdit_algila(anomali))
    print(f"Normal trafikte yanlış alarm oranı     : %{yanlis_alarm / len(test_normal) * 100:.1f}")
