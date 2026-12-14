"""Katman 4: 2B doku matrisinde CFL-kararlı reaksiyon-difüzyon çözücüsü."""

from __future__ import annotations

import numpy as np


class DokuDifuzyonSimulasyonu:
    """
    2 boyutlu doku mikroçevresinde ilaç veya oksijen difüzyonunu ve
    hücresel tüketimi açık sonlu farklar (explicit finite-difference) ile çözer.
    """

    def __init__(
        self,
        izgara_boyutu: tuple[int, int] = (20, 20),
        dx_mm: float = 0.1,
        difuzyon_katsayisi: float = 0.05,
        tuketim_hizi: float = 0.02,
    ) -> None:
        if dx_mm <= 0.0 or difuzyon_katsayisi <= 0.0 or tuketim_hizi < 0.0:
            raise ValueError("Fiziksel parametreler geçersiz.")
        self.izgara_boyutu = izgara_boyutu
        self.dx_mm = dx_mm
        self.difuzyon_katsayisi = difuzyon_katsayisi
        self.tuketim_hizi = tuketim_hizi
        self.alan = np.zeros(izgara_boyutu, dtype=float)
        # 2B explicit Laplacian için CFL kararlılık sınırı: dt <= dx^2 / (4 * D)
        self.maks_kararli_dt = (dx_mm ** 2) / (4.0 * difuzyon_katsayisi)

    def merkez_kaynak_ekle(self, miktar: float = 1.0) -> None:
        """Doku merkezindeki kılcal damar kaynağından başlangıç konsantrasyonu enjekte eder."""
        cx, cy = self.izgara_boyutu[0] // 2, self.izgara_boyutu[1] // 2
        self.alan[cx, cy] += miktar

    def adim_at(self, adim_sayisi: int = 50, dt: float | None = None) -> np.ndarray:
        """Verilen adım sayısı kadar difüzyon ve hücresel tüketim adımı uygular."""
        if dt is None:
            dt = 0.8 * self.maks_kararli_dt
        elif dt > self.maks_kararli_dt:
            raise ValueError(
                f"CFL kararlılık sınırı aşıldı: dt={dt:.6f} > {self.maks_kararli_dt:.6f}"
            )

        katsayi = self.difuzyon_katsayisi * dt / (self.dx_mm ** 2)
        for _ in range(adim_sayisi):
            pad = np.pad(self.alan, 1, mode="edge")  # Sıfır akı (Neumann) sınır koşulu
            laplas = (
                pad[2:, 1:-1] + pad[:-2, 1:-1] + pad[1:-1, 2:] + pad[1:-1, :-2]
                - 4.0 * self.alan
            )
            self.alan = np.maximum(
                0.0, self.alan + katsayi * laplas - dt * self.tuketim_hizi * self.alan
            )
        return self.alan


if __name__ == "__main__":
    doku = DokuDifuzyonSimulasyonu(izgara_boyutu=(21, 21))
    doku.merkez_kaynak_ekle(10.0)
    son_alan = doku.adim_at(adim_sayisi=80)
    print(f"CFL kararlı maks dt: {doku.maks_kararli_dt:.5f} s")
    print(f"Merkez konsantrasyon: {son_alan[10, 10]:.4f}, Kenar: {son_alan[0, 10]:.4f}")
