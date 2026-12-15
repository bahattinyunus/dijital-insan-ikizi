"""
Katman 4: PhysiCell / BioFVM İlhamlı 2B Ajan Tabanlı Çok-Hücreli Doku,
Tümör Büyümesi, Oksijen/İlaç Difüzyonu ve T-Hücresi Bağışıklık Savaşı Simülatörü.
"""

from __future__ import annotations

from typing import Any

import numpy as np


class AjanTabanliDokuSimulasyonu:
    """
    2B doku mikroçevresinde (100x100 birim alan) tümör hücreleri, kemotaktik
    sitotoksik T-hücreleri ve nekrotik çekirdek etkileşimini simüle eder.
    """

    def __init__(
        self,
        baslangic_tumor: int = 45,
        baslangic_t_hucresi: int = 18,
        tohum: int = 42,
    ) -> None:
        self.rng = np.random.default_rng(tohum)
        self.alan_boyutu = 100.0
        # Tümör hücreleri merkezde kümelenir
        r = self.rng.uniform(0.0, 16.0, baslangic_tumor)
        theta = self.rng.uniform(0.0, 2.0 * np.pi, baslangic_tumor)
        self.tumor_konum = np.column_stack([50.0 + r * np.cos(theta), 50.0 + r * np.sin(theta)])
        self.nekrotik_konum = np.empty((0, 2), dtype=float)

        # T-hücreleri çevre damarlardan doku içine sızar
        r_t = self.rng.uniform(26.0, 44.0, baslangic_t_hucresi)
        theta_t = self.rng.uniform(0.0, 2.0 * np.pi, baslangic_t_hucresi)
        self.t_hucresi_konum = np.column_stack([50.0 + r_t * np.cos(theta_t), 50.0 + r_t * np.sin(theta_t)])

    def simule_et(
        self,
        adim_sayisi: int = 40,
        ilac_konsantrasyonu: float = 0.35,
        oksijen_seviyesi: float = 0.90,
        immun_aktivasyon: float = 0.80,
    ) -> dict[str, Any]:
        """Çok hücreli tümör-bağışıklık mikroçevresini adım adım evrimleştirir."""
        tumor_sayilari = [len(self.tumor_konum)]
        t_sayilari = [len(self.t_hucresi_konum)]
        nekrotik_sayilari = [len(self.nekrotik_konum)]
        oldurulen_toplam = 0

        for _ in range(adim_sayisi):
            # 1. Tümör büyümesi, hipoksik nekroz ve ilaç kaynaklı apoptoz
            if len(self.tumor_konum) > 0:
                merkeze_uzaklik = np.linalg.norm(self.tumor_konum - np.array([50.0, 50.0]), axis=1)
                # Merkez yoğunlaştıkça oksijen düşer; dış çeperde ilaç penetrasyonu yüksektir
                yerel_o2 = np.clip(oksijen_seviyesi * (0.45 + 0.55 * merkeze_uzaklik / 30.0), 0.05, 1.0)
                yerel_ilac = np.clip(ilac_konsantrasyonu * (0.5 + 0.6 * merkeze_uzaklik / 35.0), 0.0, 1.0)

                nekroz_maske = (yerel_o2 < 0.30) & (self.rng.random(len(self.tumor_konum)) < 0.14)
                apoptoz_maske = (self.rng.random(len(self.tumor_konum)) < 0.12 * yerel_ilac) & (~nekroz_maske)

                if np.any(nekroz_maske):
                    self.nekrotik_konum = np.vstack([self.nekrotik_konum, self.tumor_konum[nekroz_maske]])
                oldurulen_toplam += int(np.sum(apoptoz_maske))

                hayatta = ~(nekroz_maske | apoptoz_maske)
                self.tumor_konum = self.tumor_konum[hayatta]

                # Hayatta kalan ve yeterli oksijene sahip tümör hücrelerinin mitozu
                if len(self.tumor_konum) > 0 and len(self.tumor_konum) < 220:
                    bolunen = self.rng.random(len(self.tumor_konum)) < (0.075 * oksijen_seviyesi * (1.0 - 0.5 * ilac_konsantrasyonu))
                    if np.any(bolunen):
                        yeni = self.tumor_konum[bolunen] + self.rng.normal(0.0, 2.2, (int(np.sum(bolunen)), 2))
                        yeni = np.clip(yeni, 3.0, self.alan_boyutu - 3.0)
                        self.tumor_konum = np.vstack([self.tumor_konum, yeni])

            # 2. T-Hücrelerinin kemotaksi ile en yakın tümöre yönelmesi ve sitotoksik saldırısı
            if len(self.t_hucresi_konum) > 0 and len(self.tumor_konum) > 0:
                yeni_t = self.t_hucresi_konum.copy()
                oldurulecek_tumor = np.zeros(len(self.tumor_konum), dtype=bool)
                for i, tk in enumerate(self.t_hucresi_konum):
                    mesafeler = np.linalg.norm(self.tumor_konum - tk, axis=1)
                    en_yakin_idx = int(np.argmin(mesafeler))
                    en_yakin_mes = float(mesafeler[en_yakin_idx])
                    if en_yakin_mes < 4.5 and self.rng.random() < (0.55 * immun_aktivasyon):
                        oldurulecek_tumor[en_yakin_idx] = True
                    elif en_yakin_mes > 1e-6:
                        yon = (self.tumor_konum[en_yakin_idx] - tk) / en_yakin_mes
                        yeni_t[i] = np.clip(
                            tk + (2.6 * immun_aktivasyon) * yon + self.rng.normal(0.0, 0.7, 2),
                            2.0,
                            self.alan_boyutu - 2.0,
                        )
                self.t_hucresi_konum = yeni_t
                if np.any(oldurulecek_tumor):
                    oldurulen_toplam += int(np.sum(oldurulecek_tumor))
                    self.tumor_konum = self.tumor_konum[~oldurulecek_tumor]

            tumor_sayilari.append(len(self.tumor_konum))
            t_sayilari.append(len(self.t_hucresi_konum))
            nekrotik_sayilari.append(len(self.nekrotik_konum))

        return {
            "adimlar": list(range(len(tumor_sayilari))),
            "tumor_sayisi_serisi": tumor_sayilari,
            "t_hucresi_sayisi_serisi": t_sayilari,
            "nekrotik_sayisi_serisi": nekrotik_sayilari,
            "son_tumor_sayisi": tumor_sayilari[-1],
            "oldurulen_toplam": oldurulen_toplam,
            "tumor_konum": self.tumor_konum.tolist(),
            "t_hucresi_konum": self.t_hucresi_konum.tolist(),
            "nekrotik_konum": self.nekrotik_konum.tolist(),
        }


if __name__ == "__main__":
    abm = AjanTabanliDokuSimulasyonu()
    sonuc = abm.simule_et(adim_sayisi=40, ilac_konsantrasyonu=0.5, immun_aktivasyon=0.9)
    print(
        f"Başlangıç Tümör: {sonuc['tumor_sayisi_serisi'][0]} -> "
        f"Son Tümör: {sonuc['son_tumor_sayisi']} | "
        f"Öldürülen: {sonuc['oldurulen_toplam']} | "
        f"Nekrotik: {sonuc['nekrotik_sayisi_serisi'][-1]}"
    )
