"""Açık kaynak ekosistem repolarının (Git Submodule) ve çalışma zamanı motorlarının envanter tarayıcısı."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RepoKaydi:
    """Ekosistemdeki tek bir açık kaynak simülasyon motorunun meta verisi."""

    katman: int
    katman_adi: str
    ad: str
    yol: str
    repo_url: str
    teknoloji: str
    python_modulu: str | None = None
    aciklama: str = ""


EKOSISTEM_REPOLARI: tuple[RepoKaydi, ...] = (
    RepoKaydi(
        katman=1,
        katman_adi="Moleküler & Atomik",
        ad="OpenMM",
        yol="ekosistem_repolari/katman_1_molekuler/openmm",
        repo_url="https://github.com/openmm/openmm.git",
        teknoloji="CUDA / OpenCL / C++ / Python",
        python_modulu="openmm",
        aciklama="GPU hızlandırmalı moleküler dinamik ve protein-ligand bağlanma motoru.",
    ),
    RepoKaydi(
        katman=1,
        katman_adi="Moleküler & Atomik",
        ad="Boltz",
        yol="ekosistem_repolari/katman_1_molekuler/boltz",
        repo_url="https://github.com/jwohlwend/boltz.git",
        teknoloji="PyTorch / Difüzyon Ağları",
        python_modulu="boltz",
        aciklama="Biyomoleküler kompleks 3B yapı ve bağlanma afinitesi tahmini.",
    ),
    RepoKaydi(
        katman=2,
        katman_adi="Organel & Hücre İçi",
        ad="Tellurium",
        yol="ekosistem_repolari/katman_2_organel/tellurium",
        repo_url="https://github.com/sys-bio/tellurium.git",
        teknoloji="Python / libRoadRunner / SBML",
        python_modulu="tellurium",
        aciklama="Hücre içi reaksiyon kinetiği, SBML/Antimony yolak simülasyonu.",
    ),
    RepoKaydi(
        katman=2,
        katman_adi="Organel & Hücre İçi",
        ad="MCell",
        yol="ekosistem_repolari/katman_2_organel/mcell",
        repo_url="https://github.com/MCellTeam/mcell.git",
        teknoloji="C++ / Python / Monte Carlo",
        python_modulu="mcell",
        aciklama="Hücre içi organel zarlarında parçacık tabanlı stokastik simülasyon.",
    ),
    RepoKaydi(
        katman=3,
        katman_adi="Tam Hücre (Whole-Cell)",
        ad="Eidosoma Cells",
        yol="ekosistem_repolari/katman_3_hucre/cells",
        repo_url="https://github.com/Eidosoma/Cells.git",
        teknoloji="Python / JAX",
        python_modulu="cells",
        aciklama="Moleküler seviyeden hücre fizyolojisine diferansiyellenebilir sanal mikroskop.",
    ),
    RepoKaydi(
        katman=3,
        katman_adi="Tam Hücre (Whole-Cell)",
        ad="COBRApy",
        yol="ekosistem_repolari/katman_3_hucre/cobrapy",
        repo_url="https://github.com/opencobra/cobrapy.git",
        teknoloji="Python / SBML / FBA",
        python_modulu="cobra",
        aciklama="Genom ölçekli metabolik ağlarda akı dengesi analizi (FBA).",
    ),
    RepoKaydi(
        katman=4,
        katman_adi="Çok Hücreli Doku",
        ad="PhysiCell",
        yol="ekosistem_repolari/katman_4_doku/physicell",
        repo_url="https://github.com/MathCancer/PhysiCell.git",
        teknoloji="C++ / OpenMP / BioFVM",
        python_modulu="pyphysicell",
        aciklama="3B doku mikroçevresinde ajan tabanlı çok hücreli tümör/immün simülasyonu.",
    ),
    RepoKaydi(
        katman=4,
        katman_adi="Çok Hücreli Doku",
        ad="CompuCell3D",
        yol="ekosistem_repolari/katman_4_doku/compucell3d",
        repo_url="https://github.com/CompuCell3D/CompuCell3D.git",
        teknoloji="C++ / Python / Cellular Potts",
        python_modulu="cc3d",
        aciklama="Doku morfogenezi, hücre göçü ve mekanik adaptasyon simülatörü.",
    ),
    RepoKaydi(
        katman=5,
        katman_adi="Tekil Organ",
        ad="openCARP",
        yol="ekosistem_repolari/katman_5_organ/opencarp",
        repo_url="https://git.opencarp.org/openCARP/openCARP.git",
        teknoloji="C++ / FEM / PETSc",
        python_modulu="carputils",
        aciklama="3B kalp elektrofizyolojisi, aksiyon potansiyeli yayılımı ve aritmi motoru.",
    ),
    RepoKaydi(
        katman=5,
        katman_adi="Tekil Organ",
        ad="NEURON",
        yol="ekosistem_repolari/katman_5_organ/neuron",
        repo_url="https://github.com/neuronsimulator/nrn.git",
        teknoloji="C++ / Python / HOC",
        python_modulu="neuron",
        aciklama="İyon kanallarından geniş ölçekli nöral devrelere beyin simülatörü.",
    ),
    RepoKaydi(
        katman=6,
        katman_adi="Fizyolojik Sistemler",
        ad="OpenCOR",
        yol="ekosistem_repolari/katman_6_sistem/opencor",
        repo_url="https://github.com/OpenCOR/opencor.git",
        teknoloji="C++ / CellML / SUNDIALS",
        python_modulu=None,
        aciklama="CellML tabanlı çoklu organ ve fizyolojik sistem DAE modelleme ortamı.",
    ),
    RepoKaydi(
        katman=6,
        katman_adi="Fizyolojik Sistemler",
        ad="libCellML",
        yol="ekosistem_repolari/katman_6_sistem/libcellml",
        repo_url="https://github.com/cellml/libcellml.git",
        teknoloji="C++ / Python / CellML",
        python_modulu="libcellml",
        aciklama="CellML fizyolojik sistem modellerini doğrulama ve kod üretme kütüphanesi.",
    ),
    RepoKaydi(
        katman=7,
        katman_adi="Tüm İnsan (Organizma)",
        ad="Pulse Physiology Engine",
        yol="ekosistem_repolari/katman_7_tum_insan/pulse_engine",
        repo_url="https://gitlab.kitware.com/physiology/engine.git",
        teknoloji="C++ / Python / Java",
        python_modulu="pulse",
        aciklama="Solunum, dolaşım, sinir ve böbrek sistemlerini birleştiren tam insan motoru.",
    ),
    RepoKaydi(
        katman=7,
        katman_adi="Tüm İnsan (Organizma)",
        ad="OpenHumSim-RL",
        yol="ekosistem_repolari/katman_7_tum_insan/openhumsim_rl",
        repo_url="https://github.com/lysyloxidase/openhumsim-rl.git",
        teknoloji="Python / Gymnasium",
        python_modulu="openhumsim",
        aciklama="Mekanistik çoklu organ fizyolojisi ve tedavi dozajı optimizasyonu için RL ortamı.",
    ),
)


def envanter_tara(kok_dizin: str | Path | None = None) -> list[dict[str, Any]]:
    """Tüm 14 ekosistem alt modülünün yerel disk ve Python çalışma zamanı durumunu tarar."""
    kok = Path(kok_dizin) if kok_dizin is not None else Path(__file__).resolve().parents[1]
    sonuclar: list[dict[str, Any]] = []

    for kayit in EKOSISTEM_REPOLARI:
        hedef_yol = kok / kayit.yol
        kaynak_hazir = hedef_yol.is_dir() and any(hedef_yol.iterdir())
        python_hazir = (
            importlib.util.find_spec(kayit.python_modulu) is not None
            if kayit.python_modulu
            else False
        )
        sonuclar.append(
            {
                "katman": kayit.katman,
                "katman_adi": kayit.katman_adi,
                "ad": kayit.ad,
                "yol": kayit.yol,
                "repo_url": kayit.repo_url,
                "teknoloji": kayit.teknoloji,
                "python_modulu": kayit.python_modulu or "-",
                "kaynak_submodule_hazir": kaynak_hazir,
                "calisma_zamani_kurulu": python_hazir,
                "aciklama": kayit.aciklama,
            }
        )
    return sonuclar


def envanter_ozeti_yazdir(kok_dizin: str | Path | None = None) -> None:
    """Ekosistemdeki tüm alt modüllerin okunabilir durum tablosunu yazdırır."""
    kayitlar = envanter_tara(kok_dizin)
    hazir_kaynak = sum(1 for k in kayitlar if k["kaynak_submodule_hazir"])
    hazir_py = sum(1 for k in kayitlar if k["calisma_zamani_kurulu"])
    print(f"=== EKOSİSTEM ENVANTERİ ({hazir_kaynak}/{len(kayitlar)} Submodule Kaynağı, {hazir_py} Python Paketi) ===")
    for k in kayitlar:
        durum_git = "KAYNAK OK" if k["kaynak_submodule_hazir"] else "KAYNAK YOK"
        durum_py = "PY KURULU" if k["calisma_zamani_kurulu"] else "CEKIRDEK FALLBACK"
        print(f"[Katman {k['katman']}] {k['ad']:<24} | {durum_git:<10} | {durum_py:<17} | {k['yol']}")


if __name__ == "__main__":
    envanter_ozeti_yazdir()
