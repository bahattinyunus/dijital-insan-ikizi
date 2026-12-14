"""
SBML ve CellML Standart Ayrıştırıcıları ve Alt Modül Model Köprüsü:
`ekosistem_repolari/` içindeki gerçek `.cellml` ve `.sbml` dosyalarını (ör. Noble 1962,
Hodgkin-Huxley 1952, Tellurium/CompuCell3D SBML modelleri) ek bağımlılık gerektirmeden
ayrıştırarak bileşen, tür, reaksiyon ve parametre envanterini çıkarır.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path
from typing import Any


def _yerel_etiket(tag: str) -> str:
    """XML namespace önekini temizleyerek yerel etiket adını döndürür."""
    return tag.split("}", 1)[-1] if "}" in tag else tag


def cellml_ozetle(dosya_yolu: str | Path) -> dict[str, Any]:
    """Bir CellML (.cellml) dosyasının model adı, bileşen ve değişken özetini çıkarır."""
    yol = Path(dosya_yolu)
    kok = ET.parse(yol).getroot()

    bilesenler: list[dict[str, Any]] = []
    toplam_degisken = 0
    for elem in kok.iter():
        if _yerel_etiket(elem.tag) == "component":
            degiskenler = []
            for alt in elem:
                if _yerel_etiket(alt.tag) == "variable":
                    degiskenler.append(
                        {
                            "ad": alt.attrib.get("name", ""),
                            "birim": alt.attrib.get("units", ""),
                            "baslangic": alt.attrib.get("initial_value", ""),
                        }
                    )
            toplam_degisken += len(degiskenler)
            bilesenler.append(
                {
                    "ad": elem.attrib.get("name", ""),
                    "degisken_sayisi": len(degiskenler),
                    "ornek_degiskenler": [d["ad"] for d in degiskenler[:5]],
                }
            )

    return {
        "format": "CellML",
        "dosya": str(yol),
        "model_adi": kok.attrib.get("name", yol.stem),
        "bilesen_sayisi": len(bilesenler),
        "degisken_sayisi": toplam_degisken,
        "ornek_bilesenler": [b["ad"] for b in bilesenler[:8]],
        "bilesenler": bilesenler,
    }


def sbml_ozetle(dosya_yolu: str | Path) -> dict[str, Any]:
    """Bir SBML (.sbml / .xml) dosyasının kompartman, tür (species) ve reaksiyonlarını çıkarır."""
    yol = Path(dosya_yolu)
    kok = ET.parse(yol).getroot()

    model_elem = None
    for elem in kok.iter():
        if _yerel_etiket(elem.tag) == "model":
            model_elem = elem
            break

    kompartmanlar: list[str] = []
    turler: list[dict[str, str]] = []
    reaksiyonlar: list[str] = []
    parametre_sayisi = 0

    if model_elem is not None:
        for elem in model_elem.iter():
            etiket = _yerel_etiket(elem.tag)
            if etiket == "compartment":
                kompartmanlar.append(elem.attrib.get("id") or elem.attrib.get("name") or "")
            elif etiket == "species":
                turler.append(
                    {
                        "id": elem.attrib.get("id", ""),
                        "ad": elem.attrib.get("name", elem.attrib.get("id", "")),
                        "kompartman": elem.attrib.get("compartment", ""),
                    }
                )
            elif etiket == "reaction":
                reaksiyonlar.append(elem.attrib.get("id") or elem.attrib.get("name") or "")
            elif etiket == "parameter":
                parametre_sayisi += 1

    model_adi = (
        model_elem.attrib.get("name") or model_elem.attrib.get("id")
        if model_elem is not None
        else yol.stem
    )
    return {
        "format": "SBML",
        "dosya": str(yol),
        "model_adi": model_adi or yol.stem,
        "kompartman_sayisi": len(kompartmanlar),
        "tur_sayisi": len(turler),
        "reaksiyon_sayisi": len(reaksiyonlar),
        "parametre_sayisi": parametre_sayisi,
        "ornek_turler": [t["id"] for t in turler[:8]],
        "ornek_reaksiyonlar": reaksiyonlar[:8],
    }


@lru_cache(maxsize=16)
def _ekosistem_modellerini_tara_onbellekli(kok_str: str, limit: int) -> tuple[dict[str, Any], ...]:
    kok = Path(kok_str)
    eko_dizini = kok / "ekosistem_repolari"
    if not eko_dizini.is_dir():
        return ()

    oncelikli_yollar = [
        eko_dizini / "katman_6_sistem/opencor/models/noble_model_1962.cellml",
        eko_dizini / "katman_6_sistem/opencor/models/hodgkin_huxley_squid_axon_model_1952.cellml",
    ]
    bulunanlar: list[Path] = [p for p in oncelikli_yollar if p.is_file()]

    # Önce bilinen model klasörlerini tara (tüm C++ kaynak ağaçlarını gezmekten kaçınır)
    hedef_alt_dizinler = [
        eko_dizini / "katman_6_sistem/opencor/models",
        eko_dizini / "katman_2_organel/tellurium/tellurium/tests/testdata",
        eko_dizini / "katman_4_doku/compucell3d/CompuCell3D/core/Demos",
        eko_dizini / "katman_6_sistem/libcellml/tests/resources",
    ]
    arama_kokleri = [d for d in hedef_alt_dizinler if d.is_dir()] or [eko_dizini]

    for arama_koku in arama_kokleri:
        for uzanti in ("*.cellml", "*.sbml"):
            for dosya in sorted(arama_koku.rglob(uzanti)):
                if dosya not in bulunanlar:
                    bulunanlar.append(dosya)
                if len(bulunanlar) >= limit:
                    break
            if len(bulunanlar) >= limit:
                break
        if len(bulunanlar) >= limit:
            break

    ozetler: list[dict[str, Any]] = []
    for yol in bulunanlar[:limit]:
        try:
            ozet = cellml_ozetle(yol) if yol.suffix.lower() == ".cellml" else sbml_ozetle(yol)
            ozet["goreli_yol"] = str(yol.relative_to(kok)).replace("\\", "/")
            ozetler.append(ozet)
        except ET.ParseError:
            continue
    return tuple(ozetler)


def ekosistem_modellerini_tara(
    kok_dizin: str | Path | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """
    `ekosistem_repolari/` altındaki gerçek CellML ve SBML modellerini tarar ve
    ayrıştırılmış özetlerini döndürür (sonuçlar önbelleğe alınır).
    """
    kok = Path(kok_dizin) if kok_dizin is not None else Path(__file__).resolve().parents[1]
    return [dict(m) for m in _ekosistem_modellerini_tara_onbellekli(str(kok.resolve()), limit)]


if __name__ == "__main__":
    modeller = ekosistem_modellerini_tara(limit=8)
    print(f"=== BULUNAN STANDART MODELLER ({len(modeller)} adet) ===")
    for m in modeller:
        if m["format"] == "CellML":
            print(
                f"[CellML] {m['model_adi']} | Bileşen: {m['bilesen_sayisi']} | "
                f"Değişken: {m['degisken_sayisi']} | {m['goreli_yol']}"
            )
        else:
            print(
                f"[SBML]   {m['model_adi']} | Tür: {m['tur_sayisi']} | "
                f"Reaksiyon: {m['reaksiyon_sayisi']} | {m['goreli_yol']}"
            )
