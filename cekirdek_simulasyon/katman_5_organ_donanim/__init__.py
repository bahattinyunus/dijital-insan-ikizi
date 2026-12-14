"""Katman 5: Tekil organ elektrofizyolojisi, nöral uyarılma, EKG ve damar akışkan dinamikleri."""

from .ekg_sentezleyici import ekg_dalgasi_uret
from .organ_dinamikleri import FitzHughNagumoKalpVeNoron, WindkesselDamarPompasi

__all__ = ["FitzHughNagumoKalpVeNoron", "WindkesselDamarPompasi", "ekg_dalgasi_uret"]
