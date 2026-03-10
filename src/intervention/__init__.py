from .core import Intervention
from .extinction import ExtinctionIntervention
from .viability import ViabilityIntervention, ContinuousViabilityIntervention, FixedViabilityZone
from .islands import IslandTopology

INTERVENTIONS = {
    "extinction": ExtinctionIntervention,
    "viability": ViabilityIntervention,
    "continuous_viability": ContinuousViabilityIntervention,
    "fixed_viability": FixedViabilityZone,
    "islands": IslandTopology
}