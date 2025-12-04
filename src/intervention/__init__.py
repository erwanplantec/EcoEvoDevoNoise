from .core import Intervention
from .extinction import ExtinctionIntervention
from .viability import ViabilityIntervention, ContinuousViabilityIntervention

INTERVENTIONS = {
    "extinction": ExtinctionIntervention,
    "viability": ViabilityIntervention,
    "continuous_viability": ContinuousViabilityIntervention
}