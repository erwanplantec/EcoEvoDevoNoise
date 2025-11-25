from .core import Intervention
from .extinction import ExtinctionIntervention
from .viability import ViabilityIntervention

INTERVENTIONS = {
    "extinction": ExtinctionIntervention,
    "viability": ViabilityIntervention
}