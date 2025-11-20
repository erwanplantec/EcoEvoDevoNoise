from .mutation import MutationFunction, ContinuousMutation
from .mapelites import MapElitesRepertoire
from .spe_mapelites import SpecialisationRepertoire
from .stochastic_spe import StochasticSpecialisationRepertoire
from .greedy_me import GreedyMapElitesRepertoire
from .implicit_spe_me import ImplicitSpecialisationMapElites
from .spe_mome import SpeMOME
from .deep_me import DeepMapElitesRepertoire

from .train import make_train_fn
from .metrics import default_metrics, spe_me_metrics, spe_mome_metrics, deep_metrics
from qdax.core.containers.mapelites_repertoire import compute_cvt_centroids, compute_euclidean_centroids
from .intervention import ZoneDeletionIntervention, UniformDeletionIntervention

REPERTOIRES = {
	"spe_me": SpecialisationRepertoire,
    "spe_mome": SpeMOME,
	"me": MapElitesRepertoire,
    "stochastic_spe": StochasticSpecialisationRepertoire,
    "greedy_me": GreedyMapElitesRepertoire,
    "implicit_me": ImplicitSpecialisationMapElites,
    "deep_me": DeepMapElitesRepertoire
}

MUTATIONS = {
	"continuous": ContinuousMutation
}

METRICS = {
    "me": default_metrics,
    "spe_me": spe_me_metrics,
    "spe_mome": spe_mome_metrics,
    "stochastic_spe": spe_me_metrics,
    "greedy_me": default_metrics,
    "implicit_me": default_metrics,
    "deep_me": deep_metrics
}

INTERVENTIONS = {
    "zone": ZoneDeletionIntervention,
    "uniform": UniformDeletionIntervention
}
