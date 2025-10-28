from .mutation import MutationFunction, ContinuousMutation
from .spe_mapelites import SpecializationRepertoire
from .train import make_train_fn
from .metrics import default_metrics, spe_me_metrics
from qdax.core.containers.mapelites_repertoire import compute_cvt_centroids

REPERTOIRES = {
	"spe_me": SpecializationRepertoire
}

MUTATIONS = {
	"continuous": ContinuousMutation
}
