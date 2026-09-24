from .ga import GeneticAlgorithmRepertoire, FitnessMapElites
from .mutation import AnnealedMutation, EvolvableMutation, MutationFunction, ContinuousMutation
from .crossover import CrossoverFunction, UniformCrossover, ArithmeticCrossover, SinglePointCrossover, IsolineVariation
from .pairing import PairingStrategy, RandomPairing, LocalPairing, NearestNeighborPairing, RadiusPairing, GeneticDistancePairing, SoftGeneticPairing
from .mapelites import MapElitesRepertoire
from .spe_mapelites import SpecialisationRepertoire
from .stochastic_spe import StochasticSpecialisationRepertoire
from .greedy_me import GreedyMapElitesRepertoire
from .implicit_spe_me import ImplicitSpecialisationMapElites
from .spe_mome import SpeMOME
from .deep_me import DeepMapElitesRepertoire
from .mapelites_renew import RenewMapElitesRepertoire
from .stochastic_mapelites import StochasticMapELites
from .mapelites_prox import MapElitesProxRepertoire

from .train import make_train_fn
from .metrics import default_metrics, spe_me_metrics, spe_mome_metrics, deep_metrics
from .evaluation import make_evaluation_fn
from qdax.core.containers.mapelites_repertoire import compute_cvt_centroids, compute_euclidean_centroids

REPERTOIRES = {
	"spe_me": SpecialisationRepertoire,
    "spe_mome": SpeMOME,
	"me": MapElitesRepertoire,
    "stochastic_spe": StochasticSpecialisationRepertoire,
    "greedy_me": GreedyMapElitesRepertoire,
    "implicit_me": ImplicitSpecialisationMapElites,
    "deep_me": DeepMapElitesRepertoire,
    "renew_me": RenewMapElitesRepertoire,
    "stochastic_me": StochasticMapELites,
    "ga": GeneticAlgorithmRepertoire,
    "fitness_me": FitnessMapElites,
    "me_prox": MapElitesProxRepertoire
}

MUTATIONS = {
	"continuous": ContinuousMutation,
    "evolvable": EvolvableMutation,
    "annealed": AnnealedMutation
}

CROSSOVERS = {
    "uniform":      UniformCrossover,
    "arithmetic":   ArithmeticCrossover,
    "single_point": SinglePointCrossover,
    "isoline":      IsolineVariation,
}

PAIRINGS = {
    "random":   RandomPairing,
    "local":    LocalPairing,
    "nearest":  NearestNeighborPairing,
    "radius":   RadiusPairing,
    "genetic":      GeneticDistancePairing,
    "soft_genetic": SoftGeneticPairing,
}

METRICS = {
    "me": default_metrics,
    "spe_me": spe_me_metrics,
    "spe_mome": spe_mome_metrics,
    "stochastic_spe": spe_me_metrics,
    "greedy_me": default_metrics,
    "implicit_me": default_metrics,
    "deep_me": deep_metrics,
    "renew_me": default_metrics,
    "stochastic_me": default_metrics,
    "ga": default_metrics,
    "me_prox": default_metrics
}
