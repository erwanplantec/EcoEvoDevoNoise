from .ga import GeneticAlgorithmRepertoire, FitnessMapElites
from .mutation import AnnealedMutation, EvolvableMutation, MutationFunction, ContinuousMutation
from .crossover import CrossoverFunction, UniformCrossover, ArithmeticCrossover, SinglePointCrossover, IsolineVariation
from .pairing import PairingStrategy, RandomPairing, LocalPairing, NearestNeighborPairing, RadiusPairing, GeneticDistancePairing, SoftGeneticPairing
from .mapelites import MapElitesRepertoire
from .greedy_me import GreedyMapElitesRepertoire
from .implicit_spe_me import ImplicitSpecialisationMapElites

from .train import make_train_fn
from .metrics import default_metrics
from .evaluation import make_evaluation_fn
from qdax.core.containers.mapelites_repertoire import compute_cvt_centroids, compute_euclidean_centroids

REPERTOIRES = {
	"me": MapElitesRepertoire,
    "greedy_me": GreedyMapElitesRepertoire,
    "implicit_me": ImplicitSpecialisationMapElites,
    "ga": GeneticAlgorithmRepertoire,
    "fitness_me": FitnessMapElites,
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
    "greedy_me": default_metrics,
    "implicit_me": default_metrics,
    "ga": default_metrics,
    "fitness_me": default_metrics,
}
