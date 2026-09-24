import equinox as eqx
from .policy import Policy
from .rand import RANDPolicy
from .hypernetwork import HyperNetworkPolicy, NeuronHyperNetworkPolicy, PlasticHyperNetworkPolicy, SimpleHyperNetworkPolicy, RNNHyperNetworkPolicy
from .direct import DirectCTRNNPolicy
from .hnca import HyperNCA, NeuronNCA
from .grn import GRN

def make_prms_to_policy_fn(policy: Policy):
	_, sttcs = eqx.partition(policy, eqx.is_array)
	return lambda prms: eqx.combine(prms, sttcs)

POLICIES = {
	"rand": RANDPolicy,
	"direct": DirectCTRNNPolicy,
	"hypernet": HyperNetworkPolicy,
	"rnn_hypernet": RNNHyperNetworkPolicy,
	"plastic_hypernet": PlasticHyperNetworkPolicy,
	"simple_hypernet": SimpleHyperNetworkPolicy,
	"neuron_nca": NeuronNCA,
	"hypernca": HyperNCA,
	"neuron_hypernetwork": NeuronHyperNetworkPolicy,
	"grn": GRN
}