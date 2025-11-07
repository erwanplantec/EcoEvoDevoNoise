import equinox as eqx
from .policy import Policy, CTRNNPolicy
from .rand import RANDPolicy
from .hypernetwork import HyperNetworkPolicy

def make_prms_to_policy_fn(policy: Policy):
	_, sttcs = eqx.partition(policy, eqx.is_array)
	return lambda prms: eqx.combine(prms, sttcs)

POLICIES = {
	"rand": RANDPolicy,
	"direct": CTRNNPolicy,
	"hypernet": HyperNetworkPolicy,
}