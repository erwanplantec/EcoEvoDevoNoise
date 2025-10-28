import equinox as eqx
from .policy import Policy, CTRNNPolicy
from .rand import RANDPolicy

def make_prms_to_policy_fn(policy: Policy):
	prms, sttcs = eqx.partition(policy, eqx.is_array)
	return lambda prms: eqx.combine(prms, sttcs)


POLICIES = {
	"rand": RANDPolicy,
	"direct": CTRNNPolicy
}