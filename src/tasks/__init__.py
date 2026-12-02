from .. import jax_compat   # before kheperax is used
from .core import Task
from .kpx import KheperaxQDTask
from .topology import TopologyTask
from .simple import SimpleTask
from .grn_task import GRNTask, GRNDynamicalTask

TASKS = {
	"kpx": KheperaxQDTask,
	"topo": TopologyTask,
	"simple": SimpleTask,
	"grn": GRNTask,
	"grn_dyn": GRNDynamicalTask,
}