from .core import Task
from .kpx import KheperaxQDTask
from .topology import TopologyTask
from .simple import SimpleTask
from .grn_task import GRNTask

TASKS = {
	"kpx": KheperaxQDTask,
	"topo": TopologyTask,
	"simple": SimpleTask,
	"grn": GRNTask
}