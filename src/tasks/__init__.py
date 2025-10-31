from .core import Task
from .kpx import KheperaxQDTask
from .topology import TopologyTask
from .simple import SimpleTask

TASKS = {
	"kpx": KheperaxQDTask,
	"topo": TopologyTask,
	"simple": SimpleTask
}