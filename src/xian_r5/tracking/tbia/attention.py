"""Historical import alias; implementation lives in urban_monitor.submeter.tracking.tbia.attention."""
import sys
from importlib import import_module
_impl = import_module("urban_monitor.submeter.tracking.tbia.attention")
sys.modules[__name__] = _impl
