"""Historical import alias; implementation lives in urban_monitor.submeter.tracking.tbia.features."""
import sys
from importlib import import_module
_impl = import_module("urban_monitor.submeter.tracking.tbia.features")
sys.modules[__name__] = _impl
