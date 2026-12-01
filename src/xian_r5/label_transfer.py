"""Historical import alias; implementation lives in urban_monitor.submeter.label_transfer."""
import sys
from importlib import import_module
_impl = import_module("urban_monitor.submeter.label_transfer")
sys.modules[__name__] = _impl
