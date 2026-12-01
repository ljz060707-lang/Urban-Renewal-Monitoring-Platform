"""Historical import alias; implementation lives in urban_monitor.submeter.application_contract."""
import sys
from importlib import import_module
_impl = import_module("urban_monitor.submeter.application_contract")
sys.modules[__name__] = _impl
