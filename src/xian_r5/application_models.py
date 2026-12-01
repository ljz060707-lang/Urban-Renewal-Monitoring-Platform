"""Historical import alias; implementation lives in urban_monitor.submeter.application_models."""
import sys
from importlib import import_module
_impl = import_module("urban_monitor.submeter.application_models")
if __name__ == "__main__":
    _impl.run_worker(sys.argv[1])
else:
    sys.modules[__name__] = _impl
