"""Historical import alias; implementation lives in urban_monitor.submeter.application."""
import sys
from importlib import import_module
_impl = import_module("urban_monitor.submeter.application")
if __name__ == "__main__":
    _impl.main()
else:
    sys.modules[__name__] = _impl
