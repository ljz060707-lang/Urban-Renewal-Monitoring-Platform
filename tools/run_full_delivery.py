"""Compatibility CLI for the system full-run orchestrator."""
import argparse
from urban_monitor.submeter.full_orchestrator import run
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);a=p.parse_args();run(a.manifest)