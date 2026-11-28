import sys
from pathlib import Path
import torch

def test_zero_scan_ablation_starts_from_identical_shared_predictions():
    root=Path(__file__).resolve().parents[1]/'research/temporal_tracking/overnight_20261125'
    sys.path.insert(0,str(root))
    previous=torch.get_num_threads();torch.set_num_threads(2)
    try:
        import train
        train.seed_all();plain=train.StateModel('factorized').eval()
        train.seed_all();scan=train.StateModel('factorized_scan').eval()
        # Use the common transferable weights, as in the actual training loader.
        shared={k:v for k,v in plain.state_dict().items() if not k.startswith(('single.','semantic.'))}
        scan.load_state_dict(shared,strict=False)
        for key,value in plain.single.state_dict().items():
            assert torch.equal(value,scan.single.state_dict()[key])
        a=torch.rand(1,3,64,64);b=torch.rand_like(a)
        with torch.no_grad():pa=plain(a,b);pb=scan(a,b)
        for key in pa:torch.testing.assert_close(pa[key],pb[key],rtol=0,atol=1e-6)
    finally:
        torch.set_num_threads(previous);sys.path.pop(0)
