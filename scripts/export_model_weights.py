"""Export the TD3 policy weights and normalization constants to a numpy file so the web app
does not need PyTorch at runtime (PyTorch alone uses ~300 MB, too much for a 512 MB host).

Run from src/RL_model with torch installed:
    python ../../scripts/export_model_weights.py seed760928_paramset160
"""
import pickle, sys
from pathlib import Path
import numpy as np, torch

sys.path.insert(0, '.')
folder = Path(sys.argv[1])
policy = torch.load(folder / 'bestPolicyNetwork_Hatchery3.3.7_par0_dis-1_TD3.pt', map_location='cpu', weights_only=False).eval()
rms = pickle.load(open(folder / 'rms_Hatchery3.3.7_par0_dis-1_TD3.pkl', 'rb'))
assert getattr(rms, 'mask_idx', None) is None, 'effort/numsamples masking is not exported'
assert getattr(policy, 'fstack', 1) == 1, 'frame stacking is not exported'
linears = [m for m in policy.body if isinstance(m, torch.nn.Linear)]
out = {'mean': np.asarray(rms.mean, dtype=np.float64), 'var': np.asarray(rms.var, dtype=np.float64),
       'n_layers': np.array(len(linears))}
for i, lin in enumerate(linears):
    out[f'W{i}'] = lin.weight.detach().numpy().astype(np.float32)
    out[f'b{i}'] = lin.bias.detach().numpy().astype(np.float32)
np.savez(folder / 'model_params.npz', **out)
print('saved', folder / 'model_params.npz', [lin.weight.shape for lin in linears])
