"""Simulate the selected TD3 policy and save the context data the decision tool plots.

Run from the 'dynamic programming2' folder (needs Hatchery3_3_7.py, stacking2.py and the
'TD3 results/good_ones' policy folder):
    python <path>/generate_simulation_data.py 760928 160 <output_dir>
Outputs spring_context.csv and fall_context.csv (100 episodes x 100 seasonal steps).
"""
import ast, pickle, random, sys
from pathlib import Path
import numpy as np, pandas as pd, torch

sys.path.insert(0, '.')
from Hatchery3_3_7 import Hatchery3_3_7
from stacking2 import stacking

seed, paramset, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
SIM_SEED, EPISODES, MAX_STEPS = 20261123, 100, 100
KAF_PER_M3 = 8.107132e-7

folder = Path('TD3 results/good_ones') / f'seed{seed}_paramset{paramset}'
line = next(l for l in (folder / 'config.txt').read_text().splitlines() if l.startswith('envconfig: '))
cfg = ast.literal_eval(line.split(': ', 1)[1])
env = Hatchery3_3_7(cfg['init'], cfg['paramset'], cfg['discretization'], cfg['LC'], cfg['uncertainty'], cfg['Rinfo'])
suffix = f'{env.envID}_par{env.parset}_dis{env.discset}_TD3'
policy = torch.load(folder / f'bestPolicyNetwork_{suffix}.pt', map_location='cpu', weights_only=False).eval()
rms = pickle.load(open(folder / f'rms_{suffix}.pkl', 'rb'))

random.seed(SIM_SEED); np.random.seed(SIM_SEED); torch.manual_seed(SIM_SEED)
oidx, sidx = env.oidx, env.sidx
spring, fall = [], []
for ep in range(EPISODES):
    env.reset()
    stack = np.concatenate([rms.normalize(env.obs.copy())] * getattr(policy, 'fstack', 1))
    for step in range(MAX_STEPS):
        obs, state = env.obs.copy(), env.state.copy()
        with torch.no_grad():
            a = policy(torch.tensor(stack, dtype=torch.float32).unsqueeze(0)).numpy().flatten()
        pop = np.expm1(state[sidx['logN0']]).sum() + np.expm1(state[sidx['logN1']]).sum()
        if step > 1 and pop > 0:
            cpue_on = np.expm1(obs[oidx['logcpue_r_oct+nov']])   # per reach, Oct+Nov (prev. fall)
            cpue_s = np.expm1(obs[oidx['logcpue_r_sep']])        # per reach, September
            row = dict(episode=ep, step=step,
                       flow_kaf=np.expm1(obs[oidx['Ologq']][0]) * KAF_PER_M3,
                       cpue_on_a=cpue_on[0], cpue_on_i=cpue_on[1], cpue_on_s=cpue_on[2],
                       cpue_sep_a=cpue_s[0], cpue_sep_i=cpue_s[1], cpue_sep_s=cpue_s[2])
            if state[sidx['t'][0]] == 0:
                spring.append({**row, 'production': a[0]})
            else:
                nh = np.expm1(obs[oidx['OlogNh']][0])
                if nh > 0:
                    d = a[1:] / a[1:].sum()
                    fall.append({**row, 'Nh': nh, 'stock_a': d[0], 'stock_i': d[1], 'stock_s': d[2]})
        _, _, done, _ = env.step(a)
        if done: break
        stack = stacking(env, stack, rms.normalize(env.obs.copy()))
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame(spring).round(5).to_csv(out / 'spring_context.csv', index=False)
pd.DataFrame(fall).round(5).to_csv(out / 'fall_context.csv', index=False)
print(len(spring), 'spring rows;', len(fall), 'fall rows')
