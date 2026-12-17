from flask import Flask, request, jsonify, redirect, url_for, send_file, send_from_directory
from flask_cors import CORS
from functools import lru_cache
from pathlib import Path
import os
import sys
import importlib.util
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import json
import datetime
import pickle
import base64
import io
import gc

# Fix OpenMP duplicate library issue
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# Base paths and RL model configuration
BASE_DIR = Path(__file__).resolve().parent
MODEL_SEED = 760928
MODEL_PARAMSET = 160

RL_MODEL_DIR = BASE_DIR / 'src' / 'RL_model'
if str(RL_MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_MODEL_DIR))

PARAMS_PATH = RL_MODEL_DIR / f'seed{MODEL_SEED}_paramset{MODEL_PARAMSET}' / 'model_params.npz'


@lru_cache(maxsize=1)
def get_model_params():
    """Load the policy weights + normalization constants once per process.

    The policy is a small MLP; its weights were exported with scripts/export_model_weights.py so the
    server runs it in plain numpy (PyTorch alone would use ~300 MB, too much for Render Free).
    """
    if not PARAMS_PATH.exists():
        raise FileNotFoundError(f"Model parameters not found at {PARAMS_PATH}")
    with np.load(PARAMS_PATH) as f:
        params = {k: f[k] for k in f.files}
    print(f"Loaded model parameters from: {PARAMS_PATH}")
    return params


def policy_action(state_vector):
    """Normalize the 9-element state, run the policy MLP and return the 4 action values.

    Output: [production fraction (sigmoid), 3 stocking proportions (softmax)].
    """
    p = get_model_params()
    y = np.asarray(state_vector, dtype=np.float32).copy()
    y[:-1] = (y[:-1] - p['mean'][:-1]) / np.sqrt(p['var'][:-1] + 1e-8)  # the season flag is not normalized
    n = int(p['n_layers'])
    for i in range(n):
        y = p[f'W{i}'] @ y + p[f'b{i}']
        if i < n - 1:
            y = np.maximum(y, 0)
    out = np.empty(4, dtype=np.float64)
    out[0] = 1.0 / (1.0 + np.exp(-y[0]))
    e = np.exp(y[1:] - np.max(y[1:]))
    out[1:] = e / e.sum()
    return out


app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

@app.route('/')
def index():
    print("=== INDEX PAGE REQUESTED ===")
    # Serve the HTML file with proper encoding
    with open('src/html/index.html', 'r', encoding='utf-8') as f:
        html_content = f.read()
    return html_content

@app.route('/decision-tool')
def decision_tool_page():
    print("=== DECISION TOOL PAGE REQUESTED ===")
    # Serve the decision tool page with proper encoding
    with open('src/html/decision-tool.html', 'r', encoding='utf-8') as f:
        html_content = f.read()
    return html_content

@app.route('/images/<filename>')
def serve_image(filename):
    """Serve images from the src/images directory"""
    try:
        return send_from_directory('src/images', filename)
    except FileNotFoundError:
        return jsonify({'error': 'Image not found'}), 404

@app.route('/img/<filename>')
def serve_img(filename):
    """Serve favicon or other assets from the top-level img directory"""
    try:
        return send_from_directory('img', filename)
    except FileNotFoundError:
        return jsonify({'error': 'Image not found'}), 404

REACHES = [('angostura', 'Angostura', 'a'), ('isleta', 'Isleta', 'i'), ('san-acacia', 'San Acacia', 's')]
KAF_TO_M3 = 1233481.84


def _fig_to_data_uri(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=110, bbox_inches='tight')
    fig.clf()
    plt.close(fig)
    gc.collect()  # keep memory low on the 512 MB Render free instance
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode('utf-8')


def _load_context(name):
    path = RL_MODEL_DIR / f'seed{MODEL_SEED}_paramset{MODEL_PARAMSET}' / f'{name}_context.csv'
    return pd.read_csv(path)


def _histogram_grid(data, ctx, prefix, extras):
    """3x3 grid: row 1 Oct+Nov CPUE by reach, row 2 September CPUE by reach, row 3 other inputs.
    extras: list of (values, input value, title, xlabel, color)."""
    fig, axs = plt.subplots(3, 3, figsize=(18, 14))
    for row, (period, label) in enumerate([('ON', 'last Oct + Nov'), ('SEP', 'September')]):
        col = 'on' if period == 'ON' else 'sep'
        for i, (key, name, idx) in enumerate(REACHES):
            ax = axs[row, i]
            ax.hist(np.log10(ctx[f'cpue_{col}_{idx}'] + 1), bins=30, color='skyblue', edgecolor='black')
            ax.axvline(x=np.log10(data[f'{prefix}-cpue-{period}-{key}'] + 1), color='red', linestyle='--',
                       label='Current Input CPUE', linewidth=2)
            ax.set_title(f'{name}: {label} CPUE', fontsize=15)
            ax.set_xlabel(f'Log10(1 + CPUE) ({label})', fontsize=13)
            ax.set_ylabel('Frequency', fontsize=13)
            ax.legend(loc='upper right')
    for j in range(3):
        ax = axs[2, j]
        if j < len(extras):
            values, current, title, xlabel, color = extras[j]
            ax.hist(values, bins=30, color=color, edgecolor='black')
            ax.axvline(x=current, color='red', linestyle='--', label='Current Input', linewidth=2)
            ax.set_title(title, fontsize=15)
            ax.set_xlabel(xlabel, fontsize=13)
            ax.set_ylabel('Frequency', fontsize=13)
            ax.legend(loc='upper right')
        else:
            ax.set_visible(False)
    plt.tight_layout()
    return _fig_to_data_uri(fig)


def _production_figures(data, ctx, flow_kaf):
    """Spring (production) context figures. Inputs and simulation data are CPUE (fish per 100 m^2)."""
    on = np.array([data[f'prod-cpue-ON-{r}'] for r, _, _ in REACHES], dtype=float)
    mean_cpue = np.log10(on.mean() + 1)
    min_cpue = np.log10(on.min() + 1)
    sim_on = ctx[['cpue_on_a', 'cpue_on_i', 'cpue_on_s']]
    sim_mean = np.log10(sim_on.mean(axis=1) + 1)
    sim_min = np.log10(sim_on.min(axis=1) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    sc1 = ax1.scatter(ctx['flow_kaf'], sim_mean, c=ctx['production'], cmap='viridis', s=5, vmin=0, vmax=1)
    plt.colorbar(sc1, ax=ax1, label='Production Level')
    ax1.set_xlabel('Forecasted Spring Flow (KAF)', fontsize=16)
    ax1.set_ylabel('Log10(1 + mean reach CPUE)\nlast Oct + Nov', fontsize=16)
    ax1.set_title('Production Decisions on\nFlow and Mean CPUE space', fontsize=18)
    ax1.scatter(flow_kaf, mean_cpue, c='red', s=50, label='Current Data Point')
    ax1.legend(loc='upper right')

    sc2 = ax2.scatter(sim_mean, sim_min, c=ctx['production'], cmap='viridis', s=5, vmin=0, vmax=1)
    cbar2 = plt.colorbar(sc2, ax=ax2)
    cbar2.ax.tick_params(labelsize=14)
    cbar2.set_label('Production level', fontsize=14)
    ax2.set_xlabel('Log10(1 + mean reach CPUE)\nlast Oct + Nov', fontsize=16)
    ax2.set_ylabel('Log10(1 + minimum reach CPUE)\nlast Oct + Nov', fontsize=16)
    ax2.set_title('Production Decisions on\nMean CPUE and Minimum Local CPUE space', fontsize=18)
    ax2.scatter(mean_cpue, min_cpue, c='red', s=50, label='Current Data Point')
    ax2.legend(loc='upper right')
    ax2.tick_params(axis='both', which='major', labelsize=14)
    plt.tight_layout()
    plot_uri = _fig_to_data_uri(fig)

    hist_uri = _histogram_grid(data, ctx, 'prod', [
        (ctx['flow_kaf'], flow_kaf, 'Spring Flow Distribution', 'Forecasted Spring Flow (KAF)', 'lightgreen')])
    return plot_uri, hist_uri


def _distribution_figures(data, ctx, recommended):
    """Fall (distribution) context: ternary data for the browser and September CPUE histograms."""
    ternary_points = {'a': ctx['stock_a'].tolist(), 'b': ctx['stock_i'].tolist(), 'c': ctx['stock_s'].tolist()}
    hist_uri = _histogram_grid(data, ctx, 'dist', [
        (ctx['flow_kaf'], data['dist-spring-flow'], 'Spring Flow Distribution', 'Observed Spring Flow (KAF)', 'lightgreen'),
        (ctx['Nh'], data['dist-hatchery-production'], 'Hatchery Production Distribution',
         'Fish ready to be stocked', 'plum')])
    return ternary_points, hist_uri


@app.route('/get-rl-recommendations', methods=['POST'])
def get_rl_recommendations():
    try:
        data = request.get_json() or {}
        decision_type = data.get('decision_type', 'production')
        if decision_type == 'production':
            prefix = 'prod'
            required = [f'prod-cpue-{p}-{r}' for p in ('ON', 'SEP') for r, _, _ in REACHES] + ['prod-spring-flow']
        elif decision_type == 'distribution':
            prefix = 'dist'
            required = [f'dist-cpue-{p}-{r}' for p in ('ON', 'SEP') for r, _, _ in REACHES] + \
                       ['dist-spring-flow', 'dist-hatchery-production']
        else:
            return jsonify({'error': f'Invalid decision_type: {decision_type}. Must be "production" or "distribution"'}), 400
        for field in required:
            if field not in data:
                return jsonify({'error': f'Missing required field: {field}'}), 400
            if data[field] < 0:
                return jsonify({'error': f'{field} must be non-negative'}), 400

        # State (observation) vector the policy was trained on:
        # [log(1+CPUE Oct+Nov) x3 reaches, log(1+CPUE Sep) x3 reaches, log(1+hatchery fish), log(1+flow m^3), season]
        log_on = [np.log(data[f'{prefix}-cpue-ON-{r}'] + 1) for r, _, _ in REACHES]
        log_sep = [np.log(data[f'{prefix}-cpue-SEP-{r}'] + 1) for r, _, _ in REACHES]
        flow_kaf = data[f'{prefix}-spring-flow']
        log_flow = np.log(flow_kaf * KAF_TO_M3 + 1)
        if decision_type == 'production':
            nh, t = 0, 0   # no fish in the hatchery yet; spring
        else:
            nh, t = np.log(data['dist-hatchery-production'] + 1), 1   # fall
        state_vector = np.array(log_on + log_sep + [nh, log_flow, t])

        action = policy_action(state_vector)
        if len(action) != 4:
            raise ValueError(f"Expected 4 action values, got {len(action)}")
        prod_recomm = action[0]
        dist_recomm = action[1:] / np.sum(action[1:])

        if decision_type == 'production':
            recommendations = {'production_recommendation': float(np.round(prod_recomm, 3) * 100)}
            try:
                plot_uri, hist_uri = _production_figures(data, _load_context('spring'), flow_kaf)
                recommendations['plot_data'] = plot_uri
                recommendations['histogram_data'] = hist_uri
            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f"ERROR creating production figures: {e}")
        else:
            recommendations = {
                'angostura': float(np.round(dist_recomm[0], 3) * 100),
                'isleta': float(np.round(dist_recomm[1], 3) * 100),
                'san_acacia': float(np.round(dist_recomm[2], 3) * 100),
            }
            try:
                ternary_points, hist_uri = _distribution_figures(data, _load_context('fall'), dist_recomm)
                recommendations['ternary_points'] = ternary_points
                recommendations['recommended_dist'] = {'a': float(dist_recomm[0]), 'b': float(dist_recomm[1]),
                                                       'c': float(dist_recomm[2])}
                recommendations['histogram_data'] = hist_uri
            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f"ERROR creating distribution figures: {e}")

        return jsonify({'success': True, 'recommendations': recommendations})

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Error generating recommendations: {str(e)}'}), 500


if __name__ == '__main__':
    app.run(debug=True, host='localhost', port=5000)