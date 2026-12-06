import argparse
import contextlib
import csv
import multiprocessing as mp
import os
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr
from scipy.stats import chi2

project_root = Path(__file__).resolve().parents[2] # under ExplainerTFM/scripts/results
sys.path.insert(0, str(project_root))

if mp.current_process().name == 'MainProcess':
    import matplotlib.pyplot as plt
    import pandas as pd
    import scienceplots
    import torch
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator, NullLocator
    from tqdm.auto import tqdm

    from explainertfm.base import ExplainerTFM
    from explainertfm.utils import fit_linear_passthrough

    plt.style.use(['science', 'no-latex'])

    METHODS = {
        'marginal': ('Marginal SHAP', '#B3A4CB', (0, (3, 3)), '>'),
        'conditional': ('Conditional SHAP', '#F6C98F', '--', 's'),
        'ETFM': ('ETFM', '#E9ADC8', (3, (3, 3)), 'o'),
        'ETFM_no_pt': ('ETFM (-pt)', '#A5C9EB', ':', 'D'),
        'ETFM_no_pt_no_c': ('ETFM (-pt, -c)', '#A9DCC7', '-.', '^'),
    }
    MODELS = ['linear', 'quadratic', 'periodic']

    plt.rcParams.update({
        'font.size': 24,
        'axes.labelsize': 26,
        'axes.titlesize': 29,
        'axes.titleweight': 'semibold',
        'xtick.labelsize': 20,
        'ytick.labelsize': 23,
        'legend.fontsize': 25,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.linewidth': .9,
        'xtick.top': False,
        'ytick.right': False,
        'xtick.bottom': True,
        'ytick.left': True,
        'xtick.minor.visible': False,
        'ytick.minor.visible': False,
        'xtick.direction': 'out',
        'ytick.direction': 'out',
        'xtick.major.size': 4,
        'ytick.major.size': 4,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.facecolor': 'white',
    })
else:
    import shap


def sample(z, rho):
    return np.column_stack((z[:, 0], rho * z[:, 0] + np.sqrt(1 - rho**2) * z[:, 1]))


def predictive_function(kind):
    if kind == 'linear':
        return lambda z: np.asarray(z)
    if kind == 'quadratic':
        return lambda z: np.asarray(z) + np.asarray(z)**2 - 1
    if kind == 'periodic':
        return lambda z: np.sin(2 * np.asarray(z))
    raise ValueError(kind)


def shap_from_values(v0, v1, v2, v12):
    return np.column_stack(((v1 - v0 + v12 - v2) / 2, (v2 - v0 + v12 - v1) / 2))


def metrics(phi):
    mag = np.abs(phi)
    return float(mag[:, 1].mean()), float(100 * mag[:, 1].sum() / max(mag.sum(), 1e-15))


def top_x1(phi):
    diff = np.abs(phi[:, 0]) - np.abs(phi[:, 1])
    tie = np.isclose(diff, 0, atol=1e-10, rtol=0)
    return float(100 * np.mean((diff > 0) & ~tie) + 50 * np.mean(tie))


def l1_drift(phi, base):
    return float(np.abs(phi - base).sum(axis=1).mean()) if len(phi) else float('nan')


def etfm_predictions(a, seed, R, yr, X, yt):

    kwargs = dict(model_path=a.model_path, device=a.device, random_state=seed,
                  inference_precision=torch.float32)
    Z, y = np.vstack([R, X]), np.r_[yr, yt]

    neural = ExplainerTFM(
        **kwargs,
        r2_threshold=None,
        quantile_transform=True,
    )
    neural.fit(Z, y)
    raw = np.asarray(neural.predict(X, yt)).copy()
    no_passthrough = np.asarray(neural.apply_correction(
        yt, raw.copy(), kind=['statistical', 'additive']))
    coef, mean, r2 = fit_linear_passthrough(Z, y)
    r2 = float(r2)
    linear = coef * (X - mean)
    passed = bool(np.isfinite(r2) and r2 >= 0.9)
    main = linear.copy() if passed else no_passthrough.copy()
    result = {
        'ETFM': main,
        'ETFM_no_pt': no_passthrough,
        'ETFM_no_pt_no_c': raw / np.sqrt(X.shape[1]),
    }
    return result, r2, passed


def marginal_worker(kind, X, B, rho=None, q=None, delta=0, tol=0):
    g = predictive_function(kind)

    def f(z):
        z = np.asarray(z)
        y = g(z[..., 0])
        if rho is not None:
            outside = z[..., 0]**2 + ((z[..., 1]-rho*z[..., 0])/np.sqrt(1-rho**2))**2 > q+tol
            y = y + delta*z[..., 1]*outside
        return y

    masker = shap.maskers.Independent(B, max_samples=len(B))
    explainer = shap.ExactExplainer(f, masker)
    return np.asarray(explainer(X, max_evals=2**X.shape[1], silent=True).values)


def marginal_shap(pool, kind, X, B, rho=None, q=None, delta=0, tol=0):
    return pool.apply(marginal_worker, (kind, X, B, rho, q, delta, tol))


def normal_pdf(t):
    return np.exp(-t*t/2)/np.sqrt(2*np.pi)


def integrate_normal(f, lo=-np.inf, hi=np.inf):
    return quad(lambda t: float(f(t))*normal_pdf(t), lo, hi, epsabs=1e-10, epsrel=1e-10)[0]


def conditional_components(f, X, rho, q, truncated=False):
    s = np.sqrt(1-rho**2)
    v1, v2, p1, p2 = [np.empty(len(X)) for _ in range(4)]
    for i, (x1, x2) in enumerate(X):
        h1 = np.sqrt(max(q-x1*x1, 0))
        h2 = np.sqrt(max(q-x2*x2, 0))
        v1[i] = f(np.array([x1, x2]))
        if truncated:
            mass = 2*ndtr(h2)-1
            if mass <= 0:
                raise ValueError('Empty conditional support')
            v2[i] = integrate_normal(lambda t: f(np.array([rho*x2+s*t, x2])), -h2, h2)/mass
            p1[i] = p2[i] = 0.0
        else:
            v2[i] = integrate_normal(lambda t: f(np.array([rho*x2+s*t, x2])))
            p1[i] = integrate_normal(lambda t: rho*x1+s*t, -np.inf, -h1) + integrate_normal(lambda t: rho*x1+s*t, h1, np.inf)
            p2[i] = x2*(ndtr(-h2)+ndtr(-h2))
    return v1, v2, p1, p2


def population_base(f, rho, q, truncated=False):
    r = np.sqrt(q)
    if truncated:
        mass = integrate_normal(lambda t: 2*ndtr(np.sqrt(max(q-t*t, 0)))-1, -r, r)
        base = integrate_normal(lambda t: f(np.array([t, 0.0]))*(2*ndtr(np.sqrt(max(q-t*t, 0)))-1), -r, r)/mass
        return base, 0.0
    base = integrate_normal(lambda t: f(np.array([t, 0.0])))
    tail = lambda t: rho*t*2*ndtr(-np.sqrt(max(q-t*t, 0)))
    perturbation_base = sum(integrate_normal(tail, lo, hi) for lo, hi in [(-np.inf, -r), (-r, r), (r, np.inf)])
    return base, perturbation_base


# Experiment 1: Sensitivity to rarely or never observed (unknown) model behavior: off-support


def truncated_samples(rng, n, rho, alphas):
    alphas = sorted(set(alphas))
    q_min = chi2.ppf(min(alphas), 2)
    q_max = chi2.ppf(max(alphas), 2)
    chunks = []
    count = 0
    while count < n:
        z = rng.normal(size=(max(n, 1024), 2))
        chunks.append(z)
        count += np.sum(np.sum(z ** 2, axis=1) <= q_min)
    Z = np.vstack(chunks)
    radius2 = np.sum(Z ** 2, axis=1)
    max_indices = np.flatnonzero(radius2 <= q_max)[:n]
    cutoff = max_indices[-1]
    result = {}
    for alpha in alphas:
        q = chi2.ppf(alpha, 2)
        indices = np.flatnonzero(radius2 <= q)[:n]
        core = (radius2[indices] <= q_min) & (indices <= cutoff)
        result[alpha] = (sample(Z[indices], rho), core)
    return result


def prepare_off_support_refs(X, B, rho, alpha, deltas, f, pool, kind):
    s = np.sqrt(1-rho**2)
    q = chi2.ppf(alpha, 2)

    def inside(z):
        z = np.asarray(z)
        return z[..., 0]**2 + ((z[..., 1]-rho*z[..., 0])/s)**2 <= q + 1e-12

    keep = inside(X)
    A = X
    if not keep.all() or not inside(B).all():
        raise RuntimeError('Observed samples outside support')

    n, k = len(A), len(B)
    x1 = np.broadcast_to(A[:, 0, None], (n, k))
    x2 = np.broadcast_to(A[:, 1, None], (n, k))
    m1 = np.stack((x1, np.broadcast_to(B[:, 1], (n, k))), axis=-1)
    m2 = np.stack((np.broadcast_to(B[:, 0], (n, k)), x2), axis=-1)
    mask1, mask2 = inside(m1), inside(m2)

    fa = f(A)
    base, bp = population_base(f, rho, q, truncated=True)
    v1, v2, p1, p2 = conditional_components(f, A, rho, q, truncated=True)
    refs = {}
    for delta in deltas:
        refs[delta] = {
            'marginal': marginal_shap(pool, kind, A, B, rho, q, delta, 1e-12),
            'conditional': shap_from_values(base+delta*bp, v1+delta*p1, v2+delta*p2, fa),
        }
    diagnostics = {
        'marginal_off_support_s1': float((~mask1).mean()),
        'marginal_off_support_s2': float((~mask2).mean()),
        'marginal_off_support_rate': float(((~mask1).mean()+(~mask2).mean())/2),
        'conditional_off_support_rate': 0.0,
    }
    return inside, refs, diagnostics


def run_off_support(a, pool):
    total = len(a.seeds) * len(a.models) * len(a.alphas) * len(a.deltas)
    with (
        open(a.off_support_output, 'w', newline='') as output_file,
        tqdm(total=total, desc='Off-support') as progress,
    ):
        writer = None
        for seed in a.seeds:
            rng = np.random.default_rng(seed)
            bg_samples = truncated_samples(rng, a.n_bg, a.rho, a.alphas)
            test_samples = truncated_samples(rng, a.n_test, a.rho, a.alphas)
            for kind in a.models:
                g = predictive_function(kind)
                f = lambda z: g(z[..., 0])
                for alpha in a.alphas:
                    R, _ = bg_samples[alpha]
                    X, core_keep = test_samples[alpha]
                    B = R
                    yr0 = g(R[:, 0])
                    yt0 = g(X[:, 0])
                    E0, r20, passed0 = etfm_predictions(a, seed, R, yr0, X, yt0)
                    inside, refs, diagnostics = prepare_off_support_refs(X, B, a.rho, alpha, a.deltas, f, pool, kind)
                    ref_tail = ~inside(R)
                    test_tail = ~inside(X)
                    if ref_tail.any() or test_tail.any():
                        raise RuntimeError('Observed samples outside support')
                    for delta in a.deltas:
                        yr = yr0 + delta * R[:, 1] * ref_tail
                        yt = yt0 + delta * X[:, 1] * test_tail
                        prediction_mse = float(np.mean(np.r_[yr - yr0, yt - yt0] ** 2))
                        if prediction_mse != 0:
                            raise RuntimeError('Observed predictions changed')
                        E, r2, passed = E0, r20, passed0
                        method_to_phi = {**refs[delta], **E}
                        for method, phi in method_to_phi.items():
                            base = E0[method] if method in E else refs[0][method]
                            dummy_abs, dummy_share_pct = metrics(phi)
                            row = dict(
                                seed=seed,
                                model=kind,
                                alpha=alpha,
                                delta=delta,
                                method=method,
                                top_x1_pct=top_x1(phi),
                                dummy_abs=dummy_abs,
                                dummy_share_pct=dummy_share_pct,
                                attr_l1_in=l1_drift(phi, base),
                                top_x1_core_pct=top_x1(phi[core_keep]),
                                attr_l1_core=l1_drift(phi[core_keep], base[core_keep]),
                                prediction_mse=prediction_mse,
                                r2=r2,
                                passthrough=(passed if method == 'ETFM' else False),
                                attr_l1_tail=float('nan'),
                                x2_abs_tail=float('nan'),
                                x2_change_abs_tail=float('nan'),
                                n_core=int(core_keep.sum()),
                                **diagnostics
                            )
                            if writer is None:
                                writer = csv.DictWriter(output_file, fieldnames=list(row))
                                writer.writeheader()
                            writer.writerow(row)
                            output_file.flush()
                        progress.update(1)


# Experiment 1: Sensitivity to rarely or never observed (unknown) model behavior: low-density


def prepare_low_density_refs(X, B, rho, alpha, deltas, f, pool, kind):
    s = np.sqrt(1-rho**2)
    q = chi2.ppf(alpha, 2)

    def inside(z):
        z = np.asarray(z)
        return z[..., 0]**2 + ((z[..., 1]-rho*z[..., 0])/s)**2 <= q

    keep = inside(X)
    A = X[keep]
    fa = f(A)
    base, bp = population_base(f, rho, q)
    v1, v2, p1, p2 = conditional_components(f, A, rho, q)
    refs = {}
    for delta in deltas:
        refs[delta] = {
            'marginal': marginal_shap(pool, kind, A, B, rho, q, delta, 0),
            'conditional': shap_from_values(base+delta*bp, v1+delta*p1, v2+delta*p2, fa),
        }
    return inside, keep, refs


def run_low_density(a, pool):
    total = len(a.seeds) * len(a.models) * len(a.alphas) * len(a.deltas)
    with (
        open(a.low_density_output, 'w', newline='') as output_file,
        tqdm(total=total, desc='Low-density') as progress,
    ):
        writer = None
        q_core = chi2.ppf(min(a.alphas), 2)

        for seed in a.seeds:
            rng = np.random.default_rng(seed)
            R0, X0 = [rng.normal(size=(n, 2)) for n in (a.n_bg, a.n_test)]
            R, X = [sample(z, a.rho) for z in (R0, X0)]
            B = R


            common_core = (X0[:, 0] ** 2 + X0[:, 1] ** 2) <= q_core

            for kind in a.models:
                g = predictive_function(kind)
                yr0, yt0 = g(R[:, 0]), g(X[:, 0])
                f = lambda z: g(z[..., 0])

                E0, r20, passed0 = etfm_predictions(a, seed, R, yr0, X, yt0)

                for alpha in a.alphas:
                    inside, keep, refs = prepare_low_density_refs(X, B, a.rho, alpha, a.deltas, f, pool, kind)
                    ref_tail = ~inside(R)
                    test_tail = ~keep
                    core_keep = common_core[keep]

                    for delta in a.deltas:
                        yr = yr0 + delta * R[:, 1] * ref_tail
                        yt = yt0 + delta * X[:, 1] * test_tail
                        prediction_mse = float(np.mean(np.r_[yr - yr0, yt - yt0] ** 2))

                        if delta == 0:
                            E, r2, passed = E0, r20, passed0
                        else:
                            E, r2, passed = etfm_predictions(a, seed, R, yr, X, yt)

                        method_to_phi = {**refs[delta], **{k: v[keep] for k, v in E.items()}}
                        for method, phi in method_to_phi.items():
                            base = E0[method][keep] if method in E else refs[0][method]
                            dummy_abs, dummy_share_pct = metrics(phi)
                            row = dict(
                                seed=seed,
                                model=kind,
                                alpha=alpha,
                                delta=delta,
                                method=method,
                                top_x1_pct=top_x1(phi),
                                dummy_abs=dummy_abs,
                                dummy_share_pct=dummy_share_pct,
                                attr_l1_in=l1_drift(phi, base),
                                top_x1_core_pct=top_x1(phi[core_keep]),
                                attr_l1_core=l1_drift(phi[core_keep], base[core_keep]),
                                prediction_mse=prediction_mse,
                                r2=r2,
                                passthrough=(passed if method == 'ETFM' else False),
                            )
                            if method in E:
                                row.update(
                                    attr_l1_tail=l1_drift(E[method][test_tail], E0[method][test_tail]),
                                    x2_abs_tail=(float(np.abs(E[method][test_tail, 1]).mean()) if test_tail.any() else float('nan')),
                                    x2_change_abs_tail=(float(np.abs(E[method][test_tail, 1] - E0[method][test_tail, 1]).mean()) if test_tail.any() else float('nan')),
                                )
                            else:
                                row.update(attr_l1_tail=float('nan'), x2_abs_tail=float('nan'), x2_change_abs_tail=float('nan'))
                            if writer is None:
                                writer = csv.DictWriter(output_file, fieldnames=list(row))
                                writer.writeheader()
                            writer.writerow(row)
                            output_file.flush()
                        progress.update(1)


# Experiment 2: Sensitivity to dependence between used and unused features


def dummy_references(g, X, B, lam, pool, kind):
    M = marginal_shap(pool, kind, X, B)
    base = integrate_normal(g)
    fx = g(X[:, 0])
    s = np.sqrt(1-lam**2)
    cv = np.array([integrate_normal(lambda t: g(lam*x2+s*t)) for x2 in X[:, 1]])
    dummy = (cv-base)/2
    C = np.column_stack((fx-base-dummy, dummy))
    assert np.allclose(C.sum(1), fx-base)
    return M, C


def run_dependence(a, pool):
    total = len(a.seeds) * len(a.models) * len(a.lambdas)
    with (
        open(a.lambda_output, 'w', newline='') as output_file,
        tqdm(total=total, desc='Dependence') as progress,
    ):
        writer = None
        for seed in a.seeds:
            rng = np.random.default_rng(seed)
            R0, X0 = [rng.normal(size=(n, 2)) for n in (a.n_bg, a.n_test)]
            for kind in a.models:
                g = predictive_function(kind)
                yr, yt = g(R0[:, 0]), g(X0[:, 0])
                for lam in a.lambdas:
                    R, X = [sample(z, lam) for z in (R0, X0)]
                    B = R
                    M, C = dummy_references(g, X, B, lam, pool, kind)
                    E, r2, passed = etfm_predictions(a, seed, R, yr, X, yt)
                    for method, phi in {'marginal': M, 'conditional': C, **E}.items():
                        ab, share = metrics(phi)
                        row = dict(
                            seed=seed,
                            model=kind,
                            lambda_value=lam,
                            method=method,
                            dummy_abs=ab,
                            dummy_share_pct=share,
                            r2=r2,
                            passthrough=(passed if method == 'ETFM' else False),
                        )
                        if writer is None:
                            writer = csv.DictWriter(output_file, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                        output_file.flush()
                    progress.update(1)


def curves(ax, df, x, y, bounds=None):
    ticks = np.sort(df[x].unique())
    positions = {v: i for i, v in enumerate(ticks)}
    plot_order = ['conditional', 'ETFM', 'marginal', 'ETFM_no_pt', 'ETFM_no_pt_no_c']
    for method in plot_order:
        label, color, style, marker = METHODS[method]
        sub = df[df.method == method]
        if sub.empty:
            continue
        stats = sub.groupby(x)[y].agg(['mean', 'std']).sort_index()
        xx = np.array([positions[v] for v in stats.index])
        mu = stats['mean'].to_numpy(float)
        sd = stats['std'].fillna(0).to_numpy(float)
        lo, hi = mu - sd, mu + sd
        if bounds is not None:
            lo = np.clip(lo, *bounds)
            hi = np.clip(hi, *bounds)
        ax.fill_between(xx, lo, hi, color=color, alpha=.19, linewidth=0)
        ax.plot(xx, mu, color=color, linestyle=style, marker=marker,
            markersize=13 if method == 'ETFM' else 7,
            markerfacecolor=color,
            markeredgewidth=1.2 if method == 'ETFM' else .8,
            linewidth=3.5, markeredgecolor=color, label=label)
    ax.set_xticks(np.arange(len(ticks)), [f'{v:g}' for v in ticks])
    ax.set_xlim(-.28, len(ticks)-.72)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.tick_params(axis='both', which='both', top=False, right=False,
                   labeltop=False, labelright=False)
    ax.tick_params(axis='x', which='major', labelbottom=True, labelsize=20, labelrotation=35 if len(ticks) > 6 else 0)
    ax.tick_params(axis='y', which='major', labelsize=23)
    ax.grid(axis='y', alpha=.15, linewidth=.7)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


def save(fig, name, out, methods):
    handles = [
        Line2D([0], [0], color=c, linestyle=s, marker=m,
            markersize=13 if key == 'ETFM' else 7,
            markerfacecolor=c,
            markeredgewidth=1.2 if key == 'ETFM' else .8,
            linewidth=3.5, label=l)
        for key, (l, c, s, m) in METHODS.items() if key in methods
    ]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles),
               frameon=False, fontsize=25, bbox_to_anchor=(.5, .995),
               borderaxespad=0, handlelength=1.5, columnspacing=.7,
               handletextpad=.5)
    fig.tight_layout(rect=(0, 0, 1, .995), pad=.45, h_pad=.35, w_pad=.35)
    fig.align_ylabels()
    # for ext in ['pdf', 'png']:
    for ext in ['pdf']:
        fig.savefig(out / f'{name}.{ext}', dpi=300, bbox_inches='tight', pad_inches=.07)
    plt.close(fig)


def plot_perturbations(off, low, out):
    metrics = [
        ('attr_l1_core', 'Attribution drift', (0, np.inf)),
        ('top_x1_core_pct', r'Top-$X_1$ (%)', (0, 100)),
    ]

    sweeps = [
        ('delta', r'$\delta$'),
        ('alpha', r'$\alpha$'),
    ]

    drift_upper = 0

    for df in [off, low]:
        df = df[df.method.isin(METHODS)]
        for x, _ in sweeps:
            sub = df if x == 'delta' else df[df.delta != 0]
            sub = sub.groupby(
                ['seed', 'model', 'method', x],
                as_index=False
            )['attr_l1_core'].mean()

            stats = sub.groupby(
                ['model', 'method', x]
            )['attr_l1_core'].agg(['mean', 'std'])

            upper = (
                stats['mean'] + stats['std'].fillna(0)
            ).max()

            drift_upper = max(drift_upper, upper)

    drift_upper *= 1.05

    for df, name in [
        (off, 'off_support_results'),
        (low, 'low_density_results'),
    ]:
        active_sweeps = sweeps[:1] if name == 'off_support_results' else sweeps
        n_sweeps = len(active_sweeps)
        n_rows = len(metrics) * n_sweeps

        fig, axes = plt.subplots(
            n_rows, 3,
            figsize=(16, 7.5 * n_sweeps),
            sharey='row',
            squeeze=False
        )

        for k, (metric, ylabel, bounds) in enumerate(metrics):
            for t, (x, xlabel) in enumerate(active_sweeps):
                r = n_sweeps * k + t
                sub = df if x == 'delta' else df[df.delta != 0]
                sub = sub.groupby(
                    ['seed', 'model', 'method', x],
                    as_index=False
                )[metric].mean()

                for j, model in enumerate(MODELS):
                    ax = axes[r, j]
                    curves(ax, sub[sub.model == model], x, metric, bounds)

                    if r == 0:
                        ax.set_title(model.title(), fontsize=29, pad=5)

                    if j == 0:
                        ax.set_ylabel(ylabel, fontsize=26)

                    ax.set_xlabel(xlabel, fontsize=26, labelpad=4)

                    if metric == 'top_x1_core_pct':
                        ax.set_ylim(-2.5, 105)
                        ax.set_yticks([0, 25, 50, 75, 100])
                    else:
                        ax.set_ylim(-.025 * drift_upper, drift_upper)

        save(fig, name, out, set(df.method))


def plot_lambda(df, out):
    df = df.copy()
    df['attribution_share'] = df.dummy_share_pct / 100.0
    base = df[df.lambda_value == 0][['seed', 'model', 'method', 'attribution_share']].rename(columns={'attribution_share': 'base'})
    df = df.merge(base, on=['seed', 'model', 'method'], validate='many_to_one')
    df['attribution_change'] = df.attribution_share - df.base
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5), sharex=True, sharey='row', squeeze=False)
    for j, model in enumerate(MODELS):
        sub = df[df.model == model]
        for i, (metric, ylabel, bounds) in enumerate([
            ('attribution_share', r'$A_2$', (0,1)),
            ('attribution_change', r'$\Delta A_2$', None),
        ]):
            ax = axes[i,j]
            curves(ax, sub, 'lambda_value', metric, bounds)
            if i == 0:
                ax.set_title(model.title(), fontsize=29, pad=5)
            else:
                ax.axhline(0, color='.65', linewidth=.8, zorder=0)
                ax.set_xlabel(r'$\lambda$', fontsize=26, labelpad=4)
            if j == 0:
                ax.set_ylabel(ylabel, fontsize=26)
    upper = axes[0,0].get_ylim()[1]
    axes[0,0].set_ylim(-.025 * upper, upper)
    save(fig, 'unused_feature_attribution', out, set(df.method))


def plot_results(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    plot_lambda(pd.read_csv(a.lambda_output), out)
    plot_perturbations(
        pd.read_csv(a.off_support_output),
        pd.read_csv(a.low_density_output),
        out,
    )


def run_experiment(experiment, a):
    with open(os.devnull, 'w') as sink, contextlib.redirect_stdout(sink):
        with warnings.catch_warnings():
            warnings.filterwarnings(
                'ignore',
                category=UserWarning,
                message='The linear fit of the scores.*',
            )
            with mp.get_context('spawn').Pool(1) as pool:
                experiment(a, pool)


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-path', default='final_model.ckp')
    parser.add_argument('--device', default='cpu') # cuda
    parser.add_argument('--seeds', type=int, nargs='+', default=[256, 512, 1024])
    parser.add_argument(
        '--models',
        nargs='+',
        choices=['linear', 'quadratic', 'periodic'],
        default=['linear', 'quadratic', 'periodic'],
    )
    parser.add_argument('--rho', type=float, default=0.85)
    parser.add_argument(
        '--alphas',
        type=float,
        nargs='+',
        default=[0.8, 0.9, 0.95, 0.99, 0.999],
    )
    parser.add_argument(
        '--deltas',
        type=float,
        nargs='+',
        default=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    )
    parser.add_argument(
        '--lambdas',
        type=float,
        nargs='+',
        default=[i / 10 for i in range(10)] + [0.99],
    )
    parser.add_argument('--n-bg', type=int, default=1000)
    parser.add_argument('--n-test', type=int, default=1000)
    parser.add_argument('--off-support-output', default='exp1_off_results.csv')
    parser.add_argument('--low-density-output', default='exp1_low_results.csv')
    parser.add_argument('--lambda-output', default='exp2_results.csv')
    parser.add_argument('--out', default='controlled_experiments')
    return parser.parse_args(argv)


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    args.off_support_output = out / args.off_support_output
    args.low_density_output = out / args.low_density_output
    args.lambda_output = out / args.lambda_output

    run_experiment(run_off_support, args)
    run_experiment(run_low_density, args)
    run_experiment(run_dependence, args)
    plot_results(args)


if __name__ == '__main__':
    main()

