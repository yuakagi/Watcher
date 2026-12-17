"""Fig. 4: laboratory co-occurrence, correlation and values (and Supplementary Fig. 7 panels)"""

import os
import pickle
import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.stats import pearsonr
from watcher.utils import set_figure_params, cm_to_inch, CUSTOM_PALETTES
from ..paths import MC_RUN, NOTEBOOK_DATA, PANELS, out_dir
from ..compose import compose
from ..analysis import fidelity_sets

N_SIM = 256
MAX_HORIZON = 7
SEED = 20261005
DPI = 700
DEVICE = "cuda:0"
COOC_SOURCE = os.path.join(MC_RUN, "set_results/adm_lab_cooc.pkl")
LABS = os.path.join(NOTEBOOK_DATA, "labs/data")
COOC_BASELINE = os.path.join(LABS, "cooc/baseline/{h}_days_baseline_distribution.pkl")
STORED_CORR = os.path.join(LABS, "corr/lab_corr_plot_data.pkl")
STORED_DIST = os.path.join(LABS, "dist/lab_dist_plot_data.pkl")
LETTER_SIZE = 8
ROW_CM = tuple(cm_to_inch(h) for h in (5.4, 5.3, 5.3))
CANVAS_CM = 19.0
LEGEND_SIZE = 5
TEXT_SIZE = 5
NEWLINE = "\n"
DISTRIBUTION_MARKS = ((3, "LN"), (8, "N"), (39, "D"))
HEATMAP_BAR = {"shrink": 0.8, "aspect": 50, "pad": 0.05}
DIST_BAR = {"shrink": 1, "aspect": 50, "pad": 0.1}


def _r_squared(actual, predicted):
    ss_res = np.sum((actual - predicted) ** 2)
    ss_tot = np.sum((actual - np.mean(actual)) ** 2)
    return 1 - ss_res / ss_tot if ss_tot != 0 else np.nan


def _mean_abs_err(actual, predicted):
    return np.mean(np.abs(actual - predicted))


def _lower(matrix):
    return matrix[np.tril_indices(matrix.shape[0], k=-1)]


def _lower_finite(matrix):
    flat = matrix[~np.triu(np.ones(matrix.shape, dtype=bool))].flatten()
    return flat[~np.isnan(flat)]


def run_cooc_original():
    """Computes the co-occurrence of 256 sets of one timeline per prompt."""
    out = out_dir("laboratory/cooccurrence")
    with open(COOC_SOURCE, "rb") as f:
        data = pickle.load(f)
    for horizon in range(1, MAX_HORIZON + 1):
        horizon_key = f"{horizon}_days"
        actual, sim, lengths = [], [], []
        for _, day_res in data.items():
            if not isinstance(day_res, dict):
                continue
            for row in day_res[horizon_key]["actual_cooc"] or []:
                actual.append(row)
            for counts in day_res[horizon_key]["simulation_cooc"] or []:
                lengths.append(counts.shape[0])
                sim.append(counts)
        lengths = np.array(lengths)
        ends = np.cumsum(lengths)
        saved = {
            "actual": np.concatenate(actual, axis=0).astype(float),
            "sim": np.concatenate(sim, axis=0),
            "starts": ends - lengths,
            "ranges": lengths,
        }
        with open(os.path.join(out, f"matrices_{horizon_key}.pkl"), "wb") as f:
            pickle.dump(saved, f, protocol=4)
        del actual, sim, saved
    del data
    rng = np.random.default_rng(SEED)
    for h in range(1, MAX_HORIZON + 1):
        horizon_key = f"{h}_days"
        with open(os.path.join(out, f"matrices_{horizon_key}.pkl"), "rb") as f:
            data = pickle.load(f)
        ac_matrix = data["actual"].astype(np.float64)
        ac_cooc = (ac_matrix.T @ ac_matrix) / ac_matrix.shape[0]
        ac_flat = _lower(ac_cooc)
        starts, ranges = data["starts"], data["ranges"]
        all_sim = data["sim"].astype(np.float64)
        del data
        shuffled = np.concatenate(
            [rng.permutation(np.arange(s, s + r)) for s, r in zip(starts, ranges)]
        )
        all_sim = all_sim[shuffled, :]
        with open(COOC_BASELINE.format(h=h), "rb") as f:
            baseline = np.stack(pickle.load(f)).astype(np.float64)
        ends = starts + ranges
        mean_sim = mean_ctl = None
        rs, r2s, maes, rs_ctl, r2s_ctl, maes_ctl = [], [], [], [], [], []
        for i in range(N_SIM):
            idx = starts + i
            idx = idx[idx < ends]
            sub = all_sim[idx, :]
            sim_cooc = (sub.T @ sub) / sub.shape[0]
            mean_sim = (
                sim_cooc
                if mean_sim is None
                else mean_sim + (sim_cooc - mean_sim) / (i + 1)
            )
            ctl = baseline[rng.integers(0, baseline.shape[0], ac_matrix.shape[0])]
            ctl_cooc = (ctl.T @ ctl) / ctl.shape[0]
            mean_ctl = (
                ctl_cooc
                if mean_ctl is None
                else mean_ctl + (ctl_cooc - mean_ctl) / (i + 1)
            )
            sim_flat = _lower(sim_cooc)
            ctl_flat = _lower(ctl_cooc)
            rs.append(pearsonr(ac_flat, sim_flat)[0])
            r2s.append(_r_squared(ac_flat, sim_flat))
            maes.append(_mean_abs_err(ac_flat, sim_flat))
            rs_ctl.append(pearsonr(ac_flat, ctl_flat)[0])
            r2s_ctl.append(_r_squared(ac_flat, ctl_flat))
            maes_ctl.append(_mean_abs_err(ac_flat, ctl_flat))
        q = lambda v: tuple(np.percentile(v, (50, 2.5, 97.5)))
        plot_data = {
            "ac_cooc": ac_cooc,
            "sim_cooc": mean_sim,
            "ctl_cooc": mean_ctl,
            "r": q(rs),
            "r2": q(r2s),
            "mae": q(maes),
            "r_ctl": q(rs_ctl),
            "r2_ctl": q(r2s_ctl),
            "mae_ctl": q(maes_ctl),
            "n_real_rows": int(ac_matrix.shape[0]),
            "n_prompts": int(len(starts)),
        }
        with open(os.path.join(out, f"cooc_plot_data_{horizon_key}.pkl"), "wb") as f:
            pickle.dump(plot_data, f, protocol=4)
        del all_sim, baseline
        print(f"co-occurrence {horizon_key}: r {plot_data['r'][0]:.5f}", flush=True)


def run_uniform_sets():
    """Computes correlation, KS and densities of each randomly assigned set."""
    master, _ = fidelity_sets.patient_weights()
    position = {p: i for i, p in enumerate(master)}
    plotted, index99, _, _ = fidelity_sets.plotted_tests()
    n_tests = len(plotted)
    to85 = np.full(len(fidelity_sets.value_codes()), -1)
    to85[index99] = np.arange(n_tests)
    data = fidelity_sets.load_values(position, to85)
    occ_r, ent_r = data["real"]
    occ_s, ent_s = data["sim"]
    with open(STORED_DIST, "rb") as f:
        stored = pickle.load(f)
    set_of_entry = occ_s["set"][ent_s["occasion"]]
    order = np.argsort(set_of_entry, kind="stable")
    bounds = np.searchsorted(set_of_entry[order], np.arange(N_SIM + 1))
    for k in ("occasion", "test", "value"):
        ent_s[k] = ent_s[k][order]
    del order, set_of_entry
    bucket_s = occ_s["bucket"][ent_s["occasion"]]
    bucket_r = occ_r["bucket"][ent_r["occasion"]]
    by_set = [np.where(occ_s["set"] == j)[0] for j in range(N_SIM)]
    centre = torch.from_numpy(
        np.array(
            [
                ent_r["value"][ent_r["test"] == t].astype(np.float64).mean()
                for t in range(n_tests)
            ]
        )
    ).to(DEVICE)
    rows_i, cols_i = np.tril_indices(n_tests, -1)
    a_all = torch.from_numpy(rows_i).to(DEVICE)
    b_all = torch.from_numpy(cols_i).to(DEVICE)
    out = {}
    for h in range(1, MAX_HORIZON + 1):
        key = f"{h}_days"
        bins = stored[key]["bins"]
        real_sorted = [
            np.sort(ent_r["value"][(ent_r["test"] == t) & (bucket_r < h)])
            for t in range(n_tests)
        ]
        corr_sets = np.full((N_SIM, n_tests, n_tests), np.nan)
        ks_sets = np.full((N_SIM, n_tests), np.nan)
        hist_sets = np.zeros((N_SIM, n_tests, bins.shape[1] - 1))
        for j in range(N_SIM):
            lo, hi = bounds[j], bounds[j + 1]
            chosen = by_set[j][occ_s["bucket"][by_set[j]] < h]
            dense, _ = fidelity_sets.dense_occasions(
                chosen,
                occ_s,
                ent_s["occasion"][lo:hi],
                ent_s["test"][lo:hi],
                ent_s["value"][lo:hi],
                centre,
                DEVICE,
            )
            present = torch.isfinite(dense)
            v = torch.where(present, dense, torch.zeros_like(dense))
            m = present.double()
            r = (
                fidelity_sets.corr_from_sums(
                    m.T @ m, v.T @ m, (v * v).T @ m, v.T @ v, a_all, b_all
                )
                .cpu()
                .numpy()
            )
            corr_sets[j][rows_i, cols_i] = r
            corr_sets[j][cols_i, rows_i] = r
            keep = bucket_s[lo:hi] < h
            test, value = ent_s["test"][lo:hi][keep], ent_s["value"][lo:hi][keep]
            by_test = np.lexsort((value, test))
            test, value = test[by_test], value[by_test]
            cuts = np.searchsorted(test, np.arange(n_tests + 1))
            for t in range(n_tests):
                x = value[cuts[t] : cuts[t + 1]]
                if len(x) and len(real_sorted[t]):
                    grid = np.concatenate([x, real_sorted[t]])
                    f_sim = np.searchsorted(x, grid, side="right") / len(x)
                    f_real = np.searchsorted(real_sorted[t], grid, side="right") / len(
                        real_sorted[t]
                    )
                    ks_sets[j, t] = np.max(np.abs(f_sim - f_real))
                index = np.searchsorted(bins[t], x, side="right") - 1
                counts = np.bincount(
                    index[(index >= 0) & (index < bins.shape[1] - 1)],
                    minlength=bins.shape[1] - 1,
                )
                if counts.sum() > 0:
                    hist_sets[j, t] = counts / counts.sum()
            del dense, v, m, present
        out[key] = {
            "corr_sets": corr_sets.astype(np.float32),
            "ks_sets": ks_sets,
            "sim_dist": hist_sets.mean(0),
        }
        print(f"uniform sets {key}", flush=True)
    with open(
        os.path.join(out_dir("laboratory/uniform_sets"), "uniform_sets.pkl"), "wb"
    ) as f:
        pickle.dump(out, f, protocol=4)


def _median_ks_text(boot):
    medians = [np.median(row) for row in boot]
    low, mid, high = np.percentile(medians, (2.5, 50, 97.5))
    return f"{mid:.5f} ({low:.5f}–{high:.5f})"


def plot_data():
    """Assembles the co-occurrence, correlation and distribution plot data."""
    cooc = {}
    for h in range(1, MAX_HORIZON + 1):
        path = os.path.join(
            out_dir("laboratory/cooccurrence"), f"cooc_plot_data_{h}_days.pkl"
        )
        with open(path, "rb") as f:
            cooc[f"{h}_days"] = pickle.load(f)
    with open(STORED_CORR, "rb") as f:
        corr = pickle.load(f)
    with open(STORED_DIST, "rb") as f:
        dist = pickle.load(f)
    with open(
        os.path.join(out_dir("laboratory/uniform_sets"), "uniform_sets.pkl"), "rb"
    ) as f:
        sets = pickle.load(f)
    for key, block in corr.items():
        real = block["ac_corr_matrix_plot"]
        shown = np.isfinite(real)
        matrices = sets[key]["corr_sets"].astype(np.float64)
        mean = matrices.mean(0)
        mean[~shown] = np.nan
        block["sim_corr_matrix_plot"] = mean
        rs = [np.corrcoef(real[shown], m[shown])[0, 1] for m in matrices]
        block["metrics"]["r"] = tuple(np.percentile(rs, (50, 2.5, 97.5)))
        lower = np.tril(np.ones(real.shape, dtype=bool), k=-1)
        block["metrics"]["n_pairs"] = int((lower & shown & np.isfinite(mean)).sum())
    for key, block in dist.items():
        ks = sets[key]["ks_sets"]
        block["sim_dist"] = sets[key]["sim_dist"]
        block["ks_low"] = np.percentile(ks, 2.5, axis=0)
        block["ks_med"] = np.median(ks, axis=0)
        block["ks_up"] = np.percentile(ks, 97.5, axis=0)
        block["boot_ks"] = [list(row) for row in ks]
        block["ks_median_text"] = _median_ks_text(block["boot_ks"])
        block["ks_median_ctl_text"] = _median_ks_text(block["boot_ks_ctl"])
    return cooc, corr, dist


def _colored_hist(data, ax_hist, cmap):
    counts, bins = np.histogram(data, bins=50)
    with np.errstate(divide="ignore"):
        log_counts = np.where(counts > 0, np.log10(counts), 0)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    norm = plt.Normalize(bin_centers.min(), bin_centers.max())
    colors = cmap(norm(bin_centers))
    for left, height, width, color in zip(bins[:-1], log_counts, np.diff(bins), colors):
        ax_hist.bar(
            left,
            height,
            width=width,
            color=color,
            align="edge",
            edgecolor="lightgray",
            linewidth=0.2,
        )
    max_power = int(np.floor(log_counts.max()))
    yticks = list(range(max_power + 1))
    labels = []
    for t in yticks:
        if t == 0:
            labels.append("0")
        elif t == max_power:
            labels.append(r"$10^{{{}}}$".format(t))
        else:
            labels.append("")
    ax_hist.set_yticks(yticks)
    ax_hist.set_yticklabels(labels)


def _heatmap_pair(ax, matrices, flats, cmap, vmin, hist_label=None):
    for axis, matrix, flat in zip(ax[:2], matrices, flats):
        divider = make_axes_locatable(axis)
        ax_hist = divider.append_axes("bottom", size=0.12, pad=0.15)
        _colored_hist(flat, ax_hist, cmap)
        sns.heatmap(
            matrix,
            cmap=cmap,
            mask=np.triu(np.ones_like(matrices[0], dtype=bool)),
            ax=axis,
            vmin=vmin,
            vmax=1,
            square=True,
            cbar_kws=HEATMAP_BAR,
        )
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_xlabel("")
        axis.set_ylabel("")
        ax_hist.spines[["right", "top"]].set_visible(False)
        if hist_label:
            ax_hist.set_xlabel(hist_label)
            ax_hist.set_ylabel("log(count)")


def _plot_cooc(block, figsize):
    ac_flat = _lower(block["ac_cooc"])
    sim_flat = _lower(block["sim_cooc"])
    ctl_flat = _lower(block["ctl_cooc"])
    set_figure_params(dpi=DPI, line_width=0.5, font_medium=6)
    fig, ax = plt.subplots(1, 3, figsize=figsize, gridspec_kw={"wspace": 0.4})
    cmap = LinearSegmentedColormap.from_list(
        "white_to_green", ["#ffffff", CUSTOM_PALETTES["ac_blue"][5]], N=256
    )
    _heatmap_pair(
        ax,
        (block["ac_cooc"], block["sim_cooc"]),
        (ac_flat, sim_flat),
        cmap,
        0,
        "Cooccurrence",
    )
    ax[2].set_aspect("equal")
    ax[2].scatter(
        ac_flat,
        sim_flat,
        color=CUSTOM_PALETTES["ac_blue"][4],
        edgecolor="white",
        linewidth=0.3,
        s=10,
        zorder=3,
    )
    ax[2].scatter(
        ac_flat,
        y=ctl_flat,
        marker="o",
        facecolors="none",
        s=5,
        edgecolors=CUSTOM_PALETTES["bg_gray"][2],
        zorder=2,
        linewidth=0.2,
    )
    ax[2].spines[["right", "top"]].set_visible(False)
    ax[2].set_ylim(0, 1)
    ax[2].set_xlim(0, 1)
    ax[2].set_xlabel("Real cooccurrence")
    ax[2].set_ylabel("Cooccurrence in simulation")
    return fig, ax


def _plot_other_cooc(cooc, figsize):
    set_figure_params(dpi=DPI, font_medium=6)
    fig, ax = plt.subplots(1, MAX_HORIZON - 1, figsize=figsize)
    for h in range(1, MAX_HORIZON):
        block = cooc[f"{h}_days"]
        ax[h - 1].scatter(
            _lower(block["ac_cooc"]),
            _lower(block["sim_cooc"]),
            s=0.4,
            edgecolor="white",
            linewidth=0.1,
            color=CUSTOM_PALETTES["ac_blue"][4],
            alpha=0.5,
        )
        ax[h - 1].set_title("1 day" if h == 1 else f"{h} days")
        ax[h - 1].set_xlabel("Real cooccurrence")
        if h == 1:
            ax[h - 1].set_ylabel("Cooccurrence in simulation")
        ax[h - 1].set_xlim(0, 1)
        ax[h - 1].set_ylim(0, 1)
        ax[h - 1].spines[["right", "top"]].set_visible(False)
        ax[h - 1].set_aspect("equal")
    return fig, ax


def _plot_corr(block, figsize):
    real = block["ac_corr_matrix_plot"]
    sim = block["sim_corr_matrix_plot"]
    ac_flat = _lower_finite(real)
    sim_flat = _lower_finite(sim)
    set_figure_params(dpi=DPI, line_width=0.5, font_medium=6)
    fig, ax = plt.subplots(1, 3, figsize=figsize, gridspec_kw={"wspace": 0.4})
    cmap = LinearSegmentedColormap.from_list(
        "red_white_blue",
        [CUSTOM_PALETTES["ac_blue"][4], "#f7f7f7", CUSTOM_PALETTES["ac_red"][4]],
        N=256,
    )
    _heatmap_pair(ax, (real, sim), (ac_flat, sim_flat), cmap, -1)
    ax[2].set_aspect("equal")
    sns.scatterplot(
        x=ac_flat, y=sim_flat, ax=ax[2], zorder=2, color=CUSTOM_PALETTES["ac_blue"][4]
    )
    ax[2].spines[["right", "top"]].set_visible(False)
    ax[2].set_ylim(-1, 1)
    ax[2].set_xlim(-1, 1)
    return fig, ax


def _plot_other_corr(corr, figsize):
    set_figure_params(dpi=DPI, font_medium=6)
    fig, ax = plt.subplots(1, MAX_HORIZON - 1, figsize=figsize)
    for h in range(1, MAX_HORIZON):
        block = corr[f"{h}_days"]
        sns.scatterplot(
            x=_lower_finite(block["ac_corr_matrix_plot"]),
            y=_lower_finite(block["sim_corr_matrix_plot"]),
            ax=ax[h - 1],
            color=CUSTOM_PALETTES["ac_blue"][4],
        )
        ax[h - 1].set_title("1 day" if h == 1 else f"{h} days")
        ax[h - 1].set_xlim(-1, 1)
        ax[h - 1].set_ylim(-1, 1)
        ax[h - 1].spines[["right", "top"]].set_visible(False)
        ax[h - 1].set_aspect("equal")
    return fig, ax


def _plot_dist(block, figsize):
    ac_dist, sim_dist = block["ac_dist"], block["sim_dist"]
    ks_low, ks_med, ks_up = block["ks_low"], block["ks_med"], block["ks_up"]
    ks_ctl_low, ks_ctl_med = block["ks_ctl_low"], block["ks_ctl_med"]
    ks_ctl_up = block["ks_ctl_up"]
    set_figure_params(dpi=DPI, line_width=0.5, font_medium=6)
    fig, ax = plt.subplots(1, 3, figsize=figsize, sharey=True)
    cmap = LinearSegmentedColormap.from_list(
        "white_to_green", ["#ffffff", CUSTOM_PALETTES["ext_blue"][4]], N=256
    )
    n_bins = ac_dist.shape[1]
    for axis, matrix in zip(ax[:2], (ac_dist, sim_dist)):
        sns.heatmap(
            matrix,
            cmap=cmap,
            mask=None,
            ax=axis,
            vmin=0,
            vmax=1,
            square=False,
            norm=mcolors.LogNorm(vmin=1e-3, vmax=1),
            cbar_kws=DIST_BAR,
        )
        axis.set_xticks([0, n_bins - 1])
        axis.set_xticklabels(["Min", "Max"], rotation=0)
    ks_ys = np.arange(len(ks_med))
    ax[2].barh(
        ks_ys,
        ks_ctl_med,
        xerr=[ks_ctl_med - ks_ctl_low, ks_ctl_up - ks_ctl_med],
        height=0.8,
        color=CUSTOM_PALETTES["bg_gray"][3],
        ecolor="none",
        alpha=0.8,
        zorder=4,
    )
    ax[2].barh(
        ks_ys,
        ks_med,
        xerr=[ks_med - ks_low, ks_up - ks_med],
        height=0.8,
        color=CUSTOM_PALETTES["ext_orange"][4],
        ecolor="none",
        alpha=0.8,
        zorder=5,
    )
    ax[2].set_title("Difference")
    ax[2].set_yticks([])
    ax[2].set_xlabel("KS statistic")
    ax[2].set_ylabel("Laboratory tests")
    ax[2].spines[["right", "top"]].set_visible(False)
    ax[0].spines[["left", "bottom"]].set_visible(True)
    ax[1].spines[["left", "bottom"]].set_visible(True)
    n_codes = len(block["codes"])
    y_max = max(len(ks_med), len(ac_dist), len(sim_dist)) * ((n_codes + 1) / n_codes)
    for axis in ax:
        axis.set_ylim(0, y_max)
    return fig, ax


def _plot_other_dist(dist, figsize):
    n_cols = int(np.ceil(len(dist) / 2))
    set_figure_params(dpi=DPI, line_width=0.5, font_medium=6)
    fig, ax = plt.subplots(2, n_cols, figsize=figsize)
    ax = ax.flatten()
    for i, block in enumerate(dist.values()):
        ks_ys = np.arange(len(block["ks_med"]))
        ax[i].barh(
            ks_ys[::-1],
            block["ks_ctl_med"][::-1],
            height=0.8,
            color=CUSTOM_PALETTES["bg_gray"][3],
            ecolor="none",
            alpha=0.8,
            zorder=4,
        )
        ax[i].barh(
            ks_ys[::-1],
            block["ks_med"][::-1],
            height=0.8,
            color=CUSTOM_PALETTES["ext_orange"][4],
            ecolor="none",
            alpha=0.8,
            zorder=5,
        )
        ax[i].set_yticks([])
        ax[i].spines[["right", "top"]].set_visible(False)
    for j in range(i + 1, len(ax)):
        fig.delaxes(ax[j])
    return fig, ax


def _letter(ax, text, x=-0.12, y=1.06):
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        fontsize=LETTER_SIZE,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def _drop_first_colorbar(ax):
    try:
        ax.collections[0].colorbar.ax.set_visible(False)
    except (IndexError, AttributeError):
        pass


def _histogram_axes(fig, main_axes):
    extra = [a for a in fig.axes if a not in list(main_axes) and len(a.patches) > 0]
    return sorted(extra, key=lambda a: a.get_position().x0)


def _legend_box(ax, handles, labels, loc):
    legend = ax.legend(
        handles,
        labels,
        loc=loc,
        fontsize=LEGEND_SIZE,
        frameon=True,
        handletextpad=0.4,
        borderpad=0.4,
        labelspacing=0.3,
        handlelength=1.2,
    )
    legend.get_frame().set_facecolor(CUSTOM_PALETTES["bg_gray"][0])
    legend.get_frame().set_alpha(0.4)
    legend.get_frame().set_edgecolor("none")
    return legend


def _range_text(triple, digits=5, sep=" "):
    mid, low, high = triple
    return f"{mid:.{digits}f}{sep}({low:.{digits}f}–{high:.{digits}f})"


def _save(fig, stem):
    fig.savefig(
        os.path.join(PANELS, f"{stem}.png"),
        dpi=700,
        bbox_inches="tight",
        pad_inches=0.02,
        facecolor="white",
    )
    plt.close(fig)


def draw_figure4_panels():
    """Draws the panels of Fig. 4 and Supplementary Fig. 7."""
    cooc_data, corr_data, dist_data = plot_data()
    width = cm_to_inch(CANVAS_CM)
    blue = CUSTOM_PALETTES["ac_blue"][4]
    grey = CUSTOM_PALETTES["bg_gray"][2]
    cooc = cooc_data[f"{MAX_HORIZON}_days"]
    fig, ax = _plot_cooc(cooc, (width, ROW_CM[0]))
    _drop_first_colorbar(ax[0])
    ax[0].set_title("Real")
    ax[1].set_title("Simulation")
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            ls="",
            color=blue,
            markeredgecolor="white",
            markeredgewidth=0.3,
            markersize=3.5,
        ),
        Line2D(
            [],
            [],
            marker="o",
            ls="",
            markerfacecolor="none",
            markeredgecolor=grey,
            markeredgewidth=0.4,
            markersize=2.8,
        ),
    ]
    labels = [
        f"Simulation ($r$ = {_range_text(cooc['r'])})",
        f"Baseline ($r$ = {_range_text(cooc['r_ctl'])})",
    ]
    _legend_box(ax[2], handles, labels, "upper left")
    _letter(ax[0], "a")
    _letter(ax[2], "b")
    _save(fig, "fig4_ab")

    block = corr_data[f"{MAX_HORIZON}_days"]
    metrics = block["metrics"]
    fig, ax = _plot_corr(block, (width, ROW_CM[1]))
    _drop_first_colorbar(ax[0])
    ax[0].set_title("Real")
    ax[1].set_title("Simulation")
    for hist in _histogram_axes(fig, ax):
        hist.set_xlabel("Correlation")
        hist.set_ylabel("log(count)")
    ax[2].set_xlabel("Real correlation")
    ax[2].set_ylabel("Correlation in simulation")
    handles = [Line2D([], [], marker="o", ls="", color=blue, markersize=3.5)]
    labels = [
        f"Simulation: $r$ = {_range_text(metrics['r'], sep=NEWLINE)}\n"
        f"Baseline: $r$ = {_range_text(metrics['r_ctl'], sep=NEWLINE)}"
    ]
    _legend_box(ax[2], handles, labels, "lower right")
    _letter(ax[0], "c")
    _letter(ax[2], "d")
    _save(fig, "fig4_cd")

    dist = dist_data[f"{MAX_HORIZON}_days"]
    fig, ax = _plot_dist(dist, (width, ROW_CM[2]))
    _drop_first_colorbar(ax[0])
    ax[0].set_title("Real")
    ax[1].set_title("Simulation")
    ax[0].set_xlabel("Density histogram")
    ax[1].set_xlabel("Density histogram")
    ax[0].set_ylabel("Laboratory test")
    ax[2].set_title(
        "Similarity of distributions between real and simulation", fontsize=5
    )
    ax[2].set_ylabel("Laboratory test")
    handles = [
        Patch(facecolor=CUSTOM_PALETTES["ext_orange"][4], alpha=0.8),
        Patch(facecolor=CUSTOM_PALETTES["bg_gray"][3], alpha=0.8),
    ]
    _legend_box(ax[2], handles, ["Simulation", "Baseline"], "lower right")
    n_codes, n_bins = dist["ac_dist"].shape
    y_low, y_high = ax[0].get_ylim()
    inverted = y_low > y_high
    for row_from_top, mark in DISTRIBUTION_MARKS:
        heat_row = row_from_top if inverted else n_codes - 1 - row_from_top
        y = heat_row + 0.5
        visible = np.where(dist["ac_dist"][heat_row] > 1e-3)[0]
        x_start = (visible.max() + 1) if visible.size else n_bins
        ax[0].annotate(
            mark,
            xy=(x_start, y),
            xytext=(n_bins + 2.5, y),
            textcoords="data",
            ha="left",
            va="center",
            fontsize=LEGEND_SIZE,
            annotation_clip=False,
            arrowprops=dict(arrowstyle="-", lw=0.4, color="0.15", shrinkA=0, shrinkB=1),
        )
    _letter(ax[0], "e")
    _letter(ax[2], "f", x=-0.22)
    _save(fig, "fig4_ef")

    width = cm_to_inch(18)
    fig, ax = _plot_other_cooc(cooc_data, (width, width / 6))
    for h in range(1, MAX_HORIZON):
        block = cooc_data[f"{h}_days"]
        ax[h - 1].text(
            0.04,
            0.97,
            f"$r$ = {_range_text(block['r'], sep=NEWLINE)}",
            transform=ax[h - 1].transAxes,
            ha="left",
            va="top",
            fontsize=TEXT_SIZE,
            linespacing=1.2,
        )
        ax[h - 1].text(
            0.97,
            0.04,
            f"Baseline: {_range_text(block['r_ctl'], sep=NEWLINE)}",
            transform=ax[h - 1].transAxes,
            ha="right",
            va="bottom",
            fontsize=TEXT_SIZE,
            linespacing=1.2,
        )
    fig.tight_layout()
    _save(fig, "supp_fig7_a")

    fig, ax = _plot_other_corr(corr_data, (width, cm_to_inch(5.5)))
    for h in range(1, MAX_HORIZON):
        metrics = corr_data[f"{h}_days"]["metrics"]
        ax[h - 1].text(
            0.03,
            0.97,
            f"$r$ = {_range_text(metrics['r'], 4, NEWLINE)}",
            transform=ax[h - 1].transAxes,
            ha="left",
            va="top",
            fontsize=TEXT_SIZE,
            linespacing=1.2,
        )
        ax[h - 1].text(
            0.97,
            0.04,
            f"Baseline: {_range_text(metrics['r_ctl'], 4, NEWLINE)}\n"
            f"$n$ = {metrics['n_pairs']:,}",
            transform=ax[h - 1].transAxes,
            ha="right",
            va="bottom",
            fontsize=TEXT_SIZE,
            linespacing=1.2,
        )
        ax[h - 1].set_xlabel("Real correlation")
    ax[0].set_ylabel("Correlation in simulation")
    fig.tight_layout()
    _save(fig, "supp_fig7_b")

    fig, ax = _plot_other_dist(dist_data, (width, cm_to_inch(7.5)))
    for h in range(1, MAX_HORIZON):
        block = dist_data[f"{h}_days"]
        panel = ax[h - 1]
        panel.set_title("1 day" if h == 1 else f"{h} days")
        panel.set_xlabel("KS statistics")
        if (h - 1) % 4 == 0:
            panel.set_ylabel("Laboratory test")
        panel.text(
            0.97,
            0.04,
            f"Median KS = {block['ks_median_text']}\n"
            f"(baseline: {block['ks_median_ctl_text']})",
            transform=panel.transAxes,
            ha="right",
            va="bottom",
            fontsize=TEXT_SIZE,
            linespacing=1.2,
            zorder=10,
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1.0),
        )
    handles = [
        Patch(facecolor=CUSTOM_PALETTES["ext_orange"][4], alpha=0.8),
        Patch(facecolor=CUSTOM_PALETTES["bg_gray"][3], alpha=0.8),
    ]
    fig.tight_layout()
    spare = ax[MAX_HORIZON - 1].get_position()
    fig.delaxes(ax[MAX_HORIZON - 1])
    fig.legend(
        handles,
        ["Simulation", "Baseline"],
        loc="center",
        bbox_to_anchor=((spare.x0 + spare.x1) / 2, (spare.y0 + spare.y1) / 2),
        frameon=True,
        fontsize=LEGEND_SIZE,
        edgecolor="0.6",
    )
    _save(fig, "supp_fig7_c")
    print(f"Fig. 4 and Supplementary Fig. 7 panels -> {PANELS}")


def run():
    """Computes the intermediate results."""
    run_cooc_original()
    run_uniform_sets()


def main():
    """Draws the figure or writes the table."""
    draw_figure4_panels()
    compose("Figure4")
