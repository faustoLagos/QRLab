#!/usr/bin/env python3
"""Plot the combined Monte Carlo initial-position outcomes from a ZIP, directory or CSV.

Dependencies: numpy, pandas, matplotlib (>=3.5).
No simulation or trained policy is needed.
"""
from pathlib import Path, PurePosixPath
import argparse
import zipfile
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize

RECOVERED = ('recovered_cleanly', 'recovered_with_training_envelope_violation')
# Marker shape and failure colors match the original XY map.
STYLES = {
    'recovered_cleanly': ('o', 'Recovered cleanly', None, 1.0),
    'recovered_with_training_envelope_violation': ('^', 'Recovered; training envelope exceeded', None, 1.6),
    'not_recovered_by_horizon': ('X', 'Not recovered by horizon', 'tab:blue', 2.4),
    'hard_failure': ('s', 'Hard failure', 'tab:orange', 2.4),
    'evaluation_guard_reached': ('D', 'Evaluation guard reached', 'tab:red', 2.4),
}
XYZ = ['ic_x0', 'ic_y0', 'ic_z0']
RMSE = 'terminal_rmse_position'


def load_combined_trials(path):
    path = Path(path)
    if path.is_file() and path.suffix.lower() == '.zip':
        with zipfile.ZipFile(path) as archive:
            matches = [name for name in archive.namelist()
                       if PurePosixPath(name).parts[-2:] == ('combined', 'monte_carlo_trials.csv')]
            if len(matches) != 1:
                raise ValueError(f'Expected exactly one combined trials CSV in ZIP; found {matches}')
            with archive.open(matches[0]) as stream:
                return pd.read_csv(stream)
    if path.is_dir():
        if path.name == 'combined' and (path / 'monte_carlo_trials.csv').is_file():
            return pd.read_csv(path / 'monte_carlo_trials.csv')
        matches = sorted(path.rglob('combined/monte_carlo_trials.csv'))
        if len(matches) != 1:
            raise ValueError(f'Expected exactly one combined trials CSV; found {matches}')
        return pd.read_csv(matches[0])
    if path.is_file() and path.suffix.lower() == '.csv':
        return pd.read_csv(path)  # Supply the combined CSV explicitly.
    raise FileNotFoundError(f'Cannot read {path}; provide the study ZIP, directory or combined CSV.')


def plot_initial_xyz(data, args):
    required = set(XYZ + ['outcome', RMSE])
    if missing := required - set(data.columns):
        raise ValueError(f'Missing columns: {sorted(missing)}')
    if data.empty or not np.isfinite(data[XYZ].to_numpy(dtype=float)).all():
        raise ValueError('Initial positions must be finite and the dataset nonempty.')
    if data['outcome'].isna().any() or (unknown := set(data['outcome']) - set(STYLES)):
        raise ValueError('Dataset contains missing or unrecognized outcome values.')
    recovered = data['outcome'].isin(RECOVERED)
    rmse = data.loc[recovered, RMSE].to_numpy(dtype=float)
    if not rmse.size or not np.isfinite(rmse).all():
        raise ValueError('Expected finite terminal RMSE for recovered trials.')
    vmin = rmse.min() if args.vmin is None else args.vmin
    vmax = rmse.max() if args.vmax is None else args.vmax
    if vmax == vmin:
        vmax = vmin + 1e-9
    if vmax < vmin:
        raise ValueError('--vmax must exceed --vmin.')
    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap(args.cmap)
    extend = ('both' if rmse.min() < vmin and rmse.max() > vmax else
              'min' if rmse.min() < vmin else 'max' if rmse.max() > vmax else 'neither')

    with mpl.rc_context({'font.size': args.font_size,
                         'axes.labelsize': args.font_size,
                         'axes.titlesize': args.font_size + 1,
                         'xtick.labelsize': args.font_size - 1,
                         'ytick.labelsize': args.font_size - 1,
                         'legend.fontsize': args.font_size - 2,
                         'pdf.fonttype': 42, 'ps.fonttype': 42}):
        fig = plt.figure(figsize=(args.width, args.height))
        ax = fig.add_axes([0.03, 0.19, 0.77, 0.76], projection='3d', computed_zorder=False)
        legend_handles = []
        for order, (outcome, (marker, label, color, size)) in enumerate(STYLES.items()):
            subset = data.loc[data['outcome'] == outcome]
            if subset.empty:
                continue
            style = dict(marker=marker, s=args.marker_size * size, depthshade=False,
                         alpha=args.alpha if color is None else 1.0, zorder=3+order)
            if color is None:
                style.update(c=subset[RMSE], cmap=cmap, norm=norm,
                             edgecolors='black', linewidths=0.25)
            else:
                style.update(color=color, edgecolors='white', linewidths=0.45)
            ax.scatter(*(subset[col].to_numpy(dtype=float) for col in XYZ), **style)
            legend_handles.append(Line2D([], [], linestyle='none', marker=marker,
                                         markersize=np.sqrt(args.marker_size * size),
                                         markerfacecolor=cmap(0.35) if color is None else color,
                                         markeredgecolor='black' if color is None else 'white',
                                         markeredgewidth=0.4, label=label))
        # Equal physical lengths per metre, while retaining the rectangular domain.
        limits = [(-2, 2), (-2, 2), (0, 2)]
        limits = [(min(lo, float(data[col].min())), max(hi, float(data[col].max())))
                  for col, (lo, hi) in zip(XYZ, limits)]
        ax.set_xlim(*limits[0]); ax.set_ylim(*limits[1]); ax.set_zlim(*limits[2])
        ax.set_box_aspect([hi-lo for lo, hi in limits])
        ax.set_proj_type('ortho')
        ax.view_init(elev=args.elev, azim=args.azim)
        ax.set_xlabel(r'$x_0$ (m)', labelpad=8)
        ax.set_ylabel(r'$y_0$ (m)', labelpad=8)
        ax.set_zlabel(r'$z_0$ (m)', labelpad=8)
        ax.set_xticks(np.arange(-2, 2.1, 1))
        ax.set_yticks(np.arange(-2, 2.1, 1))
        ax.set_zticks(np.arange(0, 2.1, .5))
        ax.tick_params(pad=2)
        ax.grid(True)
        if args.target is not None:
            ax.scatter(*args.target, marker='*', s=args.marker_size*5, c='black',
                       edgecolors='white', linewidths=.6, depthshade=False, zorder=10)
            legend_handles.append(Line2D([], [], linestyle='none', marker='*', color='black',
                                         markersize=11, label='Target position'))
        mappable = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
        mappable.set_array([])
        cax = fig.add_axes([0.86, 0.30, 0.025, 0.52])
        cbar = fig.colorbar(mappable, cax=cax, extend=extend)
        cbar.set_label('Terminal position RMSE (m)', labelpad=10)
        cbar.ax.tick_params(labelsize=args.font_size-1)
        fig.legend(handles=legend_handles, loc='lower center', bbox_to_anchor=(0.5, 0.015),
                   ncol=1 if args.width < 7 else 2, frameon=False, columnspacing=1.1,
                   handletextpad=.45)
        if not args.no_titles:
            fig.suptitle('Monte Carlo recovery outcomes — Combined', y=.97)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=300, bbox_inches='tight', pad_inches=.12)
        if args.show:
            plt.show()
        plt.close(fig)
    print(f'Plotted {len(data)} trials ({int(recovered.sum())} recovered).')
    print(data['outcome'].value_counts().to_string())
    print(f'Saved: {output.resolve()}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, help='Study ZIP, extracted directory, or combined CSV')
    parser.add_argument('--output', default='combined_initial_xyz_recovery_outcomes.pdf')
    parser.add_argument('--font-size', type=float, default=14)
    parser.add_argument('--width', type=float, default=9)
    parser.add_argument('--height', type=float, default=7)
    parser.add_argument('--elev', type=float, default=23, help='Camera elevation in degrees')
    parser.add_argument('--azim', type=float, default=-55, help='Camera azimuth in degrees')
    parser.add_argument('--marker-size', type=float, default=22, help='Base marker area in points squared')
    parser.add_argument('--alpha', type=float, default=.78, help='Recovered-point opacity')
    parser.add_argument('--cmap', default='viridis')
    parser.add_argument('--vmin', type=float, help='Fixed colorbar lower limit in metres')
    parser.add_argument('--vmax', type=float, help='Fixed colorbar upper limit in metres')
    parser.add_argument('--target', type=float, nargs=3, metavar=('X','Y','Z'), help='Optional target marker')
    parser.add_argument('--no-titles', action='store_true')
    parser.add_argument('--show', action='store_true', help='Open interactive Matplotlib window after saving')
    args = parser.parse_args()
    plot_initial_xyz(load_combined_trials(args.input), args)


if __name__ == '__main__':
    main()
