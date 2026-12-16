"""
full_megasims.py
==================================================================================================================
Full shape-composition sweep (megasims) used in the paper, its analysis, and Figure 5.

For each new shape (triangle, kite, convex squares 30/45/75 degrees), 10-particle chains are built with 10, 9, ..., 0
squares (the rest of the chain is the new shape). At each composition SWEEP_S_SIMS random chains are generated,
each is simulated R_SIMS times with the validated settings and clustered (mc.mod_megasim_varyshapes), then every
fold is measured (mc.analyze_dataset: end-to-end distance, radius of gyration, dRg, symmetry).

HOW TO USE (run from this folder:  python full_megasims.py)
    1. All flags False (default): only redraw Figure 5 from the saved analyzed results.
    2. RUN_PILOT = True: time ONE chain to estimate how long the full sweep will take on this computer.
    3. RUN_SWEEP = True: run the sweep (many hours). Each shape is checkpointed to
       Simulation Results/shape_sweep_<shape>_results.csv after every composition point; SHAPES_TO_RUN lets you
       run one shape at a time. Re-running a shape overwrites its file.
    4. RUN_ANALYSIS = True: measure every chain -> Simulation Results/analyzed_shape_sweep_<shape>_results.csv.
Figure 5 is saved as Simulation Results/fig5_drg.png.
"""
import matplotlib
matplotlib.use('Agg')                       # draw figures to files only (no windows), safe for long unattended runs
import matplotlib.pyplot as plt             # plotting
import matplotlib.patheffects as pe         # dark outline around light-coloured lines
import New_Shapes_Tutorial_Functions as mc  # the Monte Carlo pipeline (same folder)
import pandas as pd                         # results tables
import os, time, warnings                   # paths, timing, quieter output
warnings.filterwarnings('ignore')           # hide harmless library warnings

# Paper colour palette
MAROON, YELLOW, BLUE = '#C43C37', '#CFE227', '#74C9E8'
YELLOW_LIGHT, YELLOW_DARK, INK = '#E2EE7D', '#9AA91A', '#1f2328'

# ================================================================================================================
# SETTINGS -- sweep size matches the saved paper sweep: 5 shapes x 11 compositions x 50 chains, 1000 simulations each
# ================================================================================================================
RUN_PILOT = False       # time ONE chain to estimate the full run time
RUN_SWEEP = False       # run the full sweep (many hours to days)
RUN_ANALYSIS = False    # measure dRg / end-to-end / symmetry for every chain (minutes to hours)

VALIDATION_PREFIX = os.path.join('Simulation Results', 'Shapes_validation', 'experimental_validation_10-2-2026')
RESULTS_DIR = 'Simulation Results'
OTHER_SHAPES = ['t', 'k', 'cs30', 'cs45', 'cs75']   # one sweep per new shape
SHAPES_TO_RUN = OTHER_SHAPES                        # e.g. ['k'] to run a single shape
CHAIN_LEN = 10                                      # particles per chain
SHAPE_NUMBERS = list(range(CHAIN_LEN, -1, -1))      # number of squares: 10, 9, ..., 0
SWEEP_S_SIMS = 50                                   # random chains per composition point
R_SIMS = 1000                                       # simulations per chain
MOVES = 1000                                        # maximum MC moves per simulation
CLUSTER_MAX = 20                                    # largest number of fold families
ORIENTATIONS = ['A', 'B']                           # allowed orientations
LENGTHS = [10]                                      # particle side length (um)
METRIC = 'avg dRg area'                             # Figure 5 quantity ('avg dRg' = point-cloud version)

REFINE_KEYS = ['joint_step_prob', 'joint_attempts', 'reheat_std', 'reheat_E_ref', 'reheat_moves',
               'max_reheat_rounds', 'direction_decay_cutoff', 'max_refinement_deviation_deg']  # refinement settings


def results_file(name):
    '''Path of a saved results CSV. save_mainframe() writes to "Simulation results" (lower-case r); on macOS/Windows
    that is the same folder as "Simulation Results", on Linux it is a separate one, so check both.'''
    for folder in (RESULTS_DIR, 'Simulation results'):
        path = os.path.join(folder, name + '.csv')
        if os.path.exists(path):
            return path
    raise FileNotFoundError(name + '.csv not found in Simulation Results')


def run_composition_point(best, other, n_squares, s_sims):
    '''Simulates s_sims random chains with n_squares squares (the rest = `other`) and returns their results table
    (one row per chain).'''
    mainframe, indexlist = mc.define_mainframe(0, [], s_sims, [n_squares])   # empty table, one row per chain
    mainframe, _ = mc.mod_megasim_varyshapes(
        MOVES, best['std'], best['initial_angle'], best['anneal_steps'], s_sims, R_SIMS, CLUSTER_MAX, CHAIN_LEN,
        ['s', other], [100],              # squares + this one other shape (all non-squares are `other`)
        ORIENTATIONS, LENGTHS, [n_squares], indexlist, mainframe, mc.define_savedict(), 0,
        None, best['equilibrium_cutoff'], **{k: best[k] for k in REFINE_KEYS})
    return mainframe


def plot_figure5():
    '''Figure 5: change in radius of gyration vs. number of other shapes, paper colours, mean +/- s.e.m.'''
    labels = {'t': 'Triangle', 'k': 'Kite', 'cs30': 'Convex square 30°', 'cs45': 'Convex square 45°', 'cs75': 'Convex square 75°'}
    colors = {'t': BLUE, 'k': MAROON, 'cs30': YELLOW_LIGHT, 'cs45': YELLOW, 'cs75': YELLOW_DARK}   # convex squares: yellow family
    markers = {'t': '^', 'k': 'D', 'cs30': 'o', 'cs45': 's', 'cs75': 'v'}                         # second cue besides colour
    frames = []
    for other in OTHER_SHAPES:                                               # load every analyzed sweep file
        df = mc.load_mainframe(results_file(f'analyzed_shape_sweep_{other}_results'))
        df['sweep shape'] = other
        frames.append(df)
    sweep = pd.concat(frames)
    summary = sweep.groupby(['sweep shape', 'n other shapes'])[METRIC].agg(mean='mean', sem='sem', n='count').reset_index()
    print('chains per point:', sorted(summary['n'].unique()))
    print('settings stored in these files:', sweep[['std', 'initial angle', 'anneal steps', 'equilibrium cutoff']].drop_duplicates().to_dict('records'))

    fig, ax = plt.subplots(figsize=(7, 5))
    for other in OTHER_SHAPES:                                               # one line per new shape
        d = summary[summary['sweep shape'] == other].sort_values('n other shapes')
        line, caps, bars = ax.errorbar(d['n other shapes'], d['mean'], yerr=d['sem'], label=labels[other], color=colors[other],
                                       marker=markers[other], markersize=8, linewidth=2.2, markeredgecolor=INK,
                                       markeredgewidth=0.9, capsize=3, elinewidth=1.2, ecolor=INK, zorder=3)
        line.set_path_effects([pe.Stroke(linewidth=3.6, foreground=INK), pe.Normal()])   # dark outline
    ax.set_xlabel('Number of other shapes (chain of 10)', fontsize=13)
    ax.set_ylabel('Change in radius of gyration\n' r'$\Delta R_g = 1 - R_g\,/\,R_{g,0}$', fontsize=13, linespacing=1.4)
    ax.set_xticks(range(0, 11)); ax.tick_params(labelsize=11)
    ax.grid(axis='y', color='0.9', linewidth=0.8, zorder=0)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, fontsize=11); fig.tight_layout()
    out = os.path.join(RESULTS_DIR, 'fig5_drg.png')
    fig.savefig(out, dpi=300, facecolor='white'); plt.close(fig)
    print('Figure 5 saved to', out)


if __name__ == '__main__':                  # required for multiprocessing on macOS / Windows
    # Validated simulation settings from the experimental validation (full_validation.py)
    best = mc.optimal_parameters(f'{VALIDATION_PREFIX}_history.csv', f'{VALIDATION_PREFIX}_per_structure.csv', verbose=False)
    for k, v in best.items():
        print(f'{k:>30s}: {v:.4g}')

    # ------------------------------------------------------------------ timing pilot
    if RUN_PILOT:
        t0 = time.time()
        run_composition_point(best, OTHER_SHAPES[0], CHAIN_LEN - 3, s_sims=1)    # one chain with 3 triangles
        per_chain = time.time() - t0
        n_chains = len(SHAPES_TO_RUN) * len(SHAPE_NUMBERS) * SWEEP_S_SIMS
        print(f'\none chain took {per_chain:.0f} s -> full sweep of {n_chains} chains ~ {per_chain * n_chains / 3600:.1f} h')

    # ------------------------------------------------------------------ the sweep (checkpointed per composition)
    if RUN_SWEEP:
        for other in SHAPES_TO_RUN:
            t_shape, results = time.time(), None
            for n_squares in SHAPE_NUMBERS:
                t_point = time.time()
                point = run_composition_point(best, other, n_squares, SWEEP_S_SIMS)
                results = point if results is None else pd.concat([results, point])
                filename = mc.save_mainframe(results, f'shape_sweep_{other}_results')    # checkpoint
                print(f'[{other}] {n_squares} squares done in {time.time() - t_point:.0f} s -> {filename}')
            print(f'shape {other} finished in {(time.time() - t_shape) / 3600:.1f} h')

    # ------------------------------------------------------------------ analysis
    if RUN_ANALYSIS:
        for other in SHAPES_TO_RUN:
            t0 = time.time()
            mainframe = mc.load_mainframe(results_file(f'shape_sweep_{other}_results'))
            analyzed = mc.analyze_dataset(mainframe)                                        # parallel over chains
            analyzed['n other shapes'] = analyzed['shapes'].apply(lambda s: sum(v[0] != 's' for v in s.values()))
            filename = mc.save_mainframe(analyzed, f'analyzed_shape_sweep_{other}_results')
            print(f'{other}: {len(analyzed)} chains analyzed in {time.time() - t0:.0f} s -> {filename}')

    # ------------------------------------------------------------------ Figure 5
    plot_figure5()
