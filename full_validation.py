"""
full_validation.py
==================================================================================================================
Full experimental validation -- the Bayesian optimization used in the paper.

Finds ONE set of 12 Monte Carlo settings that reproduces as many of Kendra's 20 measured structures as possible
at the same time (mc.optimize_experimental_match), then tests the result on structures held out of the search.

HOW TO USE (run from this folder:  python full_validation.py)
    1. RUN_SEARCH = False (default): only reload the saved paper run (experimental_validation_10-2-2026) and make
       the report figures. Takes under a minute.
    2. RUN_SEARCH = True with a NEW CSV_PREFIX: run a new search. With the paper settings this takes several days.
       Progress is written to CSV every SAVE_EVERY evaluations, so a stopped run loses little work.
    3. WARM_START = True: continue the run saved under CSV_PREFIX, adding N_CALLS new evaluations (same structures,
       RANDOM_STATE, MATCH_MODE and OBJECTIVE_MODE required -- checked automatically).
All figures are saved as PNG files in FIG_DIR (nothing pops up, so the script can run unattended).
"""
import matplotlib
matplotlib.use('Agg')                       # draw figures to files only (no windows), safe for long unattended runs
import matplotlib.pyplot as plt             # plotting
import New_Shapes_Tutorial_Functions as mc  # the Monte Carlo pipeline (same folder)
from validation_structures import experimental_structures  # Kendra's 20 measured structures (same folder)
import numpy as np                          # numerical arrays
import pandas as pd                         # results tables
import os, time, json, warnings, logging    # paths, timing, saving settings, quieter output
warnings.filterwarnings('ignore')           # hide harmless library warnings
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)  # hide missing-font notices

# Paper colour palette
MAROON, YELLOW, BLUE, INK = '#C43C37', '#CFE227', '#74C9E8', '#1f2328'

# ================================================================================================================
# SETTINGS -- values below are the ones used for the paper run (250 evaluations, 16 tuning + 4 held-out structures)
# ================================================================================================================
RUN_SEARCH = False        # True = run a new optimization (days); False = only reload and plot an existing run
WARM_START = False        # True = continue the run saved under CSV_PREFIX instead of starting fresh

OUT_DIR = os.path.join('Simulation Results', 'Shapes_validation')            # where results are saved
CSV_PREFIX = os.path.join(OUT_DIR, 'experimental_validation_10-2-2026')      # change for a NEW run so nothing is overwritten
FIG_DIR = os.path.join(OUT_DIR, 'figures_' + os.path.basename(CSV_PREFIX))   # where figures are saved

N_CALLS = 250             # Bayesian-optimization evaluations (new ones, if warm-starting)
N_INITIAL_POINTS = 10     # random evaluations before the statistical model guides the search
MOVES_SEARCH = 500        # MC moves per simulation during the search (cheap)
R_SIMS_SEARCH = 200       # simulations per structure per evaluation during the search
MOVES_FINAL = 1000        # MC moves per simulation in the final full-precision check
R_SIMS_FINAL = 1000       # simulations per structure in the final check
CLUSTER_MAX = 20          # largest number of fold families clustering may report
VAL_FRACTION = 0.2        # fraction of structures held out of the search (4 of 20)
RANDOM_STATE = 0          # seeds the tuning / held-out split and the optimizer
MATCH_MODE = 'angle'      # a run matches if every hinge is within +/- angle_var degrees of the measurement
OBJECTIVE_MODE = 'log_prob'  # score = sum over structures of log(match probability)
SAVE_EVERY = 10           # write the history CSV every this many evaluations


def save_open_figures(name):
    '''Saves every open matplotlib figure as FIG_DIR/<name>_<n>.png, then closes them.'''
    os.makedirs(FIG_DIR, exist_ok=True)                                      # make the folder if needed
    for n, num in enumerate(plt.get_fignums()):                             # every figure still open
        plt.figure(num).savefig(os.path.join(FIG_DIR, f'{name}_{n + 1}.png'), dpi=200, bbox_inches='tight', facecolor='white')
    plt.close('all')                                                         # free the memory


def check_structures():
    '''Prints one line per structure: are there as many measured angles as movable hinges, and as many measured
    overlaps as rigid interfaces? A mismatch would make that structure's comparison meaningless.'''
    rows = []
    for s in experimental_structures:
        out = mc.generate({k: list(v) for k, v in s['shapes'].items()})     # build the geometry (copy of the dictionary)
        hingenum, changes_dict = out[7], out[9]                              # movable hinges, rigid interfaces
        n_interfaces = sum(len(x) for x in changes_dict.values())            # rigid interfaces that take an overlap value
        rows.append(dict(name=s['name'], particles=len(s['shapes']), movable_hinges=len(hingenum),
                         measured_angles=len(s['experimental_hinges']), rigid_interfaces=n_interfaces,
                         measured_overlaps=len(s['experimental_overlap'])))
    check = pd.DataFrame(rows).set_index('name')
    check['ok'] = (check.movable_hinges == check.measured_angles) & (check.rigid_interfaces == check.measured_overlaps)
    print(check.to_string(), '\n')
    if not check['ok'].all():                                                # warn loudly about bad entries
        print('WARNING: fix the structures marked ok=False in validation_structures.py before running a search\n')


if __name__ == '__main__':                  # required for multiprocessing on macOS / Windows
    history_csv = f'{CSV_PREFIX}_history.csv'                                # one row per evaluated setting vector
    per_structure_csv = f'{CSV_PREFIX}_per_structure.csv'                   # one row per structure (final check)
    os.makedirs(OUT_DIR, exist_ok=True)

    print(len(experimental_structures), 'experimental structures loaded')
    check_structures()

    search_space = mc.wide_search_space()                                    # allowed range of each of the 12 settings
    for dim in search_space:                                                 # print the search ranges
        print(f'{dim.name:>30s}: {dim.low} to {dim.high}')

    # ------------------------------------------------------------------ the search (days with the paper settings)
    if RUN_SEARCH:
        t0 = time.time()
        res, history_df, per_structure_df, best_params = mc.optimize_experimental_match(
            experimental_structures, search_space=search_space, n_calls=N_CALLS, n_initial_points=N_INITIAL_POINTS,
            moves_search=MOVES_SEARCH, r_sims_search=R_SIMS_SEARCH, cluster_max=CLUSTER_MAX,
            moves_final=MOVES_FINAL, r_sims_final=R_SIMS_FINAL, val_fraction=VAL_FRACTION, random_state=RANDOM_STATE,
            csv_prefix=CSV_PREFIX, match_mode=MATCH_MODE, objective_mode=OBJECTIVE_MODE, save_every=SAVE_EVERY,
            warm_start_history_csv=history_csv if WARM_START else None, show_plots=False)
        print(f'\nSearch finished in {(time.time() - t0) / 3600:.1f} h; results saved under {CSV_PREFIX}_*.csv')
    else:
        print('\nRUN_SEARCH is False: skipping the search and reloading', history_csv)

    # ------------------------------------------------------------------ results (from the saved CSV files)
    best_params = mc.optimal_parameters(history_csv, per_structure_csv, verbose=True)   # best settings + per-structure summary
    history_df = mc.load_optimization_history(history_csv)
    per_structure_df = mc.load_per_structure_results(per_structure_csv)

    # Convergence: if "best so far" is still rising at the end, continue with WARM_START = True
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(history_df['iteration'], history_df['score'], 'o', ms=4, color=BLUE, markeredgecolor=INK,
            markeredgewidth=0.4, label='each evaluation')
    ax.plot(history_df['iteration'], history_df['score'].cummax(), color=MAROON, lw=2.5, label='best so far')
    ax.set_xlabel('evaluation'); ax.set_ylabel(f'score ({OBJECTIVE_MODE})'); ax.legend(frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    save_open_figures('convergence')

    mc.show_optimization_report(history_df=history_df, per_structure_df=per_structure_df)  # standard report figures
    save_open_figures('optimization_report')
    headline = mc.plot_validation_at_a_glance(per_structure_df, history_df)              # summary figure
    save_open_figures('validation_at_a_glance')
    print('\nHeadline numbers:', headline)
    mc.plot_fold_gallery(experimental_structures, per_structure_df)                      # experiment vs simulation folds
    save_open_figures('fold_gallery')

    # Save the best settings so full_megasims.py (or any script) can load them directly
    with open(f'{CSV_PREFIX}_best_params.json', 'w') as f:
        json.dump({k: (int(v) if isinstance(v, (int, np.integer)) else float(v)) for k, v in best_params.items()}, f, indent=2)
    print(f'\nSaved best settings to {CSV_PREFIX}_best_params.json and figures to {FIG_DIR}')
