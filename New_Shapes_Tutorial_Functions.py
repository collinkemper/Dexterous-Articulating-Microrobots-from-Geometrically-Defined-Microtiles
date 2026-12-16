"""
New_Shapes_Tutorial_Functions.py
==================================================================================================================
Every function the "New Shapes" Monte Carlo pipeline actually uses -- and nothing else -- in the order the
pipeline uses them. It was extracted from new_shapes_functions_v5.py; the code itself is unchanged, so results
are identical (see the accompanying New_Shapes_Tutorial_Notebook.ipynb, which walks through each stage).

WHAT THE CODE DOES (big picture)
    Kendra's particles are flat, 10 um polymer shapes (squares, triangles, kites, convex squares) printed in a
    chain. Each particle carries a thin magnetic strip ("patch") along one or more edges. Neighboring particles
    are joined either by a flexible HINGE (they can rotate relative to each other) or rigidly (they share one
    continuous patch). The magnetic patches attract and repel each other like small bar magnets, so the chain
    folds itself into a compact shape. This file predicts WHICH folds a chain will form and HOW OFTEN, using a
    Monte Carlo (random-sampling) simulation, then checks the predictions against Kendra's videos and uses the
    validated model to study how changing the particle shapes changes the folding.

HOW THE FILE IS ORGANIZED (each stage builds on the previous one)
    Stage 1  Build a chain          generate, shapeplots, vary_overlap, vary_specific_overlap, count_shapes,
                                    check_overlap
    Stage 2  Move a hinge           translate_to_origin, rotate, translate_back, rotate_once
    Stage 3  Magnetic energy        initialize_energy, energy_math, characteristic_energy
    Stage 4  Monte Carlo folding    mod_multihinge_magrun_forward (one run), show_final_structure,
                                    mod_multihinge_runrun_parallel (many runs in parallel)
    Stage 5  Group the folds        _cluster_by_hinge_count, cluster_stats, show_probable_structures
    Stage 6  Validate vs. videos    match_experiment_multihinge, optimize_experimental_match,
                                    optimal_parameters, plot_validation_at_a_glance, plot_fold_gallery
    Stage 7  Shape-composition      define_savedict, mod_multihinge_parallellel_powerful, vary_shapes,
             sweep                  define_mainframe, mod_megasim_varyshapes, save_mainframe, load_mainframe
    Stage 8  Analyze the sweep      analyze_dataset (end-to-end distance, radius of gyration, symmetry),
                                    weighted_avg_and_std
    Stage 9  Pair energies          pair_energy_table, plot_pair_stability_heatmap (finite-strip magnet model)
    Within a stage, each main function is followed by the helper functions it calls, in the order it calls them.
    Helper names start with an underscore (_like_this); you never need to call those yourself.

VOCABULARY USED THROUGHOUT
    shapes dictionary  {'shape 1': ['s', 'A', 10], ...} = [type code, orientation, side length in um].
                       Type codes: 's' square, 't' triangle, 'k' kite, 'cs30'/'cs45'/'cs75' convex squares
                       (the number is the bump angle; 'cst', 'scst', 'tcss' are the same particle connected through
                       a different edge, assigned automatically). Orientation 'A' = particle hangs below the chain
                       line, 'B' = above it.
    hinge / hinge_vec  a movable joint between two particles; hinge_vec holds one angle per junction in degrees
                       (180 = flat). hingenum lists which junctions can actually move.
    patch / patch_arr  a magnetic strip, stored as its start and end points (2 x 2m array for m patches).
    shape_arr          the end points of every edge of every particle (2 x 2N array: row 0 = x, row 1 = y).
    linelist           number of edges of each particle (4 for a square, 3 for a triangle, ...).
    E_ref, E_low       the simulation's "temperature" (energy scale for accepting uphill moves) and the energy
                       below which cooling (annealing) starts.
    descriptor         a fingerprint of a folded shape: all distances between particle centers. Used to group
                       runs that look alike.
    cluster            a group of runs that ended in the same fold ("fold family").
    mainframe          a pandas DataFrame with one row per simulated chain (the results table of a sweep).

UNITS: lengths in micrometers (um), angles in degrees, magnetic energies in joules (J) unless a function says kT
(1 kT = thermal energy at 298 K = 4.11e-21 J).

USE: put this file in the same folder as your script / notebook and write
    import New_Shapes_Tutorial_Functions as mc
Functions that run simulations in parallel (Stages 4-7) must be called from inside an
    if __name__ == '__main__':
block when used in a .py script (a Python multiprocessing requirement on macOS and Windows).
"""


# ============================================================================================================
# IMPORTS -- the outside libraries this file relies on
# ============================================================================================================
# numpy: fast arrays and linear algebra; nearly all geometry here (points, segments, rotations) is numpy arrays
import numpy as np
# matplotlib.pyplot: the standard plotting interface, used to draw shapes, folds and summary figures
import matplotlib.pyplot as plt
# pandas: table-like DataFrames, used later to store many simulation runs and their analysis metrics
import pandas as pd
# warnings: lets us silence specific, known-harmless warning messages (see filterwarnings below)
import warnings
# copy: provides deepcopy, which makes a fully independent copy of nested lists/dicts/arrays
import copy
# shapely: 2D computational geometry (polygons, intersections); used to detect when shapes overlap
import shapely as sp
# polygonize: turns a set of line segments into closed polygons (converts edge lists into shape outlines)
from shapely.ops import polygonize
# time: wall-clock timing, used to report how long simulations take
import time
# KMeans: clustering algorithm that groups folded structures into k groups ("clusters") of similar folds
from sklearn.cluster import KMeans
# HDBSCAN: density-based clustering that finds the number of clusters itself and can label outliers
from sklearn.cluster import HDBSCAN
# silhouette_score: measures how well-separated clusters are (closer to 1 = cleaner clustering)
from sklearn.metrics import silhouette_score
# davies_bouldin_score: another cluster-quality metric (lower = more compact, better-separated clusters)
from sklearn.metrics import davies_bouldin_score
# LinearSegmentedColormap: builds custom color gradients for plots
from matplotlib.colors import LinearSegmentedColormap
# Line2D: matplotlib line object, used here to build custom legend entries
from matplotlib.lines import Line2D
# multiprocessing: runs many independent simulations in parallel on several CPU cores
import multiprocessing as mp
# integrate / optimize: numerical integration and minimization routines from scipy
from scipy import integrate, optimize
# json: read/write results and settings as JSON text files
import json
# io: in-memory file-like objects (e.g. writing a figure to a memory buffer)
import io
# os: file paths and directory handling for saving outputs
import os
# gc: garbage collector; calling it frees memory between large batches of simulations
import gc
# gp_minimize: Bayesian optimization (Gaussian-process model) used to tune simulation parameters
from skopt import gp_minimize
# Real / Integer: define the allowed range of each parameter that gp_minimize may search over
from skopt.space import Real, Integer
# use_named_args: decorator letting the objective function receive parameters by name instead of a list
from skopt.utils import use_named_args
# re: regular expressions (text pattern matching), used e.g. to pull the angle number out of 'cst45'
import re
# itertools: tools for combinations/permutations/products of lists (e.g. parameter grids)
import itertools
# unary_union: merges many polygons into one combined region (e.g. total area covered by the chain)
from shapely.ops import unary_union
# affine_transform: rotates/translates/scales a shapely geometry with a single matrix
from shapely.affinity import affine_transform

# FancyBboxPatch (rounded boxes) and Polygon (filled outlines) are matplotlib drawing shapes used by the
# validation figures; Polygon is renamed _MplPolygon so it cannot be confused with a shapely polygon.
from matplotlib.patches import FancyBboxPatch, Polygon as _MplPolygon

# Silence a known, harmless warning raised when all points lie on a line (e.g. a perfectly flat chain);
# otherwise it would flood the console during thousands of Monte Carlo steps.
warnings.filterwarnings("ignore", message="Singular matrix. Likely caused by all points lying in an N-1 space.")


##################################################################################################################
# STAGE 1 -- BUILD A CHAIN OF PARTICLES
##################################################################################################################
# Turns a human-readable shapes dictionary into the numbers the simulation works with. generate() draws each
# particle edge by edge (via one _step_* function per particle type), decides which junctions are hinges and which
# are rigid shared patches, and records every magnetic patch. shapeplots() draws the result. Real fabricated chains
# have a small, random overlap where rigidly joined particles meet; vary_overlap() draws a random overlap from the
# measured distribution and vary_specific_overlap() applies measured values. count_shapes() / check_overlap() are
# the collision test used at every Monte Carlo step: if particles overlap, the drawn edges enclose a different
# number of regions than the flat chain does.
##################################################################################################################


# ============================================================================================================
# MAGNETIC PATCH STRENGTHS
# A "patch" is a thin magnetized strip deposited along an edge of a particle. Each patch behaves like a small
# bar magnet (a dipole) with a north and south "pole" at its two ends. The dipole-dipole attraction between
# patches on different shapes is what drives the chain to fold.
# ============================================================================================================
# Measured magnetic moment of each patch (A·m^2), in each shape's patch order, for 10 µm particles.
# Keys are shape-type codes: 's' square, 't' triangle, 'k' kite, 'csNN'/'cstNN'/'scstNN'/'tcssNN' are the
# convex-square variants with a characteristic angle NN = 30, 45 or 75 degrees. Each value lists one moment per
# patch "slot" of that shape (convex squares have 3 slots: side, middle, side).
# These are MOMENTS (A·m^2), not pole strengths. A patch's moment is its pole strength times its length
# (m = q·L), so _M_VAL_DICT below is rebuilt from these at the end of Stage 1 as q = m / L, using each patch's
# length from generate()'s own geometry (see _pole_strengths_from_moments).
# The convex-square middle patch is 8.63e-14 A·m^2 for every 30-degree variant.
# The dictionary spans several lines; Python keeps reading until the closing brace.
_PATCH_MOMENT_DICT = {'s': [1.08e-13], 't': [1.25e-13], 'k': [1.09e-13, 1.09e-13], 'cs30':[1.69e-14,8.63e-14,1.69e-14], 'cst30':[1.69e-14,8.63e-14,1.69e-14],
          'cs45':[2.04e-14,8.96e-14,2.04e-14],'cst45':[2.04e-14,8.96e-14,2.04e-14], 'cs75':[2.31e-14,9.2e-14,2.31e-14], 'cst75':[2.31e-14,9.2e-14,2.31e-14],
          'scst30':[1.69e-14,8.63e-14,1.69e-14], 'scst45':[2.04e-14,8.96e-14,2.04e-14], 'scst75':[2.31e-14,9.2e-14,2.31e-14],
          'tcss30':[1.69e-14,8.63e-14,1.69e-14], 'tcss45':[2.04e-14,8.96e-14,2.04e-14], 'tcss75':[2.31e-14,9.2e-14,2.31e-14]}


# Magnetic pole strength of each patch end (A·m), used by generate() to build magvec. Holds moments only until the
# end of this file, where it is replaced by _pole_strengths_from_moments(_PATCH_MOMENT_DICT).
# copy.deepcopy makes a completely independent copy (including the inner lists), so later edits to
# _M_VAL_DICT can never accidentally modify _PATCH_MOMENT_DICT (a plain "=" would share the same object).
_M_VAL_DICT = copy.deepcopy(_PATCH_MOMENT_DICT)


# =====================================================================================================
# generate: build the full geometry of a flat (unfolded) chain from the shapes dictionary.
# Pipeline role: this is the starting point of every simulation. It produces shape_arr (all edge segments),
# patch_arr (the magnetic patch segments), the list of hinges, and bookkeeping indices needed later to
# rotate hinges and to vary the overlap between shapes. The per-shape-type drawing work is delegated to
# small _step_* functions (one per type) that all read/write a shared _GenState object.
# =====================================================================================================
def generate(shapes):
    '''Behavior-equivalent rewrite of generate(), split into small per-shape-type helper
    functions instead of one 2,200-line function. Same inputs/outputs as generate() -- see
    its docstring for details on the returned tuple.'''

    # Same in-place renaming of adjacent shape pairs as in hinges_from_shapes; indexvec gives keys in order
    indexvec, changed = _normalize_shape_types(shapes)
    # _GenState is a simple container object holding all the "running" variables (current pen position,
    # growing shape_arr, hinge list, patch indices, magnetization list, ...) shared by the _step_* helpers
    state = _GenState()

    for i in range(len(shapes)):  # walk along the chain, adding one shape at a time
        cur_code = shapes[indexvec[i]][0]  # type code ('s', 't', 'k', 'cs45', ...) of the shape being added

        if i == 0:  # first shape: set up the bookkeeping for the very first magnetic patch
            # shift_dict maps patch number -> list of interface angles where overlap shifts happen
            # (used later by vary_overlap); start an empty list for patch 0
            state.shift_dict[state.patchnum] = []
            state.cs_v = False  # there is no previous shape, so "previous is side-convex" is False

        if i > 0:  # every later shape: look back at its predecessor
            prev_code = shapes[indexvec[i-1]][0]  # type code of the previous shape
            # cs_v flags "previous shape is a side-convex or top-side-convex square", which changes how the
            # current shape attaches (and whether a hinge forms)
            if prev_code in ('cs30', 'cs45', 'cs75', 'tcss30', 'tcss45', 'tcss75'):
                state.cs_v = True  # previous shape is in the side-convex family
            else:  # any other predecessor
                state.cs_v = False  # previous shape is not side-convex

        if i < len(shapes) - 1:  # if there is a next shape, peek ahead at it
            nxt_code = shapes[indexvec[i+1]][0]  # type code of the next shape
            # cs_n flags "next shape is a side-convex or side-top-convex square"
            state.cs_n = nxt_code in ('cs30', 'cs45', 'cs75', 'scst30', 'scst45', 'scst75')

        # If the next shape is a kite or side-convex square, the current shape's patch will need to be tracked
        # differently (the next shape hinges onto a different edge), so set a flag the _step_* helper reads
        if i < len(shapes) - 1 and (shapes[indexvec[i+1]][0] == 'k' or state.cs_n):
            state.next_patch_track = 1  # special patch tracking needed for the upcoming junction
        else:  # last shape, or an ordinary next shape
            state.next_patch_track = 0  # normal patch tracking

        # _STEP_FUNCS is a dictionary mapping each type code to its drawing function (e.g. 's' -> _step_square).
        # Looking up the function and calling it appends this shape's edges, patches and hinges to `state`.
        _STEP_FUNCS[cur_code](state, i, shapes, indexvec)

    hinges = np.array(state.hinges)  # convert the Python list of hinge positions into a numpy array
    # hinge_vec holds one angle per junction (len(shapes)-1 of them); 180 degrees means "flat/unfolded".
    # np.ones(n) * 180 makes an array of n copies of 180.
    hinge_vec = np.ones(len(shapes) - 1) * 180

    # next(reversed(dict)) gets the LAST key of the (insertion-ordered) dictionary, i.e. the last patch number
    last_key = next(reversed(state.shift_dict))
    if not state.shift_dict[last_key]:  # if that last patch recorded no overlap shifts (empty list)...
        del state.shift_dict[last_key]  # ...remove the empty entry so it doesn't count as a patch group

    # Build patch_arr: a 2 x 0 empty array (row 0 = x values, row 1 = y values) that we will grow column-wise
    patch_arr = np.array(([], []))
    for i in range(len(state.ps_ind)):  # for every magnetic patch (ps_ind = patch-start column indices)
        # shape_arr[:, a:a+1] means "all rows (x and y), column a only" but kept as a 2x1 column (slicing
        # a:a+1 keeps the 2-D shape, while shape_arr[:, a] would give a flat 1-D array). np.hstack glues
        # arrays side by side, so this appends the patch's START point as a new column of patch_arr.
        patch_arr = np.hstack((patch_arr, state.shape_arr[:, state.ps_ind[i]:state.ps_ind[i]+1]))
        # ...and then the patch's END point, so patch_arr columns go start0, end0, start1, end1, ...
        patch_arr = np.hstack((patch_arr, state.shape_arr[:, state.pe_ind[i]:state.pe_ind[i]+1]))

    magvec = np.array(state.magvec)  # magnetic pole strength at each patch end point (same order as patch_arr columns)
    changes_dict = state.shift_dict  # patch number -> interface angles; used by vary_overlap
    patch_start_ind = state.ps_ind  # column indices in shape_arr where each patch starts
    patch_end_ind = state.pe_ind  # column indices in shape_arr where each patch ends

    # Return everything downstream code needs, as one tuple (unpack it in this same order when calling):
    # angles, edge geometry, orientation sequence, edges-per-shape, patch geometry, (normalized) shapes,
    # renamed flag, hinge positions, overlap start indices, overlap directions, patch indices, magnetizations
    return (hinge_vec, state.shape_arr, state.sequence, state.linelist, patch_arr, shapes,
            changed, hinges, state.shape_ind, changes_dict, patch_start_ind, patch_end_ind, magvec)


# ------------------------------------------------------------------------------------------------------------
# SHAPE-TYPE NORMALIZATION
# A convex square can be connected to its neighbors through different edges (its flat edge or its slanted
# bump edges), and the correct drawing/patch layout depends on BOTH neighbors. Before drawing, this function
# walks the chain and renames convex-square codes so each one matches how it actually connects:
#   cs   = bump side on both ends          cst  = flat (top) side on both ends
#   scst = bump in, flat out               tcss = flat in, bump out
# It also flips some orientations ('A' <-> 'B') where a junction physically forces the next shape onto the other
# side of the baseline. `changed` reports whether anything was modified (callers can warn the user).
# The shapes dict is modified IN PLACE (the caller's dict itself changes, no copy is made).
# ------------------------------------------------------------------------------------------------------------
# Takes the shapes dict; returns the list of its keys in chain order plus the changed flag.
def _normalize_shape_types(shapes):
    '''Cleans up the shapes dictionary BEFORE anything is drawn.

    A convex square can join its neighbors through its flat edge or through its slanted "bump" edges, and the
    correct drawing depends on both neighbors. This function walks the chain once and renames each convex-square
    code (cs / cst / scst / tcss) so it matches how that particle actually connects, and flips a few orientations
    ('A' <-> 'B') where a junction physically forces the next particle onto the other side of the chain.

    The dictionary is changed IN PLACE (the caller's own dict is edited, not a copy).
    Inputs:
        shapes: {'shape 1': [type code, 'A' or 'B', side length], 'shape 2': [...], ...}
    Outputs:
        indexvec: ['shape 1', 'shape 2', ...] -- the dictionary keys in chain order
        changed: True if any type or orientation was rewritten'''
    # list of N copies of the string 'shape '; the number is appended in the loop to form the dict keys
    indexvec = ['shape '] * len(shapes)
    # becomes True if any shape type or orientation gets modified
    changed = False

    # visit each shape in chain order
    for i in range(len(shapes)):
        # build this shape's key, e.g. 'shape 3' (keys are 1-based, i is 0-based)
        indexvec[i] += str(i + 1)

        # all rules compare a shape with its predecessor, so skip the first shape
        if i > 0:
            # CASE 1: current is an open convex square (cs)
            if shapes[indexvec[i]][0] in ('cs30', 'cs45', 'cs75'):
                # predecessor is a flat-sided cst: it meets our bump, so we become "flat in, bump out"
                if shapes[indexvec[i-1]][0] in ('cst30', 'cst45', 'cst75'):
                    # string slicing [2:] drops the first 2 characters: 'cs45' -> '45', giving 'tcss45'
                    shapes[indexvec[i]][0] = 'tcss' + shapes[indexvec[i]][0][2:]
                    # note that the input was modified
                    changed = True
                    # flat-to-flat joints need opposite orientations, so a same-side pair is flipped
                    if shapes[indexvec[i]][1] == shapes[indexvec[i-1]][1]:
                        # 'A' becomes 'B'
                        if shapes[indexvec[i]][1] == 'A':
                            # flip to above the baseline
                            shapes[indexvec[i]][1] = 'B'
                        # 'B' becomes 'A'
                        elif shapes[indexvec[i]][1] == 'B':
                            # flip to below the baseline
                            shapes[indexvec[i]][1] = 'A'
                # predecessor is scst (its flat side faces us): same treatment
                elif shapes[indexvec[i-1]][0] in ('scst30', 'scst45', 'scst75'):
                    # rename cs -> tcss, keeping the angle digits
                    shapes[indexvec[i]][0] = 'tcss' + shapes[indexvec[i]][0][2:]
                    # record modification
                    changed = True
                    # same side as predecessor -> flip
                    if shapes[indexvec[i]][1] == shapes[indexvec[i-1]][1]:
                        # A -> B
                        if shapes[indexvec[i]][1] == 'A':
                            # set B
                            shapes[indexvec[i]][1] = 'B'
                        # B -> A
                        elif shapes[indexvec[i]][1] == 'B':
                            # set A
                            shapes[indexvec[i]][1] = 'A'

            # CASE 2: current is a flat-top convex square (cst)
            elif shapes[indexvec[i]][0] in ('cst30', 'cst45', 'cst75'):
                # predecessor is cs (its bump faces us): become "bump in, flat out" = scst
                if shapes[indexvec[i-1]][0] in ('cs30', 'cs45', 'cs75'):
                    # [3:] drops 'cst', keeping the angle digits
                    shapes[indexvec[i]][0] = 'scst' + shapes[indexvec[i]][0][3:]
                    # record modification
                    changed = True
                # predecessor is tcss (its bump faces us): also become scst
                elif shapes[indexvec[i-1]][0] in ('tcss30', 'tcss45', 'tcss75'):
                    # rename cst -> scst
                    shapes[indexvec[i]][0] = 'scst' + shapes[indexvec[i]][0][3:]
                    # record modification
                    changed = True
                # predecessor is a same-side cst: flat-to-flat joint, so flip our orientation
                elif shapes[indexvec[i-1]][0] in ('cst30', 'cst45', 'cst75') and shapes[indexvec[i]][1] == shapes[indexvec[i-1]][1]:
                    changed = True  # record modification
                    # redundant re-check of the same-side condition (always True here)
                    if shapes[indexvec[i]][1] == shapes[indexvec[i-1]][1]:
                        # A -> B
                        if shapes[indexvec[i]][1] == 'A':
                            # set B
                            shapes[indexvec[i]][1] = 'B'
                        # B -> A
                        elif shapes[indexvec[i]][1] == 'B':
                            # set A
                            shapes[indexvec[i]][1] = 'A'
                # predecessor is a same-side scst (flat side faces us): flip
                elif shapes[indexvec[i-1]][0] in ('scst30', 'scst45', 'scst75') and shapes[indexvec[i]][1] == shapes[indexvec[i-1]][1]:
                    changed = True  # record modification
                    # A -> B
                    if shapes[indexvec[i]][1] == 'A':
                        # set B
                        shapes[indexvec[i]][1] = 'B'
                    # B -> A
                    elif shapes[indexvec[i]][1] == 'B':
                        # set A
                        shapes[indexvec[i]][1] = 'A'
                # predecessor is a same-side square: square hinges onto our bump side -> scst
                elif shapes[indexvec[i-1]][0] == 's' and shapes[indexvec[i]][1] == shapes[indexvec[i-1]][1]:
                    # rename cst -> scst
                    shapes[indexvec[i]][0] = 'scst' + shapes[indexvec[i]][0][3:]
                    # record modification
                    changed = True
                # same-side kite or triangle predecessor (except for cst30) -> scst
                elif shapes[indexvec[i-1]][0] in ['k', 't'] and shapes[indexvec[i]][0] != 'cst30' and shapes[indexvec[i]][1] == shapes[indexvec[i-1]][1]:
                    # rename cst -> scst
                    shapes[indexvec[i]][0] = 'scst' + shapes[indexvec[i]][0][3:]
                    # record modification
                    changed = True
                # a kite immediately before a cst75 with OPPOSITE orientation is not a valid
                # unmerged junction -- it gets the same scst75 upgrade as the same-orientation case
                # above (just without the orientation flip, since none happens there either), so it
                # shares a dipole with the kite. Scoped to kite only (not triangle) and cst75 only.
                elif shapes[indexvec[i-1]][0] == 'k' and shapes[indexvec[i]][0] == 'cst75' and shapes[indexvec[i]][1] != shapes[indexvec[i-1]][1]:
                    # rename to scst75
                    shapes[indexvec[i]][0] = 'scst75'
                    # record modification
                    changed = True

            # CASE 3: current is scst ("bump in, flat out")
            elif shapes[indexvec[i]][0] in ('scst30', 'scst45', 'scst75'):
                # predecessor is cst (flat faces us): we must take our flat side in -> cst
                if shapes[indexvec[i-1]][0] in ('cst30', 'cst45', 'cst75'):
                    # [4:] drops 'scst', keeping the angle digits
                    shapes[indexvec[i]][0] = 'cst' + shapes[indexvec[i]][0][4:]
                    # record modification
                    changed = True
                    # same side -> flip
                    if shapes[indexvec[i]][1] == shapes[indexvec[i-1]][1]:
                        # A -> B
                        if shapes[indexvec[i]][1] == 'A':
                            # set B
                            shapes[indexvec[i]][1] = 'B'
                        # B -> A
                        elif shapes[indexvec[i]][1] == 'B':
                            # set A
                            shapes[indexvec[i]][1] = 'A'
                # predecessor is scst (its flat side faces us) -> also cst
                elif shapes[indexvec[i-1]][0] in ('scst30', 'scst45', 'scst75'):
                    # rename scst -> cst
                    shapes[indexvec[i]][0] = 'cst' + shapes[indexvec[i]][0][4:]
                    # record modification
                    changed = True
                    # same side -> flip
                    if shapes[indexvec[i]][1] == shapes[indexvec[i-1]][1]:
                        # A -> B
                        if shapes[indexvec[i]][1] == 'A':
                            # set B
                            shapes[indexvec[i]][1] = 'B'
                        # B -> A
                        elif shapes[indexvec[i]][1] == 'B':
                            # set A
                            shapes[indexvec[i]][1] = 'A'

            # CASE 4: current is tcss ("flat in, bump out")
            elif shapes[indexvec[i]][0] in ('tcss30', 'tcss45', 'tcss75'):
                # predecessor is cs (bump faces us): we must take our bump side in -> cs
                if shapes[indexvec[i-1]][0] in ('cs30', 'cs45', 'cs75'):
                    # rename tcss -> cs
                    shapes[indexvec[i]][0] = 'cs' + shapes[indexvec[i]][0][4:]
                    # record modification
                    changed = True
                # predecessor is tcss (bump faces us) -> cs
                elif shapes[indexvec[i-1]][0] in ('tcss30', 'tcss45', 'tcss75'):
                    # rename tcss -> cs
                    shapes[indexvec[i]][0] = 'cs' + shapes[indexvec[i]][0][4:]
                    # record modification
                    changed = True
                # same-side cst predecessor: flat-to-flat, flip orientation
                elif shapes[indexvec[i-1]][0] in ('cst30', 'cst45', 'cst75') and shapes[indexvec[i]][1] == shapes[indexvec[i-1]][1]:
                    changed = True  # record modification
                    # A -> B
                    if shapes[indexvec[i]][1] == 'A':
                        # set B
                        shapes[indexvec[i]][1] = 'B'
                    # B -> A
                    elif shapes[indexvec[i]][1] == 'B':
                        # set A
                        shapes[indexvec[i]][1] = 'A'
                # same-side square predecessor -> cs
                elif shapes[indexvec[i-1]][0] == 's' and shapes[indexvec[i]][1] == shapes[indexvec[i-1]][1]:
                    # rename tcss -> cs
                    shapes[indexvec[i]][0] = 'cs' + shapes[indexvec[i]][0][4:]
                    # record modification
                    changed = True
                # same-side scst predecessor: flat-to-flat, flip
                elif shapes[indexvec[i-1]][0] in ('scst30', 'scst45', 'scst75') and shapes[indexvec[i]][1] == shapes[indexvec[i-1]][1]:
                    changed = True  # record modification
                    # A -> B
                    if shapes[indexvec[i]][1] == 'A':
                        # set B
                        shapes[indexvec[i]][1] = 'B'
                    # B -> A
                    elif shapes[indexvec[i]][1] == 'B':
                        # set A
                        shapes[indexvec[i]][1] = 'A'
                # same-side kite/triangle predecessor (except tcss30) -> cs
                elif shapes[indexvec[i-1]][0] in ['k', 't'] and shapes[indexvec[i]][0] != 'tcss30' and shapes[indexvec[i]][1] == shapes[indexvec[i-1]][1]:
                    # rename tcss -> cs
                    shapes[indexvec[i]][0] = 'cs' + shapes[indexvec[i]][0][4:]
                    # record modification
                    changed = True
                # mirror of the cst75 case above -- a kite immediately before a tcss75 with
                # OPPOSITE orientation is not a valid unmerged junction, so it gets downgraded to
                # cs75 (same target as the same-orientation case) and shares a dipole with the kite.
                elif shapes[indexvec[i-1]][0] == 'k' and shapes[indexvec[i]][0] == 'tcss75' and shapes[indexvec[i]][1] != shapes[indexvec[i-1]][1]:
                    # rename to cs75
                    shapes[indexvec[i]][0] = 'cs75'
                    # record modification
                    changed = True

            # CASE 5: current is a square on the same side as its predecessor
            elif shapes[indexvec[i]][0] == 's' and shapes[indexvec[i]][1] == shapes[indexvec[i-1]][1]:
                # after a cst, the square is flipped to the opposite side (so it shares the flat patch)
                if shapes[indexvec[i-1]][0] in ('cst30', 'cst45', 'cst75'):
                    # record modification
                    changed = True
                    # A -> B
                    if shapes[indexvec[i]][1] == 'A':
                        # set B
                        shapes[indexvec[i]][1] = 'B'
                    # B -> A
                    elif shapes[indexvec[i]][1] == 'B':
                        # set A
                        shapes[indexvec[i]][1] = 'A'
                # same after an scst (its flat side faces the square)
                elif shapes[indexvec[i-1]][0] in ('scst30', 'scst45', 'scst75'):
                    # record modification
                    changed = True
                    # A -> B
                    if shapes[indexvec[i]][1] == 'A':
                        # set B
                        shapes[indexvec[i]][1] = 'B'
                    # B -> A
                    elif shapes[indexvec[i]][1] == 'B':
                        # set A
                        shapes[indexvec[i]][1] = 'A'

            # CASE 6: current is a kite or triangle on the same side as its predecessor
            elif shapes[indexvec[i]][0] in ['k', 't'] and shapes[indexvec[i]][1] == shapes[indexvec[i-1]][1]:
                # after a cst45/cst75 the kite/triangle is flipped (and a cst75 may be renamed, below)
                if shapes[indexvec[i-1]][0] in ('cst45', 'cst75'):
                    # record modification
                    changed = True
                    # a same-orientation kite (not triangle) also upgrades a cst75 predecessor
                    # to tcss75, on top of the pre-existing orientation flip below. cst45 is left as
                    # flip-only, per request (only cst75 matches the kite's own 75-degree angle).
                    if shapes[indexvec[i]][0] == 'k' and shapes[indexvec[i-1]][0] == 'cst75':
                        # rename the PREVIOUS shape (index i-1) to tcss75
                        shapes[indexvec[i-1]][0] = 'tcss75'
                    # A -> B
                    if shapes[indexvec[i]][1] == 'A':
                        # set B
                        shapes[indexvec[i]][1] = 'B'
                    # B -> A
                    elif shapes[indexvec[i]][1] == 'B':
                        # set A
                        shapes[indexvec[i]][1] = 'A'
                # after an scst45/scst75: flip as well
                elif shapes[indexvec[i-1]][0] in ('scst45', 'scst75'):
                    # record modification
                    changed = True
                    # mirror of the above -- a same-orientation kite also downgrades a scst75
                    # predecessor to cs75, on top of the pre-existing orientation flip below.
                    if shapes[indexvec[i]][0] == 'k' and shapes[indexvec[i-1]][0] == 'scst75':
                        # rename the previous shape to cs75
                        shapes[indexvec[i-1]][0] = 'cs75'
                    # A -> B
                    if shapes[indexvec[i]][1] == 'A':
                        # set B
                        shapes[indexvec[i]][1] = 'B'
                    # B -> A
                    elif shapes[indexvec[i]][1] == 'B':
                        # set A
                        shapes[indexvec[i]][1] = 'A'

            # a cst75/scst75 immediately followed by an OPPOSITE-orientation kite now shares a
            # dipole with it the same way cs75-cs75/kite-kite junctions do -- cst75 upgrades to tcss75
            # (mirroring the pre-existing kite-cst75->kite-scst75 rule above, which fires on matching
            # orientation) and scst75 downgrades to cs75 (mirroring kite-tcss75->kite-cs75). Scoped to
            # 75 degrees only (kite's own internal geometry uses a fixed 75-degree angle, so this is
            # the angle that now matches) and to kite only (not triangle), per request.
            # CASE 7: current is a kite on the OPPOSITE side of its predecessor
            elif shapes[indexvec[i]][0] == 'k' and shapes[indexvec[i]][1] != shapes[indexvec[i-1]][1]:
                # previous cst75 -> tcss75 (its bump now faces the kite)
                if shapes[indexvec[i-1]][0] == 'cst75':
                    # rename previous shape
                    shapes[indexvec[i-1]][0] = 'tcss75'
                    # record modification
                    changed = True
                # previous scst75 -> cs75
                elif shapes[indexvec[i-1]][0] == 'scst75':
                    # rename previous shape
                    shapes[indexvec[i-1]][0] = 'cs75'
                    # record modification
                    changed = True

    # indexvec = ordered list of dict keys; changed = whether the input was altered
    return indexvec, changed


# ============================================================================================================
# CHAIN CONSTRUCTION ("generate")
# generate() walks along the chain shape by shape, left to right, and draws each particle's edges as line
# segments. While doing so it records: where each patch starts/ends, which junctions are hinges (free to rotate
# in the Monte Carlo) versus rigid joints (shapes that share one continuous patch), and each patch's strength.
# _GenState is the "scratch pad" object that carries all of this bookkeeping from one shape to the next.
# ============================================================================================================
# Define a simple class whose only job is to bundle many variables together so helper functions can share them.
class _GenState:
    '''Mutable working state threaded through generate()'s per-shape step functions; mirrors
    the local variables generate() keeps inline.'''

    # __init__ runs automatically when _GenState() is created; it sets every field to its starting value.
    def __init__(self):
        # x-coordinate of the "pen": where the next shape's first (patch) edge will start
        self.xi = 0
        # y-coordinate of the pen; the chain's patch edges all lie roughly along one horizontal baseline
        self.yi = 0
        # tiny gap (µm) left between neighboring shapes so their outlines don't touch/overlap at the start
        self.deltax = 0.005
        # The geometry array: 2 rows (x and y) x many columns. Columns come in pairs (start point, end point),
        # one pair per edge. np.zeros((2, 2)) is a placeholder for the first edge, overwritten by shape 0.
        self.shape_arr = np.zeros((2, 2))
        # list of orientations ('A' = shape hangs below the baseline, 'B' = shape sits above it), one per shape
        self.sequence = []
        # number of edges in each shape (4 for a square, 3 for a triangle, 6 for convex squares...)
        self.linelist = []
        # flag (0/1) set by generate(): 1 if the NEXT shape will continue the current patch (so close it here)
        self.next_patch_track = 0
        # indices of junctions that are hinges; value i-1 means "hinge between shape i-1 and shape i"
        self.hinges = []
        # column indices in shape_arr where a rigidly-joined shape begins (used later to slide it for overlap)
        self.shape_ind = []
        # patch-start column indices in shape_arr; starts as [0] because the first edge drawn is always a patch
        self.ps_ind = [0]
        # patch-end column indices in shape_arr (paired one-to-one with ps_ind)
        self.pe_ind = []
        # {patch number: [interface angles in degrees]} -- for each rigid joint inside a patch, the direction
        # along which the two shapes may be pushed together ("overlap interface") later by vary_overlap()
        self.shift_dict = {}
        # counter: which entry of shift_dict is currently being filled
        self.patchnum = 0
        # column index of the start of the current shape's first patch edge
        self.start_ind = 0
        # column index of the start of the current shape's second patch edge (kites/convex squares have several)
        self.start2_ind = 0
        # column index of the start of the current shape's third patch edge
        self.start3_ind = 0
        # column index of the end of the current shape's first patch edge
        self.end_ind = 0
        # column index of the end of the second patch edge
        self.end2_ind = 0
        # column index of the end of the third patch edge
        self.end3_ind = 0
        # pending start indices of "extra dipoles": standalone patches that are recorded only when the main
        # patch closes (so the ps_ind/pe_ind/magvec lists stay in matching order)
        self.xtra_dip_start = []
        # pending end indices of those extra dipoles
        self.xtra_dip_end = []
        # pole strength for every patch end, in the same order as patch_arr points (2 entries per patch)
        self.magvec = []
        # pending pole strengths of the extra dipoles (flushed into magvec together with xtra_dip_start/end)
        self.xtra_mags = []
        # True when the previous shape is a cs/tcss convex square (changes the hinge rules for squares/triangles)
        self.cs_v = False
        # True when the next shape is a cs/scst convex square (computed by generate(), informational here)
        self.cs_n = False


# ------------------------------------------------------------------------------------------------------------
# PER-SHAPE STEP FUNCTIONS
# generate() calls one of these for each shape i in the chain (chosen via _STEP_FUNCS below). Each one:
#   1) decides whether the junction with the previous shape is a HINGE (a flexible joint the Monte Carlo can
#      rotate; recorded in state.hinges) or a RIGID JOINT (the two shapes share one continuous patch, so they
#      move as a single unit; recorded in shape_ind/shift_dict so their overlap can be adjusted later);
#   2) draws the shape's edges into state.shape_arr;
#   3) moves the pen (xi, yi) to where the next shape begins;
#   4) opens/closes patches (ps_ind/pe_ind) and records pole strengths (magvec).
# Rule of thumb for squares/triangles: neighbors on the SAME side of the baseline (same orientation) are joined
# by a hinge; neighbors on OPPOSITE sides share a patch rigidly -- unless the previous shape is a kite or a
# cs/tcss convex square, whose different patch geometry always gives a hinge.
# Shapes are stored in a dict like {'shape 1': [type code, orientation 'A'/'B', side length], ...}.
# ------------------------------------------------------------------------------------------------------------
# Step function for a square ('s'): i is the shape's position in the chain, indexvec maps i -> dict key.
def _step_square(state, i, shapes, indexvec):
    '''Draws ONE square (chain position i) into the shared build state and decides how it joins its neighbors.

    Every shape type has its own _step_* function; generate() picks the right one from _STEP_FUNCS. Each step:
        1) classifies the junction with the previous shape: a movable HINGE, or a rigid shared magnetic patch;
        2) draws the square's four edges into state.shape_arr (patch edge first);
        3) moves the drawing "pen" (state.xi, state.yi) to where the next shape starts;
        4) opens / closes magnetic patches and records their pole strengths in state.magvec.
    Rule of thumb: neighbors on the SAME side of the chain (same orientation letter) meet at a hinge; neighbors
    on OPPOSITE sides share one continuous patch and are rigidly locked together.
    Inputs:
        state: the _GenState object holding every array being built
        i: position of this shape in the chain (0 = first)
        shapes: the shapes dictionary
        indexvec: list of dictionary keys in chain order (from _normalize_shape_types)
    Outputs:
        none -- everything is written into `state`.'''
    # this shape's [type, orientation, length] list
    cur = shapes[indexvec[i]]
    # previous shape's entry, or None for the first shape (one-line "x if condition else y" expression)
    prev = shapes[indexvec[i-1]] if i > 0 else None
    # next shape's entry, or None for the last shape
    nxt = shapes[indexvec[i+1]] if i < len(shapes)-1 else None
    # side length of this square (µm)
    l = cur[2]
    # pole strength(s) for this shape type (squares have a single patch slot)
    mvals = _M_VAL_DICT[cur[0]]

    # junction classification only exists from the second shape on
    if i > 0:
        # same orientation as the previous shape: their patches are separate, joined by a hinge
        if cur[1] == prev[1]:
            # hinge index i-1 = junction between shape i-1 and shape i
            state.hinges.append(i-1)
        # opposite orientation, but previous is a cs/tcss convex square or a kite: still a hinge
        elif cur[1] != prev[1] and (state.cs_v or prev[0] == 'k'):
            # record that hinge
            state.hinges.append(i-1)
        # opposite orientation next to an ordinary shape: a rigid joint sharing one patch
        else:
            # current column count = index where this shape's first column will go; everything from here
            # on is the part that vary_overlap() slides to set how much the two joined shapes overlap
            state.shape_ind.append(state.shape_arr.shape[1])
            # interface angle 0°: the overlap slide for a flat square/triangle joint is purely horizontal
            state.shift_dict[state.patchnum].append(0)

    # a square has 4 edges
    state.linelist.append(4)

    # compute the 4 edges starting at the current pen position
    patch, left, bottom, right, xf = _square_segments(state.xi, state.yi, l, cur[1])
    # record this shape's orientation in the chain's sequence (e.g. ['A', 'A', 'B', ...])
    state.sequence.append(cur[1])

    # add the edges to shape_arr (patch first); i == 0 is True only for the first shape of the chain
    start_ind, end_ind = _append_segments(state, i == 0, patch, left, bottom, right)
    # first shape: its patch automatically starts at column 0 (ps_ind was initialised to [0])
    if i == 0:
        # remember where its patch edge ends
        state.end_ind = end_ind
        # pole strength for the start of the very first patch
        state.magvec.append(mvals[0])
    # later shapes: remember both ends of this shape's patch edge
    else:
        # column of the patch edge's start point
        state.start_ind = start_ind
        # column of the patch edge's end point
        state.end_ind = end_ind

    # move the pen for the next shape (not needed after the last one)
    if i < len(shapes)-1:
        # next shape sits on the other side of the baseline (a rigid joint)
        if cur[1] != nxt[1]:
            # step right past this square plus the small gap
            state.xi = xf + state.deltax
            # next shape hangs below: nudge the baseline down by the tiny gap so the two bodies start
            # slightly separated (vary_overlap() later pushes them together by a realistic amount)
            if nxt[1] == 'A':
                # shift baseline down
                state.yi -= state.deltax
            # next shape sits above: nudge the baseline up instead
            elif nxt[1] == 'B':
                # shift baseline up
                state.yi += state.deltax
        # same orientation (a hinge): just leave a small horizontal gap
        else:
            # step right past this square plus the gap
            state.xi = xf + state.deltax

    # opening a new patch at this shape's patch edge (needed whenever the junction behind it is a hinge)
    if i > 0:
        # same three hinge conditions as above (same orientation, previous is a kite, or previous is cs/tcss)
        if cur[1] == prev[1] or prev[0] == 'k' or state.cs_v:
            # start a new patch at this shape's patch-edge start point
            _start_patch(state, state.start_ind, mvals[0])

    # closing the patch here if the next junction will be a hinge
    if i < len(shapes)-1:
        # same orientation ahead -> hinge; or generate() flagged that the next shape (kite/cs) needs a fresh patch
        if cur[1] == nxt[1] or state.next_patch_track == 1:
            # end the patch at this square's patch-edge end point
            _close_patch(state, state.end_ind, [mvals[0]])

    # the last shape always closes whatever patch is still open
    if i == len(shapes)-1:
        # close the final patch of the chain
        _close_patch(state, state.end_ind, [mvals[0]])


# ------------------------------------------------------------------------------------------------------------
# PURE GEOMETRY FUNCTIONS
# Each returns the edges (as 2x2 arrays [[x_start, x_end], [y_start, y_end]]) of one particle whose patch edge
# starts at the pen position (xi, yi). Orientation 'A' draws the body below the baseline, 'B' mirrors it above.
# The first edge returned is always the magnetic patch edge that lies along the chain's baseline.
# ------------------------------------------------------------------------------------------------------------
# Square of side l; returns its 4 edges plus xf, the x where its patch edge ends (where the next shape starts).
def _square_segments(xi, yi, l, orientation):
    '''Pure geometry: the four edges of a square whose patch edge starts at the pen position (xi, yi).
    Orientation 'A' draws the square below the chain's baseline, 'B' mirrors it above.
    Inputs:
        xi, yi: where the patch edge starts (um)
        l: side length (um)
        orientation: 'A' or 'B'
    Outputs:
        patch, left, bottom, right: each a 2x2 array [[x_start, x_end], [y_start, y_end]]
        xf: x where the patch edge ends (where the next shape will start)'''
    # y of the bottom (A) or top (B) edge: one side length away from the baseline, on the chosen side
    yf = yi - l if orientation == 'A' else yi + l
    # x of the right-hand side of the square
    xf = xi + l
    # patch edge along the baseline: np.array(([x0, x1], [y0, y1])) makes a 2x2 array, column 0 = start point
    patch = np.array(([xi, xf], [yi, yi]))
    # right vertical edge
    right = np.array(([xf, xf], [yi, yf]))
    # left vertical edge
    left = np.array(([xi, xi], [yi, yf]))
    # edge opposite the patch (parallel to the baseline)
    bottom = np.array(([xi, xf], [yf, yf]))
    # order matters: patch first, so the patch occupies the shape's first two columns in shape_arr
    return patch, left, bottom, right, xf


# ------------------------------------------------------------------------------------------------------------
# Geometry bookkeeping helpers shared by all per-shape step functions.
# ------------------------------------------------------------------------------------------------------------
# *segments collects any number of extra positional arguments into a tuple (each one a 2x2 edge array).
def _append_segments(state, first, *segments):
    '''Appends `segments` onto state.shape_arr. If `first` is True, overwrites the initial
    placeholder instead of hstacking (mirrors generate()'s "if i == 0" initialization).
    Returns (start_ind, end_ind) spanning segments[0] only.'''
    # Very first edge of the whole chain: fill the 2x2 placeholder rather than adding new columns
    if first:
        # [:, :] means "every row, every column": copy the values in place into the existing array
        state.shape_arr[:, :] = segments[0]
        # no meaningful start index is needed for the first shape (patch start 0 is already in ps_ind)
        start_ind = None
        # .shape[1] is the number of columns; minus 1 gives the index of the last column (the edge's end point)
        end_ind = state.shape_arr.shape[1] - 1
    # every later edge is added to the right-hand side of the array
    else:
        # np.hstack ("horizontal stack") glues arrays side by side, adding the new edge's 2 columns at the end
        state.shape_arr = np.hstack((state.shape_arr, segments[0]))
        # the new edge's start point is now the second-to-last column
        start_ind = state.shape_arr.shape[1] - 2
        # and its end point is the last column
        end_ind = state.shape_arr.shape[1] - 1
    # If more edges were passed (e.g. the non-magnetic sides of the shape), append them all too
    if len(segments) > 1:
        # *segments[1:] unpacks the remaining edges so hstack receives them as separate arrays
        state.shape_arr = np.hstack((state.shape_arr, *segments[1:]))
    # indices of the FIRST edge only; callers use these to mark where a patch starts/ends
    return start_ind, end_ind


# Begin a new patch (magnetic strip) whose first point is column start_ind of shape_arr.
def _start_patch(state, start_ind, mag_value):
    '''Opens a new patch at start_ind, recording its magnetization.'''
    # remember where this patch begins
    state.ps_ind.append(start_ind)
    # pole strength assigned to this patch's starting end
    state.magvec.append(mag_value)


# Finish the current patch at column end_ind; may span several shapes if they are rigidly joined.
def _close_patch(state, end_ind, mag_values):
    '''Closes the current patch: records its end index, flushes any pending "extra dipole"
    segments/magnetizations, and rolls shift_dict/patchnum over if the closed patch had any
    recorded shift points.'''
    # record where this patch ends (pairs with the most recent unmatched ps_ind entry)
    state.pe_ind.append(end_ind)
    # now that the main patch is complete, add the waiting extra-dipole starts (list "+=" concatenates)
    state.ps_ind += state.xtra_dip_start
    # ...and their matching ends, keeping starts and ends aligned
    state.pe_ind += state.xtra_dip_end
    # empty the pending start list so these dipoles are not added twice
    state.xtra_dip_start = []
    # empty the pending end list as well
    state.xtra_dip_end = []
    # add the pole strength(s) for this patch's closing end
    for v in mag_values:
        # one entry per value given (normally just one)
        state.magvec.append(v)
    # then append the pending extra-dipole pole strengths, in the same order as their indices above
    state.magvec += state.xtra_mags
    # clear the pending strengths
    state.xtra_mags = []
    # If this patch contained any rigid joints (recorded overlap interface angles), start a fresh
    # shift_dict entry for the next patch; patches without joints keep reusing the same (empty) entry.
    if len(state.shift_dict[state.patchnum]) > 0:
        # move on to the next patch number
        state.patchnum += 1
        # create an empty list of interface angles for it
        state.shift_dict[state.patchnum] = []


# Step function for a triangle ('t'); same logic as the square, only the geometry differs.
def _step_triangle(state, i, shapes, indexvec):
    '''Draws ONE triangle (chain position i) into the shared build state.
    Same four jobs as _step_square (classify the junction, draw the edges, move the pen, open/close patches); the
    only differences are the triangle's geometry and the special cases where a triangle meets a convex square.
    Inputs / Outputs: same as _step_square.'''
    # this triangle's [type, orientation, length]
    cur = shapes[indexvec[i]]
    # previous shape or None
    prev = shapes[indexvec[i-1]] if i > 0 else None
    # next shape or None
    nxt = shapes[indexvec[i+1]] if i < len(shapes)-1 else None
    # triangle height (µm)
    l = cur[2]
    # pole strength(s) for a triangle patch
    mvals = _M_VAL_DICT[cur[0]]

    # classify the junction with the previous shape
    if i > 0:
        # same side of the baseline -> hinge
        if cur[1] == prev[1]:
            # record hinge between shapes i-1 and i
            state.hinges.append(i-1)
        # opposite side but previous is cs/tcss or kite -> still a hinge
        elif cur[1] != prev[1] and (state.cs_v or prev[0] == 'k'):
            # record hinge
            state.hinges.append(i-1)
        # otherwise a rigid shared-patch joint
        else:
            # where this rigidly attached shape begins in shape_arr (for overlap sliding)
            state.shape_ind.append(state.shape_arr.shape[1])
            # horizontal (0°) overlap interface
            state.shift_dict[state.patchnum].append(0)

    # a triangle has 3 edges
    state.linelist.append(3)

    # compute the triangle's edges from the current pen position
    patch, left, right, xf = _triangle_segments(state.xi, state.yi, l, cur[1])
    # record its orientation
    state.sequence.append(cur[1])

    # add the edges to shape_arr (patch edge first)
    start_ind, end_ind = _append_segments(state, i == 0, patch, left, right)
    # first shape of the chain
    if i == 0:
        # patch end column
        state.end_ind = end_ind
        # pole strength for the very first patch start
        state.magvec.append(mvals[0])
    # any later shape
    else:
        # patch start column
        state.start_ind = start_ind
        # patch end column
        state.end_ind = end_ind

    # advance the pen unless this is the last shape
    if i < len(shapes)-1:
        # next shape on the opposite side (rigid joint)
        if cur[1] != nxt[1]:
            # step right with a small gap
            state.xi = xf + state.deltax
            # next shape below: nudge baseline down
            if nxt[1] == 'A':
                # tiny downward offset
                state.yi -= state.deltax
            # next shape above: nudge baseline up
            elif nxt[1] == 'B':
                # tiny upward offset
                state.yi += state.deltax
        # same side (hinge)
        else:
            # step right with a small gap only
            state.xi = xf + state.deltax

    # possibly open a new patch at this triangle
    if i > 0:
        # junction behind is a hinge -> this triangle starts a new patch
        if cur[1] == prev[1] or prev[0] == 'k' or state.cs_v:
            # open the patch
            _start_patch(state, state.start_ind, mvals[0])

    # possibly close the patch at this triangle
    if i < len(shapes)-1:
        # next junction is a hinge, or the next shape (kite/cs) requires a new patch
        if cur[1] == nxt[1] or state.next_patch_track == 1:
            # close the patch at this triangle's patch end
            _close_patch(state, state.end_ind, [mvals[0]])

    # end of chain: close the last patch
    if i == len(shapes)-1:
        # close it
        _close_patch(state, state.end_ind, [mvals[0]])


# Equilateral-style triangle whose patch edge is on the baseline and whose apex points away from it.
def _triangle_segments(xi, yi, l, orientation):
    '''Pure geometry: the three edges of an equilateral-style triangle whose patch edge (its base) starts at
    (xi, yi) and whose apex points away from the chain baseline.
    Inputs: xi, yi (start of the base, um), l (height of the triangle, um), orientation ('A' or 'B')
    Outputs: the three edges as 2x2 arrays (patch edge first) plus xf, the x where the base ends.'''
    # here l is used as the triangle's height h (distance from patch edge to apex)
    h = l
    # x of the apex: halfway along the base. For an equilateral triangle, half the base = h / sqrt(3)
    xmid = h / np.sqrt(3) + xi
    # x where the base (patch edge) ends: full base length = 2h / sqrt(3)
    xf = h / np.sqrt(3) * 2 + xi
    # y of the apex: below the baseline for 'A', above for 'B'
    ymid = yi - h if orientation == 'A' else yi + h
    # base edge = magnetic patch
    patch = np.array(([xi, xf], [yi, yi]))
    # left side, from base start to the apex
    left = np.array(([xi, xmid], [yi, ymid]))
    # right side, from the apex back to the base end
    right = np.array(([xmid, xf], [ymid, yi]))
    # return the 3 edges (patch first) and the end x of the patch
    return patch, left, right, xf


# Step function for a kite ('k'). A kite carries TWO patches (its two roof edges l12 and l23). The first roof
# edge can continue a patch coming from the previous shape; the second can continue into the next shape.
def _step_kite(state, i, shapes, indexvec):
    '''Draws ONE kite (chain position i) into the shared build state.
    A kite carries TWO magnetic patches (one on each slanted top edge), so a kite always opens a new patch on its
    second edge and the junction rules look at both of its neighbors. A kite next to an opposite-side 75 degree
    convex square shares a patch with it, because the kite's own internal angle is also 75 degrees.
    Inputs / Outputs: same as _step_square.'''
    # this kite's [type, orientation, length]
    cur = shapes[indexvec[i]]
    # previous shape or None
    prev = shapes[indexvec[i-1]] if i > 0 else None
    # next shape or None
    nxt = shapes[indexvec[i+1]] if i < len(shapes)-1 else None
    # kite length from roof to tip (µm)
    l = cur[2]
    # two pole strengths: one per roof patch
    mvals = _M_VAL_DICT[cur[0]]

    # a kite has 4 edges
    state.linelist.append(4)

    # classify the junction with the previous shape
    if i > 0:
        # a cs75/tcss75 immediately before a kite with OPPOSITE orientation now shares a
        # dipole with it the same way opposite-orientation cs75-cs75/kite-kite pairs do (no hinge,
        # patch stays open into the kite) -- kite's own internal angle is 75 degrees, which is why
        # only the 75-degree variants (not 30/45) qualify here. tcss75 reaches this as a plain
        # tcss75-then-kite junction (no rename involved, unlike the cst75/scst75 cases).
        # cs_kite_share is a True/False flag: "previous is a 75° convex square on the opposite side".
        cs_kite_share = (prev[0] in ('cs75', 'tcss75') and cur[1] != prev[1])
        # any non-kite neighbor (except the 75° sharing case) -> hinge
        if prev[0] != 'k' and not cs_kite_share:
            # record hinge
            state.hinges.append(i-1)
        # kite next to a kite on the same side -> hinge
        elif prev[0] == 'k' and cur[1] == prev[1]:
            # record hinge
            state.hinges.append(i-1)
        # kite-kite on opposite sides, or the cs75/tcss75 sharing case -> rigid shared patch
        else:
            # column where this kite starts (the part to be slid for overlap)
            state.shape_ind.append(state.shape_arr.shape[1])
            # previous shape below the baseline: its roof edge tilts at -15°, so the overlap direction is -15°
            if prev[1] == 'A':
                # interface angle -15°
                state.shift_dict[state.patchnum].append(-15)
            # previous shape above: mirror image, +15°
            elif prev[1] == 'B':
                # interface angle +15°
                state.shift_dict[state.patchnum].append(15)

    # compute the kite's 4 edges and its width d
    l12, l23, l34, l41, d = _kite_segments(state.xi, state.yi, l, cur[1])
    state.sequence.append(cur[1])  # record this kite's real orientation ('A' or 'B') in the sequence

    # add the first roof edge (patch 1) and get its column indices
    start_ind, end_ind = _append_segments(state, i == 0, l12)
    # first shape of the chain
    if i == 0:
        # end column of patch 1
        state.end_ind = end_ind
        # pole strength for the start of the chain's first patch
        state.magvec.append(mvals[0])
    # later shapes
    else:
        # start column of patch 1
        state.start_ind = start_ind
        # end column of patch 1
        state.end_ind = end_ind

    # add the second roof edge (patch 2); first=False because shape_arr already has content
    start2_ind, end2_ind = _append_segments(state, False, l23)
    # remember where patch 2 starts
    state.start2_ind = start2_ind
    # and where it ends
    state.end2_ind = end2_ind

    # add the two long, non-magnetic edges (indices not needed)
    _append_segments(state, False, l34, l41)

    # move the pen for the next shape
    if i < len(shapes)-1:
        # next shape on the opposite side: offset the baseline slightly
        if cur[1] != nxt[1]:
            # next shape below -> baseline down a little
            if nxt[1] == 'A':
                # tiny downward offset
                state.yi -= state.deltax
            # next shape above -> baseline up a little
            elif nxt[1] == 'B':
                # tiny upward offset
                state.yi += state.deltax
        # always step right by the kite's width plus the gap
        state.xi = (state.xi + d) + state.deltax

    # open patch 1 here if the junction behind is a hinge
    if i > 0:
        # non-kite (non-sharing) neighbor -> hinge -> new patch
        if prev[0] != 'k' and not cs_kite_share:
            # open patch 1 at this kite
            _start_patch(state, state.start_ind, mvals[0])
        # kite neighbor
        elif prev[0] == 'k':
            # only a same-side kite neighbor was a hinge
            if cur[1] == prev[1]:
                # open patch 1 at this kite
                _start_patch(state, state.start_ind, mvals[0])

    # close patch 1 at the roof apex (the two roof edges are separate dipoles, meeting at an angle)
    state.pe_ind.append(state.end_ind)
    # open patch 2 at the roof apex
    state.ps_ind.append(state.start2_ind)
    # pole strength for patch 1's end
    state.magvec.append(mvals[0])
    # pole strength for patch 2's start
    state.magvec.append(mvals[1])

    # decide whether patch 2 ends here or continues into the next shape
    if i < len(shapes)-1:
        # mirror of cs_kite_share above, for the forward-looking (next-shape) boundary.
        # scst75 reaches this via the k-then-cst75(opposite) -> k-then-scst75 rename.
        # True if the next shape is a 75° convex square on the opposite side (shares this patch)
        nxt_cs_kite_share = (nxt[0] in ('cs75', 'scst75') and cur[1] != nxt[1])
        # same side ahead (hinge) or a non-kite neighbor, and not the sharing case -> close patch 2 here
        if (cur[1] == nxt[1] or nxt[0] != 'k') and not nxt_cs_kite_share:
            # close patch 2 at the end of the second roof edge
            _close_patch(state, state.end2_ind, [mvals[1]])

    # last shape: close patch 2
    if i == len(shapes)-1:
        # close it
        _close_patch(state, state.end2_ind, [mvals[1]])


# Kite: a four-sided shape with a short "roof" of two patch edges (l12, l23) meeting at a shallow apex on the
# baseline side, and two long edges (l34, l41) meeting at a far tip.
def _kite_segments(xi, yi, l, orientation):
    '''Pure geometry: the four edges of a kite whose first patch edge starts at (xi, yi).
    Inputs: xi, yi (start point, um), l (distance from the baseline to the kite's long tip, um), orientation
        ('A' or 'B')
    Outputs: the four edges as 2x2 arrays (the two short "roof" edges, which carry the patches, first) plus d, the
    kite's width along the baseline (how far to move the pen).'''
    # half-width of the kite: l * tan(30°) (np.deg2rad converts degrees to radians, which numpy trig needs)
    k = l * np.tan(np.deg2rad(30))
    # full width of the kite along the baseline
    d = 2 * k
    # height of the shallow roof apex: chosen so each roof edge meets the baseline at 15° (= 90° - 75°)
    r = k / np.tan(np.deg2rad(75))
    # orientation 'A': roof apex sits slightly above the baseline, long tip hangs a distance l below it
    if orientation == 'A':
        # first roof edge (patch 1): from the start point up to the roof apex
        l12 = np.array(([xi, xi + k], [yi, yi + r]))
        # second roof edge (patch 2): from the apex back down to the baseline
        l23 = np.array(([xi + k, xi + d], [yi + r, yi]))
        # long edge down to the far tip
        l34 = np.array(([xi + d, xi + k], [yi, yi - l]))
        # long edge back from the tip to the starting point, closing the outline
        l41 = np.array(([xi + k, xi], [yi - l, yi]))
    # orientation 'B': the same kite reflected across the baseline (all y offsets change sign)
    else:
        # mirrored first roof edge (patch 1)
        l12 = np.array(([xi, xi + k], [yi, yi - r]))
        # mirrored second roof edge (patch 2)
        l23 = np.array(([xi + k, xi + d], [yi - r, yi]))
        # mirrored long edge up to the tip
        l34 = np.array(([xi + d, xi + k], [yi, yi + l]))
        # mirrored long edge back to the start
        l41 = np.array(([xi + k, xi], [yi + l, yi]))
    # 4 edges in drawing order plus the kite's width d (how far to move the pen)
    return l12, l23, l34, l41, d


# Step function for the open convex squares cs30/cs45/cs75. Their patch side is a bump of 3 edges, so the
# shape carries 3 patches: left slanted (slot 0), flat middle (slot 1), right slanted (slot 2).
def _step_cs(state, i, shapes, indexvec):
    '''Handles cs30/cs45/cs75.'''
    # this shape's [type, orientation, length]
    cur = shapes[indexvec[i]]
    # previous shape or None
    prev = shapes[indexvec[i-1]] if i > 0 else None
    # next shape or None
    nxt = shapes[indexvec[i+1]] if i < len(shapes)-1 else None
    # side length (µm)
    l = cur[2]
    # characteristic angle (30, 45 or 75) read from the code
    a = _shape_angle(cur[0])
    # f-strings: f'cs{a}' becomes e.g. 'cs45'. Shapes whose right slanted patch can mate with this one's left patch
    same_family = (f'cs{a}', f'tcss{a}')
    # shapes whose left slanted patch can mate with this one's right patch
    other_family = (f'cs{a}', f'scst{a}')
    # three pole strengths, one per patch slot
    mvals = _M_VAL_DICT[cur[0]]

    # 6 edges in a convex square
    state.linelist.append(6)

    # a kite immediately before/after a cs75 with OPPOSITE orientation now shares a dipole
    # with it the same way opposite-orientation cs75-cs75/kite-kite pairs do (no hinge, patch
    # stays open into/out of the kite). Kite's own internal angle is 75 degrees, which is why
    # only cs75 (not cs30/cs45) qualifies here. Mirrors _step_kite's cs_kite_share.
    # flag: kite behind, on the opposite side, and this is a cs75
    prev_cs_kite_share = (i > 0 and a == 75 and prev[0] == 'k' and cur[1] != prev[1])
    # flag: kite ahead, on the opposite side, and this is a cs75
    nxt_cs_kite_share = (i < len(shapes)-1 and a == 75 and nxt[0] == 'k' and cur[1] != nxt[1])

    # classify the junction with the previous shape
    if i > 0:
        # neighbor from another family (and not the kite-sharing case) -> hinge
        if prev[0] not in same_family and not prev_cs_kite_share:
            # record hinge
            state.hinges.append(i-1)
        # same-family neighbor on the same side -> hinge
        elif prev[0] in same_family and cur[1] == prev[1]:
            # record hinge
            state.hinges.append(i-1)
        # same-family neighbor on the opposite side (or kite sharing) -> rigid joint along slanted patches
        else:
            # column where this shape begins (slid later to set overlap)
            state.shape_ind.append(state.shape_arr.shape[1])
            # slanted patches are tilted 90 - a degrees from the baseline: that is the overlap direction
            offset = 90 - a
            # previous shape below the baseline -> negative tilt
            if prev[1] == 'A':
                # interface angle -(90 - a)
                state.shift_dict[state.patchnum].append(-offset)
            # previous shape above -> positive tilt
            elif prev[1] == 'B':
                # interface angle +(90 - a)
                state.shift_dict[state.patchnum].append(offset)

    # compute the 6 edges and dimensions (open form: bump on the baseline side)
    l12, l23, l34, l45, l56, l61, n, m, d, r = _convex_square_open_segments(state.xi, state.yi, l, a, cur[1])
    # record orientation
    state.sequence.append(cur[1])

    # add the left slanted edge (patch slot 0)
    start_ind, end_ind = _append_segments(state, i == 0, l12)
    # first shape of the chain
    if i == 0:
        # end column of the left patch
        state.end_ind = end_ind
        # pole strength for the chain's first patch start
        state.magvec.append(mvals[0])
    # later shapes
    else:
        # start column of the left patch
        state.start_ind = start_ind
        # end column of the left patch
        state.end_ind = end_ind

    # add the flat middle edge (patch slot 1)
    start2_ind, end2_ind = _append_segments(state, False, l23)
    # its start column
    state.start2_ind = start2_ind
    # its end column
    state.end2_ind = end2_ind

    # add the right slanted edge (patch slot 2)
    start3_ind, end3_ind = _append_segments(state, False, l34)
    # its start column
    state.start3_ind = start3_ind
    # its end column
    state.end3_ind = end3_ind

    # add the three non-magnetic body edges
    _append_segments(state, False, l45, l56, l61)

    # move the pen for the next shape
    if i < len(shapes)-1:
        # opposite side ahead: small baseline offset
        if cur[1] != nxt[1]:
            # next below -> nudge down
            if nxt[1] == 'A':
                # tiny downward offset
                state.yi -= state.deltax
            # next above -> nudge up
            elif nxt[1] == 'B':
                # tiny upward offset
                state.yi += state.deltax
        # step right by the full bump width (2 slanted + flat) plus the gap
        state.xi = (state.xi + 2*n + d) + state.deltax

    # open the left patch here if the junction behind is a hinge
    if i > 0:
        # other-family neighbor (not kite-sharing) -> hinge
        if prev[0] not in same_family and not prev_cs_kite_share:
            # open left patch
            _start_patch(state, state.start_ind, mvals[0])
        # same-family neighbor
        elif prev[0] in same_family:
            # only a same-side neighbor was a hinge
            if cur[1] == prev[1]:
                # open left patch
                _start_patch(state, state.start_ind, mvals[0])

    # close the left patch at the bump corner
    state.pe_ind.append(state.end_ind)
    # open the middle patch
    state.ps_ind.append(state.start2_ind)
    # close the middle patch
    state.pe_ind.append(state.end2_ind)
    # open the right patch
    state.ps_ind.append(state.start3_ind)
    # pole strength: end of left patch
    state.magvec.append(mvals[0])
    # pole strength: start of middle patch
    state.magvec.append(mvals[1])
    # pole strength: end of middle patch
    state.magvec.append(mvals[1])
    # pole strength: start of right patch
    state.magvec.append(mvals[2])

    # decide whether the right patch ends here or continues into the next shape
    if i < len(shapes)-1:
        # same side ahead -> hinge -> close here
        if cur[1] == nxt[1]:
            # close the right patch
            _close_patch(state, state.end3_ind, [mvals[2]])
        # opposite side, but the next shape cannot share this slanted patch -> close here
        elif cur[1] != nxt[1] and nxt[0] not in other_family and not nxt_cs_kite_share:
            # close the right patch
            _close_patch(state, state.end3_ind, [mvals[2]])

    # last shape: close the right patch
    if i == len(shapes)-1:
        # close it
        _close_patch(state, state.end3_ind, [mvals[2]])


# ------------------------------------------------------------------------------------------------------------
# Small helper: shape codes like 'cst45' carry their characteristic angle at the end; the geometry functions
# below need that angle as a number.
# ------------------------------------------------------------------------------------------------------------
# Define a function taking a shape-type code string (leading underscore = "internal helper" by convention).
def _shape_angle(code):
    '''Parses the trailing angle (30/45/75) off a shape-type code such as 'cst45'.'''
    # re.search(r'\d+$', ...) finds the run of digits at the very end of the string ('45' in 'cst45');
    # .group() returns that matched text, and int() turns it into the number 45.
    return int(re.search(r'\d+$', code).group())


# Convex square "open" form: a square-like hexagon whose patch side is a convex bump made of three edges
# (slanted side patch, flat middle patch, slanted side patch). Used for 'cs' and 'scst' shapes.
def _convex_square_open_segments(xi, yi, l, a, orientation):
    '''Shared geometry for cs30/45/75 and scst30/45/75 (identical formulas, angle-parameterized).'''
    # length (µm) of each slanted side edge of the bump (a fixed fabrication dimension)
    z = 1.92
    # length of the flat middle edge = the nominal side length
    d = l
    # horizontal extent of each slanted edge; a is the shape's characteristic angle measured from vertical
    n = z * np.sin(np.deg2rad(a))
    # vertical extent of each slanted edge (how far the bump rises above the baseline)
    m = z * np.cos(np.deg2rad(a))
    # remaining depth of the body below the baseline, so the total height (m + r) equals l
    r = l - m
    # orientation 'A': bump points up, body hangs down
    if orientation == 'A':
        # left slanted edge rising from the baseline (side patch)
        l12 = np.array(([xi, xi + n], [yi, yi + m]))
        # flat top of the bump (middle patch)
        l23 = np.array(([xi + n, xi + n + d], [yi + m, yi + m]))
        # right slanted edge returning to the baseline (side patch)
        l34 = np.array(([xi + n + d, xi + 2*n + d], [yi + m, yi]))
        # lower-right edge going down into the body
        l45 = np.array(([xi + 2*n + d, xi + n + d], [yi, yi - r]))
        # bottom edge (opposite the bump)
        l56 = np.array(([xi + n + d, xi + n], [yi - r, yi - r]))
        # lower-left edge back up to the starting point
        l61 = np.array(([xi + n, xi], [yi - r, yi]))
    # orientation 'B': mirror image across the baseline
    else:
        # mirrored left slanted edge
        l12 = np.array(([xi, xi + n], [yi, yi - m]))
        # mirrored flat middle edge
        l23 = np.array(([xi + n, xi + n + d], [yi - m, yi - m]))
        # mirrored right slanted edge
        l34 = np.array(([xi + n + d, xi + 2*n + d], [yi - m, yi]))
        # mirrored lower-right edge
        l45 = np.array(([xi + 2*n + d, xi + n + d], [yi, yi + r]))
        # mirrored bottom edge
        l56 = np.array(([xi + n + d, xi + n], [yi + r, yi + r]))
        # mirrored lower-left edge
        l61 = np.array(([xi + n, xi], [yi + r, yi]))
    # all 6 edges plus the dimensions the caller needs to advance the pen and offset neighbors
    return l12, l23, l34, l45, l56, l61, n, m, d, r


# Step function for cst30/45/75 ("convex square, top"): flat edge on the baseline carries the main patch,
# while both slanted edges are standalone extra dipoles.
def _step_cst(state, i, shapes, indexvec):
    '''Handles cst30/cst45/cst75.'''
    # this shape's [type, orientation, length]
    cur = shapes[indexvec[i]]
    # previous shape or None
    prev = shapes[indexvec[i-1]] if i > 0 else None
    # next shape or None
    nxt = shapes[indexvec[i+1]] if i < len(shapes)-1 else None
    # side length (µm)
    l = cur[2]
    # characteristic angle
    a = _shape_angle(cur[0])
    # three pole strengths (slot 1 = flat middle patch, slots 0/2 = slanted sides)
    mvals = _M_VAL_DICT[cur[0]]

    # 6 edges
    state.linelist.append(6)

    # classify the junction with the previous shape
    if i > 0:
        # The 30-degree variant also treats a same-orientation triangle ('t') neighbor as hinge-forming;
        # 45/60-degree variants only recognize a kite ('k') neighbor.
        # A triangle -> cst30 junction is a hinge only when both are on the SAME side of the chain (same
        # orientation letter); on opposite sides they share a patch instead.
        if (prev[0] == 'k') or (a == 30 and prev[0] == 't' and cur[1] == prev[1]):
            # record hinge
            state.hinges.append(i-1)
        # every other neighbor: rigid shared flat patch
        else:
            # column where this shape starts (for overlap sliding)
            state.shape_ind.append(state.shape_arr.shape[1])
            # flat-to-flat joint -> horizontal (0°) interface
            state.shift_dict[state.patchnum].append(0)

    # compute the 6 edges (top form: flat edge on the baseline)
    l12, l23, l34, l45, l56, l61, n, m, d, r = _convex_square_top_segments(state.xi, state.yi, l, a, cur[1])
    # record orientation
    state.sequence.append(cur[1])

    # add the flat edge (main patch)
    start_ind, end_ind = _append_segments(state, i == 0, l12)
    # first shape of the chain
    if i == 0:
        # end column of the flat patch
        state.end_ind = end_ind
        # NOTE: cst45 stores this strength in xtra_mags while cst30/cst75 store it in magvec. This only changes the
        # ORDER in which strengths are listed; it is kept exactly as in the paper code.
        if a == 45:
            # cst45: queued as an extra-dipole strength (see NOTE above)
            state.xtra_mags.append(mvals[1])
        # cst30 / cst75
        else:
            # pole strength for the first patch start
            state.magvec.append(mvals[1])
    # later shapes
    else:
        # start column of the flat patch
        state.start_ind = start_ind
        # end column of the flat patch
        state.end_ind = end_ind

    # add the right slanted edge (an extra, standalone dipole)
    start23_ind, end23_ind = _append_segments(state, False, l23)
    # queue its start index
    state.xtra_dip_start.append(start23_ind)
    # queue its end index
    state.xtra_dip_end.append(end23_ind)

    # add the remaining 4 edges directly; the last one (l61) is the left slanted extra dipole
    state.shape_arr = np.hstack((state.shape_arr, l34, l45, l56, l61))
    # l61's start point is the second-to-last column -> queue as an extra-dipole start
    state.xtra_dip_start.append(state.shape_arr.shape[1] - 2)
    # its end point is the last column
    state.xtra_dip_end.append(state.shape_arr.shape[1] - 1)

    # pole strength for the right slanted dipole's start
    state.xtra_mags.append(mvals[0])
    # ... and its end
    state.xtra_mags.append(mvals[0])
    # pole strength for the left slanted dipole's start
    state.xtra_mags.append(mvals[2])
    # ... and its end
    state.xtra_mags.append(mvals[2])

    # move the pen for the next shape
    if i < len(shapes) - 1:
        # opposite side ahead -> small baseline offset
        if cur[1] != nxt[1]:
            # next below -> nudge down
            if nxt[1] == 'A':
                # tiny downward offset
                state.yi -= state.deltax
            # next above -> nudge up
            elif nxt[1] == 'B':
                # tiny upward offset
                state.yi += state.deltax
        # step right by the flat edge length plus the gap (slanted edges hang outside, below/above the baseline)
        state.xi = (state.xi + d) + state.deltax

    # open the flat patch here if the junction behind is a hinge
    if i > 0:
        # same hinge conditions as above
        if prev[0] == 'k' or (a == 30 and prev[0] == 't' and cur[1] == prev[1]):
            # open the flat patch
            _start_patch(state, state.start_ind, mvals[1])

    # close the flat patch here if the junction ahead is a hinge
    if i < len(shapes) - 1:
        # next is a kite, or (cst30 only) a same-side triangle
        if nxt[0] == 'k' or (a == 30 and nxt[0] == 't' and cur[1] == nxt[1]):
            # close the flat patch
            _close_patch(state, state.end_ind, [mvals[1]])

    # last shape: close the flat patch
    if i == len(shapes) - 1:
        # close it
        _close_patch(state, state.end_ind, [mvals[1]])


# Convex square "top" form: same hexagon but drawn starting from the flat edge, so the flat middle edge lies on
# the baseline and the slanted edges hang off its ends. Used for 'cst' and 'tcss' shapes.
def _convex_square_top_segments(xi, yi, l, a, orientation):
    '''Shared geometry for cst30/45/75 and tcss30/45/75 (identical formulas, angle-parameterized).'''
    # slanted edge length (µm), same as in the open form
    z = 1.92
    # flat edge length
    d = l
    # horizontal extent of a slanted edge
    n = z * np.sin(np.deg2rad(a))
    # vertical extent of a slanted edge
    m = z * np.cos(np.deg2rad(a))
    # remaining body depth so that m + r = l
    r = l - m
    # orientation 'A': body hangs below the baseline
    if orientation == 'A':
        # flat edge on the baseline (middle patch)
        l12 = np.array(([xi, xi + d], [yi, yi]))
        # right slanted edge going outward and down (side patch)
        l23 = np.array(([xi + d, xi + n + d], [yi, yi - m]))
        # right lower edge going in toward the bottom
        l34 = np.array(([xi + n + d, xi + d], [yi - m, yi - m - r]))
        # bottom edge
        l45 = np.array(([xi + d, xi], [yi - m - r, yi - m - r]))
        # left lower edge going outward
        l56 = np.array(([xi, xi - n], [yi - m - r, yi - m]))
        # left slanted edge back up to the start (side patch)
        l61 = np.array(([xi - n, xi], [yi - m, yi]))
    # orientation 'B': mirrored above the baseline
    else:
        # mirrored flat edge
        l12 = np.array(([xi, xi + d], [yi, yi]))
        # mirrored right slanted edge
        l23 = np.array(([xi + d, xi + n + d], [yi, yi + m]))
        # mirrored right lower edge
        l34 = np.array(([xi + n + d, xi + d], [yi + m, yi + m + r]))
        # mirrored bottom edge
        l45 = np.array(([xi + d, xi], [yi + m + r, yi + m + r]))
        # mirrored left lower edge
        l56 = np.array(([xi, xi - n], [yi + m + r, yi + m]))
        # mirrored left slanted edge
        l61 = np.array(([xi - n, xi], [yi + m, yi]))
    # 6 edges plus dimensions
    return l12, l23, l34, l45, l56, l61, n, m, d, r


# Step function for scst30/45/75 ("side-convex then square-top"): drawn with the open/bump geometry, but only
# the left slanted patch and the flat middle patch take part in shared patches; the right slanted edge is a
# standalone "extra dipole", and the flat middle patch may continue into the next shape.
def _step_scst(state, i, shapes, indexvec):
    '''Handles scst30/scst45/scst75.'''
    # this shape's [type, orientation, length]
    cur = shapes[indexvec[i]]
    # previous shape or None
    prev = shapes[indexvec[i-1]] if i > 0 else None
    # next shape or None
    nxt = shapes[indexvec[i+1]] if i < len(shapes)-1 else None
    # side length (µm)
    l = cur[2]
    # characteristic angle from the code
    a = _shape_angle(cur[0])
    # shapes whose right slanted patch can rigidly mate with this shape's left slanted patch
    same_family = (f'cs{a}', f'tcss{a}')
    # three pole strengths (left, middle, right slots)
    mvals = _M_VAL_DICT[cur[0]]

    # 6 edges
    state.linelist.append(6)

    # a kite immediately before a scst75 with OPPOSITE orientation now shares a dipole with
    # it, mirroring _step_cs's prev_cs_kite_share -- this arises from the k-then-cst75(opposite)
    # -> k-then-scst75 rename in _normalize_shape_types. Only a==75 qualifies (kite's own angle).
    # flag for that kite-sharing case
    prev_kite_share = (i > 0 and a == 75 and prev[0] == 'k' and cur[1] != prev[1])

    # classify the junction with the previous shape (same rules as _step_cs)
    if i > 0:
        # other-family neighbor (not kite-sharing) -> hinge
        if prev[0] not in same_family and not prev_kite_share:
            # record hinge
            state.hinges.append(i-1)
        # same-family neighbor on the same side -> hinge
        elif prev[0] in same_family and cur[1] == prev[1]:
            # record hinge
            state.hinges.append(i-1)
        # otherwise a rigid joint along the slanted patches
        else:
            # column where this shape starts (for overlap sliding)
            state.shape_ind.append(state.shape_arr.shape[1])
            # tilt of the slanted interface relative to the baseline
            offset = 90 - a
            # previous below -> negative tilt
            if prev[1] == 'A':
                # interface angle -(90 - a)
                state.shift_dict[state.patchnum].append(-offset)
            # previous above -> positive tilt
            elif prev[1] == 'B':
                # interface angle +(90 - a)
                state.shift_dict[state.patchnum].append(offset)

    # compute the 6 edges (open/bump form)
    l12, l23, l34, l45, l56, l61, n, m, d, r = _convex_square_open_segments(state.xi, state.yi, l, a, cur[1])
    # record orientation
    state.sequence.append(cur[1])

    # add the left slanted edge (patch slot 0)
    start_ind, end_ind = _append_segments(state, i == 0, l12)
    # first shape of the chain
    if i == 0:
        # end column of the left patch
        state.end_ind = end_ind
        # pole strength for the first patch start
        state.magvec.append(mvals[0])
    # later shapes
    else:
        # start column of the left patch
        state.start_ind = start_ind
        # end column of the left patch
        state.end_ind = end_ind

    # add the flat middle edge (patch slot 1; this is the patch that may continue into the next shape)
    start2_ind, end2_ind = _append_segments(state, False, l23)
    # its start column
    state.start2_ind = start2_ind
    # its end column
    state.end2_ind = end2_ind

    # add the right slanted edge, which is an independent dipole
    start34_ind, end34_ind = _append_segments(state, False, l34)
    # queue its start; it is written into ps_ind when the current patch closes (keeps list order consistent)
    state.xtra_dip_start.append(start34_ind)
    # queue its end likewise
    state.xtra_dip_end.append(end34_ind)

    # add the three body edges
    _append_segments(state, False, l45, l56, l61)

    # queue the extra dipole's pole strength for its start point
    state.xtra_mags.append(mvals[2])
    # and for its end point
    state.xtra_mags.append(mvals[2])

    # NOTE: the 30-degree variant treats a triangle ('t') neighbor the same as a kite ('k')
    # neighbor here; the 45/60-degree variants only special-case 'k'. (Kept as in the paper code.)
    # tuple of neighbor codes that get special y-offset handling below
    neighbor_break_codes = ('k', 't') if a == 30 else ('k',)

    # move the pen; the next shape's patch continues from the raised flat middle edge, so the baseline must
    # move by m (the bump height) as well as the tiny gap
    if i < len(shapes) - 1:
        # opposite side ahead and an ordinary neighbor
        if cur[1] != nxt[1] and nxt[0] not in neighbor_break_codes:
            # next below -> move baseline down by bump height + gap
            if nxt[1] == 'A':
                # downward offset
                state.yi -= (m + state.deltax)
            # next above -> move baseline up
            elif nxt[1] == 'B':
                # upward offset
                state.yi += (m + state.deltax)
        # neighbor is a kite (or a triangle for scst30)
        elif nxt[0] in neighbor_break_codes:
            # opposite side: same offsets as above
            if cur[1] != nxt[1]:
                # next below -> down
                if nxt[1] == 'A':
                    # downward offset
                    state.yi -= (m + state.deltax)
                # next above -> up
                elif nxt[1] == 'B':
                    # upward offset
                    state.yi += (m + state.deltax)
            # same side: offset goes the other way (back toward the bump's top)
            else:
                # next below -> move baseline UP by the bump height + gap
                if nxt[1] == 'A':
                    # upward offset
                    state.yi += (m + state.deltax)
                # next above -> move baseline DOWN
                elif nxt[1] == 'B':
                    # downward offset
                    state.yi -= (m + state.deltax)
        # step right to just past the flat middle edge (one slanted width + flat length) plus the gap
        state.xi = (state.xi + n + d) + state.deltax

    # open the left patch here if the junction behind is a hinge
    if i > 0:
        # other-family neighbor (not kite-sharing) -> hinge
        if prev[0] not in same_family and not prev_kite_share:
            # open left patch
            _start_patch(state, state.start_ind, mvals[0])
        # same-family neighbor
        elif prev[0] in same_family:
            # only a same-side neighbor was a hinge
            if cur[1] == prev[1]:
                # open left patch
                _start_patch(state, state.start_ind, mvals[0])

    # close the left patch at its corner
    state.pe_ind.append(state.end_ind)
    # open the middle patch
    state.ps_ind.append(state.start2_ind)
    # pole strength: end of the left patch
    state.magvec.append(mvals[0])
    # pole strength: start of the middle patch
    state.magvec.append(mvals[1])

    # usually the middle patch continues into the next shape; close it only in special cases
    if i < len(shapes) - 1:
        # next is a kite -> close here
        if nxt[0] == 'k':
            # close the middle patch
            _close_patch(state, state.end2_ind, [mvals[1]])
        # scst30 followed by a same-side triangle -> close here
        elif a == 30 and nxt[0] == 't' and cur[1] == nxt[1]:
            # close the middle patch
            _close_patch(state, state.end2_ind, [mvals[1]])

    # last shape: close the middle patch
    if i == len(shapes) - 1:
        # close it
        _close_patch(state, state.end2_ind, [mvals[1]])


# Step function for tcss30/45/75 ("top-convex then side"): top-form geometry whose flat patch continues from the
# previous shape, while its right slanted edge starts a patch that can continue into the next shape.
def _step_tcss(state, i, shapes, indexvec):
    '''Handles tcss30/tcss45/tcss75.'''
    # this shape's [type, orientation, length]
    cur = shapes[indexvec[i]]
    # previous shape or None
    prev = shapes[indexvec[i-1]] if i > 0 else None
    # next shape or None
    nxt = shapes[indexvec[i+1]] if i < len(shapes)-1 else None
    # side length (µm)
    l = cur[2]
    # characteristic angle
    a = _shape_angle(cur[0])
    # shapes whose left slanted patch can mate with this shape's right slanted patch
    other_family = (f'cs{a}', f'scst{a}')
    # three pole strengths
    mvals = _M_VAL_DICT[cur[0]]

    # 6 edges
    state.linelist.append(6)

    # classify the junction with the previous shape
    if i > 0:
        # kite neighbor -> hinge
        if prev[0] == 'k':
            # record hinge
            state.hinges.append(i-1)
        # tcss30 with a same-side triangle neighbor -> hinge
        elif a == 30 and prev[0] == 't' and cur[1] == prev[1]:
            # record hinge
            state.hinges.append(i-1)
        # otherwise a rigid flat-to-flat joint
        else:
            # column where this shape starts (for overlap sliding)
            state.shape_ind.append(state.shape_arr.shape[1])
            # horizontal interface
            state.shift_dict[state.patchnum].append(0)

    # compute the 6 edges (top form)
    l12, l23, l34, l45, l56, l61, n, m, d, r = _convex_square_top_segments(state.xi, state.yi, l, a, cur[1])
    # record orientation
    state.sequence.append(cur[1])

    # add the flat edge (patch slot 1)
    start_ind, end_ind = _append_segments(state, i == 0, l12)
    # first shape of the chain
    if i == 0:
        # end column of the flat patch
        state.end_ind = end_ind
        # pole strength for the first patch start
        state.magvec.append(mvals[1])
    # later shapes
    else:
        # start column of the flat patch
        state.start_ind = start_ind
        # end column of the flat patch
        state.end_ind = end_ind

    # add the right slanted edge (patch slot 2; may continue into the next shape)
    start2_ind, end2_ind = _append_segments(state, False, l23)
    # its start column
    state.start2_ind = start2_ind
    # its end column
    state.end2_ind = end2_ind

    # add the remaining 4 edges; the last (l61, left slanted) is a standalone extra dipole
    state.shape_arr = np.hstack((state.shape_arr, l34, l45, l56, l61))
    # queue l61's start column
    state.xtra_dip_start.append(state.shape_arr.shape[1] - 2)
    # queue l61's end column
    state.xtra_dip_end.append(state.shape_arr.shape[1] - 1)

    # pole strength for the extra dipole's start
    state.xtra_mags.append(mvals[2])
    # ... and its end
    state.xtra_mags.append(mvals[2])

    # move the baseline to the end of the right slanted edge, where the next shape's patch will attach
    if i < len(shapes) - 1:
        # body below: slanted edge ends m below the baseline
        if cur[1] == 'A':
            # move baseline down by m
            state.yi -= m
        # body above: slanted edge ends m above
        elif cur[1] == 'B':
            # move baseline up by m
            state.yi += m

        # then add the small separation gap, away from the next shape's body
        if nxt[1] == 'A':
            # next below -> gap upward
            state.yi += state.deltax
        # next above -> gap downward
        elif nxt[1] == 'B':
            # gap downward
            state.yi -= state.deltax

    # step right past the flat edge and the right slanted edge, plus the gap (runs even for the last shape; harmless)
    state.xi = (state.xi + n + d) + state.deltax

    # open the flat patch here if the junction behind is a hinge
    if i > 0:
        # kite neighbor -> hinge
        if prev[0] == 'k':
            # open the flat patch
            _start_patch(state, state.start_ind, mvals[1])
        # tcss30 with a same-side triangle -> hinge
        elif a == 30 and prev[0] == 't' and prev[1] == cur[1]:
            # open the flat patch
            _start_patch(state, state.start_ind, mvals[1])

    # close the flat patch at its corner
    state.pe_ind.append(state.end_ind)
    # open the right slanted patch
    state.ps_ind.append(state.start2_ind)
    # pole strength: end of the flat patch
    state.magvec.append(mvals[1])
    # pole strength: start of the slanted patch
    state.magvec.append(mvals[2])

    # decide whether the slanted patch ends here or continues into the next shape
    if i < len(shapes) - 1:
        # a tcss75 immediately before an OPPOSITE-orientation kite shares a dipole with it
        # (patch stays open into the kite), mirroring _step_cs's nxt_cs_kite_share. Only a==75
        # qualifies (kite's own internal angle).
        # flag for that kite-sharing case
        nxt_tcss_kite_share = (a == 75 and nxt[0] == 'k' and cur[1] != nxt[1])
        # same side ahead -> hinge -> close here
        if cur[1] == nxt[1]:
            # close the slanted patch
            _close_patch(state, state.end2_ind, [mvals[2]])
        # opposite side but the next shape can't share this slanted patch -> close here
        elif cur[1] != nxt[1] and nxt[0] not in other_family and not nxt_tcss_kite_share:
            # close the slanted patch
            _close_patch(state, state.end2_ind, [mvals[2]])

    # last shape: close the slanted patch
    if i == len(shapes) - 1:
        # close it
        _close_patch(state, state.end2_ind, [mvals[2]])


# =====================================================================================================
# shapeplots: draw a structure with matplotlib.
# Pipeline role: visual check of any configuration (flat, mid-simulation, or final fold). Each shape outline
# is drawn in black; either the patches are drawn as thick black lines or (if mag_vecs is given) each patch
# is drawn as a red arrow showing its magnetization direction.
# =====================================================================================================
def shapeplots(shape_arr, linelist, blocking = False, title = '', show = True, bounds = '', mag_vecs = [], figsize = (4,3)):
    '''Plots all of the shapes in 2D space
    Inputs:
        shape_arr: 2x(2n*s) array of x and y points that describe the lines enclosing each shape. n is number of shapes. s is number of sides on that shape
        linelist:List of integers describing the number of sides in each shape
        blocking: (optional) boolean describes if plot appearing blocks further code or not
        title: (optional) string title of plot
        bounds: (optional) list of x and y bounds for the plot [xmin xmax ymin ymax]
        mag_vecs: (optinal) use patch_arr as the input for this to plot the magnetic vectors over the patches'''


    plt.figure(figsize = figsize) #Open a new matplotlib figure window; figsize = (width, height) in inches
    shape_start = 0 #Column index in shape_arr where the current shape's edges start
    shape_end = 0 #Column index in shape_arr where the current shape's edges end (exclusive)
    # Determine original data extent (the bounding box of all points), used to scale arrow heads below.
    # shape_arr[0] is the whole first row (all x values); shape_arr[1] is all y values.
    xmin0 = np.min(shape_arr[0])  # smallest x coordinate in the structure
    xmax0 = np.max(shape_arr[0])  # largest x coordinate
    ymin0 = np.min(shape_arr[1])  # smallest y coordinate
    ymax0 = np.max(shape_arr[1])  # largest y coordinate

    orig_width = xmax0 - xmin0  # horizontal size of the structure
    orig_height = ymax0 - ymin0  # vertical size of the structure

    # Determine displayed extent: either the user-supplied axis limits or the structure's own size
    if bounds != '':  # user passed explicit axis limits
        xmin, xmax, ymin, ymax = bounds  # unpack the 4-element list [xmin, xmax, ymin, ymax]
        plot_width = xmax - xmin  # width of the displayed window
        plot_height = ymax - ymin  # height of the displayed window
    else:  # no bounds given: the plot just fits the data
        plot_width = orig_width  # displayed width = data width
        plot_height = orig_height  # displayed height = data height

    for i in range(len(linelist)): #for each shape in the chain
        shape_end += linelist[i]*2 #Each edge is stored as 2 points (start, end), so the shape spans 2*(number of sides) columns
        # plt.plot(x_values, y_values, 'k') draws connected line segments in black ('k'). shape_arr[0, a:b] is
        # "row 0 (x), columns a to b-1" -- i.e. just this shape's x values; same for row 1 (y).
        plt.plot(shape_arr[0,shape_start:shape_end],shape_arr[1,shape_start:shape_end],'k')
        # The first edge of every shape is its magnetic patch edge. shape_arr[:, k] is a 1-D (x, y) point and
        # [:, None] turns it into a 2x1 column; hstack joins the two columns into a 2x2 array [start, end].
        patch = np.hstack((shape_arr[:,shape_start][:,None],shape_arr[:,shape_start+1][:,None]))
        if len(mag_vecs) == 0: #if magnetization arrows are NOT requested...
           plt.plot(patch[0,:],patch[1,:],'k',linewidth = 5) #...draw the patch as a thick black line instead
        shape_start = shape_end #The next shape starts where this one ended

    if len(mag_vecs) != 0: #If plotting magnetization vectors is desired
        #Plot each magnetization vector as an arrow. scale shrinks the arrow head when the user zoomed out
        # (bounds bigger than the data) so heads stay proportionate.
        scale = min(plot_width / orig_width, plot_height / orig_height)
        # mag_vecs (normally patch_arr) stores points in pairs (start, end), so step through columns 2 at a time;
        # np.shape(mag_vecs)[1] is the number of columns
        for i in range(0,np.shape(mag_vecs)[1],2):
            # plt.arrow(x, y, dx, dy, ...) draws an arrow from (x, y) to (x+dx, y+dy): here from patch start to
            # patch end, in red, with the head counted inside the length
            plt.arrow(mag_vecs[0,i],mag_vecs[1,i],mag_vecs[0,i+1]-mag_vecs[0,i],mag_vecs[1,i+1]-mag_vecs[1,i], color = 'r', linewidth = 3, head_width = 1*scale, length_includes_head = True)

    plt.axis('square') #Equal scaling on x and y so squares look square (no distortion)
    if title != '': #Add title if desired
        plt.title(title)  # text shown above the plot
    if bounds != '': #Apply user axis limits if desired
        plt.axis(bounds)  # set [xmin, xmax, ymin, ymax]
    if show == True: #Display the figure now (otherwise caller can keep drawing on it)
        plt.show(block = blocking) #Show plot; block=True pauses the script until the window is closed


# =====================================================================================================
# vary_overlap: add realistic random variation to how much neighboring shapes overlap.
# Pipeline role: in experiments, the magnetized patch of one particle does not end exactly at its neighbor's
# edge -- the "overlap interface" (where two shapes meet and share/abut a patch) varies from particle to
# particle. Each simulation run calls this to shift every interface by a random amount drawn from a Gaussian
# based on the measured dipole (patch) length, then rebuilds patch_arr from the shifted geometry.
# =====================================================================================================
def vary_overlap(shape_arr_init, shape_ind, patch_start_ind, patch_end_ind, changes_dict, dipole_len=9.3, dipole_len_err=0.4):
    '''
    Randomly varies the overlap between adjacent shapes by sampling overlap distances from a Gaussian distribution based on experimentally measured
    dipole lengths. The sampled overlap values are applied in the appropriate direction for each interface, and the magnetic patch coordinates are then
    reconstructed from the modified shape geometry.

    Inputs:
        shape_arr_init: 2x(2ns) array containing the x- and y-coordinates of all ine endpoints defining the shapes. n is the number of
                        shapes and s is the number of sides on each shape.
        shape_ind: List of column indices in shape_arr corresponding to locations where overlap modifications should begin.
        patch_start_ind: List of column indices in shape_arr corresponding to the starting point of each magnetic patch.
        patch_end_ind: List of column indices in shape_arr corresponding to the ending point of each magnetic patch.
        changes_dict: Dictionary whose values are lists of interface angles (in degrees). Each angle specifies the direction along which an
                      overlap modification is applied. The dictionary grouping determines which overlap changes belong to each magnetic patch.
        dipole_len: Mean magnetic dipole length reported in the literature (μm).
        dipole_len_err: Standard error in the measured dipole length (μm).

    Outputs:
        shape_arr: Modified 2x(2ns) array containing the updated shape geometry after applying randomized overlap values.
        patch_arr: 2x(2m) array containing the updated start and end coordinates of each magnetic patch reconstructed from the modified
                   shape_arr, where m is the number of magnetic domains.
    '''

    # Mean overlap implied by the measured dipole length: a nominal 10 um edge minus the dipole length, split
    # between the two ends of the patch (hence /2)
    overlap = (10 - dipole_len) / 2
    overlap_err = dipole_len_err / 2  # Standard error in the overlap distance (also split between the two ends)
    # copy.deepcopy makes a fully independent copy of the array, so the edits below never change the caller's
    # original geometry (important because the same flat structure is reused for many simulations)
    shape_arr = copy.deepcopy(shape_arr_init)

    # Total number of overlap modifications: count the angles in every list stored in changes_dict
    total_changes = np.sum([len(changes_dict[key]) for key in changes_dict])
    if total_changes > 0:  # only do the random shifting if the structure actually has interfaces to shift
        # Flatten all angle lists into one array (nested list comprehension: for each key, for each angle) and
        # convert degrees -> radians for use with cos/sin
        change_angles = np.deg2rad(np.array([angle for key in changes_dict for angle in changes_dict[key]]))

        overlap_val = []  # Store randomly generated overlap distances (one per interface)

        # Continue sampling until enough non-negative overlap values have been obtained (a negative overlap
        # would be unphysical -- a gap where the shapes should touch -- so those draws are thrown away)
        while len(overlap_val) < total_changes:
            # Draw however many values are still missing from a normal distribution (mean overlap, std overlap_err)
            values = np.random.normal(overlap, overlap_err, total_changes - len(overlap_val))
            overlap_val.extend([val for val in values if val >= 0])  # keep only the non-negative draws

        overlap_vec = np.zeros((2, total_changes))  # x- and y-components of each overlap shift (one column each)

        # Apply each overlap modification to all downstream geometry
        for i in range(total_changes):  # for every interface
            # Turn the scalar overlap distance into a 2-D displacement along the interface direction
            overlap_vec[:, i] = [overlap_val[i] * np.cos(change_angles[i]), overlap_val[i] * np.sin(change_angles[i])]
            # shape_arr[:, k:] selects ALL points from column k to the end, i.e. every shape after this interface.
            # Subtracting the 2x1 column overlap_vec[:, i:i+1] shifts all of them together ("broadcasting":
            # numpy repeats the single column across every selected column), sliding the rest of the chain in.
            shape_arr[:, shape_ind[i]:] -= overlap_vec[:, i:i+1]

        patch_arr = np.array(([], []))  # Initialize an empty 2 x 0 reconstructed patch array

        # Rebuild the patch array from the updated shape geometry (patches move with the shapes they sit on)
        for i in range(len(patch_start_ind)):  # for every magnetic patch
            # Append the patch start point as a 2x1 column (slice a:a+1 keeps it 2-D; hstack adds it on the right)
            patch_arr = np.hstack((patch_arr, shape_arr[:, patch_start_ind[i]:patch_start_ind[i] + 1]))
            # Append the patch end point as the next column
            patch_arr = np.hstack((patch_arr, shape_arr[:, patch_end_ind[i]:patch_end_ind[i] + 1]))

        return shape_arr, patch_arr  # shifted geometry and its matching patch coordinates

    else:  # no interfaces to vary: geometry stays as it was
        patch_arr = np.array(([], []))  # Initialize an empty 2 x 0 reconstructed patch array

        # Rebuild the patch array from the (unchanged) shape geometry
        for i in range(len(patch_start_ind)):  # for every magnetic patch
            # Append the patch start point as a column
            patch_arr = np.hstack((patch_arr, shape_arr[:, patch_start_ind[i]:patch_start_ind[i] + 1]))
            # Append the patch end point as a column
            patch_arr = np.hstack((patch_arr, shape_arr[:, patch_end_ind[i]:patch_end_ind[i] + 1]))

        return shape_arr, patch_arr  # unchanged geometry (copied) and its patch coordinates


# =====================================================================================================
# vary_specific_overlap: same as vary_overlap, but with overlap distances chosen by the user instead of drawn
# at random. Useful for testing how a particular overlap affects folding, or for parameter fitting.
# =====================================================================================================
def vary_specific_overlap(shape_arr_init, shape_ind, patch_start_ind, patch_end_ind, changes_dict, overlap_val):
    '''
    Applies a user-specified overlap value at each interface between adjacent
    shapes. The overlap values are applied in the appropriate direction for
    each interface, and the magnetic patch coordinates are then reconstructed
    from the modified shape geometry.

    Inputs:
        shape_arr_init: 2x(2ns) array containing the x- and y-coordinates of all
                        line endpoints defining the shapes. n is the number of
                        shapes and s is the number of sides on each shape.
        shape_ind: List of column indices in shape_arr corresponding to locations
                   where overlap modifications should begin.
        patch_start_ind: List of column indices in shape_arr corresponding to the
                         starting point of each magnetic patch.
        patch_end_ind: List of column indices in shape_arr corresponding to the
                       ending point of each magnetic patch.
        changes_dict: Dictionary whose values are lists of interface angles (in
                      degrees). Each angle specifies the direction along which an
                      overlap modification is applied. The dictionary grouping
                      determines which overlap changes belong to each magnetic
                      patch.
        overlap_val: List or array containing the overlap distance to apply at
                     each interface. The length must equal the total number of
                     interface changes described by changes_dict.

    Outputs:
        shape_arr: Modified 2x(2ns) array containing the updated shape geometry
                   after applying the specified overlap values.
        patch_arr: 2x(2m) array containing the updated start and end coordinates
                   of each magnetic patch reconstructed from the modified
                   shape_arr, where m is the number of magnetic domains.
    '''

    shape_arr = copy.deepcopy(shape_arr_init)  # Work on an independent copy so the caller's geometry is untouched

    # Determine the total number of overlap modifications (sum of list lengths in changes_dict)
    total_changes = np.sum([len(changes_dict[key]) for key in changes_dict])
    if total_changes > 0:  # only shift if there are interfaces
        # Flatten all interface angles into one array, converted from degrees to radians
        change_angles = np.deg2rad(np.array([angle for key in changes_dict for angle in changes_dict[key]]))

        overlap_vec = np.zeros((2, total_changes))  # Store the x- and y-components of each overlap shift

        # Apply each specified overlap modification to all downstream geometry
        for i in range(total_changes):  # for every interface
            # Displacement vector = given overlap distance along the interface direction
            overlap_vec[:, i] = [overlap_val[i] * np.cos(change_angles[i]), overlap_val[i] * np.sin(change_angles[i])]
            # Shift every point from this interface to the end of the chain by that vector (broadcast 2x1 column)
            shape_arr[:, shape_ind[i]:] -= overlap_vec[:, i:i+1]

        patch_arr = np.array(([], []))  # Initialize the (empty, 2 x 0) reconstructed patch array

        # Rebuild the patch array from the updated shape geometry
        for i in range(len(patch_start_ind)):  # for every magnetic patch
            # Append the patch start point as a 2x1 column
            patch_arr = np.hstack((patch_arr, shape_arr[:, patch_start_ind[i]:patch_start_ind[i] + 1]))
            # Append the patch end point as a 2x1 column
            patch_arr = np.hstack((patch_arr, shape_arr[:, patch_end_ind[i]:patch_end_ind[i] + 1]))

        return shape_arr, patch_arr  # shifted geometry and matching patches

    else:  # nothing to shift
        patch_arr = np.array(([], []))  # Initialize the (empty, 2 x 0) reconstructed patch array
        # Rebuild the patch array from the (unchanged) shape geometry
        for i in range(len(patch_start_ind)):  # for every magnetic patch
            # Append the patch start point as a column
            patch_arr = np.hstack((patch_arr, shape_arr[:, patch_start_ind[i]:patch_start_ind[i] + 1]))
            # Append the patch end point as a column
            patch_arr = np.hstack((patch_arr, shape_arr[:, patch_end_ind[i]:patch_end_ind[i] + 1]))

        return shape_arr, patch_arr  # unchanged geometry and its patches


# =====================================================================================================
# Overlap (collision) detection with the shapely geometry library.
# Idea: draw ALL edges of all shapes as one big set of lines and ask shapely how many closed regions
# (polygons) those lines enclose. If no shapes overlap, you get exactly one polygon per shape. If two shapes
# overlap, their crossing edges cut out extra little regions, so the polygon count goes UP. count_shapes
# measures the reference count once (on the flat, non-overlapping structure); check_overlap compares later.
# =====================================================================================================
def count_shapes(shape_arr):
    '''This functions uses the shapely library to count the number of shapes in a structure
    Inputs:
        shape_arr: 2x(2n*s) array of x and y points that describe the lines enclosing each shape. n is number of shapes. s is number of sides on that shape
    Outputs:
        polycount: number of shapes counted
    '''

    # shape_arr.T transposes the 2xN array to Nx2 (one (x, y) row per point), the format shapely expects.
    # sp.LineString joins the points into one long polyline; sp.unary_union splits it at every crossing/touching
    # point into a clean network of segments; polygonize finds every closed region in that network.
    polygons = list(polygonize(sp.unary_union(sp.LineString(shape_arr.T)))) #Turn all the points into shapely polygons
    polycount = len(polygons) #The number of enclosed regions found = reference number of shapes

    return polycount  # stored and passed to check_overlap as the "no overlap" reference count


# Collision test used on every Monte Carlo trial: returns True if the trial structure has shapes overlapping.
def check_overlap(shape_arr, polycount):
    '''This function checks if any structures overlap each other
    Inputs:
        shape_arr: 2x(2n*s) array of x and y points that describe the lines enclosing each shape. n is number of shapes. s is number of sides on that shape
        sequence: List of strings describing the orientation of each shape
                  Example: ['A','B','B','A']
    Outputs:
        Boolean value
            True for overlap
            False for no overlap
    '''

    #use shapely library to create a LineString object. This object can be turned into a unary_union which can be
    # turned into separate polygons using shapely.ops polygonize (same recipe as count_shapes)
    polygons = list(polygonize(sp.unary_union(sp.LineString(shape_arr.T)))) #Create list of shapely polygons

    if len(polygons)!= polycount: #If the number of enclosed regions differs from the reference count, the shapes must be overlapping
        return True #Overlap -> the Monte Carlo will reject this trial move as physically impossible
    else:  # same number of regions as the reference structure
        return False #No overlap -> the trial move is geometrically allowed


# ------------------------------------------------------------------------------------------------------------
# PIPELINE ROLE: unit conversion for the magnetic model. Experiments give each patch's total magnetic moment m
# (A·m^2). The finite-strip energy model below instead needs the "pole strength" q (A·m): the amount of
# magnetic "charge" sitting on each end of a patch. For a uniform strip m = q * L, so q = m / L. This function
# finds L for every patch "slot" of every shape code by actually building the shape with generate().
# ------------------------------------------------------------------------------------------------------------
# def: takes {shape code: [moments]} and the particle side length used when the moments were measured.
def _pole_strengths_from_moments(moment_dict, length=10):
    '''Converts measured patch moments (A·m^2) into magnetic pole strengths (A·m) with q = m / L, where L is that
    patch's length in generate()'s geometry for a single shape of side `length` (µm). A uniformly magnetized strip
    has pole strength q = Ms * (cross-sectional area), independent of its length, so q is what the energy functions
    need at each patch end. Patch lengths are read from generate() itself: each slot of a shape's entry is tagged
    with a unique value, one shape is generated, and magvec reveals which drawn patch came from which slot.
    Inputs:
        moment_dict: {shape code: [moment of each patch slot (A·m^2)]}, e.g. _PATCH_MOMENT_DICT
        length: side length (µm) of the particles the moments were measured on
    Outputs:
        q_dict: {shape code: [pole strength of each patch slot (A·m)]}, same layout as moment_dict
    '''
    # `global` lets this function temporarily overwrite the module-level _M_VAL_DICT, which generate() reads to
    # decide the value it stores for each patch (in magvec). We hijack it to "label" patches with slot numbers.
    global _M_VAL_DICT
    # Remember the original dictionary so it can be restored afterwards no matter what happens.
    saved = _M_VAL_DICT
    q_dict = {}  # result: shape code -> list of pole strengths, one per patch slot
    # try/finally: the `finally` block below always runs (even on an error), guaranteeing _M_VAL_DICT is restored.
    try:
        # Loop over every shape type (e.g. 's', 't', 'k', 'cs30') and its list of measured slot moments.
        for code, moments in moment_dict.items():
            # Build a copy of the saved dict ({**saved, ...} unpacks it) but replace this code's values with tags
            # 1.0, 2.0, 3.0... so each patch generate() draws carries the number of the slot it came from.
            _M_VAL_DICT = {**saved, code: [float(slot + 1) for slot in range(len(moments))]}  # tag each slot with a unique value
            # Generate a structure containing just ONE particle of this shape (orientation 'A', side `length`).
            out = generate({'shape 1': [code, 'A', length]})
            # generate() returns a 13-item tuple; item 4 is patch_arr (patch endpoints) and item 12 is magvec.
            patch_arr, magvec = out[4], out[12]
            # patch_arr columns alternate start, end, start, end... ; [:, 1::2] takes every end column (all rows)
            # and [:, 0::2] every start column. Their difference is each patch's vector; its norm (axis=0 means
            # per column) is the patch length in µm, and *1e-6 converts it to metres.
            patch_lengths = np.linalg.norm(patch_arr[:, 1::2] - patch_arr[:, 0::2], axis=0) * 1e-6  # m
            # One length per slot, initially 0 meaning "not found yet".
            slot_lengths = np.zeros(len(moments))
            # magvec holds two entries per patch; every other entry ([0::2]) is the tag we planted. zip pairs each
            # tag with the matching patch's length.
            for tag, patch_length in zip(magvec[0::2], patch_lengths):
                # Tag 1.0 means slot 0, etc.; round() guards against tiny floating-point drift before int().
                slot_lengths[int(round(tag)) - 1] = patch_length
            # np.flatnonzero(mask) returns the indices where the boolean mask is True -> slots still of length 0.
            for slot in np.flatnonzero(slot_lengths == 0):  # a slot generate() never draws for a lone shape (e.g. tcss slot 0)
                # Look for a drawn slot whose moment is numerically equal (np.isclose with a tight relative
                # tolerance) -- such a patch is a mirror twin, so it must have the same length.
                same = [k for k in np.flatnonzero(slot_lengths > 0) if np.isclose(moments[k], moments[slot], rtol=1e-9, atol=0)]
                if not same:  # no drawn patch with the same moment to borrow a length from
                    # Fail loudly: dividing by a zero length would silently give an infinite pole strength.
                    raise ValueError(f'could not find a patch length for slot {slot} of {code!r}')
                slot_lengths[slot] = slot_lengths[same[0]]  # equal moments here are the two mirror-image side patches
            # Pole strength q = m / L for every slot (moment in A·m^2 divided by length in m gives A·m).
            q_dict[code] = [m / L for m, L in zip(moments, slot_lengths)]
    # finally: runs whether the loop succeeded or raised, so the global is never left holding the slot tags.
    finally:
        _M_VAL_DICT = saved  # restore the real dictionary
    return q_dict  # {shape code: [pole strength per slot (A·m)]}


# ------------------------------------------------------------------------------------------------------------
# Dispatch table: maps each shape-type code to the step function that draws it. generate() looks up
# _STEP_FUNCS[code] and calls it, which avoids a long if/elif chain. Functions are objects in Python, so they
# can be stored as dictionary values. All angle variants of a family share one function (the angle is parsed
# from the code inside it).
# ------------------------------------------------------------------------------------------------------------
_STEP_FUNCS = {
    's': _step_square, 't': _step_triangle, 'k': _step_kite,
    'cs30': _step_cs, 'cs45': _step_cs, 'cs75': _step_cs,
    'cst30': _step_cst, 'cst45': _step_cst, 'cst75': _step_cst,
    'scst30': _step_scst, 'scst45': _step_scst, 'scst75': _step_scst,
    'tcss30': _step_tcss, 'tcss45': _step_tcss, 'tcss75': _step_tcss,
}


# Run the conversion once at import time: from here on _M_VAL_DICT holds pole strengths (A·m), which is what
# generate() will put in magvec and what the strip energy functions below expect.
_M_VAL_DICT = _pole_strengths_from_moments(_PATCH_MOMENT_DICT)


##################################################################################################################
# STAGE 2 -- MOVE ONE HINGE
##################################################################################################################
# Folding = rotating everything on one side of a hinge. The recipe is: shift the structure so the hinge sits at
# the origin (translate_to_origin), rotate every point to the right of the hinge with a 2x2 rotation matrix
# (rotate), and shift the structure back (translate_back). rotate_once() does all three in one call.
##################################################################################################################


# =====================================================================================================
# Hinge rotation = translate -> rotate -> translate back.
# Rotating about a hinge is easiest if that hinge sits at the origin (0, 0): then a plain rotation matrix
# rotates points around it. So we (1) shift the whole structure so the hinge point is at the origin,
# (2) rotate every point downstream of the hinge, (3) shift back to the reference position.
# =====================================================================================================
def translate_to_origin(patch_arr_init, shape_arr_init, linelist, hingechoice, sym = False):
    '''function translates first point of shape to the right of the hinge to the origin. Necessary for simple rotation
    Inputs:
        patch_arr: 2x(2n) array of x and y points that describe the lines of the magnetic patch. n is number of shapes
        shape_arr: 2x(2n*s) array of x and y points that describe the lines enclosing each shape. n is number of shapes. s is number of sides on that shape
        linelist: List of integers describing the number of sides in each shape
        hingechoice: Chosen hinge to revolve around
        sym: (optional) Boolean indicating whether or not the translation is for the symmetry function
    Outputs:
        new_line_arr: translated line_arr
        new_shape_arr: translated shape_arr
    '''
    #Create a deepcopy of both arrays (necessary to prevent modifying original when performing trial runs in Monte Carlo)
    patch_arr = copy.deepcopy(patch_arr_init)  # independent copy of the patch points
    shape_arr = copy.deepcopy(shape_arr_init)  # independent copy of the shape edge points
    #If the change is not for the symmetry function (the normal case during Monte Carlo)
    if sym == False:
        # Column index of the first point of the shape just after the hinge: add up the side counts of shapes
        # 0..hingechoice and multiply by 2 (two stored points per side)
        index = sum(linelist[i] for i in range(hingechoice+1))*2
        # Translation vector = that point's (x, y), stored as a 2x1 column so it can be subtracted from all columns
        xy_trans = np.array(([shape_arr[0,index]],[shape_arr[1,index]])) #Determine how far to translate each shape in order to place first point
                                                                                           #past hinge on the origin
    else: #if the change is for the symmetry function
        index = sum(linelist[i] for i in range(hingechoice+1))*2-7 #only change is that the index is now before the hinge rather than after
        # Same idea: the 2x1 column holding that point's coordinates
        xy_trans = np.array(([shape_arr[0,index]],[shape_arr[1,index]])) #Determine how far to translate each shape in order to place first point
                                                                                           #past hinge on the origin
    patch_arr -= xy_trans #translate patch_arr (broadcasting subtracts the column from every point)
    shape_arr -= xy_trans #translate shape_arr the same way, so the hinge point is now at (0, 0)

    return patch_arr,shape_arr  # both arrays shifted so the chosen hinge sits at the origin


# Core rotation step: given a structure already translated so the hinge is at the origin, rotate every point
# downstream of the hinge by `angle` degrees and update that hinge's recorded angle in hinge_vec.
def rotate(shape_arr_init, patch_start_ind, patch_end_ind, linelist, hinge_vec_init, hingechoice, hinges, angle):
    '''This function rotates a structure. All points to the right of the origin are rotated by multiplying by the rotation matrix
    Inputs:
        patch_arr: 2x(2n) array of x and y points that describe the lines of the magnetic patch. n is number of shapes
        shape_arr: 2x(2n*s) array of x and y points that describe the lines enclosing each shape. n is number of shapes. s is number of sides on that shape
        linelist: List of integers describing the number of sides in each shape
        hinge_vec: Vector of hinge angles. Interdipolar angle between each shape
        hingechoice: integer chosen hinge about which to revolve
        hinges: all hinges capable of rotating
        angle: float chosen angle by which to revolve
    #Outputs:
        new patch-arr: rotated line_arr
        new_shape_arr: rotated shape_arr
        new_hinge_vec: rotated hinge_vec
    '''
    hinge_vec = copy.deepcopy(hinge_vec_init)  # independent copy of the hinge angles
    shape_arr = copy.deepcopy(shape_arr_init)  # independent copy of the geometry (assumed already translated)
    #Create deep copies of the arrays to be modified (necessary to prevent modifying original when performing trial runs in Monte Carlo)
    hinge_vec[hingechoice] += angle #Record the new hinge angle (degrees) by adding the rotation

    angle = angle*np.pi/180 #convert angle from degrees to radians for cos/sin
    #Rotation matrix: [cos -sin]
    #                 [sin  cos]
    # Multiplying a column vector (x, y) by this matrix rotates it counter-clockwise about the origin by `angle`
    rotation_matrix =np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]]) #Build the rotation matrix for that angle
    # np.nonzero(hinges == hingechoice)[0][0] finds the position of hingechoice inside the hinges array
    # (hinges == hingechoice is a boolean mask; nonzero returns where it is True). NOTE: `index` is not used below.
    index = (np.nonzero(hinges == hingechoice)[0][0])*2 + 2
    #rotate shape array using matrix multiplication (np.matmul: 2x2 matrix times 2xN points = 2xN rotated points).
    # Only columns from the first point after the hinge to the end are rotated (everything downstream of the
    # hinge swings; the upstream part stays put). np.sum(linelist[:hingechoice+1]*2) is that starting column.
    shape_arr[:,np.sum(linelist[:hingechoice+1]*2):] = np.matmul(rotation_matrix,shape_arr[:,np.sum(linelist[:hingechoice+1]*2):])

    patch_arr = np.array(([], []))  # Initialize an empty (2 x 0) reconstructed patch array
    # Rebuild the patch array from the updated shape geometry (patch points are copies of shape points)
    for i in range(len(patch_start_ind)):  # for every magnetic patch
        # Append the patch start point as a 2x1 column
        patch_arr = np.hstack((patch_arr, shape_arr[:, patch_start_ind[i]:patch_start_ind[i] + 1]))
        # Append the patch end point as a 2x1 column
        patch_arr = np.hstack((patch_arr, shape_arr[:, patch_end_ind[i]:patch_end_ind[i] + 1]))

    return patch_arr, shape_arr, hinge_vec  # rotated patches, rotated shapes, updated angles


# Undo translate_to_origin: shift the structure so the first point of the first shape is back at (0, 0).
def translate_back(patch_arr_init,shape_arr_init):
    '''This function translates any structure back to the reference position where the leftmost point of the first shape is located at the origin
    Inputs:
        patch_arr: 2x(2n) array of x and y points that describe the lines of the magnetic patch. n is number of shapes
        shape_arr: 2x(2n*s) array of x and y points that describe the lines enclosing each shape. n is number of shapes. s is number of sides on that shape
    Outputs:
        new_line_arr: translated line_arr
        new_shape_arr: translated shape_arr
    '''

    patch_arr = copy.deepcopy(patch_arr_init)  # independent copy of patch points
    shape_arr = copy.deepcopy(shape_arr_init)  # independent copy of shape points
    #Create a deepcopy of both arrays (necessary to prevent modifying original when performing trial runs in Monte Carlo)
    xy_trans = np.array(([shape_arr[0,0]],[shape_arr[1,0]]))#Determine how far to translate each shape in order to place the first point of the first shape on the origin.
                                                          #This should be the negative of the location of the first point
    patch_arr -= xy_trans #translate patch_arr by subtracting that offset from every point
    shape_arr -= xy_trans #translate shape_arr; the first shape's first point is now back at (0, 0)

    return patch_arr,shape_arr  # structure in the standard reference position


# Convenience wrapper: one complete hinge rotation (translate -> rotate -> translate back) in a single call.
def rotate_once(patch_arr, shape_arr, patch_start_ind, patch_end_ind, linelist, hinge_vec, hingechoice, hinges, angle):
    '''This function performs the translate,rotate,translate cycle all together and is important in later functions and for plotting or troubleshooting
    Inputs:
        patch_arr: 2x(2n) array of x and y points that describe the lines of the magnetic patch. n is number of shapes
        shape_arr: 2x(2n*s) array of x and y points that describe the lines enclosing each shape. n is number of shapes. s is number of sides on that shape
        linelist: List of integers describing the number of sides in each shape
        hinge_vec: Vector of hinge angles. Interdipolar angle between each shape
        hingechoice: integer chosen hinge about which to revolve
        hinges: all hinges capable of rotating
        angle: float chosen angle by which to revolve
    #Outputs:
        new patch-arr: rotated line_arr
        new_shape_arr: rotated shape_arr
        new_hinge_vec: rotated hinge_vec
    '''

    patch_arr, shape_arr = translate_to_origin(patch_arr, shape_arr, linelist, hingechoice) #translate so the hinge is at the origin
    # Rotate everything downstream of the hinge by `angle` degrees (rotate rebuilds patch_arr from shape_arr)
    patch_arr, shape_arr, hinge_vec = rotate(shape_arr, patch_start_ind, patch_end_ind, linelist, hinge_vec, hingechoice, hinges, angle) #rotate structure
    patch_arr,shape_arr = translate_back(patch_arr,shape_arr) #translate structure back to the reference position

    return patch_arr,shape_arr,hinge_vec  # the structure after one hinge rotation


##################################################################################################################
# STAGE 3 -- MAGNETIC ENERGY OF A CONFIGURATION
##################################################################################################################
# Each patch is modeled as a magnetic dipole: a north and a south "pole" (point charge) at its two ends. The
# energy of a configuration is the sum of the pole-pole interaction energies between patches on different particles
# (like charges repel, opposite charges attract; energy ~ q1*q2 / distance). initialize_energy() precomputes the
# matrices that let energy_math() do this sum quickly with numpy. characteristic_energy() test-folds each hinge to
# find the typical energy change of this particular chain, which sets the simulation's starting temperature E_ref
# and the annealing threshold E_low.
##################################################################################################################


# =====================================================================================================
# Magnetic energy model.
# Each magnetic patch is treated as a magnetic dipole made of two "magnetic charges" (poles) at its two end
# points: +q at the start and -q at the end. The interaction energy between two poles is
#     U = (mu0 / 4 pi) * q_i * q_j / r_ij
# and the total energy is the sum over all pairs of poles that belong to DIFFERENT patches. Folding lowers this
# energy by bringing opposite poles close together. initialize_energy precomputes everything that does not
# change during a simulation (pairwise q_i*q_j products, sign pattern, which pairs to include) so that
# energy_math, called at every Monte Carlo step, is just a few fast matrix operations.
# =====================================================================================================
def initialize_energy(magvec):
    '''This function initializes a series fo matrices that help to reduce computational expense of later code. This is necessary for the
        magnetic energy calculation performed at each step of the MC simulation. This initialized energy already acounts for the magentization
        values of the patches
    #Inputs:
        magvec: a vector contianing the magnetic moments/length of each point at the end of a patch. This should be input manually or scaled based on SQUID data (A*m)
    Outputs:
        #mask_arr: An special nxn upper diagonal matrix of 0's, 1's, and -1's useful for the energy calculation. n is 2x number of shapes
        #v_xmat: An nx2 array of 1's
        #h_xmat: A 2xn array of -1's
        #v_ymat: An nx2 array of 1's
        #h_ymat: A 2xn array of -1's
        #Ml_mat: An nxn array that contains combinations of magnetizations and lengths
    '''

    n = len(magvec) #Determine the number of pole points (n = 2 x number of patches)
    mask_arr = np.ones((n, n)) #Initialize mask_arr as an n x n matrix of ones

    M0 = (4*np.pi)*10**(-7) #magnetic constant mu0 (vacuum permeability, SI units)
    constant = M0/(4*np.pi) #prefactor mu0/(4 pi) that appears in the pole-pole energy formula

    #Perform matrix multiplication to obtain the product between every possible pair of poles, times the constant.
    #magvec[:,None] is an n x 1 column and magvec[None,:] is a 1 x n row (None adds a new axis); a column times a
    #row (np.matmul) gives the n x n "outer product" whose entry [i, j] = magvec[i] * magvec[j]
    Ml_mat = np.matmul(magvec[:,None],magvec[None,:])*constant #Ml_mat[i, j] = (mu0/4pi) * q_i * q_j for each pairwise interaction

    #Turn mask_arr into a checkerboard that alternates between 1 and -1. Poles alternate +,-,+,- along patch_arr
    # (start, end, start, end...), so the sign of q_i*q_j is + when i and j have the same parity and - otherwise.
    for i in range(n):  # rows
            for l in range(n):  # columns
                if (i+l) % 2 != 0:  # i and l have different parity -> one is a start (+), other an end (-)
                    mask_arr[i,l] *= -1  # the pair attracts -> negative sign

    #mask array must be a special upper diagonal matrix. entries below the diagonal are omitted because they're the
    #mirror of the upper (each pair should be counted once). entries on the diagonal are omitted because they would be
    #a point interacting with itself. entries one above the diagonal describe a point on one line interacting with a
    #point on the same line (the two ends of the same patch) and must be omitted
    k = 0 #Initialize counter: first row index (in the current column) that gets zeroed
    for i in range(n): #columns
        #Every two columns, k increases by 2 such that the omitted values are shifted down by two rows
        for j in range(k,n):  # rows from k down to the bottom of column i
            mask_arr[j,i] = 0 #Replace unwanted entry with a zero (pair excluded from the energy sum)
        if i>0 and i%2 != 0: #After finishing the second column of each patch pair, move the cutoff down two rows
            k+=2  # so the next patch's columns keep the rows of all EARLIER patches only

    #Create horizontal and vertical helper matrices needed to subtract each x point from every other using matrix math.
    #Each vertical (n x 2) array will have its [:,0] column filled with x or y values (column 1 stays 1). Each
    #horizontal (2 x n) array will have its [1,:] row filled with x or y values (row 0 stays -1). Then
    #(v @ h)[j, i] = -coord_j + coord_i, i.e. an n x n table of every pairwise coordinate difference.
    v_xmat = np.ones((n,2))  # vertical helper for x differences (column 0 filled later)
    h_xmat = np.ones((2,n))*-1  # horizontal helper for x differences (row 1 filled later)
    v_ymat = np.ones((n,2))  # vertical helper for y differences
    h_ymat = np.ones((2,n))*-1  # horizontal helper for y differences

    return mask_arr, v_xmat, h_xmat, v_ymat, h_ymat, Ml_mat  # pass all of these into energy_math every step


# Fast total magnetic energy of one configuration, using the matrices precomputed by initialize_energy.
def energy_math(patch_arr, mask_arr, v_xmat, h_xmat, v_ymat, h_ymat, Ml_mat):
    '''This function calculates the total interdipolar energy of the system
    Inputs:
        patch_arr_init: 2x(2n) array of x and y points that describe the lines of the magnetic patch. n is number of distinct magnetic domains
        mask_arr: An special nxn upper diagonal matrix of 0's, 1's, and -1's useful for the energy calculation. n is 2x number of shapes
        v_xmat: An nx2 array of 1's
        h_xmat: A 2xn array of -1's
        v_ymat: An nx2 array of 1's
        h_ymat: A 2xn array of -1's
        Ml_mat: An nxn array that contains combinations of magnetizations and lengths
    #Outputs:
        #E: total energy of the system
    '''
    #Create a deepcopy of patch_arr to prevent the caller's array from being modified during the vector operations
    patch_arr = copy.deepcopy(patch_arr)

    v_xmat[:,0] = patch_arr[0,:] #fill first column with the x-values of all poles
    h_xmat[1,:] = patch_arr[0,:] #fill second row with the x-values of all poles
    xmat = np.matmul(v_xmat,h_xmat)*1e-6 #matrix product gives every x-value subtracted from every other. Multiply by 1e-6 to convert um -> m (SI)
    xmat_upper = np.multiply(xmat,mask_arr) #Element-wise multiply by the mask: keeps only the counted pairs and applies the +/-1 sign pattern
                                            #(this pattern is removed when squaring and will have to be reinstated later)
    x_square = np.square(xmat_upper) #square all values (dx^2). note that squaring removes the -1/1 pattern

    v_ymat[:,0] = patch_arr[1,:] #fill first column with the y-values
    h_ymat[1,:] = patch_arr[1,:] #fill second row with the y-values
    ymat = np.dot(v_ymat,h_ymat) #matrix product (np.dot = matmul for 2-D arrays) gives every y-value subtracted from another (still in um here)
    ymat_upper = np.multiply(ymat,mask_arr)*1e-6 #Apply the mask (counted pairs + sign pattern) and convert um -> m
                                            #(the sign pattern is removed when squaring and reinstated later)
    y_square = np.square(ymat_upper ) #square all values (dy^2). note that squaring removes the -1/1 pattern

    final_mat = np.multiply(np.sqrt(x_square + y_square),mask_arr) #distance r = sqrt(dx^2 + dy^2) for every pair, then multiply element-wise
                                                                   #by mask_arr to reinstate the -1/1 sign pattern (and zero out excluded pairs)
    indices = np.nonzero(final_mat) #np.nonzero returns the (row, col) positions of all nonzero entries -- the pairs to include (avoids dividing by 0)
    vec = np.multiply(Ml_mat[indices],np.reciprocal(final_mat[indices])) #for each included pair: (mu0/4pi) q_i q_j * (+/-1 / r_ij),
                                                                         #i.e. the signed pole-pole interaction energy
    #print(vec)
    E = np.sum(vec) #Sum all pair energies to get the total magnetic interaction energy (J); lower = more favorable fold

    return E  # scalar total energy


# characteristic_energy: apply energyscale_magnetic to every hinge, in both fold directions, to get a list of typical
# energy changes (E_refs, later averaged into the Metropolis "temperature") and starting energies (E_low, the energy
# the system must drop below before annealing -- gradual lowering of E_ref -- begins).
def characteristic_energy(std, sequence, patch_arr_init, shape_arr_init, hinge_vec_init, linelist, patch_start_ind, patch_end_ind, hinges, polycount,
                          initial_angle, mask_arr, v_xmat, h_xmat, v_ymat, h_ymat, Ml_mat):
    '''This function determines the characteristic energy by taking every movable hinge, rotating it by a specified angle (usually set to
        30 degrees) and applies energyscale magnetic to determine the energy landscape of that hinge. An average can be taken of the change in
        energy about each hinge in both positiive and negative direcctions to determine a relevant acceptance-rejection energy change.
        Additionally, it returns the energy value that the system energy must drop below for annealing to begin
    Inputs:
        std: standard deviation for angle selection about each hinge
        sequence: list of strings describing shape orientation
        patch_arr_init: 2x(2n) array of x and y points that describe the magnetic domains of the patch. n is number of distinct domains
        shape_arr_init: 2x(2n*s) array of x and y points that describe the lines enclosing each shape in the initial position. n is number of shapes. s is number of sides on that shape
        hinge_vec_init: Vector of initial hinge angles. Interdipolar angle between each shape
        linelist: List of integers describing the number of sides in each shape
        polycount: number of polygons shapely initially counts in the system
        initial_angle: Initial angle to rotate all hinges to when calculating characteristic energy
        mask_arr: An special nxn upper diagonal matrix of 0's, 1's, and -1's useful for the energy calculation. n is 2x number of shapes
        v_xmat: An nx2 array of 1's
        h_xmat: A 2xn array of -1's
        v_ymat: An nx2 array of 1's
        h_ymat: A 2xn array of -1's
        l_mat: An nxn array that contains combinations of magnetizations and lengths
    Outputs:
        E_refs: A list of reference energies (energy change) for each hinge in each rotation direction
        E_low: the energy value associated with crossing into the threshold of the characteristic energy
               This will be used to mark where annealing starts
    '''

    E_refs = [] #Initialize list to hold reference energies (one per valid hinge/direction)
    E_low = []  # list of the pre-move energies for each valid hinge/direction (annealing thresholds)
    options = [1,-1] #Indicates that the configuration can be initially folded in either the positive or negative direction

    for i in range(len(hinges)): #Loop through all movable hinges
        hingechoice = hinges[i] #hingechoice is that particular hinge's junction index

        for j in options: #Try out both a positive and negative rotation

            angle = initial_angle*j #angle is the desired pre-fold angle multiplied by +/- 1
            patch_arr = copy.deepcopy(patch_arr_init)  # fresh copy of the flat patches for this test
            shape_arr = copy.deepcopy(shape_arr_init)  # fresh copy of the flat shapes
            hinge_vec = copy.deepcopy(hinge_vec_init)  # fresh copy of the hinge angles
            # Pre-fold this one hinge by +/- initial_angle so the energy landscape is probed away from the flat state
            patch_arr,shape_arr,hinge_vec = rotate_once(patch_arr, shape_arr, patch_start_ind, patch_end_ind, linelist, hinge_vec, hingechoice, hinges, angle) #Rotate the structure to its
                                                                                                                                                               #initial position
            overlap = check_overlap(shape_arr, polycount) #check to see if this initial position makes shapes collide
            if overlap == False: #If there is no overlap (a physically valid starting point)
                 #Perform energyscale_magnetic to determine the energy landscape about that hinge in that direction
                 d_e, last_e  = energyscale_magnetic(hingechoice, hinges, patch_arr, shape_arr, linelist, patch_start_ind, patch_end_ind, std, hinge_vec,
                                                     mask_arr, v_xmat, h_xmat, v_ymat, h_ymat, Ml_mat)
                 d_e = np.abs(d_e) #Use the magnitude of the energy change (direction doesn't matter for a scale)
                 # Convert the 1-sigma energy change into a reference energy: sqrt(2 pi)/2 relates the std of a normal
                 # distribution to the scale used in the acceptance rule
                 E_refs.append(d_e*np.sqrt(2*np.pi)/2)
                 E_low.append(last_e) #Append the annealing threshold energy for that hinge/direction to the E_low list

    return E_refs, E_low  # lists; the caller typically averages them


# =====================================================================================================
# Energy scale for the Metropolis acceptance rule.
# The Monte Carlo accepts an uphill move with probability exp(-dE / E_ref). E_ref plays the role of a thermal
# energy kT ("temperature"). Because absolute magnetic energies depend on the shapes and magnetizations, E_ref
# is set from the system itself: how much the energy typically changes when one hinge moves by one standard
# deviation of the trial-angle distribution.
# =====================================================================================================
def energyscale_magnetic(hingechoice, hinges, patch_arr, shape_arr, linelist, patch_start_ind, patch_end_ind, std, hinge_vec, mask_arr, v_xmat, h_xmat, v_ymat, h_ymat, Ml_mat):
    '''This function determinese the reference energy change with which to scale the acceptance-rejection Criterion. It works by calculating
        the change in energy about a single hinge for a move that is exactly one standard deviation change in angle. This works because a
        standard deviation in the change in angle corresponds to a standard deviation in the change in energy when examining one hinge
    Inputs:
        hingechoice: the hinge about which the energy is calculated
        hinges: list of moving hinges
        patch_arr: 2x(2n) array of x and y points that describe the magnetic domains of the patch. n is number of distinct domains
        shape_arr: 2x(2n*s) array of x and y points that describe the lines enclosing each shape. n is number of shapes. s is number of sides on that shape
        linelist: List of integers describing the number of sides in each shape
        std: standard deviation of gaussian distribution from which to pull each rotation angle
        hinge_vec: vector holding the value of all interdipolar angles
        mask_arr: An special nxn upper diagonal matrix of 0's, 1's, and -1's useful for the energy calculation. n is 2x number of shapes
        v_xmat: An nx2 array of 1's
        h_xmat: A 2xn array of -1's
        v_ymat: An nx2 array of 1's
        h_ymat: A 2xn array of -1's
        M1_mat: An nxn array that contains combinations of magnetizations and lengths
    Outputs:
        d_energy: scalar energy difference
        last_energy: The energy of the system before a change in the angle of the chosen hinge of one standard deviation
    '''

    angle_trial = std #Set the trial rotation to exactly one standard deviation of the trial-angle distribution
    lastenergy = energy_math(patch_arr, mask_arr, v_xmat, h_xmat, v_ymat, h_ymat,Ml_mat) #Calculate energy of the system before rotating
    patch_arr_trial,shape_arr_trial = translate_to_origin(patch_arr, shape_arr, linelist, hingechoice) #Translate so the chosen hinge is at the origin
    # Rotate everything downstream of the hinge by angle_trial. NOTE: this passes the untranslated shape_arr, so the
    # test rotation pivots about the chain's first point rather than about the hinge itself (the translated copy
    # above is not used). This only affects the size of the reference energy E_ref; the tuned simulation settings
    # were found with this exact calculation, so it is kept unchanged.
    patch_arr_trial,shape_arr_trial,hinge_vec_trial = rotate(shape_arr, patch_start_ind, patch_end_ind, linelist, hinge_vec, hingechoice, hinges, angle_trial)
    newenergy = energy_math(patch_arr_trial, mask_arr, v_xmat, h_xmat, v_ymat, h_ymat, Ml_mat) #Calculate the new energy of the trial configuration
    d_energy = newenergy - lastenergy #Energy change caused by a one-standard-deviation hinge move

    return d_energy, lastenergy  # energy change, and the starting energy (used as an annealing threshold)


##################################################################################################################
# STAGE 4 -- MONTE CARLO FOLDING SIMULATION
##################################################################################################################
# One simulation = start flat, then repeatedly try random hinge rotations and keep or reject each one with the
# Metropolis rule (always keep a move that lowers the energy; keep an uphill move only sometimes, less often the
# colder the system). The temperature is lowered gradually (annealing) so the chain settles into a low-energy fold,
# and a final refinement step polishes that fold. Because each run is random, the same chain is simulated hundreds
# of times (mod_multihinge_runrun_parallel) to learn which folds are possible and how likely each one is.
##################################################################################################################


# =====================================================================================================
# mod_multihinge_magrun_forward()
# Where this fits: a thin wrapper that runs ONE complete MC folding simulation (via mod_multihinge_magrun_worker)
# and returns its final hinge angles, final energy and a shape "descriptor". It is the unit of work that
# mod_multihinge_runrun_parallel() hands to each CPU core. Optionally it first applies vary_overlap(), which
# randomly perturbs the geometry (e.g. how far neighbouring shapes overlap at their shared joints / patch
# lengths) to mimic fabrication variability between real experimental samples.
# A DESCRIPTOR here is a fixed-length vector summarizing the folded shape: all pairwise distances between
# shape centroids (centers), which is independent of how the whole structure is rotated or translated.
# =====================================================================================================
# def line: same inputs as the worker, plus shape_ind/changes_dict/change_overlap for the geometry variation.
def mod_multihinge_magrun_forward(patch_arr_init, shape_arr_init, hinge_vec_init, hingenum, linelist, patch_start_ind, patch_end_ind, polycount, moves,
                              std, E_ref_initial, E_low, anneal_rate, mask_arr, v_xmat, h_xmat, v_ymat, h_ymat, Ml_mat, shape_ind, changes_dict,
                              anneal_steps, equilibrium_cutoff, change_overlap, joint_step_prob=0.5, joint_attempts=5, reheat_std=1.0, reheat_E_ref=1e-4,
                              reheat_moves=50, max_reheat_rounds=3, direction_decay_cutoff=15, max_refinement_deviation_deg=10.0, normalize_descriptor=True):
    '''Runs ONE complete Monte Carlo folding simulation of one chain.

    This is a thin wrapper around mod_multihinge_magrun_worker(). Its only extra job is the per-run geometry
    variation: if change_overlap is True it first calls vary_overlap() so this run gets its own random overlap at
    every rigid (shared-patch) interface, mimicking run-to-run fabrication scatter. It then hands everything to the
    worker and returns the folded result.
    Inputs:
        patch_arr_init, shape_arr_init, hinge_vec_init: the flat starting geometry from generate()
        hingenum: indices of the movable hinges
        linelist, patch_start_ind, patch_end_ind, polycount: geometry bookkeeping from generate()/count_shapes()
        moves: maximum number of trial moves before the run is stopped
        std: width (degrees) of the random hinge rotations
        E_ref_initial, E_low, anneal_rate: energy scale, annealing threshold and cooling rate (from
            characteristic_energy(); anneal_rate = E_ref_initial / anneal_steps)
        mask_arr, v_xmat, h_xmat, v_ymat, h_ymat, Ml_mat: energy lookup matrices from initialize_energy()
        shape_ind, changes_dict: where the rigid interfaces are (from generate(); used by vary_overlap())
        anneal_steps, equilibrium_cutoff: annealing length and the "no improvement for this many moves" stop rule
        change_overlap: True = randomize the overlap for this run
        joint_step_prob ... max_refinement_deviation_deg: refinement settings, see mod_multihinge_magrun_worker()
        normalize_descriptor: see _centroid_descriptor_from_shape_arr()
    Outputs:
        save_hinge_vec: final hinge angle at every junction (degrees; 180 = flat)
        E: final magnetic energy (J)
        descriptor: this run's shape fingerprint (pairwise particle-center distances) used for clustering'''
    # copy.deepcopy makes a fully independent copy (including nested contents), so this simulation can never
    # modify the caller's starting hinge angles, which are shared by all simulations.
    hinge_vec = copy.deepcopy(hinge_vec_init)#Make a deepcopy of the initial hinges
    # If requested, randomize the joint overlaps for this particular simulation.
    if change_overlap == True:
        # vary_overlap returns new shape and patch coordinate arrays with perturbed overlaps between shapes.
        shape_arr, patch_arr = vary_overlap(shape_arr_init, shape_ind, patch_start_ind, patch_end_ind, changes_dict) #Vary the overlapping shapes in the
                                                                                                       #structure
        # Re-count polygons in the modified geometry: check_overlap compares against this number, so it must match.
        polycount = count_shapes(shape_arr) #count the shapes in the structure
    else:  # keep the nominal geometry, just copied so the originals stay untouched
        shape_arr = copy.deepcopy(shape_arr_init)  # independent copy of shape outlines
        patch_arr = copy.deepcopy(patch_arr_init)  # independent copy of patch coordinates

    #Fold the system until equilibrium
    # Run the full MC + annealing + refinement; returns final patch coordinates, hinge angles and the descriptor.
    save_patch_arr, save_hinge_vec, descriptor = mod_multihinge_magrun_worker(patch_arr, shape_arr, hinge_vec, linelist, patch_start_ind, patch_end_ind, polycount, moves,
                                                              hingenum, std, E_ref_initial, E_low, anneal_rate, mask_arr, v_xmat, h_xmat, v_ymat, h_ymat,
                                                              Ml_mat, anneal_steps, equilibrium_cutoff, joint_step_prob= joint_step_prob, joint_attempts= joint_attempts,
                                                              reheat_std= reheat_std, reheat_E_ref= reheat_E_ref, reheat_moves= reheat_moves, max_reheat_rounds= max_reheat_rounds,
                                                              direction_decay_cutoff= direction_decay_cutoff, max_refinement_deviation_deg= max_refinement_deviation_deg,
                                                              normalize_descriptor=normalize_descriptor)

    E = energy_math(save_patch_arr, mask_arr, v_xmat, h_xmat, v_ymat, h_ymat,Ml_mat) #calculate the energy of the minimum energy state (save_line_arr)

    return save_hinge_vec, E, descriptor  # final hinge angles, final dipole energy, centroid-distance descriptor


# =====================================================================================================
# mod_multihinge_magrun_worker: ONE complete Monte Carlo folding simulation of one structure.
# Pipeline role: called many times (often in parallel) per structure; each call returns one final folded state
# (patch positions, hinge angles) plus a shape descriptor used later to CLUSTER runs into distinct fold types and
# compare them to experimentally observed folds.
# Stages inside:
#   Phase 1 - free Monte Carlo: random subsets of hinges get random Gaussian rotations; overlapping trials are
#             rejected; the rest are accepted by the Metropolis rule (always if energy drops, otherwise with
#             probability exp(-dE/E_ref)).
#   Phase 2 - annealing: once the energy first drops below E_low, each hinge is locked to keep moving in the direction
#             it was moving ("momentum", which can decay/flip after repeated failures), and E_ref (the effective
#             temperature) is lowered step by step, so uphill moves become rarer -- like slowly cooling a system.
#   Phase 3 - after anneal_steps, E_ref is set to ~0 and one hinge moves at a time with smaller steps.
#   Refinement - once no new energy minimum has been found for equilibrium_cutoff attempts, a deterministic local
#             search (coordinate descent, joint moves, small bounded "reheat" bursts) polishes the final fold.
# Key variables: hingenum = list of movable hinge indices; std = width (degrees) of trial rotations; moves = maximum
# number of trial moves; polycount = reference polygon count for overlap checks.
# =====================================================================================================
def mod_multihinge_magrun_worker(patch_arr, shape_arr, hinge_vec, linelist, patch_start_ind, patch_end_ind, polycount, moves, hingenum, std,
                             E_ref_initial, E_low, anneal_rate, mask_arr, v_xmat, h_xmat, v_ymat, h_ymat, Ml_mat, anneal_steps, equilibrium_cutoff,
                             joint_step_prob=0.5, joint_attempts=5, reheat_std=1.0, reheat_E_ref=1e-4, reheat_moves=50, max_reheat_rounds=3,
                             direction_decay_cutoff=15, max_refinement_deviation_deg=10.0, normalize_descriptor=True):
    '''The Monte Carlo folding engine: folds ONE chain ONE time.

    The run moves through four phases:
        Phase 1, free Monte Carlo: pick a random set of movable hinges, rotate each by a random angle drawn from a
            normal distribution of width std, and accept or reject the move with the Metropolis rule (downhill
            moves are always accepted; uphill moves with probability exp(-dE / E_ref)). Moves that make particles
            overlap are always rejected. This continues until the energy first drops below E_low.
        Phase 2, annealing: each hinge is now pushed to keep turning in the direction it was last moving (a simple
            model of inertia), while the effective temperature E_ref is lowered linearly over anneal_steps steps.
            A hinge whose locked direction keeps failing direction_decay_cutoff times in a row is allowed to flip
            (see _decay_hinge_direction()).
        Phase 3, low temperature: E_ref is set essentially to zero, so only downhill moves pass, one hinge at a time.
            The run waits until the lowest energy found has not improved for equilibrium_cutoff moves.
        Refinement: a deterministic clean-up of the nearby minimum -- small single-hinge steps (coordinate
            descent), random "joint" moves of several hinges together, and short low-temperature "reheat" bursts.
            Every refinement move must stay within max_refinement_deviation_deg of where refinement started, so it
            polishes the fold annealing found instead of wandering to a different fold.
    If `moves` trial moves are used up before refinement is reached, the run stops and returns where it is.
    Inputs:
        patch_arr, shape_arr, hinge_vec, linelist, patch_start_ind, patch_end_ind, polycount, hingenum: geometry
        moves, std, E_ref_initial, E_low, anneal_rate, anneal_steps, equilibrium_cutoff: schedule (see
            mod_multihinge_magrun_forward())
        mask_arr, v_xmat, h_xmat, v_ymat, h_ymat, Ml_mat: energy lookup matrices from initialize_energy()
        joint_step_prob: chance that a joint (several-hinge) move is tried when single-hinge steps have stalled
        joint_attempts: how many joint moves to try before falling back to a reheat burst
        reheat_std, reheat_E_ref, reheat_moves: angle width (degrees), temperature (J) and length of a reheat burst
        max_reheat_rounds: how many reheat bursts are allowed in total
        direction_decay_cutoff: consecutive failures before a hinge's locked annealing direction may flip
        max_refinement_deviation_deg: how far (degrees) refinement may move any hinge from where it started
        normalize_descriptor: see _centroid_descriptor_from_shape_arr()
    Outputs:
        patch_arr: final patch end points
        hinge_vec: final hinge angles (degrees)
        descriptor: shape fingerprint of the final fold (pairwise particle-center distances)'''

    # np.seterr controls how numpy reports floating-point problems; here overflow warnings are silenced.
    np.seterr(over='ignore')  # Ignore floating-point overflow warnings from the Metropolis exponential, harmless even when d_energy/E_ref is very large.

    E_ref = 1.0  # Effective reference energy used in the Metropolis acceptance probability; modified later during annealing.
    count = total_moves = min_count = 0  # count = accepted moves, total_moves = attempted moves, min_count = attempts since the last new minimum was found.
    store_vec = [[energy_math(patch_arr,mask_arr,v_xmat,h_xmat,v_ymat,h_ymat,Ml_mat), 0.0]]  # Energy history: each entry is [energy, change from the previous state]; the initial entry's change is defined as 0.
    accept_store_vec = [store_vec[0]]  # History of only accepted configurations; starts with the initial state.
    lastenergy = newenergy = min_e = min_e_try = store_vec[0][0]  # lastenergy = current accepted energy, newenergy = latest trial's energy, min_e = lowest energy seen, min_e_try = scratch var for checking a new minimum.
    total_hinge_vec = [hinge_vec.copy()]  # History of accepted hinge-angle vectors; .copy() so later mutation of hinge_vec doesn't alter this record.
    # NOTE: the chained assignment makes forward_direction and current_direction the SAME array object at first
    # (numpy arrays are shared, not copied, by `=`); forward_direction is replaced by a .copy() once annealing begins.
    forward_direction = current_direction = np.ones(len(hinge_vec))  # forward_direction: the direction each hinge is CURRENTLY constrained to move (it can flip during annealing, see _decay_hinge_direction). current_direction: direction of the most recently accepted move. Both start at +1.
    angle_counter = np.ones(len(hinge_vec))  # each hinge's consecutive-rejection-in-its-frozen-direction counter, reset to 1 on any accepted move for that hinge.
    forward_only = 0  # 0 = hinges may move in either direction, 1 = hinges are restricted to forward_direction.
    E_check = check1 = counte = 0  # E_check = whether E_low has been crossed and annealing begun, check1 = whether annealing has finished, counte = steps used reducing E_ref.
    std_stages = [std, std/2, std/4]  # Gaussian trial-angle widths: the initial search uses std, later stages use progressively smaller rotations.

    while total_moves < moves:  # Continue proposing trial moves until the requested maximum has been reached.
        total_moves += 1  # Count this attempt, whether it ends up accepted or rejected.
        patch_arr, shape_arr = translate_back(patch_arr, shape_arr)  # Translate back into the global coordinate system before generating a new trial move.
        lastenergy = store_vec[-1][0]  # Energy of the most recently stored state -- the reference against which the next trial move is compared.

        if forward_only != 1:  # PHASE 1: standard Monte Carlo -- hinges may rotate freely in either direction.
            # np.random.randint(1, N+1) picks how many hinges move (1..N); np.random.choice(..., replace=False) picks
            # that many distinct hinges; np.sort puts them in chain order.
            hinge_choices = np.sort(np.random.choice(hingenum, size=np.random.randint(1, len(hingenum)+1), replace=False))  # Random subset of movable hinges to try this trial (1 through every hinge).
            angles_trial = np.random.normal(0, std, len(hinge_choices))  # One Gaussian-distributed rotation angle per selected hinge, positive or negative.

        elif forward_only == 1 and not check1:  # PHASE 2: direction-constrained annealing -- begun, but not yet in the final low-temperature stage.
            hinge_choices = np.sort(np.random.choice(hingenum, size=np.random.randint(1, len(hingenum)+1), replace=False))  # Same random-subset selection as Phase 1.
            angles_trial = np.random.normal(0, std, len(hinge_choices))  # Initial (possibly wrong-signed) Gaussian rotation guesses.
            sign_vec = np.sign(angles_trial)  # Sign of each drawn angle -- must match forward_direction for every selected hinge.
            # forward_direction[hinge_choices] uses an index array to pick out just the selected hinges' entries;
            # sign_vec != ... is an element-wise boolean comparison, and np.any is True if any element is True.
            while np.any(sign_vec != forward_direction[hinge_choices]):  # Redraw only the mismatched angles until every selected hinge rotates in its (possibly since-decayed) direction.
                # np.where(boolean_array)[0] returns the positions where the condition is True
                mismatch = np.where(sign_vec != forward_direction[hinge_choices])[0]  # Positions within hinge_choices whose drawn sign disagrees with forward_direction.
                angles_trial[mismatch] = np.random.normal(0, std, len(mismatch))  # Redraw just those angles.
                sign_vec = np.sign(angles_trial)  # Recompute signs for the next loop check.

        else:  # PHASE 3: post-annealing Monte Carlo -- only one hinge moves per trial, still constrained to its (possibly since-decayed) direction.
            hinge_choices = np.sort(np.random.choice(hingenum, size=1, replace=False))  # Exactly one movable hinge, chosen at random.
            angles_trial = np.random.normal(0, std, 1)  # One Gaussian-distributed rotation guess.
            sign_vec = np.sign(angles_trial)  # Sign of the drawn angle -- must match forward_direction for this hinge.
            while np.any(sign_vec != forward_direction[hinge_choices]):  # Redraw the angle until it agrees with the required direction for the selected hinge.
                mismatch = np.where(sign_vec != forward_direction[hinge_choices])[0]  # Will just be [0] here, since there's only one hinge selected.
                angles_trial[mismatch] = np.random.normal(0, std, len(mismatch))  # Redraw the angle.
                sign_vec = np.sign(angles_trial)  # Recompute the sign for the next loop check.

        patch_trial, shape_trial = patch_arr.copy(), shape_arr.copy()  # Copies so the proposed move can be tested without modifying the accepted configuration.
        hinge_vec_trial = hinge_vec.copy()  # Same copy-for-testing reasoning, for the hinge-angle vector.

        for j, hingechoice in enumerate(hinge_choices):  # j = position within hinge_choices/angles_trial, hingechoice = actual hinge index being rotated.
            patch_trial, shape_trial = translate_to_origin(patch_trial, shape_trial, linelist, hingechoice)  # Translate so the selected hinge lies at the origin, simplifying rotation about it.
            patch_trial, shape_trial, hinge_vec_trial = rotate(shape_trial, patch_start_ind, patch_end_ind, linelist, hinge_vec_trial, hingechoice, hingenum, angles_trial[j])  # Rotate everything right of this hinge by the drawn angle.
            patch_trial, shape_trial = translate_back(patch_trial, shape_trial)  # Translate the newly rotated structure back before applying the next hinge rotation.

        if not check_overlap(shape_trial, polycount):  # Only evaluate energy when the trial geometry is physically/geometrically valid.
            newenergy = energy_math(patch_trial, mask_arr, v_xmat, h_xmat, v_ymat, h_ymat, Ml_mat)  # Magnetic energy of the proposed trial configuration.
            d_energy = newenergy - lastenergy  # <0: trial is lower energy, >0: trial is higher energy.
            # Metropolis rule. 2.0 is just any value > 1 so a downhill move always passes the rand() test below.
            boltze = 2.0 if d_energy <= 0 else np.exp(-d_energy / E_ref)  # Lower-energy moves always accepted; higher-energy moves accepted with probability exp(-d_energy/E_ref).

            if np.random.rand() <= boltze:  # ACCEPT the trial configuration.
                patch_arr, shape_arr, hinge_vec = (patch_trial, shape_trial, hinge_vec_trial)  # Replace the accepted state with the trial's geometry/angles.
                total_hinge_vec.append(hinge_vec.copy())  # Record this accepted hinge configuration in the full history.
                current_direction[hinge_choices] = np.sign(angles_trial)  # Record the direction each selected hinge moved during this accepted trial.
                angle_counter[hinge_choices] = 1  # this direction is still finding accepted moves -- reset the rejection streak
                count += 1  # One more accepted move.
                movevec = [newenergy, d_energy]  # This attempt's outcome: the new energy and how much it changed.
                accept_store_vec.append(movevec)  # Log it to the accepted-only history.

                if newenergy < E_low and not E_check:  # Start annealing the first time an accepted configuration drops below E_low; `not E_check` prevents re-triggering later.
                    E_check = 1  # Mark that annealing has begun.
                    forward_direction = current_direction.copy()  # Freeze each hinge's current accepted direction as its (now decay-able) forward direction.
                    anneal_start = total_moves  # Record the move at which annealing begins.
                    forward_only = 1  # Turn on directional restrictions.

            else:  # REJECT based on the Metropolis criterion.
                movevec = [lastenergy, d_energy]  # Energy stays at its previous value; the attempted (rejected) change is still logged.
                angle_counter[hinge_choices] += 1  # Count this as a failed attempt in the current direction, for each hinge involved.
                if forward_only == 1:  # Only decay the direction lock once annealing/Phase 3 is actually constraining directions at all.
                    _decay_hinge_direction(hinge_choices, forward_direction, angle_counter, direction_decay_cutoff)  # let momentum give way after enough consecutive failures

        else:  # REJECT due to geometric overlap -- no energy calculation or Metropolis test performed.
            movevec = [lastenergy, 0.0]  # Energy difference stored as 0 since an overlapping state is never a valid energetic configuration.
            angle_counter[hinge_choices] += 1  # Overlap counts as a failed attempt in the current direction too.
            # if forward_only == 1:
            #     print('switch forward direction (steric)')
            #     _decay_hinge_direction(hinge_choices, forward_direction, angle_counter, direction_decay_cutoff)  # (disabled: overlaps do not count toward flipping)

        store_vec.append(movevec)  # Record this attempt regardless of whether it was accepted, energetically rejected, or overlap-rejected.

        if count > 0:  # Only begin equilibrium tracking once at least one move has been accepted.
            min_e_try = min(row[0] for row in store_vec)  # Lowest energy seen anywhere in the full history so far.
            if min_e_try < min_e:  # this history contains an energy lower than the best known so far
                min_e = min_e_try  # Record the newly discovered global minimum.
                min_count = 0  # Reset the no-improvement counter -- a new minimum was just found.
            else:
                min_count += 1  # No new minimum this move -- increment the number of consecutive attempts without improvement.

        if not E_check:  # Before E_low is crossed, keep updating anneal_start to the current move; once E_check becomes true, anneal_start freezes at the crossing point.
            anneal_start = total_moves  # keep moving the annealing start marker along with the current move count

        if total_moves - anneal_start > anneal_steps and not check1:  # Transition from annealing to low-temperature MC once anneal_steps have elapsed (`not check1` makes this one-time).
            std = std_stages[1]  # Smaller trial-angle width for more localized changes.
            check1 = 1  # Mark that the annealing period has ended.
            E_ref = 1e-30  # Effectively zero -- makes acceptance of energetically unfavorable moves essentially impossible.
            min_count = 0  # Reassess convergence fresh in this low-temperature stage.

        if min_count > equilibrium_cutoff and check1:  # equilibrium_cutoff attempts without a new minimum, and annealing finished: stop stochastic sampling, begin deterministic refinement.

            # ---------------------------------------------------------------
            # REFINEMENT: NEVER-RETIRE COORDINATE DESCENT + JOINT MOVES + BOUNDED LOCAL REHEAT
            # ---------------------------------------------------------------

            max_delta_deg = 2.0  # Maximum hinge rotation tested during refinement.
            min_delta_deg = 0.5  # Smallest allowed refinement step; once a hinge's step reaches this without improvement, it's considered resting.
            delta_factor = 0.5  # Factor by which an unsuccessful step is reduced (halved) each time.
            lastenergy = store_vec[-1][0]  # Reference energy for refinement, starting from wherever Phase 1-3 left off.
            refinement_start_hinge_vec = hinge_vec.copy()  # fixed reference point for the whole refinement call -- every move below is bounded relative to THIS, not wherever a previous round left off
            best_patch_arr, best_shape_arr, best_hinge_vec, best_energy = patch_arr.copy(), shape_arr.copy(), hinge_vec.copy(), lastenergy  # Checkpoint of the lowest-energy state seen anywhere during refinement; returned at the end instead of wherever the last accepted move happened to leave things.

            for reheat_round in range(max_reheat_rounds + 1):  # Each round: coordinate+joint descent to a stall, then one bounded reheat burst, unless the reheat budget is exhausted.

                new_forward = forward_direction.copy()  # Start refinement searching in the same preferred directions established during annealing.
                hinge_deltas = {hinge: max_delta_deg for hinge in hingenum}  # Every movable hinge gets its own independent trial step size, initially the maximum.
                hinge_resting = {hinge: False for hinge in hingenum}  # True once THIS hinge's own step has shrunk to min_delta_deg and still failed -- distinct from hinge_deltas, which tracks step size.

                while not all(hinge_resting.values()):  # Keep sweeping until every hinge has been shrunk down to the floor and failed there.
                    any_improved_this_sweep = False  # Tracks whether ANY hinge improved during this particular sweep.

                    for hinge in hingenum:  # Single-hinge coordinate-descent pass -- resting hinges are skipped THIS sweep, but never permanently.
                        # Resting hinges have already shrunk their step to the minimum without improving
                        if hinge_resting[hinge]:
                            continue  # Skip -- this hinge is resting for now, but will be reopened below if anything else improves.

                        delta = hinge_deltas[hinge] * new_forward[hinge]  # Signed rotation to test: magnitude from hinge_deltas, direction from new_forward.
                        patch_gd, shape_gd = patch_arr.copy(), shape_arr.copy()  # Copies so the refinement move can be tested without modifying the accepted geometry.
                        hinge_vec_gd = hinge_vec.copy()  # Same copy-for-testing reasoning, for the hinge-angle vector.
                        patch_gd, shape_gd = translate_to_origin(patch_gd, shape_gd, linelist, hinge)  # Move the selected hinge to the origin so the trial rotation is about it.
                        patch_gd, shape_gd, hinge_vec_gd = rotate(shape_gd, patch_start_ind, patch_end_ind, linelist, hinge_vec_gd, hinge, hingenum, delta)  # Rotate everything right of this hinge by the trial step.
                        patch_gd, shape_gd = translate_back(patch_gd, shape_gd)  # Return the trial structure to the global coordinate system.

                        if _within_refinement_bounds(hinge_vec_gd, [hinge], refinement_start_hinge_vec, max_refinement_deviation_deg) and not check_overlap(shape_gd, polycount):  # only proceed if this hinge is still within its allowed drift from refinement's start, AND the geometry is valid.
                            energy_try = energy_math(patch_gd, mask_arr, v_xmat, h_xmat, v_ymat, h_ymat, Ml_mat)  # Energy of this refinement trial.
                            if energy_try < lastenergy:  # Refinement is deterministic -- only strictly lower-energy states are accepted.
                                patch_arr, shape_arr, hinge_vec = (patch_gd, shape_gd, hinge_vec_gd)  # Accept the lower-energy trial geometry and hinge angles.
                                store_vec.append([energy_try, energy_try - lastenergy])  # Log this accepted refinement move to the full history.
                                accept_store_vec.append([energy_try, energy_try - lastenergy])  # And to the accepted-only history.
                                lastenergy = energy_try  # Update the reference energy for the next refinement trial.
                                if lastenergy < best_energy:  # New global best found during refinement -- update the checkpoint.
                                    # Save independent copies (.copy()) so later moves can't alter the checkpoint
                                    best_patch_arr, best_shape_arr, best_hinge_vec, best_energy = patch_arr.copy(), shape_arr.copy(), hinge_vec.copy(), lastenergy
                                hinge_deltas[hinge] = max_delta_deg  # This hinge is productive -- reset ITS OWN step back to max.
                                any_improved_this_sweep = True  # Something improved this sweep -- the outer while loop will keep going.
                                continue  # Move on to the next hinge in this sweep.

                        new_forward[hinge] *= -1  # Step failed (out of bounds, overlap, or no improvement): flip direction, shrink step.
                        hinge_deltas[hinge] = max(hinge_deltas[hinge] * delta_factor, min_delta_deg)  # Halve the step, but never below min_delta_deg.
                        if hinge_deltas[hinge] <= min_delta_deg:  # step has reached the floor and this hinge still failed
                            hinge_resting[hinge] = True  # Shrunk to the floor and still failing -- rest THIS hinge (not permanently: reopened below whenever anything elsewhere improves).

                    if any_improved_this_sweep:  # Something improved somewhere this sweep -- reopen every RESTING hinge for a fresh chance, without disturbing hinges still actively shrinking.
                        for hinge in hingenum:  # loop over all movable hinges
                            if hinge_resting[hinge]:  # only hinges that were resting get reopened
                                hinge_resting[hinge] = False  # Give this resting hinge another chance -- the landscape may have changed for it too.
                                hinge_deltas[hinge] = max_delta_deg  # Reopen at the maximum step size.
                        continue  # Go back to the top of the while loop for another sweep.

                    for _joint_try in range(joint_attempts):  # Every hinge is resting (single-hinge search exhausted): try up to joint_attempts fresh random joint moves before falling back to reheat.
                        # A joint move needs at least 2 hinges, and is attempted only with probability joint_step_prob
                        # (np.random.rand() is a uniform random number in [0, 1))
                        if not (len(hingenum) > 1 and np.random.rand() < joint_step_prob):
                            continue  # Either only one hinge exists (no joint move possible) or this attempt's random roll didn't fire -- skip to the next attempt.
                        n_joint = np.random.randint(2, len(hingenum)+1)  # How many hinges to move together this attempt (at least 2, up to all of them).
                        joint_hinges = np.sort(np.random.choice(hingenum, size=n_joint, replace=False))  # Which hinges to move together.
                        joint_signs = np.random.choice([-1.0, 1.0], size=n_joint)  # Genuinely random directions per attempt, not just each hinge's last coordinate-descent direction.
                        joint_deltas = np.array([hinge_deltas[h] for h in joint_hinges]) * joint_signs * 0.5  # Half-size steps -- several hinges moving together, more conservative than one at a time.

                        patch_gd, shape_gd = patch_arr.copy(), shape_arr.copy()  # Copies so the joint trial can be tested without modifying the accepted geometry.
                        hinge_vec_gd = hinge_vec.copy()  # Same copy-for-testing reasoning, for the hinge-angle vector.
                        for k, hinge in enumerate(joint_hinges):  # Apply each hinge's rotation in turn, accumulating the combined joint move.
                            patch_gd, shape_gd = translate_to_origin(patch_gd, shape_gd, linelist, hinge)  # Move this hinge to the origin so its rotation is about it.
                            patch_gd, shape_gd, hinge_vec_gd = rotate(shape_gd, patch_start_ind, patch_end_ind, linelist, hinge_vec_gd, hinge, hingenum, joint_deltas[k])  # Apply this hinge's share of the joint move.
                            patch_gd, shape_gd = translate_back(patch_gd, shape_gd)  # Return to the global coordinate system before the next hinge in the joint move.

                        if _within_refinement_bounds(hinge_vec_gd, joint_hinges, refinement_start_hinge_vec, max_refinement_deviation_deg) and not check_overlap(shape_gd, polycount):  # every touched hinge must still be within bounds, AND the combined geometry must be valid.
                            energy_try = energy_math(patch_gd, mask_arr, v_xmat, h_xmat, v_ymat, h_ymat, Ml_mat)  # Energy of this joint-move trial.
                            if energy_try < lastenergy:  # Joint moves are also deterministic -- only accept if strictly lower energy.
                                patch_arr, shape_arr, hinge_vec = (patch_gd, shape_gd, hinge_vec_gd)  # Accept the lower-energy joint-move geometry and hinge angles.
                                store_vec.append([energy_try, energy_try - lastenergy])  # Log this accepted joint move to the full history.
                                accept_store_vec.append([energy_try, energy_try - lastenergy])  # And to the accepted-only history.
                                lastenergy = energy_try  # Update the reference energy.
                                if lastenergy < best_energy:  # New global best found via a joint move -- update the checkpoint.
                                    # Save independent copies of the new best joint-move state
                                    best_patch_arr, best_shape_arr, best_hinge_vec, best_energy = patch_arr.copy(), shape_arr.copy(), hinge_vec.copy(), lastenergy
                                for hinge in hingenum:  # Joint move worked -- every hinge was resting at this point anyway, so reopening all of them is correct here.
                                    hinge_resting[hinge] = False  # mark this hinge active again
                                    hinge_deltas[hinge] = max_delta_deg  # and give it the full step size again
                                break  # Stop trying further joint attempts this round -- go back to single-hinge descent on the newly-reopened hinges.

                # Descent has stalled. If this was the last allowed round, stop; otherwise try a reheat burst below.
                if reheat_round == max_reheat_rounds:
                    break  # Out of reheat budget -- return the current configuration as final.

                any_accepted = False  # Tracks whether this reheat burst accepted anything at all.
                for _ in range(reheat_moves):  # Attempt reheat_moves Metropolis trial moves in this burst.
                    n_move = np.random.randint(1, len(hingenum)+1)  # How many hinges to move together this reheat trial.
                    reheat_choices = np.sort(np.random.choice(hingenum, size=n_move, replace=False))  # Which hinges to move.
                    reheat_angles = np.random.normal(0, reheat_std, n_move)  # Fully bidirectional Gaussian rotation angles -- no forward_direction constraint during reheat.

                    patch_gd, shape_gd = patch_arr.copy(), shape_arr.copy()  # Copies so the reheat trial can be tested without modifying the accepted geometry.
                    hinge_vec_gd = hinge_vec.copy()  # Same copy-for-testing reasoning, for the hinge-angle vector.
                    for k, hinge in enumerate(reheat_choices):  # Apply each selected hinge's rotation in turn.
                        patch_gd, shape_gd = translate_to_origin(patch_gd, shape_gd, linelist, hinge)  # Move this hinge to the origin so its rotation is about it.
                        patch_gd, shape_gd, hinge_vec_gd = rotate(shape_gd, patch_start_ind, patch_end_ind, linelist, hinge_vec_gd, hinge, hingenum, reheat_angles[k])  # Apply this hinge's reheat rotation.
                        patch_gd, shape_gd = translate_back(patch_gd, shape_gd)  # Return to the global coordinate system before the next hinge.

                    if not _within_refinement_bounds(hinge_vec_gd, reheat_choices, refinement_start_hinge_vec, max_refinement_deviation_deg):  # reheat is the mechanism most likely to wander -- it has no built-in step cap of its own, unlike coordinate descent/joint moves.
                        continue  # Skip this trial entirely -- it would push a hinge outside the allowed vicinity, so don't even evaluate its energy.
                    if not check_overlap(shape_gd, polycount):  # Only evaluate energy when the (in-bounds) reheat trial geometry is also valid.
                        energy_try = energy_math(patch_gd, mask_arr, v_xmat, h_xmat, v_ymat, h_ymat, Ml_mat)  # Energy of this reheat trial.
                        d_energy = energy_try - lastenergy  # Change in energy relative to the current refinement state.
                        boltze = 2.0 if d_energy <= 0 else np.exp(-d_energy / reheat_E_ref)  # Metropolis acceptance probability at the small, fixed reheat temperature.
                        if np.random.rand() <= boltze:  # Accept this reheat move (possibly uphill, per the Metropolis criterion above).
                            patch_arr, shape_arr, hinge_vec = (patch_gd, shape_gd, hinge_vec_gd)  # Replace the current state with the accepted reheat trial.
                            store_vec.append([energy_try, d_energy])  # Log this accepted reheat move to the full history.
                            accept_store_vec.append([energy_try, d_energy])  # And to the accepted-only history.
                            lastenergy = energy_try  # Update the reference energy for subsequent reheat trials.
                            if lastenergy < best_energy:  # Reheat can also accept a slightly uphill move (that's the point), so this check only fires on genuine improvements.
                                # Save independent copies of the new best reheat state
                                best_patch_arr, best_shape_arr, best_hinge_vec, best_energy = patch_arr.copy(), shape_arr.copy(), hinge_vec.copy(), lastenergy
                            forward_direction = forward_direction.copy()  # Copy before mutating, so other references to the old array aren't affected.
                            forward_direction[reheat_choices] = np.sign(reheat_angles)  # Warm-start the next coordinate-descent round from whichever direction reheat just moved these hinges.
                            any_accepted = True  # Record that this reheat burst found at least one acceptable move.

                if not any_accepted:  # the whole reheat burst failed to move anywhere acceptable
                    break  # Reheating found nothing either -- no more available improvement, stop here.

            descriptor, _ = _centroid_descriptor_from_shape_arr(best_shape_arr, linelist, normalize=normalize_descriptor)  # computed here for free -- best_shape_arr is already sitting in memory, no reconstruction needed
            return np.array(best_patch_arr), np.array(best_hinge_vec), descriptor  # Return the best (lowest-energy) state ever seen during refinement, not necessarily wherever the last accepted move happened to leave things.

        if E_check and not check1:  # After annealing has started (E_check true) but before the annealing period has finished (check1 false).
            if anneal_rate:  # only lower E_ref if a nonzero cooling rate was given
                E_ref = max(E_ref_initial - anneal_rate * counte, 1e-30)  # Decrease E_ref linearly with the annealing step count; the 1e-30 floor prevents E_ref reaching zero/negative.
            counte += 1  # Increment the annealing-step counter regardless of whether anneal_rate itself is zero.

    descriptor, _ = _centroid_descriptor_from_shape_arr(shape_arr, linelist, normalize=normalize_descriptor)  # computed here for free -- shape_arr is already sitting in memory, no reconstruction needed
    return np.array(patch_arr), np.array(hinge_vec), descriptor  # Main loop reached `moves` before the equilibrium criterion triggered refinement -- return the configuration reached at the end of the Monte Carlo simulation.


# Helper for the Monte Carlo below. During annealing each hinge is "locked" to keep moving in one direction
# (mimicking momentum). This helper un-locks (flips) a hinge's direction once it has failed too many times in a row.
def _decay_hinge_direction(hinges_rejected, forward_direction, angle_counter, direction_decay_cutoff):
    '''Lets a hinge's locked annealing direction flip after it has failed too many times in a row.

    During annealing each hinge is only allowed to keep turning the way it was last moving. angle_counter counts how
    many consecutive moves of that hinge were rejected. Once a hinge reaches direction_decay_cutoff failures, its
    direction in forward_direction is reversed and its counter is reset. Physically: momentum eventually loses to a
    strong enough restoring force, so a chain does not get stuck in a stretched-out shape just because a hinge was
    moving outward when annealing began. forward_direction and angle_counter are changed in place.
    Inputs:
        hinges_rejected: the hinges that were part of the rejected move
        forward_direction: array of +1 / -1, the allowed direction of every hinge
        angle_counter: array of consecutive-failure counts
        direction_decay_cutoff: number of failures that triggers a flip
    Outputs:
        none (the two arrays are edited directly)'''
    for h in hinges_rejected:  # every hinge involved in the rejected trial
        if angle_counter[h] >= direction_decay_cutoff:  # this hinge has failed enough times in a row
            forward_direction[h] *= -1  # flip its allowed direction (+1 <-> -1)
            angle_counter[h] = 1  # restart its failure streak for the new direction


# Helper for the refinement stage: checks that a trial move keeps every touched hinge close to where refinement
# started, so refinement only polishes the fold that annealing found instead of wandering to a different fold.
def _within_refinement_bounds(hinge_vec_trial, hinges_touched, refinement_start_hinge_vec, max_refinement_deviation_deg):
    '''True if every touched hinge's angle in hinge_vec_trial is still within max_refinement_deviation_deg of
    where it stood when refinement began. Used to keep every refinement-stage move (single-hinge, joint, and
    reheat alike) strictly local to the vicinity of the resting place annealing actually reached, rather than
    letting refinement -- especially the stochastic reheat step, which has no built-in step-size cap the way
    coordinate descent and joint moves do -- wander into an entirely different conformation. Refinement is
    meant to fine-tune the nearby minimum, not discover new ones.'''
    # all(...) is True only if the condition holds for every touched hinge h
    return all(abs(hinge_vec_trial[h] - refinement_start_hinge_vec[h]) <= max_refinement_deviation_deg for h in hinges_touched)


# ===================================================================================================
# _centroid_descriptor_from_shape_arr(): THE core shape descriptor. For n shapes it returns the n(n-1)/2
# distances between every pair of shape centroids. Distances don't change when the whole structure is
# moved, rotated, or mirrored, so two runs folded into the same physical shape give the same descriptor.
# ===================================================================================================
# def line: normalize=True divides by the largest distance so overall size/scale doesn't matter.
def _centroid_descriptor_from_shape_arr(shape_arr, linelist, normalize=True):
    '''Turns a folded structure into a fixed-length list of numbers (its "descriptor" or fingerprint).

    The descriptor is the distance between the area-centers (centroids) of every pair of particles. Two folds that
    look the same have nearly the same descriptor, no matter where the whole structure sits or how it is rotated,
    and it is not thrown off by small per-run overlap changes. Clustering on descriptors therefore groups runs by
    what the fold LOOKS like rather than by raw hinge angles.
    Inputs:
        shape_arr: edge end points of every particle (from generate() / the MC run)
        linelist: number of edges of each particle
        normalize: if True, divide all distances by the largest one so the descriptor is size-independent
    Outputs:
        descriptor: 1-D array with n_particles * (n_particles - 1) / 2 entries
        centroids: 2 x n_particles array of the particle centers'''
    n_shapes = len(linelist)  # one entry in linelist per shape
    # np.triu_indices(n, k=1) gives the (row, col) index pairs above the matrix diagonal, i.e. every pair i<j.
    iu = np.triu_indices(n_shapes, k=1)
    # List comprehension: for each shape's polygon, compute (area, centroid) and keep [1] = the centroid.
    centroids = np.array([_polygon_area_and_centroid(verts)[1] for verts in _shape_polygon_vertices(shape_arr, linelist)])
    # Broadcasting trick for ALL pairwise distances at once: centroids[:, None, :] is (n,1,2) and
    # centroids[None, :, :] is (1,n,2); their difference is (n,n,2). Square, sum over x/y, sqrt -> (n x n) matrix.
    dists = np.sqrt(((centroids[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=-1))
    row = dists[iu]  # pick the upper-triangle entries -> a flat vector, each unordered pair once
    if normalize:  # optional scale-invariance
        row = row / np.max(row)  # divide by the largest distance so values lie in (0, 1]
    return row, centroids  # descriptor vector and the centroids (for plotting)


# ===================================================================================================
# _polygon_area_and_centroid(): geometry helper; area and center of mass of one flat polygon.
# ===================================================================================================
# def line: verts = (n x 2) corners in perimeter order.
def _polygon_area_and_centroid(verts):
    '''Signed area and centroid of a simple polygon via the standard shoelace formulas.
    verts: (n,2) ordered vertex loop. Sign of the returned area follows the vertices' winding direction.'''
    x = verts[:,0]  # all x coordinates (column 0)
    y = verts[:,1]  # all y coordinates (column 1)
    x1 = np.roll(x, -1)  # np.roll shifts by one, so x1[i] = x[i+1] (the NEXT vertex, wrapping last -> first)
    y1 = np.roll(y, -1)  # same for y: next vertex's y coordinate
    cross = x*y1 - x1*y  # element-wise 2-D cross product of consecutive vertices (shoelace terms)
    area = 0.5*np.sum(cross)  # shoelace formula: signed polygon area (positive if counter-clockwise)
    cx = np.sum(cross*(x+x1))/(6*area)  # standard centroid formula, x component
    cy = np.sum(cross*(y+y1))/(6*area)  # standard centroid formula, y component
    return area, np.array([cx, cy])  # area and the (x, y) centroid as a length-2 array


# ===================================================================================================
# _shape_polygon_vertices(): turn the edge-segment storage of shape_arr back into one polygon per shape.
# Needed to compute each shape's area and centroid (center of mass for a uniform flat plate).
# ===================================================================================================
# def line: shape_arr (2 x total endpoints), linelist (number of edges of each shape).
def _shape_polygon_vertices(shape_arr, linelist):
    '''Reconstructs each shape's ordered polygon vertex loop from shape_arr, for use in area-based
    (filled-lamina) mass calculations. shape_arr stores each shape as linelist[i] independent 2-point
    edge segments (mirroring shapeplots()' per-shape slicing, shape_end += linelist[i]*2) rather than
    a deduplicated, connectivity-ordered vertex list, so the corner points must be recovered here.
    Every shape type in this codebase (square, triangle, kite, and the convex-square/cst/scst/tcss
    families) is a simple convex polygon, so sorting each shape's unique corner points by angle around
    their own centroid recovers the correct perimeter winding regardless of how the segments were stored.
    Returns a list of (linelist[i], 2) vertex arrays, one per shape, in shape order.'''
    polygons = []  # will collect one vertex array per shape
    shape_start = 0  # column index in shape_arr where the current shape's points begin
    for n_sides in linelist:  # walk through the shapes in chain order; n_sides = this shape's number of edges
        shape_end = shape_start + n_sides * 2  # each edge contributes 2 columns (start point, end point)
        # Slice [:, a:b] = both rows (x and y), columns a..b-1 -> this shape's points; .T makes it (points x 2).
        chunk = shape_arr[:, shape_start:shape_end].T #all segment endpoints for this shape, as (2*n_sides, 2) points
        # Rounding to 8 decimals removes tiny floating-point differences; np.unique(axis=0) keeps distinct rows.
        verts = np.unique(np.round(chunk, 8), axis=0) #dedupe shared corners (each of the n_sides corners appears in two segments)
        center = verts.mean(axis=0)  # average of the corner points (column-wise mean) -> a point inside the shape
        # arctan2(dy, dx) gives each corner's angle (radians) as seen from that interior point.
        angles = np.arctan2(verts[:,1]-center[1], verts[:,0]-center[0])
        # np.argsort gives the order that sorts the angles; reorder vertices so they go around the perimeter.
        verts = verts[np.argsort(angles)] #convex polygon -> angular sort around its own centroid recovers perimeter order
        polygons.append(verts)  # store this shape's ordered corner loop
        shape_start = shape_end  # next shape's points begin where this one's ended
    return polygons  # list of (n_sides x 2) arrays, one per shape


# show_final_structure: plot the starting structure, then apply the final hinge angles from a simulation and plot the
# folded result -- a quick visual check of a simulated fold.
def show_final_structure(shape_arr, patch_arr, patch_start_ind, patch_end_ind, linelist, hinge_vec, hingenum, final_hinges):
    '''Draws a chain before and after folding: first the flat starting structure, then the structure with the final
    hinge angles of one simulation applied (one rotate_once() per movable hinge).
    Inputs:
        shape_arr, patch_arr, hinge_vec: the flat starting geometry
        patch_start_ind, patch_end_ind, linelist: geometry bookkeeping from generate()
        hingenum: movable hinge indices
        final_hinges: full-length vector of final hinge angles (one per junction, like hinge_vec)
    Outputs:
        none (two figures are shown)'''

    patch_arr1 = copy.deepcopy(patch_arr)  # working copy of the patches (original left untouched)
    shape_arr1 = copy.deepcopy(shape_arr)  # working copy of the shapes
    hinge_vec1 = copy.deepcopy(hinge_vec)  # working copy of the hinge angles
    shapeplots(shape_arr1, linelist, mag_vecs = patch_arr1, figsize = (6,5))  # plot the starting (usually flat) structure with arrows
    for i in range(len(hingenum)):  # for every movable hinge
        hingechoice = hingenum[i]  # junction index of this hinge
        # Rotation needed = final angle minus starting angle at this hinge.
        # final_hinges and hinge_vec are FULL-length (one entry per junction), so index them by the junction number
        # hingechoice, not by the loop counter i.
        angle = final_hinges[hingechoice] - hinge_vec[hingechoice]
        # Apply that rotation (translate -> rotate -> translate back)
        patch_arr1, shape_arr1, hinge_vec1 = rotate_once(patch_arr1, shape_arr1, patch_start_ind, patch_end_ind, linelist, hinge_vec1, hingechoice, hingenum, angle)

    shapeplots(shape_arr1, linelist, mag_vecs = patch_arr1, title = str(i)) #Display the final folded orientation (title = last loop index)


# =====================================================================================================
# mod_multihinge_runrun_parallel()
# Where this fits: runs `sims` independent folding simulations of the same chain in parallel on all CPU
# cores and gathers the results into arrays. Because MC folding is random, different simulations end in
# different folded states; this ensemble is later clustered (_cluster_by_hinge_count, Stage 5) to
# find the distinct fold "families" and their populations, which are compared with experiments.
# =====================================================================================================
# def line: inputs are passed straight through to mod_multihinge_magrun_forward(); sims = number of runs.
def mod_multihinge_runrun_parallel(patch_arr, shape_arr, hinge_vec, hingenum, linelist, patch_start_ind, patch_end_ind, polycount, moves, std,
                                    E_ref_initial, E_low, anneal_rate, sims, mask_arr, v_xmat, h_xmat, v_ymat, h_ymat, Ml_mat, shape_ind,
                                    changes_dict, anneal_steps, equilibrium_cutoff, change_overlap = True, joint_step_prob=0.5, joint_attempts=5,
                                    reheat_std=1.0, reheat_E_ref=1e-4, reheat_moves=50, max_reheat_rounds=3, direction_decay_cutoff=15,
                                    max_refinement_deviation_deg=10.0, normalize_descriptor=True):
    '''Runs `sims` independent folding simulations of the same chain in parallel, one per CPU core.

    Every run starts from the same flat structure but uses its own random numbers (and, if change_overlap is True,
    its own random interface overlap), so the collection of end states samples which folds the chain can reach and
    how often. Uses Python's multiprocessing Pool, which is why scripts that call this need the
    `if __name__ == '__main__':` guard.
    Inputs:
        all of mod_multihinge_magrun_forward()'s inputs, plus
        sims: number of independent simulations to run
    Outputs:
        final_hinges: (sims x n_junctions) array, one row of final hinge angles per run
        final_e: (sims,) array of final energies (J)
        final_descriptors: (sims x n_pairs) array, one shape fingerprint per run (same row order)'''

    # np.zeros((rows, cols)) creates an all-zero 2D array: one row per simulation, one column per movable hinge.
    final_hinges = np.zeros((sims,len(hingenum))) #Initialize an array to store all final hinge conformations
    final_e = np.zeros(sims) #Initialize vector to store final energy state of each fold
    n_shapes = len(linelist)  # number of shapes in the chain (linelist has one entry per shape)
    # Number of distinct shape pairs = n(n-1)/2 ("//" is integer division), i.e. the descriptor length.
    final_descriptors = np.zeros((sims, n_shapes*(n_shapes-1)//2))  # one pairwise-centroid-distance descriptor row per simulation

    num_workers = mp.cpu_count() #Determine the number of available cpu cores
    # A Pool is a set of worker processes; each can run one simulation at a time, in parallel with the others.
    pool = mp.Pool(processes = num_workers) #Instantiate the worker pool

    results = [] #Initialize results for multiprocessing pool
    for i in range(sims): #For loop runs through all simulations
        #Use multiprocessing pool to assign tasks to worker function magrun. Each instance of magrun performs one full monte carlo simulation. These can be applied asynchronously
        #because each simulation is independent
        # apply_async(func, args_tuple, kwargs_dict) queues func(*args, **kwargs) and returns immediately with a
        # placeholder "AsyncResult"; the actual output is fetched later with .get().
        result = pool.apply_async(mod_multihinge_magrun_forward,(patch_arr, shape_arr, hinge_vec, hingenum, linelist, patch_start_ind, patch_end_ind,
                                                             polycount, moves, std, E_ref_initial, E_low, anneal_rate, mask_arr, v_xmat, h_xmat,
                                                             v_ymat, h_ymat, Ml_mat, shape_ind, changes_dict, anneal_steps,
                                                             equilibrium_cutoff, change_overlap),
                                   dict(joint_step_prob=joint_step_prob, joint_attempts=joint_attempts, reheat_std=reheat_std, reheat_E_ref=reheat_E_ref,
                                        reheat_moves=reheat_moves, max_reheat_rounds=max_reheat_rounds, direction_decay_cutoff=direction_decay_cutoff,
                                        max_refinement_deviation_deg=max_refinement_deviation_deg, normalize_descriptor=normalize_descriptor))
        results.append(result) #append the results of each instance of the process pool

    pool.close() #close the process pool
    pool.join() #join the process pool
    # (close = accept no new tasks; join = wait here until every queued simulation has finished)

    gc.collect()  # run Python's garbage collector to free memory left over from the worker processes

    processed_results = [result.get() for result in results] #process the multiprocessing results
    # Each entry is the tuple (save_hinge_vec, E, descriptor) returned by mod_multihinge_magrun_forward.

    for i in range(len(processed_results)): #loop through all processed results
        save_hinge_vec, E, descriptor = processed_results[i] #record outputs from each simulation
        #For all hinges that actually move
        for j in range(len(hingenum)): #loop through number of movable hinges
            # hingenum[j] is the index of the j-th movable hinge inside the full hinge_vec (fixed joints skipped).
            final_hinges[i,j]= save_hinge_vec[hingenum[j]] #Place all values of the final hinge angles into their corresponding index in final_hinges
            final_e[i] = E #The minimum energy of a fold is stored
        # final_descriptors[i,:] = "row i, every column": fill that whole row with this simulation's descriptor.
        final_descriptors[i,:] = descriptor #Place this simulation's descriptor into its row

    return final_hinges, final_e, final_descriptors  # (sims x hinges) angles, (sims,) energies, (sims x pairs) descriptors


##################################################################################################################
# STAGE 5 -- GROUP THE FINAL FOLDS INTO FOLD FAMILIES
##################################################################################################################
# Hundreds of runs give hundreds of slightly different end states. Clustering groups runs whose folds LOOK alike
# (using the shape descriptor, i.e. the distances between particle centers). KMeans is used for chains with up to 5
# movable hinges, HDBSCAN for 6 or more. cluster_stats() then turns the groups into results: the probability of each
# fold (fraction of runs that ended in it), its energy, and its spread. show_probable_structures() draws one
# representative of each fold family.
##################################################################################################################


# ===================================================================================================
# _cluster_by_hinge_count(): the central "which clustering method?" switch used by the matching/optimization
# pipeline. Few movable hinges (<=5): KMeans with an automatically chosen k. Many hinges (>=6): HDBSCAN,
# either auto-tuned by a parameter sweep (slow, accurate) or with fixed defaults (fast, for inner loops).
# ===================================================================================================
# def line: n_hinges = number of movable hinges; cluster_max = hard cap on the cluster count.
def _cluster_by_hinge_count(final_descriptors, final_hinges, final_e, n_hinges, cluster_max, hdbscan_sweep=True,
                             hdbscan_defaults=None, sweep_kwargs=None, print_statement=False):
    '''Groups the final states of many runs into distinct fold "families" (clusters).

    This is the single clustering entry point used by the whole pipeline. Clustering happens on the shape
    descriptors (what each fold looks like), and two methods are used depending on how many hinges move:
        5 or fewer movable hinges -> KMeans. cluster_num_fast() first picks the number of clusters k (searching up
            to min(2**n_hinges, cluster_max)), then min_cluster_centers_from_descriptors() fits KMeans with that k.
        6 or more movable hinges -> HDBSCAN, a density-based method that finds the number of clusters by itself
            and labels runs that do not clearly belong anywhere as "noise" (label -1). Its settings either come from
            a full hdbscan_parameter_sweep() (hdbscan_sweep=True, slower) or from the fixed hdbscan_defaults
            (hdbscan_sweep=False, fast; used inside big batch runs).
    Each cluster is represented by the hinge angles of its lowest-energy real member, so the output can be fed
    straight into cluster_stats() and show_probable_structures().
    Inputs:
        final_descriptors, final_hinges, final_e: outputs of mod_multihinge_runrun_parallel()
        n_hinges: number of movable hinges (len(hingenum)); decides which method runs
        cluster_max: hard upper limit on the number of clusters
        hdbscan_sweep: True = tune HDBSCAN with a parameter sweep; False = use hdbscan_defaults
        hdbscan_defaults: HDBSCAN settings used when hdbscan_sweep is False (defaults to min_cluster_size=12,
            min_samples=2, cluster_selection_epsilon=0.2, cluster_selection_method='leaf')
        sweep_kwargs: extra settings passed to hdbscan_parameter_sweep()
        print_statement: True prints progress information
    Outputs:
        clustercenters: (k x n_junctions) array, the representative hinge angles of each cluster
        cluster_labels: (runs,) array, which cluster each run belongs to (-1 = noise, HDBSCAN only)
        clusternumber: k, the number of clusters found'''
    if n_hinges <= 5:  # small structures: KMeans branch
        ceiling = min(2 ** n_hinges, cluster_max)  # upper limit on k: 2 states per hinge -> 2**n combos, capped
        # cluster_num_fast() (defined elsewhere) picks the best k by scanning candidate cluster counts and scoring
        # them (silhouette / Davies-Bouldin / gap statistic); initial_max sets the first search ceiling.
        clusternumber = cluster_num_fast(final_descriptors, ceiling, states=3, Plot=False, gap_B=15, gap_seed=0,
                                          initial_max=3 * n_hinges, coarse_step=2, print_statement=print_statement)
        # Run KMeans with that k and pick each cluster's lowest-energy representative.
        clustercenters, cluster_labels, clusternumber = min_cluster_centers_from_descriptors(final_descriptors, final_hinges, final_e, clusternumber)
        return clustercenters, cluster_labels, clusternumber  # done; the HDBSCAN code below is skipped

    if hdbscan_sweep:  # large structure, accurate mode: auto-tune HDBSCAN first
        target_range = (3 * n_hinges, min(2 ** n_hinges, cluster_max))  # expected number of fold families (low, high)
        # Run the full grid search, ranking combinations toward that cluster-count range.
        df = hdbscan_parameter_sweep(final_descriptors, final_hinges, final_e, target_n_clusters_range=target_range,
                                      verbose=print_statement, **(sweep_kwargs or {}))
        best = df.iloc[0]  # .iloc[0] = first row by position = highest rank_score combination
        best_min_samples = None if pd.isna(best.min_samples) else int(best.min_samples)  # guards against a sweep grid that included None (sklearn's own "use min_cluster_size" default) -- pandas stores that as NaN in an otherwise-numeric column
        # Re-cluster with the winning settings, this time also computing the representative hinge vectors.
        clustercenters, cluster_labels, clusternumber, n_noise = hdbscan_cluster_centers_from_descriptors(
            final_descriptors, final_hinges, final_e, min_cluster_size=int(best.min_cluster_size), min_samples=best_min_samples,
            cluster_selection_epsilon=float(best.cluster_selection_epsilon), cluster_selection_method=best.cluster_selection_method)
    else:  # large structure, fast mode (inside optimization loops): skip the sweep
        # HDBSCAN settings found to work well on this project's data.
        defaults = dict(min_cluster_size=12, min_samples=2, cluster_selection_epsilon=0.2, cluster_selection_method='leaf')
        defaults.update(hdbscan_defaults or {})  # any user-supplied values overwrite the matching defaults
        # Cluster directly with these settings (**defaults unpacks the dict into keyword arguments).
        clustercenters, cluster_labels, clusternumber, n_noise = hdbscan_cluster_centers_from_descriptors(
            final_descriptors, final_hinges, final_e, **defaults)

    if print_statement:  # optional progress report
        print(f'  _cluster_by_hinge_count: {clusternumber} clusters, {n_noise} noise points ({n_hinges} hinges, hdbscan_sweep={hdbscan_sweep})')  # summary line
    return clustercenters, cluster_labels, clusternumber  # same 3 outputs as the KMeans branch (n_noise not returned)


# =====================================================================================================
# cluster_num_fast()
# Where this fits: chooses the number of fold families (k) for KMeans, quickly enough to be used inside big
# sweeps and the parameter optimization.
# =====================================================================================================
# def line: initial_max/coarse_step control the adaptive search; print_statement toggles progress messages.
def cluster_num_fast(dataset, cluster_max, states=3, Plot=True, gap_B=15, gap_seed=0, initial_max=6, coarse_step=2, print_statement = False):
    '''Chooses how many clusters (fold families) KMeans should use.

    For each candidate k it fits KMeans and scores the result two ways: the silhouette score (higher = clusters
    are tight and well separated) and the Davies-Bouldin score (lower = better). The answer is the larger of the
    best-silhouette k and the best-Davies-Bouldin k. A gap-statistic check decides whether "just one cluster" fits
    better than any k >= 2. To save time it does not test every k up to cluster_max:
        1) it starts with a small ceiling (initial_max) and only raises it if the best k sits right at the ceiling;
        2) it scores every coarse_step-th k first, then fills in the neighbors of the best one;
        3) every score is cached so nothing is computed twice.
    Inputs:
        dataset: (runs x features) array to cluster (here: the shape descriptors)
        cluster_max: largest k that may ever be tested
        states: number of KMeans restarts per k (the best one is kept)
        Plot: True shows the two score curves
        gap_B, gap_seed: number of random reference sets and random seed for the gap-statistic check
        initial_max: starting ceiling for k
        coarse_step: stride of the first, coarse search
        print_statement: True prints progress
    Outputs:
        clusternumber: the chosen number of clusters'''
    n_samples = len(dataset)  # number of simulations (rows) being clustered
    if n_samples < 3:  # silhouette_score requires 2 <= k <= n_samples-1, so k=2 itself needs at least 3 points -- e.g. hit this with a very small r_sims during pipeline verification
        if print_statement:  # optional explanation
            # Too few runs to cluster at all: say so (if printing is on) and fall back to one cluster.
            print(f'cluster_num_fast: only {n_samples} samples -- too few for any real k>=2 clustering (silhouette needs at least 3). Returning clusternumber=1.')
        return 1  # cannot meaningfully split so few points
    if cluster_max > n_samples - 1:  # clamp rather than let silhouette_score raise -- e.g. cluster_max=10 with only 5 simulations to cluster is a real, easy-to-hit mistake at small scale
        if print_statement:  # optional warning
            # Warn that cluster_max is larger than the number of runs allows; the ceiling is lowered to n_samples - 1.
            print(f'cluster_num_fast: cluster_max={cluster_max} exceeds what {n_samples} samples support (max valid k = {n_samples-1}) -- clamping.')
        cluster_max = n_samples - 1  # largest k silhouette_score allows

    evaluated = {}  # k -> (sil, db), so a k scored in an earlier (smaller-ceiling) round is never rescored

    # Cached scorer: compute scores for k only the first time it is requested ("memoization").
    def _score(k):
        if k not in evaluated:  # not scored yet
            evaluated[k] = _score_at_k(dataset, k, states)  # score it and store in the cache
        return evaluated[k]  # (silhouette, Davies-Bouldin) for k

    current_max = min(initial_max, cluster_max)  # start with a small search ceiling

    # Search loop: may widen the ceiling several times (escalation) until the best k is not at the edge.
    while True:
        # Coarse grid of candidate k values: 2, 2+step, 2+2*step, ... up to the ceiling.
        coarse_ks = list(range(2, current_max + 1, coarse_step))
        if coarse_ks[-1] != current_max:  # the stride may skip the ceiling itself
            coarse_ks.append(current_max)  # always score the ceiling itself so escalation can detect "still improving at the edge"
        for k in coarse_ks:  # score every coarse candidate (cached ones are free)
            # Score this k (silhouette and Davies-Bouldin) and store the result in the cache.
            _score(k)

        sil_peak_k = max(evaluated, key=lambda k: evaluated[k][0])  # best silhouette seen so far, across every k scored this call
        db_peak_k = min(evaluated, key=lambda k: evaluated[k][1])  # best (lowest) Davies-Bouldin seen so far

        for center in {sil_peak_k, db_peak_k}:  # local refinement: fill in every integer around each coarse peak, since the stride could have straddled the true optimum
            # All integers within (coarse_step-1) of the peak, kept inside [2, current_max].
            for k in range(max(2, center - coarse_step + 1), min(current_max, center + coarse_step - 1) + 1):
                _score(k)  # score (or fetch from cache)

        # Re-pick the winners now that the neighbourhoods have been filled in.
        sil_clusternumber = max(evaluated, key=lambda k: evaluated[k][0])  # k with the highest silhouette
        davies_clusternumber = min(evaluated, key=lambda k: evaluated[k][1])  # k with the lowest Davies-Bouldin
        # If either winner sits at the ceiling, the true optimum might be larger than we've looked.
        at_ceiling = (sil_clusternumber == current_max or davies_clusternumber == current_max)

        if at_ceiling and current_max < cluster_max:  # room to widen the search
            current_max = min(current_max * 2, cluster_max)  # escalate and search wider next round
            continue  # repeat the search with the bigger ceiling
        break  # winners are safely inside the searched range (or no room left): done

    clusternumber = max(sil_clusternumber, davies_clusternumber)  # take the larger of the two answers

    # For single-hinge (1 column) data, check whether one cluster describes the data just as well.
    if np.shape(dataset)[1] == 1:
        clusternumber = _gap_statistic_one_cluster_check(dataset, clusternumber, states, B=gap_B, seed=gap_seed)  # may return 1

    # Optional diagnostic figure of the scores that were actually computed.
    if Plot == True:
        ks = sorted(evaluated)  # the k values that were scored, in increasing order
        km_silhouette = [evaluated[k][0] for k in ks]  # their silhouette scores
        davies_scores = [evaluated[k][1] for k in ks]  # their Davies-Bouldin scores

        fig, ax1 = plt.subplots(figsize=(10, 8))  # new figure + axes
        ax1.scatter(ks, km_silhouette, color='#08d1f9', s=240, alpha=0.8, edgecolors='black', linewidth=2)  # cyan dots
        ax1.plot(ks, km_silhouette, color='#08d1f9', linestyle='--', linewidth=2, label='Silhouette')  # dashed connecting line
        ax1.set_xlabel("Number of clusters", fontsize=14)  # x label
        ax1.set_ylabel("Silhouette score", fontsize=15)  # left y label
        ax1.tick_params(axis='x', labelsize=14)  # x tick label size
        ax1.tick_params(axis='y', labelsize=15)  # left y tick label size

        ax2 = ax1.twinx()  # second y-axis on the right sharing the same x-axis
        ax2.scatter(ks, davies_scores, color='#f1910c', s=240, alpha=0.8, edgecolors='black', linewidth=2)  # orange dots
        ax2.plot(ks, davies_scores, color='#f1910c', linestyle='--', linewidth=2, label='Davies-Bouldin')  # dashed line
        ax2.set_ylabel("Davies-Bouldin score", fontsize=15)  # right y label
        ax2.tick_params(axis='y', labelsize=15)  # right y tick label size

        ax1.grid(True)  # grid lines
        ax1.legend(loc='best')  # legend for the silhouette curve
        # Title reports how much work the adaptive search saved compared with a full scan.
        ax1.set_title(f'Evaluated {len(evaluated)} of {cluster_max - 1} possible k values (final ceiling searched: {current_max})')
        plt.show(block=False)  # display without pausing

    if print_statement:  # optional summary of how many k values were scored
        # Report how many k values were actually scored compared with a full scan.
        print(f'cluster_num_fast: evaluated {len(evaluated)} candidate k-values (states={states}) vs. up to {cluster_max - 1} in a full scan of every k')

    return clusternumber  # chosen number of fold families


# =====================================================================================================
# _score_at_k()
# Where this fits: helper for cluster_num_fast(): scores ONE candidate k, so results can be cached.
# =====================================================================================================
def _score_at_k(dataset, k, states, seed_offset=0):  # returns (best silhouette, best Davies-Bouldin) at k
    '''Best (across `states` restarts) silhouette and Davies-Bouldin scores for `dataset` at cluster count k.
    Shared scoring primitive for cluster_num_fast() below, split out so scores can be cached per-k and never
    recomputed across escalation rounds.'''
    best_sil, best_db = -np.inf, np.inf  # worst possible starting values for "maximize" and "minimize"
    for j in range(states):  # independent KMeans restarts with different seeds
        # Fit KMeans with k clusters.
        km = KMeans(n_clusters=k, init='k-means++', n_init=10, max_iter=300, tol=1e-04, random_state=seed_offset+j).fit(dataset)
        preds = km.labels_  # cluster label of each point (from the fit itself; no separate predict needed)
        best_sil = max(best_sil, silhouette_score(dataset, preds))  # keep the highest silhouette
        best_db = min(best_db, davies_bouldin_score(dataset, preds))  # keep the lowest Davies-Bouldin
    return best_sil, best_db  # best scores for this k


# =====================================================================================================
# _gap_statistic_one_cluster_check()
# Where this fits: a safety check used by cluster_num_fast for 1-D data (single hinge). Those
# functions can only pick k >= 2, so this asks: is the data really just ONE cluster (all simulations fold
# to the same state)? It compares how clustered the real data is against random uniform "no structure" data.
# =====================================================================================================
def _gap_statistic_one_cluster_check(dataset, candidate_k, states, B=15, seed=0):  # returns 1 or candidate_k
    '''Decides whether clusternumber=1 is at least as good a description of `dataset` as `candidate_k`
    clusters, using the gap statistic (Tibshirani, Walther & Hastie 2001): compares each k's within-cluster
    dispersion on the real data against B bootstrap resamples of a uniform reference distribution spanning
    the same bounding box (i.e. a "no real structure" null).

    This exists because neither a silhouette-score threshold nor a raw inertia-reduction threshold can tell
    real cluster separation apart from the variance reduction KMeans always produces just from partitioning
    space into more Voronoi cells -- verified empirically before writing this: a genuinely single-blob
    dataset still shows silhouette scores around 0.35 and 40-75% inertia reduction when forcibly split into
    2-5 clusters, so both of those signals are unusable on their own to detect "no real cluster structure".
    Only a comparison against a null/no-structure reference distribution, like the gap statistic, can tell
    the two apart.

    Inputs:
        dataset: the same clustering input passed to cluster_num_fast
        candidate_k: the cluster count cluster_num_fast's silhouette/Davies-Bouldin logic already selected
        states: same random-restart count used in cluster_num_fast
        B: number of uniform reference resamples to bootstrap per k (15 is the range Tibshirani et al.
           found sufficient; higher is more stable but costs more KMeans fits)
        seed: seed for the reference resampling, for reproducibility
    Outputs:
        1 if k=1 is not meaningfully worse than candidate_k by the standard one-standard-error rule,
        otherwise candidate_k unchanged

    Known scope limitation (kept intentionally): this only ever compares k=1 against candidate_k -- it does
    not re-derive candidate_k itself. cluster_num_fast's max(sil_clusternumber, davies_clusternumber) selection is
    a separate, pre-existing heuristic that can occasionally overfit on its own (e.g. verified picking k=5 for
    a dataset with true 2-cluster structure, since davies-bouldin barely favored 5 over 2 there). When that
    happens, this check compares 1 against the inflated candidate rather than the true k, and can overshoot
    past the true structure straight to clusternumber=1. Deliberately left this way rather than having the
    gap statistic scan the full range itself, to avoid changing multi-cluster selection behavior for anything
    other than the explicit "is 1 cluster enough" question.'''
    if candidate_k <= 1:  # already one cluster: nothing to test
        return candidate_k  # pass it through unchanged

    rng_gap = np.random.default_rng(seed)  # dedicated, seeded random generator so results are reproducible
    mins = np.min(dataset, axis=0)  # per-feature minimum (column-wise) = lower corner of the bounding box
    maxs = np.max(dataset, axis=0)  # per-feature maximum = upper corner of the bounding box

    # Inner helper: gap(k) = how much tighter the real data clusters at k than structureless random data does.
    def gap_at(k):
        log_wk = np.log(_kmeans_inertia(dataset, k, states)) #within-cluster dispersion of the REAL data at this k
        ref_logs = np.zeros(B)  # storage for the B reference log-dispersions
        for b in range(B): #within-cluster dispersion of B uniform "no structure" reference datasets at this k
            ref = rng_gap.uniform(mins, maxs, size=np.shape(dataset))  # random points filling the same box, same count
            ref_logs[b] = np.log(_kmeans_inertia(ref, k, 1, seed_offset=b))  # its log-inertia (1 restart is enough here)
        gap = np.mean(ref_logs) - log_wk #how much better the real data's dispersion is than the null's, in log-space
        se = np.std(ref_logs)*np.sqrt(1 + 1.0/B) #standard error of the reference estimate, per Tibshirani et al.
        return gap, se  # gap value and its uncertainty

    gap1, _ = gap_at(1)  # gap for a single cluster (its error bar "_" is not needed)
    gap_k, se_k = gap_at(candidate_k)  # gap and error bar for the candidate number of clusters

    if gap1 >= gap_k - se_k: #Standard one-standard-error rule: k=1 is not meaningfully worse than the candidate, so prefer the simpler answer
        return 1  # treat the data as one cluster
    return candidate_k  # otherwise the multi-cluster answer stands


# =====================================================================================================
# _kmeans_inertia()
# Where this fits: small helper for the gap-statistic test below. CLUSTERING groups the final folded states
# into families of similar hinge angles. KMeans is a clustering algorithm that places k "centroids" and
# assigns each point to the nearest one; its INERTIA is the sum of squared distances from points to their
# assigned centroid (a measure of how spread out the clusters are; lower = tighter clusters).
# =====================================================================================================
def _kmeans_inertia(dataset, k, states, seed_offset=0):  # returns the lowest KMeans inertia over `states` restarts
    '''Best (lowest) KMeans inertia found for `dataset` at cluster count k, across `states` random restarts
    (or the closed-form k=1 inertia -- variance about the mean -- when k==1, since a single "cluster" needs
    no fitting at all). Used by _gap_statistic_one_cluster_check() below.'''
    if k == 1:  # one cluster: the centroid is just the mean of all points, so no fitting is needed
        # np.mean(..., axis=0) averages down the rows (one mean per feature/column); sum of squared deviations.
        return np.sum((dataset - np.mean(dataset, axis=0))**2)
    best = np.inf  # start with "infinitely bad" so any real inertia is smaller
    for j in range(states):  # several independent restarts with different random seeds
        # Fit KMeans with k clusters: k-means++ = smart initial centroid placement; n_init=10 internal restarts;
        # max_iter/tol = convergence limits; random_state = seed for reproducibility.
        km = KMeans(n_clusters=k, init='k-means++', n_init=10, max_iter=300, tol=1e-04, random_state=seed_offset+j).fit(dataset)
        best = min(best, km.inertia_)  # keep the lowest inertia found
    return best  # best (tightest) clustering's inertia at this k


# ===================================================================================================
# min_cluster_centers_from_descriptors(): public KMeans clustering when descriptors already exist (e.g. saved
# by the simulation workers). Thin wrapper that cleans inputs then calls the shared helper above.
# ===================================================================================================
# def line: clusternumber = how many clusters KMeans should find (chosen beforehand, e.g. by cluster_num_fast()).
def min_cluster_centers_from_descriptors(descriptors, final_hinges, final_e, clusternumber):
    '''Fits KMeans with a known number of clusters on the shape descriptors and returns one representative fold
    per cluster.

    The representative of each cluster is a REAL simulated run -- the lowest-energy run in that cluster -- given as
    its hinge angles, so it can be redrawn and fed to cluster_stats() / show_probable_structures().
    Inputs:
        descriptors: (runs x n_pairs) descriptor array, same row order as final_hinges / final_e
        final_hinges, final_e: final hinge angles and energies of every run
        clusternumber: number of clusters to fit (e.g. from cluster_num_fast())
    Outputs:
        clustercenters: (k x n_junctions) representative hinge angles
        cluster_labels: (runs,) cluster of every run
        clusternumber: returned unchanged'''
    final_hinges = np.asarray(final_hinges)  # convert list/DataFrame input to a numpy array
    if final_hinges.ndim == 1:  # single-hinge data may have been loaded as a flat 1-D array
        final_hinges = final_hinges.reshape(-1, 1)  # guards against np.loadtxt() collapsing a single-hinge CSV to 1D
    final_e = np.asarray(final_e)  # energies as a numpy array so boolean masks work on it
    descriptors = np.asarray(descriptors)  # same for the descriptor table

    # Run KMeans in descriptor space and pick each cluster's lowest-energy member as its representative.
    clustercenters, cluster_labels = _cluster_descriptors_to_hinge_centers(descriptors, final_hinges, final_e, clusternumber)
    return clustercenters, cluster_labels, clusternumber  # representative hinge angles, cluster of every run, number of clusters


# ===================================================================================================
# _cluster_descriptors_to_hinge_centers(): KMeans clustering in "descriptor space".
# A DESCRIPTOR is a fixed-length list of numbers summarizing what a folded structure looks like (here,
# typically the distances between every pair of shape centroids). Clustering on descriptors groups runs that
# LOOK alike; then, for each cluster, we report the hinge angles of its lowest-energy real member, so the
# output can be fed to the hinge-angle-based plotting/statistics functions.
# ===================================================================================================
# def line: descriptors (m runs x d features), final_hinges (m x H), final_e (m), clusternumber = k clusters.
def _cluster_descriptors_to_hinge_centers(descriptors, final_hinges, final_e, clusternumber):
    '''Does the actual KMeans fit for min_cluster_centers_from_descriptors(): clusters the descriptor rows, then
    picks the lowest-energy member of each cluster and returns its hinge angles as that cluster's representative.'''
    # KMeans splits the points into k groups minimizing within-group spread. 'k-means++' picks smart starting
    # centers; n_init=10 restarts 10 times and keeps the best; random_state=1 makes results reproducible.
    km = KMeans(n_clusters=clusternumber, init='k-means++', n_init=10, max_iter=300, tol=1e-04, random_state=1)
    # fit_predict both fits the model and returns each run's cluster label (an integer 0..k-1 per row).
    cluster_labels = km.fit_predict(descriptors)
    # Pre-allocate the output: one row per cluster, one column per hinge.
    clustercenters = np.zeros((clusternumber, final_hinges.shape[1]))
    for i in range(clusternumber):  # visit each cluster in turn
        # Boolean mask keeps only the rows (runs) labeled i; ", :" keeps all hinge columns.
        cluster_hinges = final_hinges[cluster_labels == i, :]
        cluster_e = final_e[cluster_labels == i]  # the matching final energies of those same runs
        # np.argmin gives the index of the smallest energy -> pick that run's hinge angles as the representative.
        # The real, lowest-energy hinge vector of this shape-family (used as the cluster's representative).
        clustercenters[i, :] = cluster_hinges[np.argmin(cluster_e), :]  # (a real structure, not an average)
    return clustercenters, cluster_labels  # representatives (k x H) and per-run labels (m,)


# ===================================================================================================
# hdbscan_parameter_sweep(): tries every combination of HDBSCAN settings on the same descriptors, scores each
# combination (silhouette score minus penalties for too much noise / wrong cluster count), and returns a
# ranked table, replacing manual trial-and-error tuning.
# ===================================================================================================
# def line: the *_options tuples define the grid of settings to try; target_* set what "good" means for ranking.
def hdbscan_parameter_sweep(descriptors, final_hinges, final_e,
                             min_cluster_size_options=(5, 10, 15, 20), min_samples_options=(1, 2, 3, 5),
                             cluster_selection_epsilon_options=(0.0, 0.1, 0.2, 0.4),
                             cluster_selection_method_options=('eom', 'leaf'),
                             target_noise_fraction=0.2, target_n_clusters_range=None, metric='euclidean', top_n=15, verbose=True):
    '''
    Grid-searches HDBSCAN's four hyperparameters (min_cluster_size, min_samples, cluster_selection_epsilon,
    cluster_selection_method -- exactly the ones you've been hand-tuning) and tabulates every combination's
    result -- replacing the "change one number, re-run, eyeball it, repeat" manual loop with one call that
    reports every combination at once. Deliberately does NOT hand back a single auto-magic "optimal" answer:
    there's no ground truth to validate a clustering against here, and what counts as a good tradeoff between
    cluster count and noise fraction is a real judgment call that depends on your data (exactly your own point
    that this "wouldn't be universal") -- so this ranks candidates by targets YOU set (see target_noise_
    fraction/target_n_clusters_range below) and returns the full table so you can inspect or override the
    ranking, rather than silently deciding for you.

    RANKING (only affects sort order -- every combination's raw numbers are in the returned table regardless):
    for each combination, computes a silhouette score on the NON-NOISE points only (silhouette needs real
    cluster assignments; noise isn't a cluster). This is an imperfect fit for HDBSCAN specifically -- silhouette
    assumes roughly convex/spherical clusters, the same bias problem discussed for the original KMeans pipeline
    -- but it's a real, if approximate, relative signal for comparing combinations against EACH OTHER on the
    same data, and it's what's already available in this codebase without adding a new dependency (the
    standard density-native alternative, DBCV, lives in the separate `hdbscan` PyPI package, not installed here
    -- worth adding later if this proves not good enough). Combined into one rank_score = silhouette -
    max(0, noise_fraction - target_noise_fraction) - 0.05 * (distance outside target_n_clusters_range, or 0 if
    inside/no range given). The noise term is deliberately ONE-SIDED: only noise_fraction ABOVE the target is
    penalized, never below -- less noise than you asked for is always a fine (often better) outcome, unlike
    n_clusters, where landing below OR above target_n_clusters_range is equally undesirable, so that term stays
    a two-sided distance. These specific weights are a reasonable STARTING point given the natural scales
    involved (silhouette in [-1,1], noise_fraction in [0,1]), not a validated formula, and you can always
    re-sort the returned DataFrame by any column yourself if this weighting doesn't match your judgment.

    Inputs:
        descriptors, final_hinges, final_e: see hdbscan_cluster_centers_from_descriptors()
        min_cluster_size_options, min_samples_options, cluster_selection_epsilon_options,
            cluster_selection_method_options: the grid to search -- every combination of these four is tried
            (default grid is 4*4*4*2 = 128 combinations; each is one cheap HDBSCAN fit, not a simulation, so
            this typically finishes in well under a minute even on ~1000 points)
        target_noise_fraction: the noise fraction you'd consider reasonable (default 0.2, i.e. ~20%) -- purely a
            ranking preference, not a hard filter; every combination still appears in the returned table
        target_n_clusters_range: optional (low, high) tuple -- e.g. (6, 15) if you want to bias the ranking
            toward that range, based on your own visual sense of how many distinct fold families you'd expect.
            None (default) applies no cluster-count preference to the ranking at all.
        metric: see hdbscan_cluster_centers_from_descriptors()
        top_n: how many top-ranked rows to print (the full table is still returned regardless)
        verbose: if False, suppresses both print statements below (the swept-count line and the top-N table)
            -- the table/DataFrame itself is unaffected; useful when this is called programmatically (e.g. from
            inside a simulation pipeline) rather than interactively
    Outputs:
        df: pandas DataFrame, one row per (valid) combination tried, columns: min_cluster_size, min_samples,
            cluster_selection_epsilon, cluster_selection_method, n_clusters, n_noise, noise_fraction,
            silhouette, rank_score -- sorted by rank_score descending. Combinations that raised an error for
            this data (e.g. a nonsensical min_samples/min_cluster_size pairing) are skipped, not included.
            To actually USE the top row: best = df.iloc[0]; mc.cluster_by_hdbscan(shapes, final_hinges, final_e,
            descriptors, min_cluster_size=int(best.min_cluster_size), min_samples=int(best.min_samples),
            cluster_selection_epsilon=float(best.cluster_selection_epsilon),
            hdbscan_kwargs={'cluster_selection_method': best.cluster_selection_method})
    '''
    descriptors = np.asarray(descriptors)  # ensure numpy array (needed for boolean-mask indexing below)
    final_hinges = np.asarray(final_hinges)  # ensure numpy array (kept for interface consistency)
    n_total = len(descriptors)  # number of simulations, used to turn noise counts into fractions

    rows = []  # one dict of results per tried combination; turned into a table at the end
    for mcs in min_cluster_size_options:  # grid loop 1: minimum cluster size
        for ms in min_samples_options:  # grid loop 2: min_samples (density conservativeness)
            for eps in cluster_selection_epsilon_options:  # grid loop 3: merge distance epsilon
                for method in cluster_selection_method_options:  # grid loop 4: 'eom' (bigger) vs 'leaf' (finer) clusters
                    try:  # attempt the fit; some setting combinations are invalid for a given dataset
                        # Configure HDBSCAN with this particular combination of settings.
                        clusterer = HDBSCAN(min_cluster_size=mcs, min_samples=ms, cluster_selection_epsilon=eps,
                                             cluster_selection_method=method, metric=metric)
                        # Direct HDBSCAN call here (not hdbscan_cluster_centers_from_descriptors()) -- skips computing
                        # real cluster-center hinge vectors for every one of potentially 100+ grid points, since only
                        # the labels/counts are needed to score a combination.
                        cluster_labels = clusterer.fit_predict(descriptors)  # labels: -1 = noise, 0..k-1 = clusters
                    except Exception as exc:  # catch any error raised by this combination
                        continue  # some combinations can be invalid/degenerate for a given dataset (e.g. min_samples far exceeding what the data supports) -- skip rather than abort the whole sweep over one bad combination

                    clusternumber = int(cluster_labels.max()) + 1 if cluster_labels.max() >= 0 else 0  # number of real clusters
                    n_noise = int(np.sum(cluster_labels == -1))  # count noise points
                    noise_fraction = n_noise / n_total  # share of simulations left unclustered
                    non_noise_mask = cluster_labels != -1  # True for points that belong to a real cluster
                    # Silhouette score measures how well separated clusters are (-1 bad .. +1 great); it needs
                    # 2 <= n_labels <= n_samples-1 (silhouette_score's own hard requirement).
                    if clusternumber >= 2 and non_noise_mask.sum() > clusternumber:  # only compute when valid
                        sil = silhouette_score(descriptors[non_noise_mask], cluster_labels[non_noise_mask])  # on non-noise points only
                    else:  # fewer than 2 clusters (or too few points): silhouette is undefined
                        sil = np.nan  # NaN = "not a number", a placeholder for "could not compute"

                    # Record this combination's settings and outcomes as one row (a dict of column -> value).
                    rows.append(dict(min_cluster_size=mcs, min_samples=ms, cluster_selection_epsilon=eps,
                                      cluster_selection_method=method, n_clusters=clusternumber, n_noise=n_noise,
                                      noise_fraction=noise_fraction, silhouette=sil))

    df = pd.DataFrame(rows)  # pandas DataFrame = a labeled table; each dict becomes one row
    if len(df) == 0:  # every single combination failed
        raise RuntimeError('every combination in the requested grid failed -- check that min_samples_options/min_cluster_size_options are sane for this many data points')  # stop with an informative error

    # ONE-SIDED: only penalizes noise_fraction ABOVE target -- less noise than the target is never penalized,
    # since low noise is only ever a good outcome, unlike n_clusters (below OR above the target range is equally
    # undesirable). .clip(lower=0.0) turns negative differences into 0. df['col'] selects one column.
    noise_penalty = (df['noise_fraction'] - target_noise_fraction).clip(lower=0.0) if target_noise_fraction is not None else 0.0  # per-row noise penalty
    if target_n_clusters_range is not None:  # the user expressed a preferred range for the number of clusters
        lo, hi = target_n_clusters_range  # unpack the (low, high) tuple
        # Nested np.where(cond, a, b) = element-wise "a if cond else b": distance below lo, distance above hi, or 0.
        cluster_penalty = np.where(df['n_clusters'] < lo, lo - df['n_clusters'], np.where(df['n_clusters'] > hi, df['n_clusters'] - hi, 0))
    else:  # no preferred range given
        cluster_penalty = 0.0  # no cluster-count penalty
    # fillna(-1.0): a combination where silhouette couldn't even be computed (e.g. <2 real clusters) is ranked as
    # badly as the worst possible real score, not as a mysterious/ambiguous NaN that could sort unpredictably.
    df['rank_score'] = df['silhouette'].fillna(-1.0) - noise_penalty - 0.05 * cluster_penalty  # combined ranking score (new column)
    # Sort best-first; reset_index(drop=True) renumbers rows 0,1,2,... so df.iloc[0] is the top combination.
    df = df.sort_values('rank_score', ascending=False).reset_index(drop=True)

    if verbose:  # only print when interactive output is wanted
        # Total number of combinations requested = product of the grid sizes.
        total_requested = len(min_cluster_size_options) * len(min_samples_options) * len(cluster_selection_epsilon_options) * len(cluster_selection_method_options)
        print(f'Swept {len(df)}/{total_requested} valid combinations.')  # how many fits succeeded
        # Build a human-readable description of the ranking targets for the printout.
        target_desc = f'noise_fraction near {target_noise_fraction}' + (f', n_clusters in {target_n_clusters_range}' if target_n_clusters_range is not None else '')
        print(f'Top {min(top_n, len(df))} by rank_score (higher = better fit to your targets: {target_desc}):')  # table header
        print(df.head(top_n).to_string(index=False))  # print the first top_n rows as plain text, without row numbers

    return df  # the full ranked table


# ===================================================================================================
# hdbscan_cluster_centers_from_descriptors(): same job as above but with HDBSCAN, a DENSITY-based clustering
# method. HDBSCAN finds groups where points are packed densely, decides the number of clusters itself, and
# labels isolated points as "noise" (label -1) instead of forcing them into a cluster.
# ===================================================================================================
# def line: min_cluster_size/min_samples/cluster_selection_epsilon/metric are HDBSCAN tuning knobs (see docstring);
# **hdbscan_kwargs collects any extra keyword arguments into a dict and forwards them to HDBSCAN.
def hdbscan_cluster_centers_from_descriptors(descriptors, final_hinges, final_e, min_cluster_size=5, min_samples=None,
                                              cluster_selection_epsilon=0.0, metric='euclidean', **hdbscan_kwargs):
    '''Clusters the shape descriptors with HDBSCAN (used for chains with 6 or more movable hinges).

    KMeans needs to be told how many clusters to make and tends to under-count them when the descriptor has many
    dimensions. HDBSCAN instead finds dense groups of points by itself:
        1) the number of clusters comes out of the data, nothing to guess;
        2) clusters do not have to be round or the same size, so a small but real fold family is not swallowed
           by a big neighbor;
        3) runs that do not clearly belong to any group are labeled noise (-1) instead of being forced into one.
    As everywhere else, each cluster's representative is its lowest-energy real member.
    Inputs:
        descriptors, final_hinges, final_e: as for min_cluster_centers_from_descriptors()
        min_cluster_size: smallest group HDBSCAN will call a cluster (the main setting to tune)
        min_samples: how conservative the density estimate is (higher = more noise, fewer clusters)
        cluster_selection_epsilon: clusters closer than this distance are merged
        metric: distance measure ('euclidean')
        **hdbscan_kwargs: any other sklearn HDBSCAN setting (e.g. cluster_selection_method)
    Outputs:
        clustercenters: (k x n_junctions) representative hinge angles (noise is not a cluster)
        cluster_labels: (runs,) cluster of every run, -1 = noise
        clusternumber: number of real clusters found
        n_noise: number of runs labeled noise'''
    final_hinges = np.asarray(final_hinges)  # ensure numpy array
    if final_hinges.ndim == 1:  # single-hinge data loaded as 1-D?
        final_hinges = final_hinges.reshape(-1, 1)  # guards against np.loadtxt() collapsing a single-hinge CSV to 1D -- same guard min_cluster_centers_from_descriptors() uses
    final_e = np.asarray(final_e)  # ensure numpy array for masking
    descriptors = np.asarray(descriptors)  # ensure numpy array for HDBSCAN

    # Build (but don't yet run) the HDBSCAN clustering object with the chosen settings; **hdbscan_kwargs
    # unpacks the extra-options dict back into keyword arguments.
    clusterer = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples,
                         cluster_selection_epsilon=cluster_selection_epsilon, metric=metric, **hdbscan_kwargs)
    cluster_labels = clusterer.fit_predict(descriptors)  # -1 = noise, 0..k-1 = real clusters -- sklearn's own HDBSCAN convention, unchanged here

    # Labels run 0..k-1, so k = max label + 1. Conditional expression "A if cond else B":
    clusternumber = int(cluster_labels.max()) + 1 if cluster_labels.max() >= 0 else 0  # 0 only in the degenerate case where EVERY point was called noise
    n_noise = int(np.sum(cluster_labels == -1))  # summing a True/False array counts the Trues = number of noise points

    clustercenters = np.zeros((clusternumber, final_hinges.shape[1]))  # one representative hinge vector per real cluster
    for i in range(clusternumber):  # noise (-1) is deliberately skipped
        member_mask = cluster_labels == i  # boolean mask selecting cluster i's simulations
        cluster_hinges = final_hinges[member_mask]  # their final hinge angles
        cluster_e = final_e[member_mask]  # their final energies
        # The real, lowest-energy hinge vector of this cluster -- IDENTICAL convention to
        # _cluster_descriptors_to_hinge_centers(), never a synthetic centroid (average angles may not be a valid fold).
        clustercenters[i, :] = cluster_hinges[np.argmin(cluster_e), :]  # lowest-energy member's hinge angles

    return clustercenters, cluster_labels, clusternumber, n_noise  # representatives, labels, count, noise count


# ===================================================================================================
# cluster_stats(): POST-CLUSTERING SUMMARY STEP.
# After many Monte Carlo (MC) folding simulations, each run ends in a "final conformation" (its set of
# final hinge angles). A clustering algorithm (KMeans/HDBSCAN, below) then groups similar final
# conformations into "clusters" = distinct fold families. This function summarizes those clusters:
# how often each fold occurs (probability), its average magnetic energy, and how much the hinge angles
# spread around the cluster center (standard deviation). Clusters are sorted from lowest to highest
# energy, and the result can be drawn as a bar chart of fold frequency colored by energy.
# ===================================================================================================
# def line: data = per-simulation feature rows (usually final hinge angles), clusterlabels = which cluster
# each row belongs to, final_e = final energy (Joules) of each simulation; plot/blocking/title control figure.
def cluster_stats(data, clusternumber, clustercenters, clusterlabels, final_e, plot=True, blocking=False, title=''):
    """
    This function processes the clusters and performs statistical analysis, calculating their standard deviations
    about each hinge and determining the fraction of simulations ending in each cluster (probability). Optionally, it can
    plot these probabilities as histograms.

    Inputs:
        data: np.array, dataset to be analyzed (equilibrium angles or similar).
        clusternumber: int, number of clusters.
        clustercenters: np.array, centroids of the clusters.
        clusterlabels: np.array, list assigning each final conformation to a cluster.
        final_e: np.array, final energies of each equilibrium conformation.
        plot: bool (optional), determines whether to plot the histogram.
        blocking: bool (optional), whether to block the script during plotting.
        title: str (optional), figure title -- useful to label which structure this histogram belongs to when
            showing several in one report (see _plot_structure_details()).

    Returns:
        clusternumbers: np.array, sorted labels assigned to each cluster.
        cluster_count: np.array, vector of the number of points in each cluster.
        cluster_prob: np.array, vector of probabilities of each fold (normalized cluster sizes).
        energies: np.array, vector of average final energies for each cluster.
        ordered_centers: np.array, sorted cluster centers by increasing energy.
        all_stds: np.array, array of standard deviations for hinges in each cluster.
    """

    # Initialize arrays and variables to store results
    # np.zeros(k) makes a 1-D array of k zeros; entry i will hold how many simulations landed in cluster i.
    cluster_count = np.zeros(clusternumber)  # Number of points in each cluster
    # A Python list of k empty strings; later filled with text labels (cluster energy) for the histogram.
    hist_keys = [''] * clusternumber  # Keys for histogram annotations
    # Entry i will hold cluster i's mean final energy expressed in units of kT (thermal energy at 298 K).
    energies = np.zeros(clusternumber)  # Average final energy for each cluster
    # Sorting array: rows store various cluster attributes (energy, size, etc.); one COLUMN per cluster.
    # np.shape(clustercenters)[1] = number of features per center (= number of hinges, call it H).
    # Row layout: row 0 = mean energy, row 1 = probability, row 2 = original cluster label, row 3 = count,
    # rows 4..4+H-1 = cluster center coordinates, rows 4+H..4+2H-1 = per-hinge standard deviations.
    # Packing everything into one table lets a single column-sort (by energy) reorder all properties together.
    sort_array = np.zeros((4 + np.shape(clustercenters)[1] + np.shape(clustercenters)[1], clusternumber))
    # Slice [4:4+H, :] = rows 4..4+H-1, all columns. clustercenters is (k clusters x H); .T transposes it
    # to (H x k) so each cluster's center becomes one column, matching the one-column-per-cluster layout.
    sort_array[4:(4 + np.shape(clustercenters)[1]), :] = clustercenters.T  # Assign cluster centers to sorting array

    # Process each cluster
    # Loop over cluster labels 0, 1, ..., k-1.
    for i in range(clusternumber):
        # Extract data points belonging to the current cluster
        # BOOLEAN MASK: (clusterlabels == i) is a True/False array, True for rows in cluster i; indexing
        # data with it keeps only those rows -> an (n_i x H) array of this cluster's members.
        cluster = data[clusterlabels == i]
        # Calculate deviations of points from the cluster center
        # Subtracting a 1-D row (the center) from a 2-D array "broadcasts": the center is subtracted from every row.
        r = cluster - clustercenters[i, :]
        # np.std(..., axis=0) takes the std down each column -> one spread value per hinge (how "floppy"
        # that hinge is within this fold family).
        hinge_std = np.std(r, axis=0)  # Standard deviation for each hinge
        cluster_count[i] = len(cluster)  # Number of points (simulations) in this cluster = its row count
        # Extract and calculate average energy for this cluster
        # Same boolean mask, now applied to the energy vector -> the final energies of this cluster's members.
        e_tot = final_e[clusterlabels == i]
        # Energies are in Joules; dividing by k_B (1.381e-23 J/K) and T = 298 K converts to units of kT.
        energies[i] = np.mean(e_tot) / 1.381e-23 / 298  # Scale by kT

        # Populate sorting array with cluster properties
        sort_array[0, i] = np.mean(e_tot)  # Row 0: mean energy in Joules (this is the sort key used below)
        sort_array[2, i] = i  # Row 2: original cluster label, so we remember which label ends up where after sorting
        sort_array[3, i] = cluster_count[i]  # Row 3: number of simulations in the cluster
        # Rows 4+H onward of column i receive this cluster's per-hinge standard deviations.
        sort_array[(4 + np.shape(clustercenters)[1]):, i] = hinge_std.T  # Standard deviations for hinges

    # Calculate probabilities of each final state (normalized cluster sizes)
    # Fraction of all simulations that ended in each fold = estimated probability of that fold occurring.
    cluster_prob = cluster_count / sum(cluster_count)
    sort_array[1, :] = cluster_prob  # Row 1, all columns: store each cluster's probability

    # Sort clusters by their mean energy
    # sort_array[0, :].argsort() returns the column ORDER that puts row 0 (energy) in increasing order;
    # indexing the columns with it reorders every row consistently, so lowest-energy fold comes first.
    sort_array = sort_array[:, sort_array[0, :].argsort()]
    energies = sort_array[0, :]  # Sorted energies (Joules; note this overwrites the kT-scaled values above)

    # Create keys for the histogram indicating energy of each cluster
    # Loop over each (now energy-sorted) cluster to build its text label.
    for i in range(len(energies)):
        # '{:0.3e}'.format(x) writes x in scientific notation with 3 decimals, e.g. '-1.234e+05'.
        hist_keys[i] = '{:0.3e}'.format(energies[i] / 1.381e-23 / 298)  # Scientific notation scaled by kT

    # Extract sorted cluster properties
    cluster_prob = sort_array[1, :]  # Sorted probabilities (row 1)
    clusternumbers = sort_array[2, :]  # Sorted cluster labels (row 2): tells which original label is in each slot
    # Cluster sizes, sorted (row 3 is where the loop above stored cluster_count[i]).
    cluster_count = sort_array[3, :]  # Cluster sizes in the same (energy) order

    # Optional plotting
    if plot:  # only draw the bar chart if the caller asked for it
        # plt.Normalize(vmin, vmax) builds a function mapping energies linearly onto 0..1 (needed by colormaps).
        norm = plt.Normalize(min(energies), max(energies))
        # A colormap turns a 0..1 number into a color; 'viridis' runs dark purple (low) -> yellow (high).
        cmap = plt.get_cmap('viridis')  # Colormap for energy values

        # Create a bar graph
        plt.figure(figsize=(6, 5))  # open a new figure window, 6 x 5 inches
        colors = cmap(norm(energies))  # Map energies to colors: normalize to 0..1, then look up an RGBA color
        x_pos = np.arange(len(energies))  # X-axis positions for bars: 0, 1, 2, ... one per cluster

        # Plot histogram of cluster probabilities
        # plt.bar draws one bar per cluster; height = probability x 1000 (i.e. count per 1000 simulations),
        # filled with the energy color and outlined in thick black.
        plt.bar(x_pos, cluster_prob * 1000, width=0.85, color=colors, edgecolor='black', linewidth=3)
        plt.ylabel('Folded State Frequency', fontsize=8)  # label the vertical axis
        plt.xlabel('Final Energy (kT)', fontsize=8)  # label the horizontal axis (bars are ordered by energy)

        # Add a color bar to indicate energy scale
        # A ScalarMappable is a standalone "color scale" object (colormap + normalization) that colorbar() can draw.
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])  # give it an (empty) data array; older matplotlib versions require this before colorbar()
        # ax= tells matplotlib which plot the colour bar belongs to. plt.gca() = "get current axes" (the plot area).
        plt.colorbar(sm, ax=plt.gca(), label='Final Energy (kT)')  # draw the energy color bar beside the bars

        # Enhance plot aesthetics with borders
        # "Spines" are the four border lines of the plot box; loop over them to restyle each one.
        for spine in plt.gca().spines.values():
            spine.set_edgecolor('black')  # make the border black
            spine.set_linewidth(2)  # and thicker than default

        plt.xticks([])  # Remove x-tick labels (bar position has no numeric meaning; color shows energy)
        if title:  # an empty string counts as False, so a title is only added when one was given
            plt.title(title, fontsize=9)  # put the title above the plot
        # Display the figure; block=False lets the script keep running while the window stays open.
        plt.show(block=blocking)

    # Return sorted and processed cluster information
    # Rows 4..4+H-1 hold the (now energy-sorted) centers; .T flips back to (k clusters x H hinges).
    ordered_centers = sort_array[4:(4 + np.shape(clustercenters)[1]), :].T
    # Rows 4+H to the end hold the per-hinge std devs; .T gives (k clusters x H hinges).
    all_stds = sort_array[(4 + np.shape(clustercenters)[1]):, :].T

    # Hand back all per-cluster summaries, every array ordered from lowest to highest energy.
    return clusternumbers, cluster_count, cluster_prob, energies, ordered_centers, all_stds


# ==========================================================================================
# show_probable_structures: VISUALIZATION step that comes after a batch of Monte Carlo (MC) runs
# has been clustered. A "cluster" is a group of simulated final folds that look alike; each cluster
# is summarized by one representative hinge-angle vector (its "center"/centroid). This function
# rebuilds the flat (unfolded) chain, rotates every movable hinge to the center's angles, and
# plots the resulting folded shape -- one figure per cluster -- so you can see what each fold
# family actually looks like. A "hinge" is the joint between two neighboring shapes that is free
# to rotate; its angle is 180 degrees when the two shapes lie flat side by side.
# ==========================================================================================
# def: hingenum = indices of the movable hinges; clustercenters = one row of hinge angles per cluster;
# energies (optional) = one energy per cluster; vary_overlap_vals (optional) = custom overlaps.
def show_probable_structures(hingenum, shapes, clustercenters, blocking=False, figsize = (5,4), energies = [], vary_overlap_vals = []):
    """
    Function displays the final conformation of the sequence in each cluster based on the minimum-energy centroid of that cluster.

    Inputs:
        hingenum: list, indices of moving hinges.
        shapes: dictionary, all shapes and their initial configurations.
        clustercenters: np.array, centroid points of each cluster.
        blocking: bool (optional), determines whether the plots block the script execution.

    Returns:
        None. Displays plots of the initial state and each cluster's final conformation.
    """
    
    final_blocking = False  # Determine if the last plot blocks the script

    # Generate the initial state of all shapes
    # generate() builds the unfolded reference chain from the `shapes` dict and returns a 13-item tuple:
    # hinge_vec (all hinge angles, 180 = flat), shape_arr (2 x N edge endpoints), sequence, linelist
    # (edges per shape), patch_arr (magnetic patch endpoints), hingenum (movable hinges), and index
    # bookkeeping (shape_ind, changes_dict, patch_start/end_ind) plus magvec (patch magnetizations).
    hinge_vec, shape_arr, sequence, linelist, patch_arr, shapes, changed, hingenum, shape_ind, changes_dict, patch_start_ind, patch_end_ind, magvec = generate(shapes)
    # If the caller supplied specific "overlap" values (how much neighboring shapes' edges overlap at
    # their shared interface, mimicking the real fabricated spacing), apply them before plotting.
    if len(vary_overlap_vals) != 0:
        # vary_specific_overlap() shifts the shape edges at each interface by the given overlap and rebuilds
        # the patch coordinates to match, returning updated copies of shape_arr and patch_arr.
        shape_arr, patch_arr = vary_specific_overlap(shape_arr, shape_ind, patch_start_ind, patch_end_ind, changes_dict, vary_overlap_vals)
    # mag_vecs=patch_arr tells shapeplots() to draw each magnetic patch as a red arrow.
    shapeplots(shape_arr, linelist, mag_vecs = patch_arr)  # Display the initial orientation of the system

    # Loop through each cluster center
    for i in range(len(clustercenters)):
        # Only if per-cluster energies were provided, report each cluster's relative energy.
        if len(energies) != 0:
            # Min-max normalization: (E - Emin)/(Emax - Emin) maps energies onto 0..1 (0 = lowest-energy,
            # 1 = highest), so relative cluster stability can be compared at a glance.
            print((energies[i]-np.min(energies))/(np.max(energies)-np.min(energies)))
        # Reset to the initial state for each cluster's visualization
        # Re-calling generate() gives a FRESH flat chain, so earlier rotations don't carry over.
        hinge_vec, shape_arr, sequence, linelist, patch_arr, shapes, changed, hingenum, shape_ind, changes_dict, patch_start_ind, patch_end_ind, magvec = generate(shapes)
        # Re-apply the custom overlap to the freshly generated geometry (same as before the loop).
        if len(vary_overlap_vals) != 0:
                # Returns overlap-adjusted shape_arr/patch_arr for this cluster's reconstruction.
                shape_arr, patch_arr = vary_specific_overlap(shape_arr, shape_ind, patch_start_ind, patch_end_ind, changes_dict, vary_overlap_vals)

        # Determine the number of hinges to iterate over for the current cluster
        # Special case: with a single movable hinge, clustercenters may effectively hold one angle per row.
        if len(hingenum) == 1:
            cluster_index = 1  # Only one hinge to adjust
        # More than one hinge: loop over every column of the centroid.
        else:
            # np.shape(arr)[1] is the number of columns, i.e. one column per movable hinge.
            cluster_index = np.shape(clustercenters)[1]  # Number of hinges in the centroid

        # Loop through each hinge angle in the centroid point
        for j in range(cluster_index):
            hingechoice = hingenum[j]  # Select the hinge corresponding to the centroid point
            # Calculate the angle adjustment required to match the centroid's hinge position
            # clustercenters[i, j] = row i (cluster), column j (hinge); difference = how far to turn now.
            angle = clustercenters[i, j] - hinge_vec[hingechoice]
            # Rotate the hinge by the calculated angle
            # rotate_once() rotates every shape beyond this hinge by `angle` (translate hinge to origin, rotate,
            # translate back) and returns the updated patch_arr, shape_arr and hinge_vec.
            patch_arr, shape_arr, hinge_vec = rotate_once(patch_arr, shape_arr, patch_start_ind, patch_end_ind, linelist, hinge_vec, hingechoice, hingenum, angle)

        # Determine if the final cluster should block script execution
        # Is this the last cluster in the list?
        if i == len(clustercenters) - 1:
            # Only the final figure may block (pause the script until closed), if the caller requested blocking.
            final_blocking = blocking

        # Plot the final conformation of the current cluster
        # Draw this cluster's folded structure, titled by its cluster index i.
        shapeplots(shape_arr, linelist, title=str(i), blocking=final_blocking, mag_vecs = patch_arr, figsize = figsize)


##################################################################################################################
# STAGE 6 -- VALIDATE AGAINST KENDRA'S EXPERIMENTAL VIDEOS
##################################################################################################################
# For each experimentally observed structure we know the measured hinge angles (and the measured interface
# overlaps). A simulated run "reproduces" the experiment if every movable hinge lands within +/- angle_var degrees of
# the measured angle. match_experiment_multihinge() checks one structure. optimize_experimental_match() uses
# Bayesian optimization to find ONE set of simulation settings that reproduces as many of the structures as
# possible at once, holding some structures out to test that the settings generalize. optimal_parameters() reads
# the saved result back; plot_validation_at_a_glance() and plot_fold_gallery() make the summary figures.
##################################################################################################################


# Module-level constant: the set of history-CSV column names that are NOT tunable parameters.
# frozenset = an unchangeable set (fast 'is this name in it?' checks, and nobody can modify it by accident).
_HISTORY_BOOKKEEPING_COLUMNS = frozenset({'iteration', 'score', 'n_found', 'n_train', 'n_val', 'mean_prob',
                                           'train_structure_fingerprint', 'match_mode', 'objective_mode',
                                           'is_initial_point', 'eval_time_seconds', 'elapsed_seconds'})


# Fixed colour palette (hex RGB codes) shared by all validation figures.
_V_INK = '#0b0b0b'          # primary text


_V_INK_2 = '#52514e'        # secondary text


_V_MUTED = '#898781'        # tertiary text / de-emphasized marks


_V_GRID = '#e1e0d9'         # hairline grid + axes


_V_SURFACE = '#ffffff'      # figure background


_V_PANEL = '#f6f5f2'        # card / tile background


_V_TRAIN = '#74C9E8'        # tuning set (blue)


_V_TEST = '#C43C37'         # held-out test set (maroon)


_V_GOOD = '#0ca30c'         # within tolerance


_V_GOOD_FILL = '#dff3df'    # tolerance window fill


_V_BAD = '#C43C37'          # not reproduced / outside tolerance (maroon)


_V_SIM_ALPHA = 0.5          # fill opacity of simulated folds in the fold gallery (the light blue needs more than 0.35)


# Map the CSV's 'train_val' column values to display names and colours.
_V_GROUP_LABEL = {'train': 'Tuning set', 'val': 'Held-out test'}  # legend/axis wording


_V_GROUP_COLOR = {'train': _V_TRAIN, 'val': _V_TEST}  # colour per group


# ------------------------------------------------------------------------------------------------
# match_experiment_multihinge: one-parameter sweep. For each value in test_param_list it reruns the full
# MC batch with that one parameter changed (all others at baseline), checks the match with the
# experimental fold via _evaluate_experimental_match(), and collects results in a pandas DataFrame.
# def line: long signature (moves, unused m, shapes, ..., the parameter to sweep and its values).
def match_experiment_multihinge(moves, m, shapes, cluster_max, experimental_hinges, experimental_overlap, std, initial_angle, anneal_steps, anneal_cutoff, equilibrium_cutoff,
                                 r_sims, test_param, test_param_list, angle_var = [], change_overlap = False,
                                 joint_step_prob=0.5, joint_attempts=5, reheat_std=1.0, reheat_E_ref=1e-4, reheat_moves=50, max_reheat_rounds=3,
                                 direction_decay_cutoff=15, max_refinement_deviation_deg=10.0, normalize_descriptor=True, match_mode='angle',
                                 hdbscan_sweep=True, hdbscan_defaults=None):
    '''Checks whether the simulation reproduces ONE experimentally observed fold, while sweeping one setting.

    For every value in test_param_list it runs r_sims simulations of the structure (with that one setting changed),
    clusters the results, and asks: how many runs ended in the experimental fold, and is it the most common fold?
    A run "matches" the experiment if
        match_mode='angle': every movable hinge is within +/- angle_var degrees of experimental_hinges, or
        match_mode='descriptor': its shape descriptor lies within the tolerance region that angle_var maps to in
            descriptor space (see _prepare_experimental_structure()).
    Only real simulated runs are ever compared with the experiment. The actual work for each value is done by
    _prepare_experimental_structure() (once) and _evaluate_experimental_match() (per value), the same two functions
    optimize_experimental_match() uses, so a one-structure check here and the many-structure optimization agree on
    what "matches" means. The experimental fold is drawn first for reference.
    Inputs:
        moves: maximum MC moves per run
        m, anneal_cutoff: accepted for compatibility with older scripts; not used
        shapes: the structure's shapes dictionary
        cluster_max: upper limit on the number of clusters
        experimental_hinges: measured angle of each movable hinge (degrees, same order as hingenum)
        experimental_overlap: measured overlap at each rigid interface (um), applied with vary_specific_overlap()
        std, initial_angle, anneal_steps, equilibrium_cutoff: base MC settings
        r_sims: number of simulations per tested value
        test_param: name of the setting to sweep: 'std', 'initial angle', 'anneal steps', 'r_sims',
            'equilibrium cutoff', 'joint_step_prob', 'joint_attempts', 'reheat_std', 'reheat_E_ref',
            'reheat_moves', 'max_reheat_rounds', 'direction_decay_cutoff' or 'max_refinement_deviation_deg'
        test_param_list: the values to try for that setting
        angle_var: REQUIRED, tolerance (degrees) for each movable hinge
        change_overlap: True = randomize overlap per run instead of using experimental_overlap
        joint_step_prob ... normalize_descriptor: base refinement settings (see mod_multihinge_magrun_worker())
        match_mode: 'angle' or 'descriptor' (see above)
        hdbscan_sweep, hdbscan_defaults: clustering settings for 6+ hinge chains (see _cluster_by_hinge_count())
    Outputs:
        match_list: one True/False per tested value -- was the experimental fold the single most common outcome?
        prob_list: one number per tested value -- fraction of all runs that matched the experiment
        hinges_frame: pandas DataFrame with the full per-value breakdown (clusters, probabilities, energies,
            matched fold, number of matched runs, ...)'''
    # Ensure the experimental hinges are a numpy array.
    experimental_hinges = np.asarray(experimental_hinges)
    # Per-hinge tolerances as a float array (the default [] becomes an empty array).
    angle_var = np.asarray(angle_var, dtype=float)
    # .size == 0 means no tolerance was given.
    if angle_var.size == 0:
        # Tolerance is mandatory, because it defines what a "match" is.
        raise ValueError('angle_var is required (one per-hinge tolerance value, same length as experimental_hinges) -- it defines what counts as a match to the experimental structure')

    # Set up the structure's geometry, energy matrices and descriptor tolerance ONCE for all sweep values.
    prepared = _prepare_experimental_structure(shapes, experimental_overlap, change_overlap=change_overlap,
                                                experimental_hinges=experimental_hinges, angle_var=angle_var, normalize_descriptor=normalize_descriptor)

    # Label for the next plot.
    print('Initial Structure:')
    # Plot the unfolded structure. bounds = (xmin, xmax, ymin, ymax) from the min/max of row 0 (x values)
    # and row 1 (y values) of shape_arr, with a 2-unit margin; [0,:] means "row 0, all columns".
    shapeplots(prepared['shape_arr'], prepared['linelist'], bounds = (np.min(prepared['shape_arr'][0,:])-2,np.max(prepared['shape_arr'][0,:])+2,np.min(prepared['shape_arr'][1,:])-2,np.max(prepared['shape_arr'][1,:])+2), figsize = (8,6)) #show the initial structure
    # Label for the next plot.
    print('Experimentally Observed Structure to match:')
    # Start from a copy of the full hinge vector (every hinge position, movable or not).
    experimental_hinge_vec_full = prepared['hinge_vec'].copy()  # show_final_structure() needs a FULL-length hinge vector (one entry per junction), but experimental_hinges only lists the movable hinges -- so start from the flat hinge_vec and write the measured angles into the movable positions
    # Fancy indexing assignment: write the experimental angles into just the movable hinge positions.
    experimental_hinge_vec_full[prepared['hingenum']] = experimental_hinges
    # Draw the structure folded to the experimental hinge angles (what we hope the MC reproduces).
    show_final_structure(prepared['shape_arr'], prepared['patch_arr'], prepared['patch_start_ind'], prepared['patch_end_ind'], prepared['linelist'], prepared['hinge_vec'], prepared['hingenum'], experimental_hinge_vec_full)

    # Baseline values of all sweepable MC parameters (each sweep step overrides one of them).
    base_params = dict(std=std, initial_angle=initial_angle, anneal_steps=anneal_steps, equilibrium_cutoff=equilibrium_cutoff,
                        joint_step_prob=joint_step_prob, joint_attempts=joint_attempts, reheat_std=reheat_std, reheat_E_ref=reheat_E_ref,
                        reheat_moves=reheat_moves, max_reheat_rounds=max_reheat_rounds, direction_decay_cutoff=direction_decay_cutoff,
                        max_refinement_deviation_deg=max_refinement_deviation_deg)  # every sweepable parameter's baseline value, keyed by a clean Python identifier (r_sims is handled separately below, as _evaluate_experimental_match()'s own r_sims argument, not a params dict key)
    # Maps the test_param STRING a caller passes to the internal base_params key above. Three names keep a space
    # ('initial angle', 'anneal steps', 'equilibrium cutoff') so older scripts still work; the rest use underscores.
    # Dictionary: user-facing name of the swept parameter -> internal key in base_params.
    test_param_key_map = {'std': 'std', 'initial angle': 'initial_angle', 'anneal steps': 'anneal_steps', 'r_sims': 'r_sims',
                           'equilibrium cutoff': 'equilibrium_cutoff', 'joint_step_prob': 'joint_step_prob', 'joint_attempts': 'joint_attempts',
                           'reheat_std': 'reheat_std', 'reheat_E_ref': 'reheat_E_ref', 'reheat_moves': 'reheat_moves',
                           'max_reheat_rounds': 'max_reheat_rounds', 'direction_decay_cutoff': 'direction_decay_cutoff',
                           'max_refinement_deviation_deg': 'max_refinement_deviation_deg'}
    # Reject unknown parameter names early, before any (slow) simulation runs.
    if test_param not in test_param_key_map:
        # Error lists the allowed names.
        raise ValueError(f"test_param must be one of {list(test_param_key_map)}, got {test_param!r}")
    # Internal key of the parameter being swept.
    param_key = test_param_key_map[test_param]

    # Column names of the results table.
    columnlist = ['sequence','parameter','experimental_hinges','param_list', 'hinges', 'probs', 'energies',
                  'exp_cluster_id', 'exp_cluster_prob', 'exp_cluster_count', 'exp_cluster_energy', 'exp_cluster_center', 'exp_cluster_std',
                  'exp_n_matched_points', 'exp_n_clusters_matched', 'most_probable_is_experimental']
    # Row labels such as "std: 0.5", one per swept value (list comprehension).
    indexlist = [f'{test_param}: {v}' for v in test_param_list] #one row per value being swept
    hinges_frame = pd.DataFrame(columns = columnlist, index = indexlist) #create pandas dataframe to store all values

    # Per-value flags: was the experimental fold the most common outcome?
    match_list = []
    # Per-value fraction of simulations that matched the experimental fold.
    prob_list = []

    # Announce which parameter is swept.
    print(f'Testing {test_param}')
    for v in test_param_list: #for each value to sweep for the chosen test_param
        # Print the current value being tested.
        print(f'{test_param} = {v}')
        params = dict(base_params) #fresh copy of the baseline condition for this iteration
        # Default simulation count for this sweep step.
        this_r_sims = r_sims
        if param_key == 'r_sims': #r_sims is a simulation-budget argument, not a params dict entry -- override it directly
            # Sweep the number of simulations itself.
            this_r_sims = v
        # Any other parameter ...
        else:
            params[param_key] = v #override exactly the one parameter being swept -- every other parameter stays at its baseline value

        # Run the MC batch for this condition and compare with experiment (returns a dict of results).
        result = _evaluate_experimental_match(prepared, experimental_hinges, angle_var, moves, cluster_max, this_r_sims, params, change_overlap=change_overlap, normalize_descriptor=normalize_descriptor, match_mode=match_mode,
                                               hdbscan_sweep=hdbscan_sweep, hdbscan_defaults=hdbscan_defaults)

        # Fill this sweep value's row in the DataFrame (.loc[row_label] = dict of column -> value).
        hinges_frame.loc[f'{test_param}: {v}'] = {
            'sequence': str(prepared['shapes']), 'parameter': test_param, 'experimental_hinges': experimental_hinges, 'param_list': v,
            'hinges': result['ordered_centers'], 'probs': result['cluster_prob'], 'energies': result['energies'],
            'exp_cluster_id': result['exp_cluster_id'], 'exp_cluster_prob': result['exp_cluster_prob'], 'exp_cluster_count': result['exp_cluster_count'],
            'exp_cluster_energy': result['exp_cluster_energy'], 'exp_cluster_center': result['exp_cluster_center'], 'exp_cluster_std': result['exp_cluster_std'],
            'exp_n_matched_points': result['exp_n_matched_points'], 'exp_n_clusters_matched': result['exp_n_clusters_matched'],
            'most_probable_is_experimental': result['most_probable_is_experimental']}

        # Record whether the experimental fold was the single most probable outcome.
        match_list.append(result['most_probable_is_experimental'])
        # Record the matched fraction for this value.
        prob_list.append(result['exp_cluster_prob'])

    # Return the two summary lists and the detailed DataFrame.
    return match_list, prob_list, hinges_frame


# ==========================================================================================
# _prepare_experimental_structure: setup step for comparing simulations with an experimentally
# observed fold (from Kendra's videos). Builds everything that depends only on the structure itself
# (geometry, overlap, magnetic energy matrices, descriptor tolerance region) once, so parameter
# optimization can reuse it for every MC parameter set it tries.
# ==========================================================================================
# def: experimental_hinges = measured hinge angles; angle_var = measurement tolerance per hinge.
def _prepare_experimental_structure(shapes, experimental_overlap, change_overlap=False, experimental_hinges=None, angle_var=None, normalize_descriptor=True):
    '''Does all the set-up for one experimental structure that does NOT depend on the Monte Carlo settings, so it
    only has to be done once even if the structure is simulated hundreds of times with different settings.

    It builds the geometry with generate(), applies the measured interface overlaps with vary_specific_overlap()
    (unless change_overlap is True), counts the particles, and builds the energy lookup matrices. If
    experimental_hinges and angle_var are given it also builds the descriptor-space tolerance region used by
    match_mode='descriptor': the fold is rebuilt at the experimental angles (the "center" descriptor) and at every
    corner of the +/- angle_var box (2**n_hinges corners), and the largest center-to-corner distance becomes the
    tolerance radius. Each corner is a quick geometric rotation, not a simulation.
    Inputs:
        shapes: the structure's shapes dictionary
        experimental_overlap: measured overlap at each rigid interface (um)
        change_overlap: True = skip the measured overlaps (each run randomizes its own)
        experimental_hinges, angle_var: optional; needed only for match_mode='descriptor'
        normalize_descriptor: must match the setting used for the simulations
    Outputs:
        a dictionary with everything _evaluate_experimental_match() needs (geometry arrays, hinge indices, energy
        matrices, ...) plus 'descriptor_center' and 'descriptor_tolerance_radius' (None if not requested)'''
    # generate() returns the flat chain; see its description at the first use near the top of this chunk.
    hinge_vec, shape_arr, sequence, linelist, patch_arr, shapes, changed, hingenum, shape_ind, changes_dict, patch_start_ind, patch_end_ind, magvec = generate(shapes)  # build this structure's REFERENCE geometry from scratch (unrotated hinges, no overlap applied yet) -- every other line below, and everything _evaluate_experimental_match() later does, starts from this one fixed frame
    if not change_overlap:  # the normal case: matching a real experiment means starting every simulation from the ACTUAL observed interface spacing, not a randomized one
        shape_arr, patch_arr = vary_specific_overlap(shape_arr, shape_ind, patch_start_ind, patch_end_ind, changes_dict, experimental_overlap)  # bakes the real experimentally-observed overlap into the geometry ONCE, here -- every simulation launched from this `prepared` dict starts from (and is scored against) this exact overlap. If change_overlap=True instead, this is skipped entirely and each individual simulation randomizes its own overlap later, matching mod_multihinge_runrun_parallel()'s own change_overlap behavior
    # count_shapes() uses the shapely geometry library to count closed polygons; check_overlap() later
    # compares against this number (more polygons than shapes means two shapes are overlapping).
    polycount = count_shapes(shape_arr)  # per-shape vertex/side bookkeeping that energy_math()/check_overlap() need on every Monte Carlo trial -- computed once here since it never changes for a fixed shapes/overlap combination, rather than recomputed on every one of the (potentially thousands of) trial moves inside a simulation
    # Magnetic dipole-energy lookup matrices; "mask_arr" and the x/y matrices make energy_math() vectorized.
    mask_arr, v_xmat, h_xmat, v_ymat, h_ymat, Ml_mat = initialize_energy(magvec)  # the magnetic-interaction matrices energy_math() needs on every energy evaluation -- purely a function of the (fixed) magnetization layout, so built once here rather than rebuilt inside every simulation that reuses this `prepared` dict

    descriptor_center, descriptor_tolerance_radius = None, None  # default to "no descriptor-space region available" -- stays this way (and match_mode='descriptor' will raise a clear error later, rather than silently using stale/wrong data) if the caller didn't supply experimental_hinges/angle_var
    if experimental_hinges is not None and angle_var is not None:  # only pay for the descriptor-space tolerance region if the caller actually intends match_mode='descriptor' to be usable -- skips this (and its 2**n_hinges extra geometry evaluations) entirely for callers that only ever use match_mode='angle'
        experimental_hinges = np.asarray(experimental_hinges)  # normalize input type -- callers may pass a plain Python list
        angle_var = np.asarray(angle_var, dtype=float)  # same, plus force float dtype since angle_var participates in +/- arithmetic and itertools.product() inside _descriptor_tolerance_corners()
        # _descriptor_tolerance_corners() returns (center descriptor, all corner descriptors, radius).
        descriptor_center, _, descriptor_tolerance_radius = _descriptor_tolerance_corners(
            patch_arr, shape_arr, hinge_vec, experimental_hinges, angle_var, hingenum, linelist, patch_start_ind, patch_end_ind, normalize_descriptor=normalize_descriptor)  # the one-time, per-structure computation described in the docstring above -- corner_descriptors itself (the middle return value) is discarded here (`_`) since only the center and the derived radius are needed for matching

    # dict(key=value, ...) builds a dictionary; this is the single "prepared" bundle returned to callers.
    return dict(shapes=shapes, hinge_vec=hinge_vec, shape_arr=shape_arr, sequence=sequence, linelist=linelist,
                patch_arr=patch_arr, hingenum=hingenum, shape_ind=shape_ind, changes_dict=changes_dict,
                patch_start_ind=patch_start_ind, patch_end_ind=patch_end_ind, polycount=polycount,
                mask_arr=mask_arr, v_xmat=v_xmat, h_xmat=h_xmat, v_ymat=v_ymat, h_ymat=h_ymat, Ml_mat=Ml_mat,
                descriptor_center=descriptor_center, descriptor_tolerance_radius=descriptor_tolerance_radius)  # everything _evaluate_experimental_match() needs to run a simulation batch and score it against this ONE structure, bundled into one dict so optimize_experimental_match() only has to build/store this once per structure (in prepared_structures) and pass it around by reference for every subsequent evaluation


# ===================================================================================================
# _descriptor_tolerance_corners(): experimental hinge angles have measurement uncertainty (+/- angle_var per
# hinge). This maps that uncertainty "box" in hinge-angle space into descriptor space: it computes the
# descriptor at the measured angles (center) and at every corner of the box, then takes the largest
# center-to-corner distance as a tolerance RADIUS. Simulated folds within that radius count as matching.
# ===================================================================================================
# def line: experimental_hinges = measured angles (numpy array); angle_var = per-hinge +/- uncertainty.
def _descriptor_tolerance_corners(patch_arr, shape_arr, hinge_vec, experimental_hinges, angle_var, hingenum, linelist, patch_start_ind, patch_end_ind, normalize_descriptor=True):
    '''Builds the descriptor-space tolerance region for one structure: the descriptor at exactly the experimental
    hinge angles (the center), the descriptor at each of the 2**n_hinges corners of the +/- angle_var box, and the
    largest center-to-corner distance (used as the tolerance radius).
    Outputs: center_descriptor, corner_descriptors (one row per corner), descriptor_tolerance_radius'''
    # The descriptor AT the experimental structure itself -- the middle of the tolerance region everything else
    # below is measured against.
    center_descriptor = _descriptor_for_hinges(patch_arr, shape_arr, hinge_vec, experimental_hinges, hingenum, linelist, patch_start_ind, patch_end_ind, normalize=normalize_descriptor)  # center of the region
    # Build a 2-D array whose rows are the descriptors at every corner of the hinge-angle uncertainty box.
    # itertools.product(*[(-av, av) ...]) yields every possible +/- combination across all hinges simultaneously
    # (e.g. 2 hinges -> [(-a,-b),(-a,b),(a,-b),(a,b)]) -- i.e. all 2**n_hinges corners of the axis-aligned tolerance
    # box in hinge-angle space, not just one hinge varied at a time. Each corner's descriptor uses the same
    # reconstruction machinery as the center, just displaced by that corner's +/-angle_var combination.
    corner_descriptors = np.array([
        _descriptor_for_hinges(patch_arr, shape_arr, hinge_vec, experimental_hinges + np.array(offsets), hingenum, linelist, patch_start_ind, patch_end_ind, normalize=normalize_descriptor)  # descriptor at ONE corner of the hinge-angle tolerance box -- same reconstruction machinery as the center, just displaced by this corner's +/-angle_var combination
        for offsets in itertools.product(*[(-av, av) for av in angle_var])  # every possible +/- combination across all hinges simultaneously (e.g. 2 hinges -> [(-a,-b),(-a,b),(a,-b),(a,b)]) -- i.e. all 2**n_hinges corners of the axis-aligned tolerance box in hinge-angle space, not just one hinge varied at a time
    ])
    # np.linalg.norm(..., axis=1) = Euclidean length of each row's difference from the center. The WORST-CASE (largest)
    # descriptor-space displacement seen at any corner is used as a single isotropic ball radius around
    # center_descriptor, since it's guaranteed to cover every corner the hinge-space box could produce, even though
    # the box's TRUE image under this nonlinear map isn't exactly a ball (see _prepare_experimental_structure()'s
    # docstring for the tradeoff this accepts).
    descriptor_tolerance_radius = float(np.max(np.linalg.norm(corner_descriptors - center_descriptor, axis=1)))  # tolerance radius
    return center_descriptor, corner_descriptors, descriptor_tolerance_radius  # center, all corners, radius


# ===================================================================================================
# _descriptor_for_hinges(): hinge angles -> descriptor, using a caller-supplied starting geometry. Used to
# express an EXPERIMENTAL fold (angles measured from Kendra's videos) in the same descriptor space as the
# simulated runs, so experiment and simulation can be compared directly.
# ===================================================================================================
# def line: same inputs as _reconstruct_from_prepared() plus normalize (scale-invariance on/off).
def _descriptor_for_hinges(patch_arr0, shape_arr0, hinge_vec0, target_hinges, hingenum, linelist, patch_start_ind, patch_end_ind, normalize=True):
    '''Rotates an already-built structure (with its specific interface overlaps) to the requested hinge angles and
    returns the shape descriptor of that fold. Used to express an EXPERIMENTAL fold as a descriptor so it can be
    compared with simulated runs in the same space.'''
    # Only the rotated shape_arr is needed here -- patch_arr/hinge_vec/centroids (already computed inside) are thrown
    # away ("_" is the Python convention for "ignore this value"), since this function's one job is handing back a
    # descriptor, not the full geometry.
    _, shape_arr, _, _ = _reconstruct_from_prepared(patch_arr0, shape_arr0, hinge_vec0, target_hinges, hingenum, linelist, patch_start_ind, patch_end_ind)  # fold the structure
    # The actual pairwise-centroid-distance vector this function exists to return -- the second return value (raw
    # centroids) is discarded here too; callers that need the centroids themselves (e.g. preview_experimental_structure())
    # go through _reconstruct_from_prepared() directly instead of this wrapper.
    descriptor, _ = _centroid_descriptor_from_shape_arr(shape_arr, linelist, normalize=normalize)  # measure the descriptor
    return descriptor  # 1-D vector of pairwise centroid distances


# ===================================================================================================
# _reconstruct_from_prepared(): like the function above, but starts from geometry the caller already built
# (possibly with a specific experimental overlap applied) instead of calling generate() again.
# ===================================================================================================
# def line: the "0" arrays are the starting geometry; patch_start_ind/patch_end_ind locate patches in patch_arr.
def _reconstruct_from_prepared(patch_arr0, shape_arr0, hinge_vec0, target_hinges, hingenum, linelist, patch_start_ind, patch_end_ind):
    '''Rotates an already-built structure to `target_hinges`, one movable hinge at a time, and returns the folded
    geometry together with each particle's center. Shared by the descriptor and plotting helpers so they all build
    exactly the same geometry.'''
    # Copy rather than mutate the caller's arrays -- this function gets called many times against the SAME
    # starting geometry (once per corner during descriptor-tolerance-region setup), so the original must survive every call.
    patch_arr, shape_arr, hinge_vec = patch_arr0.copy(), shape_arr0.copy(), hinge_vec0.copy()  # independent working copies
    # j = position within target_hinges (one value per movable hinge, in hingenum's order); hingechoice = that hinge's
    # actual index into the full-length hinge_vec/patch_arr arrays.
    for j, hingechoice in enumerate(hingenum):  # loop over movable hinges
        # How far THIS hinge still needs to rotate to reach its target -- hinge_vec updates after every rotate_once()
        # call below, so this delta is always relative to the CURRENT (already partially rotated) state, not the original.
        angle = target_hinges[j] - hinge_vec[hingechoice]  # required rotation for this hinge
        # Physically rotates everything on the far side of this hinge by `angle` -- one hinge at a time, in hingenum
        # order, so a multi-hinge fold composes correctly (each rotation acts on the result of the previous one,
        # not the untouched original).
        patch_arr, shape_arr, hinge_vec = rotate_once(patch_arr, shape_arr, patch_start_ind, patch_end_ind, linelist, hinge_vec, hingechoice, hingenum, angle)  # apply the rotation
    # One (x,y) centroid per shape, computed AFTER every hinge has reached its target -- this is the raw material the
    # descriptor (pairwise centroid distances) is built from.
    centroids = np.array([_polygon_area_and_centroid(verts)[1] for verts in _shape_polygon_vertices(shape_arr, linelist)])  # per-shape centroids
    return patch_arr, shape_arr, hinge_vec, centroids  # full folded geometry plus centroids


# ------------------------------------------------------------------------------------------------
# _evaluate_experimental_match: the core "one experiment, one parameter set" evaluation. It runs r_sims
# independent MC folding simulations, clusters the results (groups similar final folds together), and
# counts how many simulations ended within tolerance of the experimentally observed fold. The returned
# match fraction is what the parameter sweep and the Bayesian optimizer try to maximize.
# Jargon: "descriptor" = a fixed-length numeric fingerprint of a folded shape (built from distances between
# shape centroids) that does not change if the whole structure is moved, rotated, or mirrored; "cluster" =
# a group of simulations whose final folds are similar; "annealing" = gradually lowering the effective
# temperature (E_ref) so the simulation settles into a low-energy fold.
# def line: takes the prepared structure dict, the experimental target, the MC budget and parameters.
def _evaluate_experimental_match(prepared, experimental_hinges, angle_var, moves, cluster_max, r_sims, params, change_overlap=False, normalize_descriptor=True, match_mode='angle',
                                  hdbscan_sweep=True, hdbscan_defaults=None):
    '''Runs ONE batch of r_sims simulations, with ONE set of Monte Carlo settings, for ONE experimental structure,
    and reports how well the simulation reproduced the experiment.

    The key number is exp_cluster_prob: the fraction of ALL runs in this batch whose final fold matches the
    experiment (see match_mode below). It is a direct count of matching runs and does not depend on clustering.
    Clustering is still done so that cluster_stats() and show_probable_structures() can show the full picture of
    which other folds appeared.
        match_mode='angle': a run matches if every movable hinge is within +/- angle_var of experimental_hinges.
        match_mode='descriptor': a run matches if its shape descriptor lies within the tolerance radius of the
            experimental descriptor (both built by _prepare_experimental_structure()).
    Inputs:
        prepared: dictionary from _prepare_experimental_structure()
        experimental_hinges, angle_var: the measured fold and its tolerance (degrees)
        moves, cluster_max, r_sims: simulation budget
        params: dictionary with std, initial_angle, anneal_steps, equilibrium_cutoff, joint_step_prob,
            joint_attempts, reheat_std, reheat_E_ref, reheat_moves, max_reheat_rounds, direction_decay_cutoff,
            max_refinement_deviation_deg
        change_overlap, normalize_descriptor: as for mod_multihinge_runrun_parallel()
        match_mode: 'angle' or 'descriptor'
        hdbscan_sweep, hdbscan_defaults: clustering settings for 6+ hinge chains
    Outputs: a dictionary with
        exp_cluster_prob: fraction of runs that matched the experiment (the number the optimizer maximizes)
        found: True if at least one run matched
        exp_cluster_center: hinge angles of the lowest-energy matching run (None if nothing matched)
        exp_cluster_energy, exp_cluster_std: mean energy (kT) and per-hinge spread of the matching runs
        exp_cluster_count: number of matching runs
        exp_cluster_id, exp_n_clusters_matched: which cluster(s) the matching runs fell into (information only)
        most_probable_is_experimental: True if the experimental fold is at least as common as the most common
            cluster
        clusternumber, cluster_prob, energies, ordered_centers: the cluster summary from cluster_stats()
        final_hinges, final_e, cluster_labels, clustercenters: the raw run data, for plotting later'''
    # `p` is just a second name for the same dict (no copy is made).
    p = prepared  # short alias -- this dict gets indexed a couple dozen times below, and `p['x']` reads far better inline than `prepared['x']` at that frequency
    # characteristic_energy() rotates each movable hinge by +/-initial_angle and records the resulting energy
    # changes (E_refs) and an annealing-start energy level (E_lows), giving the energy scale of THIS
    # structure.
    E_refs, E_lows = characteristic_energy(params['std'], p['sequence'], p['patch_arr'], p['shape_arr'], p['hinge_vec'], p['linelist'], p['patch_start_ind'], p['patch_end_ind'],
                                           p['hingenum'], p['polycount'], params['initial_angle'], p['mask_arr'], p['v_xmat'], p['h_xmat'], p['v_ymat'], p['h_ymat'], p['Ml_mat'])  # empirically estimates the ENERGY SCALE this specific (structure, std, initial_angle) combination produces, by test-rotating hinges by initial_angle under this std -- needed because different structures/parameters have wildly different absolute energy scales, so a single hardcoded annealing threshold couldn't work across all of them
    # Average energy change -> starting E_ref, the "temperature" in the Metropolis acceptance rule
    # (a move raising energy by dE is accepted with probability ~exp(-dE/E_ref)).
    E_ref_initial = np.mean(E_refs) #Take the average of the reference energy changes to use as a reference energy change
    # Average annealing threshold: annealing (cooling) starts once the system energy drops below this.
    E_low = np.mean(E_lows) #Take the average of the annealing energy level
    # Linear cooling schedule: amount E_ref is reduced each annealing step.
    anneal_rate = E_ref_initial / params['anneal_steps']  # how much E_ref (the Metropolis acceptance temperature) decreases per annealing step -- spreads the cooldown from E_ref_initial down to (near) zero evenly across exactly anneal_steps steps, so `anneal_steps` directly controls how gradual vs. abrupt the annealing schedule is

    # Run the MC simulations in parallel. Arguments: the geometry and hinge bookkeeping from `p`, the number
    # of moves per run, the step size std, the annealing settings, r_sims, energy matrices, overlap info, and
    # the advanced move options (joint moves, reheating, refinement limits) taken from `params`.
    final_hinges, final_e, final_descriptors = mod_multihinge_runrun_parallel(p['patch_arr'], p['shape_arr'], p['hinge_vec'], p['hingenum'], p['linelist'], p['patch_start_ind'], p['patch_end_ind'], p['polycount'], moves,
                                               params['std'], E_ref_initial, E_low, anneal_rate, r_sims, p['mask_arr'], p['v_xmat'], p['h_xmat'], p['v_ymat'], p['h_ymat'], p['Ml_mat'], p['shape_ind'],
                                               p['changes_dict'], params['anneal_steps'], params['equilibrium_cutoff'], change_overlap,
                                               joint_step_prob=params['joint_step_prob'], joint_attempts=params['joint_attempts'], reheat_std=params['reheat_std'],
                                               reheat_E_ref=params['reheat_E_ref'], reheat_moves=params['reheat_moves'], max_reheat_rounds=params['max_reheat_rounds'],
                                               direction_decay_cutoff=params['direction_decay_cutoff'], max_refinement_deviation_deg=params['max_refinement_deviation_deg'],
                                               normalize_descriptor=normalize_descriptor)  # THE actual Monte Carlo work: launches r_sims independent annealing trajectories (in parallel worker processes) under this ONE parameter combination, each one folding from p['hinge_vec']'s reference state down to some final resting conformation. Returns one row per trajectory: its final hinge angles, final energy, and its shape-centroid descriptor (computed in-simulation, not reconstructed after the fact -- see mod_ pipeline's design note)

    # Clustering below works on the shape descriptor rather than raw hinge angles (see the next lines).
    # Cluster on the shape descriptor, not raw hinge angles -- consistent with mod_multihinge_parallellel_powerful()
    # Number of movable hinges (= dimensionality of the hinge vector).
    n_hinges = len(p['hingenum'])  # decides which clustering pipeline runs -- see _cluster_by_hinge_count()
    # Group the final folds into clusters. Returns cluster centers, a cluster label per simulation, and
    # the number of clusters found.
    clustercenters, cluster_labels, clusternumber = _cluster_by_hinge_count(final_descriptors, final_hinges, final_e, n_hinges, cluster_max,
                                                                             hdbscan_sweep=hdbscan_sweep, hdbscan_defaults=hdbscan_defaults)  # <=5 hinges: KMeans/cluster_num_fast(); >=6 hinges: HDBSCAN (swept or fixed-default, see hdbscan_sweep above) -- cluster_labels may include -1 (noise) in the >=6-hinge case; cluster_stats()/the match logic below both already tolerate that (noise rows are simply never the majority-matched cluster)
    # Per-cluster statistics (size, probability, mean energy, representative hinge angles, spread).
    # plot=False: no histogram here; the values are returned for later plotting.
    clusternumbers, cluster_count, cluster_prob, energies, ordered_centers, all_stds = cluster_stats(final_hinges, clusternumber, clustercenters, cluster_labels, final_e, plot=False)  # re-sorts every cluster by mean energy (lowest first) and computes each one's size/probability/energy/hinge-std -- this is the per-cluster SUMMARY the rest of this function reads off, once the specific experimental cluster is identified below

    # Find REAL simulated points within tolerance of the experimental structure -- this is the ENTIRE basis for
    # found/exp_n_matched_points/exp_cluster_prob below; clustering (already computed above, for the
    # diagnostic fields only) plays no role in it.
    # Total simulations in this batch (number of rows in final_hinges).
    n_total_sims = len(final_hinges)
    # Choose how a "match to the experiment" is defined.
    if match_mode == 'angle':
        # Angle mode. final_hinges is (n_sims x n_hinges); subtracting the 1-D experimental_hinges is applied
        # to every row ("broadcasting"). np.abs(...) <= angle_var gives a True/False table, and
        # np.all(..., axis=1) asks, per row (simulation), whether EVERY hinge is within tolerance.
        match_mask = np.all(np.abs(final_hinges - experimental_hinges) <= angle_var, axis=1) #True for every simulation whose hinge vector is within angle_var of experimental_hinges, hinge by hinge
    # Descriptor mode: compare fold fingerprints instead of raw angles.
    elif match_mode == 'descriptor':
        # dict.get(key) returns None instead of crashing if the key is missing.
        if prepared.get('descriptor_center') is None or prepared.get('descriptor_tolerance_radius') is None:  # fail loudly and specifically here rather than letting a None subtract from an array below raise a confusing generic TypeError -- this only happens if the caller built `prepared` without passing experimental_hinges/angle_var to _prepare_experimental_structure()
            # Stop with a clear explanation of how to fix the setup.
            raise ValueError("match_mode='descriptor' requires prepared['descriptor_center']/['descriptor_tolerance_radius'] -- pass experimental_hinges and angle_var to _prepare_experimental_structure() for this structure")
        # np.linalg.norm(..., axis=1) = Euclidean length of each row: the distance of every simulation's
        # descriptor from the experimental structure's descriptor.
        descriptor_dists = np.linalg.norm(final_descriptors - prepared['descriptor_center'], axis=1) #descriptor-space distance from every simulation's final_descriptors row to the experimental structure's own descriptor
        # Boolean mask: True where that distance is inside the tolerance radius.
        match_mask = descriptor_dists <= prepared['descriptor_tolerance_radius'] #True for every simulation whose descriptor falls within the (angle_var-derived) descriptor-space tolerance ball
    # Any other match_mode value is invalid.
    else:
        raise ValueError(f"match_mode must be 'angle' or 'descriptor', got {match_mode!r}")  # catches a typo'd match_mode immediately, rather than silently falling through to a wrong/undefined match_mask further down
    # np.sum on a boolean array counts the Trues; int() converts the numpy integer to a plain Python int.
    exp_n_matched_points = int(np.sum(match_mask))  # how many of the r_sims trajectories, out of the whole batch, actually landed close enough to count as "the experimental structure" -- this single count drives found/exp_cluster_prob directly, with no clustering step in between

    # dict(key=value, ...) builds a dictionary; these raw arrays are bundled for later re-plotting.
    raw = dict(final_hinges=final_hinges, final_e=final_e, cluster_labels=cluster_labels, clustercenters=clustercenters) #raw per-simulation arrays, common to both branches below -- everything _plot_structure_details() needs to regenerate cluster_stats()'s histogram exactly (same inputs -> same deterministic KMeans sort) without rerunning simulations

    # mask1 & mask2 is elementwise AND: matched AND not noise (label -1 = HDBSCAN noise). Indexing the
    # labels with that mask keeps only those simulations' labels; np.unique lists the distinct ones.
    exp_n_clusters_matched = len(np.unique(cluster_labels[match_mask & (cluster_labels != -1)]))  # information only -- how many distinct real clusters the matched runs fall into
    # If the matched simulations fall into several clusters, mention it (informational only).
    if exp_n_clusters_matched > 1:
        # Print an explanatory note.
        print(f'  note: {exp_n_matched_points} matched points span {exp_n_clusters_matched} clusters -- angle_var may be wider than a single clustered family, or the clustering over-split it. Not a problem: exp_cluster_prob counts every matched point regardless of which cluster (if any) it landed in.')

    # No simulation reproduced the experimental fold.
    if exp_n_matched_points == 0: #no real simulated point matched at all -- nothing to report
        # Return placeholder values (None/0/NaN) plus the diagnostic clustering results; **raw unpacks the
        # `raw` dict so its entries become extra keyword arguments (keys) in this dict.
        return dict(exp_cluster_id=None, exp_n_clusters_matched=0, exp_cluster_prob=0.0, exp_cluster_count=0,
                    exp_cluster_energy=np.nan, exp_cluster_center=None, exp_cluster_std=None,
                    most_probable_is_experimental=False, found=False, exp_n_matched_points=0,
                    clusternumber=clusternumber, cluster_prob=cluster_prob, energies=energies, ordered_centers=ordered_centers, **raw)  # found=False is the signal _lexicographic_score() reads to decide this structure contributes 0 to n_found for this parameter combination -- everything else here is a placeholder (None/0/nan) rather than a guess, since there's genuinely nothing matched to report

    # Boolean-mask indexing: energies of only the matched simulations.
    matched_e = final_e[match_mask]
    # Hinge-angle rows of only the matched simulations.
    matched_hinges = final_hinges[match_mask]
    # np.argmin gives the POSITION of the smallest value, i.e. which matched simulation has lowest energy.
    best_matched_idx = int(np.argmin(matched_e))  # the real, lowest-energy MATCHED trajectory -- a real run is used as the representative, never an averaged one
    # That simulation's actual hinge vector becomes the representative of the matched set.
    exp_cluster_center = matched_hinges[best_matched_idx]
    # axis=0 computes the standard deviation down each column, i.e. separately for each hinge.
    exp_cluster_std = np.std(matched_hinges - exp_cluster_center, axis=0)  # per-hinge spread of the matched set about that representative -- same formula cluster_stats() uses for a cluster, just applied to "the matched set" instead
    # Convert energy from joules to units of kT: divide by Boltzmann's constant (1.381e-23 J/K) and by
    # room temperature (298 K).
    exp_cluster_energy = float(np.mean(matched_e) / 1.381e-23 / 298)  # mean energy of the matched set, in kT units -- matches cluster_stats()'s own unit convention so downstream plots/tables don't need to know which code path produced this number
    # Fraction of the whole batch that matched (simple count ratio, no clustering involved).
    exp_cluster_prob = exp_n_matched_points / n_total_sims  # THE number _lexicographic_score() optimizes -- see docstring
    # Cluster label of the representative: mask first, then take the best_matched_idx-th of those labels.
    exp_cluster_id = int(cluster_labels[match_mask][best_matched_idx])  # informational only: which cluster (possibly -1/noise) the single representative trajectory happens to belong to
    # Each cluster's size as a fraction of the whole batch (array division); empty array if no clusters.
    cluster_share_of_batch = cluster_count / n_total_sims if len(cluster_count) else np.array([])  # cluster_prob itself is normalized over non-noise points only (see cluster_stats()), which isn't directly comparable to exp_cluster_prob's whole-batch denominator -- rescale to the same whole-batch basis just for this one comparison
    # True if the experimental fold is at least as common as the most common cluster (or if no clusters).
    most_probable_is_experimental = bool(exp_cluster_prob >= np.max(cluster_share_of_batch)) if len(cluster_share_of_batch) else True  # is reproducing the experimental structure the single most common outcome of this parameter combination, not just an occasional one

    # Return the full set of match statistics plus diagnostic cluster information (and the raw arrays).
    return dict(exp_cluster_id=exp_cluster_id, exp_n_clusters_matched=exp_n_clusters_matched, exp_cluster_prob=exp_cluster_prob,
                exp_cluster_count=exp_n_matched_points, exp_cluster_energy=exp_cluster_energy, exp_cluster_center=exp_cluster_center,
                exp_cluster_std=exp_cluster_std, most_probable_is_experimental=most_probable_is_experimental, found=True,
                exp_n_matched_points=exp_n_matched_points, clusternumber=clusternumber, cluster_prob=cluster_prob,
                energies=energies, ordered_centers=ordered_centers, **raw)


# wide_search_space(): same 12 parameters as above, but with some bounds widened -- for a follow-up run when
# the previous best result sat right at the edge of the default box (see docstring for which and why).
# def: no inputs; returns a list of 12 skopt Dimension objects.
def wide_search_space():
    '''Returns a wider set of search ranges for optimize_experimental_match() than _default_search_space().

    Use it when, in an earlier optimization, the best value of a setting landed on (or very near) the edge of its
    allowed range -- that suggests the true best value might lie outside it. The ranges widened here are the ones
    whose limits were arbitrary (anneal_steps, equilibrium_cutoff, reheat_E_ref, reheat_moves,
    direction_decay_cutoff, max_refinement_deviation_deg). Two settings are NOT widened because their limits are
    real: joint_step_prob is a probability (it cannot exceed 1) and joint_attempts cannot be fewer than 1.
    max_refinement_deviation_deg is only widened modestly (to 25 degrees) because refinement should not drift
    further than the experimental tolerance (about 20 degrees) it is trying to hit.
    Outputs:
        a list of skopt Real / Integer search dimensions, one per tunable setting'''
    # list of Dimensions; inline notes say whether each bound was widened relative to the default box
    return [
        Real(1.0, 20.0, name='std'),  # NOT pinned in the reference run (66% of range) -- left as-is
        Real(5.0, 90.0, name='initial_angle'),  # NOT pinned (94% of range, close but not landed exactly on the bound) -- left as-is; revisit if a future run pins it exactly
        Integer(20, 500, name='anneal_steps'),  # was pinned at the 300 ceiling -- widened (arbitrary cutoff, no physical ceiling on a longer anneal schedule)
        Integer(10, 350, name='equilibrium_cutoff'),  # was pinned at the 200 ceiling -- widened (arbitrary cutoff; NOTE this raises per-trajectory runtime, since it's the stopping criterion)
        Real(0.0, 1.0, name='joint_step_prob'),  # was pinned at 1.0 -- NOT widened, see docstring (mathematical ceiling of a probability)
        Integer(1, 15, name='joint_attempts'),  # was pinned at the floor of 1 -- NOT widened, see docstring (1 is already the smallest meaningful "attempt" count)
        Real(0.1, 10.0, name='reheat_std'),  # NOT pinned in the reference run (52% of range) -- left as-is
        Real(1e-8, 1e-2, name='reheat_E_ref', prior='log-uniform'),  # was pinned at the 1e-6 floor -- widened downward two more orders of magnitude (arbitrary cutoff; still log-uniform, same reasoning as _default_search_space())
        Integer(1, 200, name='reheat_moves'),  # was pinned at the 5 floor -- widened downward (arbitrary cutoff; a reheat burst of just 1-4 moves is still a physically sensible "small kick")
        Integer(0, 5, name='max_reheat_rounds'),  # NOT pinned in the reference run (40% of range) -- left as-is
        Integer(1, 200, name='direction_decay_cutoff'),  # was pinned at the 100 ceiling -- widened (arbitrary cutoff, no physical ceiling on how long a fold direction can stay locked)
        Real(1.0, 25.0, name='max_refinement_deviation_deg'),  # was pinned at the 15 ceiling -- widened MODESTLY only (see docstring: this one competes against the experimental tolerance itself, so it isn't left open-ended the way the others are)
    ]


# optimize_experimental_match(): THE main driver of this section. Splits the experimental structures into
# training/validation sets, runs Bayesian optimization over the MC parameters using only the training set,
# then re-evaluates the best parameters at high precision on ALL structures, saves CSVs, and plots a report.
# def: many keyword options (see docstring); returns (res, history_df, per_structure_df, best_params).
def optimize_experimental_match(experimental_structures, search_space=None, n_calls=50, n_initial_points=10,
                                 moves_search=300, r_sims_search=30, cluster_max=10,
                                 moves_final=1000, r_sims_final=300, val_fraction=0.25,
                                 change_overlap=False, normalize_descriptor=True, random_state=0,
                                 csv_prefix='experimental_match_optimization', show_plots=True,
                                 warm_start_history_csv=None, match_mode='angle', objective_mode='lexicographic',
                                 hdbscan_sweep_search=False, hdbscan_sweep_final=True, hdbscan_defaults=None,
                                 save_every=10):
    '''Finds ONE set of Monte Carlo settings that reproduces MANY experimental folds at the same time.

    Why: tuning the settings separately for every experimental structure would just curve-fit each one. Instead,
    this searches for a single setting vector that works for all of them, and then checks it on structures that
    were held out of the search entirely.

    How:
        1) Split: the structures are randomly divided (seeded by random_state) into a tuning ("train") set and a
           held-out test ("val") set (val_fraction of the total).
        2) Search: Bayesian optimization (scikit-optimize's gp_minimize) proposes setting vectors. For each one,
           every TRAINING structure is simulated with a cheap budget (moves_search moves, r_sims_search runs) and
           scored with _evaluate_experimental_match(). gp_minimize builds a statistical model of score versus
           settings and uses it to choose the next, more promising settings. It does this n_calls times.
        3) Final check: the best settings are re-run at full precision (moves_final, r_sims_final) on EVERY
           structure, training and held-out. If the held-out structures are matched about as well as the training
           ones, the settings generalize.
    The score that is maximized (objective_mode):
        'lexicographic': first the NUMBER of training structures reproduced at all, then (as a tie-breaker) the
            total match probability (see _lexicographic_score()).
        'log_prob': the sum over structures of log(match probability + a small floor) (see _continuous_score()).
            This responds smoothly to small changes and still strongly rewards matching every structure a little
            over matching one structure a lot.
    The 12 searched settings are std, initial_angle, anneal_steps, equilibrium_cutoff, joint_step_prob,
    joint_attempts, reheat_std, reheat_E_ref, reheat_moves, max_reheat_rounds, direction_decay_cutoff and
    max_refinement_deviation_deg. moves / r_sims / cluster_max are deliberately NOT searched: they control how
    many samples are drawn, and letting the optimizer change them would let it "improve" the score just by
    sampling more.

    Progress is written to f'{csv_prefix}_history.csv' every save_every evaluations and the final per-structure
    results to f'{csv_prefix}_per_structure.csv' after every structure, so a crash or power loss loses little
    work. A stopped search can be continued with warm_start_history_csv (the same structures, random_state,
    match_mode and objective_mode are required and are checked automatically).
    Inputs:
        experimental_structures: list of dicts, one per structure, with keys 'name', 'shapes',
            'experimental_hinges', 'experimental_overlap', 'angle_var'
        search_space: list of skopt dimensions (default _default_search_space(); see wide_search_space())
        n_calls, n_initial_points: total evaluations, and how many of them are random before the model guides
        moves_search, r_sims_search: cheap budget used during the search
        moves_final, r_sims_final: full-precision budget for the final check
        cluster_max: upper limit on the number of clusters
        val_fraction: fraction of structures held out for testing
        change_overlap, normalize_descriptor: as for mod_multihinge_runrun_parallel()
        random_state: seed for the split and the optimizer
        csv_prefix: name prefix of the two output CSV files
        show_plots: True shows show_optimization_report() at the end
        warm_start_history_csv: history CSV of an earlier run to continue from (None = fresh start)
        match_mode: 'angle' or 'descriptor' (see _evaluate_experimental_match())
        objective_mode: 'lexicographic' or 'log_prob' (see above)
        hdbscan_sweep_search, hdbscan_sweep_final, hdbscan_defaults: clustering settings for 6+ hinge chains
            during the search (fast defaults) and the final check (full sweep)
        save_every: write the history CSV every this many evaluations (None or 0 = only at the end)
    Outputs:
        res: the raw gp_minimize result object
        history_df: one row per evaluated setting vector (settings, score, per-structure probabilities, timing)
        per_structure_df: one row per structure from the final full-precision check
        best_params: dictionary of the best settings found'''
    n_initial_points_original = n_initial_points  # remembered before the warm-start block below may set n_initial_points to 0, so each history row can record whether it was one of the random starting points
    # --- input validation: catch bad inputs immediately, before any expensive simulation starts ---
    if len(experimental_structures) == 0:  # fail immediately rather than let n_val/train_val_tag/etc. below silently produce a degenerate (empty) search over nothing
        # raise = stop the function with an error message the user can read
        raise ValueError('experimental_structures must be non-empty')
    if objective_mode not in ('lexicographic', 'log_prob'):  # fail immediately, not deep inside objective() on the FIRST gp_minimize call -- see OBJECTIVE above
        # !r inside an f-string prints the value with quotes (its repr), making typos easy to spot
        raise ValueError(f"objective_mode must be 'lexicographic' or 'log_prob', got {objective_mode!r}")
    for s in experimental_structures:  # angle_var specifically (not the other 3 required keys) gets its own explicit check here because it's easy to forget when copy-pasting a new structure dict, and a missing one wouldn't fail until deep inside _evaluate_experimental_match()'s match_mode branch, with a much less obvious error
        # s.get('angle_var', []) returns [] if the key is absent; np.atleast_1d makes even a lone number
        # into a length-1 array so len() works; length 0 means the tolerance is missing
        if len(np.atleast_1d(s.get('angle_var', []))) == 0:
            # stop with a message naming the offending structure ('?' if it has no name either)
            raise ValueError(f"experimental structure {s.get('name','?')!r} is missing angle_var -- it's required for every structure")

    # --- train/validation split (like holding out test data in machine learning) ---
    rng = np.random.default_rng(random_state)  # seeded RNG -- reusing the same random_state elsewhere reproduces this exact split (required for warm-starting to extend a compatible run)
    n_total = len(experimental_structures)  # how many experimental structures were passed in, in total (train + validation)
    n_val = int(round(n_total * val_fraction))  # how many of them get held out for validation, rounded to the nearest whole structure
    shuffled_idx = rng.permutation(n_total)  # a random ordering of indices 0..n_total-1 -- which structures land in validation is just "however many n_val need" off the front of this shuffle
    val_idx = set(shuffled_idx[:n_val].tolist())  # the first n_val shuffled indices become the validation set; a set for fast membership checks below
    train_val_tag = ['val' if i in val_idx else 'train' for i in range(n_total)]  # one label per structure, in the SAME order as experimental_structures, so it can be zipped back against it directly

    # report the split sizes so the user knows how many structures the search will actually use
    print(f'{n_total} experimental structures: {n_total - n_val} training, {n_val} held out for validation')

    # Prepare every structure's fixed geometry ONCE, up front -- reused across every search iteration and the final evaluation
    # list that will hold one ready-to-simulate dict per structure
    prepared_structures = []
    for s, tag in zip(experimental_structures, train_val_tag):  # walks the ORIGINAL experimental_structures list in its ORIGINAL order, paired against the tags computed above (also built in that same order) -- so prepared_structures ends up carrying both the fixed geometry AND the train/val label for every structure
        prepared = _prepare_experimental_structure(s['shapes'], s['experimental_overlap'], change_overlap=change_overlap,
                                                     experimental_hinges=s['experimental_hinges'], angle_var=s['angle_var'], normalize_descriptor=normalize_descriptor)  # the expensive, one-time-per-structure setup (geometry, energy matrices, descriptor-tolerance region) -- done here, ONCE per structure for the whole function call, rather than once per (structure, parameter-combination) pair, which is the entire point of separating "prepare" from "evaluate"
        prepared_structures.append(dict(name=s['name'], prepared=prepared, experimental_hinges=np.asarray(s['experimental_hinges']),
                                         angle_var=np.asarray(s['angle_var'], dtype=float), tag=tag, experimental_overlap=s['experimental_overlap']))  # bundles the prepared geometry with everything _evaluate_experimental_match()/_evaluate_multi_structure() need per-call (experimental_hinges/angle_var) plus bookkeeping (name, train/val tag, the raw overlap for later plotting) -- this is the exact dict shape _evaluate_multi_structure()'s docstring documents
    train_structures = [s for s in prepared_structures if s['tag'] == 'train']  # ONLY the training subset is ever passed to the search objective below -- validation structures sit untouched in prepared_structures until the final full-precision pass, so the search genuinely never sees them
    train_structure_fingerprint = ','.join(sorted(s['name'] for s in train_structures))  # identifies WHICH structures were trained on, so continuation can verify it's extending a compatible run

    dimensions = search_space if search_space is not None else _default_search_space()  # the 12-dimensional (or however many the caller's custom search_space has) box gp_minimize will search over
    dim_names = [d.name for d in dimensions]  # pulled out once since this exact name list is needed repeatedly below (building `params` dicts, DataFrame columns, warm-start column-matching) -- always in the SAME order as `dimensions`, which matters since x0/res.x are positional, not keyed by name

    history = []  # one dict per BayesOpt evaluation (old + new when warm-starting), appended inside objective() for new ones
    x0, y0 = None, None  # skopt's prior-evaluated-points arguments -- stay None for a fresh search

    # --- optional WARM START: continue a previous search instead of starting from scratch ---
    if warm_start_history_csv is not None:
        prior_history_df = pd.read_csv(warm_start_history_csv)  # the previous run's FULL saved history -- every parameter combination it ever evaluated, plus the bookkeeping columns (score, fingerprint, match_mode) needed for the consistency checks just below
        prior_fingerprint = prior_history_df['train_structure_fingerprint'].iloc[0] if 'train_structure_fingerprint' in prior_history_df.columns else None  # every row shares the same fingerprint (it's fixed for a whole run, not per-iteration), so the first row's value represents the whole file; falls back to None (which never equals a real fingerprint, so the check below fails safely) if the CSV has no fingerprint column
        # mismatch means a different train set -> old scores are not comparable, so refuse to continue
        if prior_fingerprint != train_structure_fingerprint:
            # adjacent string literals are joined automatically by Python into one long error message
            raise ValueError('warm_start_history_csv was trained on a different set of structures than this call would use (or is missing the fingerprint column entirely) -- '
                              'continuation requires the exact same experimental_structures and random_state as the run being continued, so the accumulated scores stay comparable. '
                              f'Prior run trained on: {prior_fingerprint!r}. This call would train on: {train_structure_fingerprint!r}.')
        prior_match_mode = prior_history_df['match_mode'].iloc[0] if 'match_mode' in prior_history_df.columns else 'angle'  # older histories saved before match_mode existed were always 'angle'
        # different matching rule -> 'found' meant something else in the old run; refuse to mix them
        if prior_match_mode != match_mode:
            # explain both the old and new match_mode so the user sees exactly what disagrees
            raise ValueError(f"warm_start_history_csv was searched with match_mode={prior_match_mode!r}, but this call would use match_mode={match_mode!r} -- "
                              "continuation requires the same matching rule throughout, since 'found'/score mean different things under each one.")
        prior_objective_mode = prior_history_df['objective_mode'].iloc[0] if 'objective_mode' in prior_history_df.columns else 'lexicographic'  # older histories saved before objective_mode existed were always 'lexicographic'
        # different score formula -> old and new scores live on different scales; refuse to mix them
        if prior_objective_mode != objective_mode:
            # error message names both objective formulas
            raise ValueError(f"warm_start_history_csv was searched with objective_mode={prior_objective_mode!r}, but this call would use objective_mode={objective_mode!r} -- "
                              "continuation requires the same objective formula throughout, since `score` means a different quantity under each one (see OBJECTIVE above).")
        missing_cols = [c for c in dim_names if c not in prior_history_df.columns]  # catches the case of warm-starting with a DIFFERENT search_space than the run being continued (e.g. a parameter added/renamed) -- without this check, the x0 construction just below would KeyError confusingly instead of failing with a clear message here
        # a non-empty list is 'truthy' in Python, so this branch runs only if some columns are missing
        if missing_cols:
            # list the missing parameter columns so the user knows which search_space entries differ
            raise ValueError(f'warm_start_history_csv is missing columns for parameters in the current search_space: {missing_cols} -- it must have been produced with the same dimension names')
        # x0: a list of past parameter points (a list of lists, one per prior row, values in `dimensions`
        # order); iterrows() walks the DataFrame row by row, yielding (index, row) pairs
        x0 = [[int(round(row[d.name])) if isinstance(d, Integer) else float(row[d.name]) for d in dimensions]  # cast each column back to its dimension's real type -- DataFrame.values on a MIX of int/float columns silently upcasts everything to float64, which would otherwise hand gp_minimize (and eventually best_params) a float for every Integer dimension (e.g. max_reheat_rounds=2.0 instead of 2), crashing downstream range()/indexing calls that require a real int
              for _, row in prior_history_df.iterrows()]
        y0 = (-prior_history_df['score']).values.tolist()  # negated, since that's what was actually minimized originally
        history = prior_history_df.to_dict('records')  # carry the prior rows forward so the saved CSV afterward contains the FULL accumulated history, continuously numbered
        n_initial_points = 0  # the prior history already provides the initial design -- no need for fresh random exploration
        # Tell the user how much earlier history was loaded and how many new evaluations will run.
        print(f'Warm-starting from {warm_start_history_csv}: {len(x0)} prior evaluations loaded, running {n_calls} new ones on top (total will be {len(x0)+n_calls})')

    # time.time() = seconds since a fixed reference; differences of two calls give elapsed wall-clock time
    t_search_start = time.time()  # baseline for elapsed_seconds below -- set once, right before the search actually starts (a warm-started continuation's "elapsed" is relative to THIS call, not the original run's)

    # --- the objective function: one call = score ONE parameter combination on all training structures ---
    # (`@...` above a def is a decorator: it wraps the function to change how it is called)
    @use_named_args(dimensions)  # skopt decorator: lets objective() be written taking NAMED keyword arguments (params['std'] etc. become just kwarg `std`) instead of a single positional vector -- gp_minimize itself always calls objective(x) with a plain list in `dimensions` order; this decorator does that translation
    def objective(**params):  # `params` here is a plain dict of {dimension_name: value} for exactly the ONE parameter combination gp_minimize wants scored next -- this closure is THE function being optimized; everything above it (prepared_structures, train_structures, history, x0/y0) is captured from the enclosing scope rather than passed as arguments, since skopt calls this with only the search-space point itself
        t_eval_start = time.time()  # this one evaluation's own wall-clock cost -- see eval_time_seconds below
        results = _evaluate_multi_structure(train_structures, params, moves_search, cluster_max, r_sims_search,
                                             change_overlap=change_overlap, normalize_descriptor=normalize_descriptor, match_mode=match_mode,
                                             hdbscan_sweep=hdbscan_sweep_search, hdbscan_defaults=hdbscan_defaults)  # runs a full (cheap, moves_search/r_sims_search-budget) simulation batch against EVERY training structure under this one parameter combination -- this is the expensive part of one search iteration, and the reason moves_search/r_sims_search are kept deliberately small (this whole block repeats n_calls times); hdbscan_sweep_search=False by default for the exact same reason -- see this function's own docstring
        if objective_mode == 'lexicographic':  # validated at the top of this function -- see OBJECTIVE above for the tradeoff between the two
            # breadth-first integer-plus-fraction score (see _lexicographic_score above)
            score, n_found = _lexicographic_score(results, len(train_structures))
        # objective_mode == 'log_prob' (the only other allowed value, checked at the top)
        else:
            # smooth log-likelihood score; r_sims_search sets its eps floor
            score, n_found = _continuous_score(results, len(train_structures), r_sims_search)
        record = dict(params)  # a fresh copy of this iteration's parameter values, to be logged -- copied (not the same dict object) so later iterations' mutations to their own `params` can't retroactively alter an already-logged record
        record['iteration'] = len(history)  # this evaluation's position in the FULL accumulated history (continues numbering past prior_history_df's rows when warm-starting, rather than restarting at 0)
        # the score this parameter set achieved (higher = better match to experiments)
        record['score'] = score
        # how many training structures had at least one matching trajectory
        record['n_found'] = n_found
        record['n_train'] = len(train_structures)  # logged so a reloaded history_df is self-describing (how many structures were actually trained on) without needing the original experimental_structures list on hand
        record['n_val'] = n_val  # same reasoning as n_train -- self-describing without the original experimental_structures list on hand
        record['mean_prob'] = float(np.mean([r['exp_cluster_prob'] for r in results])) if results else 0.0  # a softer, easier-to-eyeball companion to `score` for the printed progress line below -- average match confidence across all training structures, not gated by the lexicographic n_found priority the way `score` is
        for r in results:  # per-structure match probability breakdown, one column per TRAINING structure -- mean_prob above is the aggregate, but this lets you plot how any ONE specific structure's fit evolved across the search (e.g. "is this the structure that's dragging the score down, and does it ever improve"), not just the average
            # column named e.g. 'prob_<structure name>' holding that structure's match probability
            record[f'prob_{r["name"]}'] = r['exp_cluster_prob']
        record['train_structure_fingerprint'] = train_structure_fingerprint  # stamped onto every row (not just once) so a warm-started continuation's consistency check (above) can read it straight back off any saved history CSV
        record['match_mode'] = match_mode  # same reasoning -- lets a later warm-start (or a human reading the CSV) know which matching rule these particular scores mean
        record['objective_mode'] = objective_mode  # same reasoning -- lets a later warm-start (or a human reading the CSV) know which score FORMULA these particular scores were computed with (see OBJECTIVE above)
        history.append(record)  # THIS is what accumulates the search's trail -- history_df (built after gp_minimize returns) is just this list turned into a DataFrame
        n_new_done = len(history) - (len(x0) if x0 is not None else 0)  # how many NEW evaluations (this call's own budget) have completed so far
        record['is_initial_point'] = n_new_done <= n_initial_points_original  # was this one of the random space-filling points before the GP surrogate started guiding the search, or a later guided one -- useful for e.g. checking the guided points actually outperform blind random exploration, not just assuming it
        record['eval_time_seconds'] = time.time() - t_eval_start  # this evaluation's own wall-clock cost -- e.g. to see whether certain parameter regions (large anneal_steps/joint_attempts) are systematically slower, or to sanity-check a runtime estimate against what's actually happening
        record['elapsed_seconds'] = time.time() - t_search_start  # cumulative wall-clock time since this call's search started -- lets you plot score vs. actual time spent instead of just vs. iteration count, which is what you actually care about for budgeting
        del results  # free the large per-run arrays right away -- only the scalar summaries above are kept
        # progress as a percentage of this call's new evaluations (not counting warm-start history)
        pct_complete = 100 * n_new_done / n_calls
        rounded = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in params.items()}  # cosmetic only -- keeps the printed line readable (skopt's raw floats often carry 15+ significant digits)
        # one-line progress report per evaluation so a long run can be monitored live
        print(f"[{n_new_done}/{n_calls}, {pct_complete:.0f}% of this search complete] score={score:.3f} (found {n_found}/{len(train_structures)}, mean_prob={record['mean_prob']:.3f})  params={rounded}")
        if save_every and n_new_done % save_every == 0:  # periodic mid-run checkpoint -- see MEMORY/CRASH SAFETY in this function's docstring for why this (not just the except BaseException handler below) is the real defense against an uncatchable OS-level kill
            # pd.DataFrame(list of dicts) makes a table with one row per dict; to_csv writes it to disk,
            # index=False skips the row-number column
            pd.DataFrame(history).to_csv(f'{csv_prefix}_history.csv', index=False)
            gc.collect()  # full cyclic-GC pass at the same cadence -- catches anything the `del results` above couldn't (a reference cycle), without paying gc.collect()'s own cost on every single iteration
        return -score  # gp_minimize MINIMIZES

    # if the search crashes partway through (bad input, worker exception, killed process, etc.), `history`
    # still holds every evaluation that completed before the crash (objective() appends to it as it goes, above)
    # -- save that partial progress to the normal history CSV before re-raising, so the failure is still visible
    # (full traceback intact) but the completed work isn't silently thrown away. A saved partial history is
    # immediately resumable via warm_start_history_csv=f'{csv_prefix}_history.csv' (see this function's
    # docstring), exactly as if the run had been stopped on
    # purpose after n_calls evaluations instead of crashing.
    # try/except: run the block under `try`; if anything raises, jump to `except` instead of dying silently
    try:
        res = gp_minimize(objective, dimensions, n_calls=n_calls, n_initial_points=n_initial_points, random_state=random_state, x0=x0, y0=y0)  # THE Bayesian optimization call: n_initial_points random/space-filling evaluations first (skipped entirely when warm-starting, since x0 already provides that initial coverage), then n_calls-n_initial_points more evaluations chosen by a Gaussian-process surrogate's acquisition function -- x0/y0 (None on a fresh search) seed the GP with every prior evaluation so a warm-started continuation never re-evaluates a point it already has
    except BaseException:  # BaseException, not Exception -- a manual Ctrl-C or a job scheduler's walltime SIGTERM
                            # raises KeyboardInterrupt/SystemExit, neither of which is an Exception subclass, and
                            # both are exactly the kind of interruption a long unattended run needs to save on
        # only save if at least one evaluation completed (an empty list is 'falsy')
        if history:
            # write the partial history to the same CSV name a normal run uses, so it can be warm-started
            pd.DataFrame(history).to_csv(f'{csv_prefix}_history.csv', index=False)
            # how many evaluations THIS call finished (excluding rows loaded from a warm-start CSV)
            n_new_saved = len(history) - (len(x0) if x0 is not None else 0)
            # loud banner so the user notices the interruption in a long log
            print(f'\n*** optimize_experimental_match stopped (error or interrupt) during the search phase after {n_new_saved} new evaluations ({len(history)} total). ***')
            # tells the user exactly how to resume from the saved file
            print(f'*** Saved to {csv_prefix}_history.csv -- resume with warm_start_history_csv="{csv_prefix}_history.csv" (see the WARM-STARTING notes in optimize_experimental_match). ***')
        # bare `raise` re-raises the original error, keeping its full traceback for debugging
        raise

    best_params = dict(zip(dim_names, res.x))  # res.x is the single best-scoring point gp_minimize observed across EVERY evaluation (old + new) -- zip with dim_names to turn skopt's positional vector back into the named dict every other function in this pipeline expects
    print(f'\nBest parameters found (score={-res.fun:.3f}), out of {len(history)} total evaluations (old + new):')  # res.fun is negative (since -score was what got minimized) -- negate back for a human-readable score here
    # .items() yields (key, value) pairs of the dict -- print each best parameter on its own line
    for k, v in best_params.items():
        # indented 'name: value' line
        print(f'  {k}: {v}')

    history_df = pd.DataFrame(history)  # the full accumulated trail (old + new evaluations, continuously numbered) as one DataFrame -- every column here is a flat scalar (see the module's CSV-round-trip design note), so this saves/reloads cleanly with no pickling needed
    # write the complete history to disk (overwrites any mid-run checkpoint with the final version)
    history_df.to_csv(f'{csv_prefix}_history.csv', index=False)
    # confirm where the file went and how many evaluations it contains
    print(f'\nSaved optimization history ({len(history_df)} evaluations) to {csv_prefix}_history.csv')

    # Final full-precision evaluation of the best parameters, across BOTH train and validation structures
    # announce the final, expensive high-precision phase
    print(f'\nRunning final full-precision evaluation (moves={moves_final}, r_sims={r_sims_final}) on all {n_total} structures...')
    per_structure_rows = []  # one row per structure -- becomes per_structure_df, the OTHER saved CSV (alongside history_df) and the direct answer to "how well does this final regime fit each individual structure"
    structure_details = {}  # raw per-simulation arrays per structure (final_hinges/cluster_labels/etc, NOT saved to CSV) -- kept only for show_optimization_report()'s cluster-histogram/probable-structure plots in THIS call
    # same idea as the search-phase try/except above -- if this loop crashes partway through (it's the
    # single most expensive per-structure phase, at full moves_final/r_sims_final precision), save whatever
    # structures already finished rather than losing that compute. The search-phase history above is ALREADY
    # saved and complete by this point regardless, so recovering here doesn't need to rerun the search at all --
    # just reload best_params and call _evaluate_experimental_match() for the remaining structures to redo this phase alone.
    try:
        # enumerate() yields (position, item) pairs, so i is a counter used for the progress percentage
        for i, s in enumerate(prepared_structures):  # looped explicitly (rather than via _evaluate_multi_structure) so a percentage-complete line can be printed per structure -- this phase can itself take a while at full precision
            r = _evaluate_experimental_match(s['prepared'], s['experimental_hinges'], s['angle_var'], moves_final, cluster_max, r_sims_final, best_params,
                                              change_overlap=change_overlap, normalize_descriptor=normalize_descriptor, match_mode=match_mode,
                                              hdbscan_sweep=hdbscan_sweep_final, hdbscan_defaults=hdbscan_defaults)  # note: EVERY structure here (train AND val) is evaluated at best_params -- this is the ONLY time a validation structure's outcome is ever computed, and the whole point of the train/val split: if these numbers look as good as the training structures', the regime generalizes rather than being overfit to what the search actually searched against. hdbscan_sweep_final=True by default -- this loop runs once per structure per call, so the full sweep's cost is affordable here even though it isn't during search
            # per-structure progress line, including whether it was a training or validation structure
            print(f"  [{i+1}/{n_total}, {100*(i+1)/n_total:.0f}% of final evaluation complete] {s['name']} ({s['tag']}): found={r['found']}, prob={r['exp_cluster_prob']:.3f}, n_matched={r['exp_n_matched_points']}")
            # one flat CSV-friendly row summarizing this structure's final fit (scalars + serialized arrays)
            per_structure_rows.append(dict(name=s['name'], train_val=s['tag'], found=r['found'], exp_cluster_prob=r['exp_cluster_prob'],
                                            exp_cluster_count=r['exp_cluster_count'], exp_n_matched_points=r['exp_n_matched_points'],
                                            exp_n_clusters_matched=r['exp_n_clusters_matched'], exp_cluster_energy=r['exp_cluster_energy'],
                                            clusternumber=r['clusternumber'],
                                            # everything below is serialized via serialize_complex_data() (this file's existing convention
                                            # for stashing an array into one flat CSV cell -- see save_mainframe()) so the round trip stays plain
                                            # CSV/JSON, no pickling. exp_cluster_center/exp_cluster_std can be None (nothing matched) --
                                            # serialize_complex_data() passes non-array/list/dict values through unchanged, so None writes as an
                                            # empty cell rather than erroring.
                                            exp_cluster_center=serialize_complex_data(r['exp_cluster_center']),  # the actual matched hinge vector (real lowest-energy MATCHED trajectory) -- lets you see/plot what the match actually looked like straight from a reloaded CSV
                                            exp_cluster_std=serialize_complex_data(r['exp_cluster_std']),  # per-hinge spread of the matched set about that representative -- how TIGHT the match is, not just whether one exists
                                            experimental_hinges=serialize_complex_data(np.asarray(s['experimental_hinges']).tolist()),  # the actual target this row was matched against -- without this, per_structure_df alone can't be compared to anything (you'd need the original experimental_structures list on hand)
                                            angle_var=serialize_complex_data(np.asarray(s['angle_var']).tolist())))  # same reasoning -- the tolerance this row's found/exp_cluster_prob were computed under
            structure_details[s['name']] = dict(result=r, shapes=s['prepared']['shapes'], hingenum=s['prepared']['hingenum'],
                                                 experimental_overlap=s['experimental_overlap'] if not change_overlap else [])  # everything _plot_structure_details() needs to redraw this structure's cluster histogram + probable-structure plots -- built fresh every call (not saved to CSV)
            pd.DataFrame(per_structure_rows).to_csv(f'{csv_prefix}_per_structure.csv', index=False)  # save after EVERY structure: each one is the most expensive evaluation in the run, so none should be lost to a crash
    except BaseException:  # see the search-phase try/except above for why BaseException, not Exception
        # save whatever structures finished before the crash (skip if none did)
        if per_structure_rows:
            # partial per-structure CSV -- the finished structures' expensive results are kept
            pd.DataFrame(per_structure_rows).to_csv(f'{csv_prefix}_per_structure.csv', index=False)
        # banner: which phase failed and how many structures were done
        print(f'\n*** optimize_experimental_match stopped (error or interrupt) during the final evaluation phase after {len(per_structure_rows)}/{n_total} structures. ***')
        # reassure the user the (long) search phase is safe on disk
        print(f'*** The search-phase history above is already complete and saved to {csv_prefix}_history.csv. ***')
        # the following printed lines are copy-pasteable recovery commands
        print(f'*** To finish just the final phase (no need to rerun the search): ***')
        # step 1 of recovery: reload the saved search history
        print(f'***   history_df = mc.load_optimization_history("{csv_prefix}_history.csv")')
        # step 2: pull the best parameter combination back out of that history
        print(f'***   best_params = mc.best_params_from_history(history_df)')
        # step 3: redo only the final evaluation phase with the same settings as this call
        print(f'***   mc.rerun_final_structure_details(experimental_structures, best_params, moves={moves_final}, r_sims={r_sims_final}, cluster_max={cluster_max}, change_overlap={change_overlap}, match_mode="{match_mode}")')
        # re-raise the original error so it is still visible with its traceback
        raise
    # all structures finished: convert the list of row-dicts into the final per-structure table
    per_structure_df = pd.DataFrame(per_structure_rows)
    # write the complete per-structure CSV (overwrites the incremental saves from inside the loop)
    per_structure_df.to_csv(f'{csv_prefix}_per_structure.csv', index=False)
    # confirm the save location
    print(f'Saved per-structure results to {csv_prefix}_per_structure.csv')

    # only draw figures if requested (e.g. turn off for batch jobs on a cluster with no display)
    if show_plots:
        show_optimization_report(history_df=history_df, per_structure_df=per_structure_df, param_names=dim_names, structure_details=structure_details)  # passes the LIVE structure_details built just above -- this is how a fresh call gets the per-structure cluster/probable-structure plots "for free" (this raw data is not saved to either CSV)

    return res, history_df, per_structure_df, best_params  # res: the raw skopt result, for anyone who wants lower-level access (res.models, res.x_iters, ...); the other three are what every other function in this pipeline (load_* / show_optimization_report / optimal_parameters) is built to consume


# ===================================================================================================
# PARAMETER-OPTIMIZATION SECTION OF THE PIPELINE
# Everything below tunes the Monte Carlo (MC) folding simulation so that it reproduces folds measured from
# Kendra's experimental videos. Vocabulary used throughout:
#   - hinge: a joint between two adjacent shapes that can rotate (angle 180 = flat); its angle is what folds.
#   - patch: a thin magnetized strip on a shape edge; the magnetic dipole energy between patches drives folding.
#   - annealing: start the MC acceptance "temperature" (E_ref) high so uphill-energy moves are sometimes
#     accepted, then cool it toward zero so the chain settles into a low-energy fold.
#   - cluster: a group of final folded states (hinge-angle vectors) that look alike; each cluster = one fold.
#   - descriptor: a numeric fingerprint of a folded shape used for clustering/matching.
#   - "found"/match: at least one simulated trajectory whose WHOLE hinge set lands within the experimental
#     tolerance (angle_var) of the measured hinge angles at the same time.
# Bayesian optimization (skopt's gp_minimize) proposes parameter combinations, the MC is run for each one,
# and a single score says how well that combination reproduces all the experimental structures.
#
# _default_search_space(): builds the list of "Dimensions" (allowed ranges) that the optimizer may explore.
# skopt's Real(lo, hi, name=...) is a continuous range; Integer(lo, hi, name=...) is a whole-number range.
# def: no inputs; returns a Python list of 12 skopt Dimension objects.
def _default_search_space():
    '''Default skopt search space for optimize_experimental_match() -- one Dimension per optimizable Monte
    Carlo parameter, covering the range these knobs are meaningfully varied over in practice. r_sims/moves/
    cluster_max are deliberately NOT included: they control estimation precision (how many samples you draw,
    how long each one runs) rather than the physical/algorithmic regime itself, so letting the optimizer tune
    them would let it "improve" the objective just by inflating sample size rather than finding a genuinely
    better parameter combination. Pass your own `search_space` to optimize_experimental_match() to override
    any of these bounds (must be a list of skopt Real/Integer objects, each with a `name` matching one of the
    12 parameter names below).'''
    # return a list literal -- one entry per tunable MC parameter, in a fixed order the optimizer relies on
    return [
        Real(1.0, 20.0, name='std'),  # Gaussian trial-rotation width (degrees) -- the fundamental step size every Monte Carlo trial move is drawn from; too small and trajectories crawl and rarely escape local traps within `moves`, too large and almost every trial gets rejected for overlapping/high-energy geometry
        Real(5.0, 90.0, name='initial_angle'),  # test rotation angle characteristic_energy() uses to estimate this structure's energy scale (E_ref_initial/E_low) -- sets where the annealing schedule starts, not a rotation ever actually applied to a real trajectory
        Integer(20, 300, name='anneal_steps'),  # how many steps the Metropolis temperature (E_ref) is spread across while cooling from E_ref_initial toward zero -- more steps = a more gradual, forgiving anneal; fewer = a sharper, more decisive one
        Integer(10, 200, name='equilibrium_cutoff'),  # consecutive REJECTED trials (after annealing) before a trajectory is declared settled and its simulation ends -- the stopping criterion, so this trades runtime against how sure the sampler is that it's actually stuck rather than just unlucky
        Real(0.0, 1.0, name='joint_step_prob'),  # probability, per trial, that the sampler attempts a coordinated MULTI-hinge move instead of moving hinges independently -- exists for folds whose energy landscape has barriers only a joint move (not a sequence of single-hinge steps) can cross
        Integer(1, 15, name='joint_attempts'),  # how many different joint-move combinations to try before giving up on a joint step this trial and falling back to normal single/multi-hinge sampling
        Real(0.1, 10.0, name='reheat_std'),  # trial-rotation width used ONLY during a reheat burst (see reheat_moves/max_reheat_rounds below) -- typically wider than the base `std`, since the whole point of reheating is a bigger kick to escape a stall the normal step size couldn't
        Real(1e-6, 1e-2, name='reheat_E_ref', prior='log-uniform'),  # the Metropolis temperature used during a reheat burst -- log-uniform prior because this parameter's effect scales multiplicatively (an order-of-magnitude change matters far more than an additive one), so the search should sample its magnitude, not its raw value, uniformly
        Integer(5, 200, name='reheat_moves'),  # how many trial moves one reheat burst gets before cooling back down -- the reheat's own mini moves-budget, separate from and in addition to the main `moves` budget
        Integer(0, 5, name='max_reheat_rounds'),  # hard cap on how many times a single trajectory can be reheated -- bounds worst-case runtime for a trajectory that keeps re-stalling, at the cost of eventually giving up on genuinely hard-to-fold structures
        Integer(1, 100, name='direction_decay_cutoff'),  # consecutive rejections (in a hinge's currently-locked annealing direction) before that lock is allowed to flip -- low values let stuck hinges reverse quickly (more exploratory), high values keep momentum longer (more committed to the current fold direction)
        Real(1.0, 15, name='max_refinement_deviation_deg'),  # how far (degrees) any hinge may drift from where annealing left it during the final refinement/polish phase -- keeps refinement local to the minimum annealing already found, rather than letting it wander into a different conformation entirely
    ]


# _evaluate_multi_structure(): runs the MC simulations for ONE candidate parameter set on EVERY structure
# in a list and collects each structure's match result -- the building block of the optimizer's objective.
# def: prepared structures + parameter dict + simulation budget/options; returns a list of result dicts.
def _evaluate_multi_structure(prepared_structures, params, moves, cluster_max, r_sims, change_overlap=False, normalize_descriptor=True, verbose=False, match_mode='angle',
                               hdbscan_sweep=True, hdbscan_defaults=None):
    '''Evaluates ONE parameter combination against a LIST of already-prepared experimental structures (each
    a dict with 'name'/'prepared'/'experimental_hinges'/'angle_var' -- see optimize_experimental_match()'s
    experimental_structures input format), reusing the exact same per-structure evaluation
    (_evaluate_experimental_match()) that match_experiment_multihinge() uses, so a single-structure sweep and
    a joint many-structure optimization always agree on what "matches the experiment" means.
    Inputs:
        prepared_structures: list of dicts, each {'name':..., 'prepared':..., 'experimental_hinges':...,
            'angle_var':...}
        params, moves, cluster_max, r_sims, change_overlap, normalize_descriptor, match_mode, hdbscan_sweep,
            hdbscan_defaults: see _evaluate_experimental_match()
        verbose: print each structure's result as it's evaluated (used for the one final full-precision pass,
            not the many cheap search-phase evaluations)
    Outputs:
        list of per-structure result dicts (same shape as _evaluate_experimental_match()'s return, plus 'name')
    '''
    # empty list that will collect one result dict per structure, in input order
    results = []
    for s in prepared_structures:  # sequentially, one structure at a time -- each call is itself a full batch of r_sims parallel-worker simulations, so the parallelism already happens inside _evaluate_experimental_match(); looping structures serially here keeps that inner parallelism simple rather than nesting multiprocessing pools
        r = dict(_evaluate_experimental_match(s['prepared'], s['experimental_hinges'], s['angle_var'], moves, cluster_max, r_sims, params,
                                               change_overlap=change_overlap, normalize_descriptor=normalize_descriptor, match_mode=match_mode,
                                               hdbscan_sweep=hdbscan_sweep, hdbscan_defaults=hdbscan_defaults))  # SAME `params` (the one parameter combination this whole call is evaluating) reused for every structure -- this is the crux of the joint, multi-structure search: one shared parameter vector is judged against ALL structures at once, not tuned separately per structure
        r['name'] = s['name']  # tag the result with which structure it came from, since the caller (objective()/the final-eval loop) needs to distinguish results across a whole list of them
        # add this structure's tagged result to the running list
        results.append(r)
        # optional progress printout (only used for slow full-precision passes, not the many cheap ones)
        if verbose:
            # one line per structure: whether matched, match probability, and how many trajectories matched
            print(f"    {s['name']}: found={r['found']}, prob={r['exp_cluster_prob']:.3f}, n_matched={r['exp_n_matched_points']}")
    return results  # one dict per structure, in the SAME order as prepared_structures -- _lexicographic_score() consumes this list directly to produce the single scalar objective


# _lexicographic_score(): turns a LIST of per-structure match results into ONE number the optimizer can
# maximize. "Lexicographic" = sort by the first criterion (how many structures found), break ties by the
# second (how probable the matches are), like sorting words letter by letter.
# def: inputs are the result dicts and how many structures there are; returns (score, n_found).
def _lexicographic_score(results, n_structures):
    '''Combines per-structure match results into ONE scalar score that provably prioritizes "found at all"
    over "found frequently": score = n_found + sum(prob_i)/(n_structures+1). Since each prob_i in [0,1], the
    fractional term is always < 1, so one additional structure found always outranks any possible change in
    the probability term, no matter how small the n_found improvement or how large the probability swing --
    i.e. a single scalar that behaves exactly like the two-stage criterion (maximize count found, THEN
    maximize how often) without needing true multi-objective/constrained optimization machinery.
    Inputs:
        results: list of dicts from _evaluate_experimental_match(), one per structure
        n_structures: len(results) (passed explicitly so the scaling constant is self-consistent even when
            results is a subset, e.g. training structures only)
    Outputs:
        score: float, higher is better
        n_found: int, how many structures had at least one tolerance-matched real point
    '''
    n_found = sum(1 for r in results if r['found'])  # the PRIMARY criterion -- count of structures with at least one tolerance-matched real trajectory, regardless of how confidently (this is the "breadth" half of the lexicographic priority)
    prob_sum = sum(r['exp_cluster_prob'] for r in results)  # the SECONDARY criterion (only ever a tiebreaker, see the docstring's proof) -- summed match-probability across every structure, found or not (unfound structures contribute exactly 0.0, from _evaluate_experimental_match()'s found=False branch)
    score = n_found + prob_sum / (n_structures + 1)  # the `+1` in the denominator is what makes the proof exact: prob_sum can reach at most n_structures (every prob_i capped at 1.0), so this fraction is STRICTLY less than 1 even in that theoretical best case -- guaranteeing one more structure found always outscores any possible probability swing among a fixed n_found, with no tie at the boundary
    return score, n_found  # both returned -- score drives gp_minimize's search directly, n_found is logged separately into history for the printed search progress and for plot_optimization_convergence()/plot_parameter_effects() to read back later


# _continuous_score(): smoother alternative objective (objective_mode='log_prob'): a sum of log match
# probabilities, so small improvements in a rare match move the score gradually instead of in 0/1 jumps.
# def: results list, structure count, simulations per structure, optional floor eps; returns (score, n_found).
def _continuous_score(results, n_structures, r_sims, eps=None):
    '''The 'log_prob' score used by optimize_experimental_match():
        score = sum over structures of log(p_i + eps),
    where p_i is the fraction of runs that reproduced structure i. Because log rises steeply near zero, getting a
    structure that is not matched at all up to even a small p_i is worth much more than improving a structure that
    is already matched well -- so the search still prefers matching MANY structures. Unlike a plain count of
    matched structures, this changes smoothly when p_i wobbles because of random sampling.
    Inputs:
        results: list of _evaluate_experimental_match() dictionaries, one per structure
        n_structures: number of structures (kept for the same call pattern as _lexicographic_score())
        r_sims: runs per structure in this batch; sets the default floor
        eps: floor added before taking the log so log(0) never occurs (default 1 / (2 * r_sims))
    Outputs:
        score: the summed log probability (higher is better)
        n_found: number of structures matched at least once (reported for progress printing)'''
    # caller did not give a floor -> use the default continuity correction based on r_sims
    if eps is None:
        # half of one 'success' out of r_sims draws: tiny but nonzero, so log() below never sees exactly 0
        eps = 1.0 / (2.0 * r_sims)
    # list comprehension pulls each structure's match probability out of its result dict; np.asarray turns
    # that Python list into a numpy float array so arithmetic below works element-by-element on all of them
    probs = np.asarray([r['exp_cluster_prob'] for r in results], dtype=float)
    # probs + eps adds eps to EVERY entry (numpy broadcasting), np.log takes the log of each, np.sum adds
    # them up = log-likelihood; float() converts the numpy scalar to a plain Python float for logging
    score = float(np.sum(np.log(probs + eps)))
    # count structures with >=1 tolerance-matched trajectory; reported for progress/CSV, not used in score
    n_found = sum(1 for r in results if r['found'])
    # same (score, n_found) return shape as _lexicographic_score() so the two are interchangeable
    return score, n_found


# ===========================================================================================================
# SAVING / LOADING RESULTS
# mainframe cells hold Python lists, dicts and numpy arrays (e.g. final hinge angles of every cluster). A CSV
# file can only hold plain text, so each such cell is converted to a JSON text string when saving
# ("serializing") and converted back into lists/dicts when loading ("deserializing").
# ===========================================================================================================

# serialize_complex_data: applied to every single cell of the DataFrame by save_mainframe().
def serialize_complex_data(data):
    '''In order to store the data in a way that it can be easily from excel, it needs to be serialized. This code was generated by chatGPT
    Inputs:
        data: pandas dataframe that needs to be serialized
    Outputs:
        data: serialized data
    '''

    #isinstance(x, (A, B)) checks whether x is of type A or B; dicts and lists can be written directly as JSON text
    if isinstance(data, (dict, list)):
        return json.dumps(data) #json.dumps converts the Python object into a JSON-formatted string
    elif isinstance(data, np.ndarray): #numpy arrays are not JSON-compatible, so convert them first
        if data.ndim == 1: #.ndim is the number of array dimensions; 1 means a simple vector
            return json.dumps(data.tolist())  # Convert 1D numpy array to list
        else: #2D or higher arrays (e.g. a matrix of cluster hinge angles)
            #.tolist() gives nested lists that keep the row/column shape; separators=(',', ':') removes the
            #spaces JSON normally adds, so the stored text is more compact
            return json.dumps(data.tolist(), separators=(',', ':'))  # Convert higher-dimensional numpy array to list while preserving shape
    return data #numbers and strings are already CSV-friendly, so return them unchanged


# show_optimization_report(): draws ALL the optimization figures, from DataFrames in memory or from CSVs.
# def: either CSV paths or DataFrames (+ optional parameter names / structure details); draws figures.
def show_optimization_report(history_csv=None, per_structure_csv=None, history_df=None, per_structure_df=None, param_names=None, structure_details=None):
    '''Draws the standard set of plots for an optimize_experimental_match() run: score versus iteration, the effect
    of each setting on the score, how well each structure was matched, and a train / held-out summary.
    Works either from the DataFrames in memory or from the two saved CSV files (no simulations are rerun).
    Inputs:
        history_csv, per_structure_csv: paths to the two saved CSV files (used if given), or
        history_df, per_structure_df: the same tables already in memory
        param_names: which history columns are settings (default: detected automatically)
        structure_details: optional {name: details} dictionary; when given, each structure's cluster histogram
            and representative folds are drawn too (needs live simulation results, which are not stored in CSV)'''
    # CSV path given -> load it (overrides any DataFrame passed in)
    if history_csv is not None:
        # read the history table from disk
        history_df = load_optimization_history(history_csv)
    # same for the per-structure results
    if per_structure_csv is not None:
        # read the per-structure table from disk
        per_structure_df = load_per_structure_results(per_structure_csv)
    # need both tables to draw the report
    if history_df is None or per_structure_df is None:
        # clear error explaining the two acceptable ways to call this function
        raise ValueError('provide either (history_csv and per_structure_csv) or (history_df and per_structure_df)')

    # one figure with two side-by-side panels (1 row, 2 columns); axes[0] is left, axes[1] is right
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    # left panel: convergence of the search
    plot_optimization_convergence(history_df, ax=axes[0])
    # right panel: train vs. validation generalization
    plot_train_val_summary(per_structure_df, ax=axes[1])
    # overall figure title
    fig.suptitle('Experimental-match optimization: convergence & generalization', fontsize=12)
    # tidy spacing
    plt.tight_layout()
    # block=True pauses here until the user closes the window, so the figures do not flash past
    plt.show(block=True)

    plot_per_structure_fit(per_structure_df)  # own figure -- sized to the number of structures, doesn't fit cleanly alongside the summary above
    plot_parameter_effects(history_df, param_names=param_names)  # own figure -- grid sized to the number of parameters

    if structure_details is not None:  # per-structure cluster histograms + probable-structure plots -- only available with live results, not from a CSV reload
        for name, detail in structure_details.items():
            # histogram + representative-fold pictures for this structure
            _plot_structure_details(name, detail)


# load_optimization_history(): reload the search history CSV so plots/analysis can be redone without
# re-simulating. def: path to CSV; returns a DataFrame.
def load_optimization_history(csv_path):
    '''Reloads an optimization history CSV saved by optimize_experimental_match() (f'{csv_prefix}_history.csv')
    -- pass the result directly to plot_optimization_convergence()/plot_parameter_effects(), or to
    show_optimization_report(history_df=...).'''
    # pandas reads the CSV straight into a table (one row per evaluation)
    return pd.read_csv(csv_path)


# load_per_structure_results(): reload the final per-structure CSV and convert columns back to usable types.
# def: path to CSV; returns a DataFrame.
def load_per_structure_results(csv_path):
    '''Reloads a per-structure results CSV saved by optimize_experimental_match()
    (f'{csv_prefix}_per_structure.csv') -- pass the result directly to plot_per_structure_fit()/
    plot_train_val_summary(), or to show_optimization_report(per_structure_df=...).'''
    # read the table
    df = pd.read_csv(csv_path)
    # make sure 'found' is a real True/False column (CSV round trips can turn it into text or 0/1)
    df['found'] = df['found'].astype(bool)
    for col in ('exp_cluster_center', 'exp_cluster_std', 'experimental_hinges', 'angle_var'):  # these columns were saved as JSON text -- turn them back into Python lists (skipped if a column is missing)
        # only convert columns that exist in this file
        if col in df.columns:
            # .apply(f) calls f on every cell of the column -- here turning JSON text back into lists
            df[col] = df[col].apply(deserialize_complex_data)
    # cleaned-up table
    return df


# deserialize_complex_data: the inverse of the function above, applied to every cell by load_mainframe().
def deserialize_complex_data(data):
    '''When loading the data from an excel csv file, the data needs to be deserialized. This code was generated by chatGPT
    Inputs:
        data: downloaded data from an excel csv file
    Outputs:
        data: pandas dataframe with all datatypes preserved
    '''
    try: #attempt to interpret the cell's text as JSON
        return json.loads(data) #json.loads turns a JSON string such as '[1, 2, 3]' back into a Python list
    #JSONDecodeError = text that is not valid JSON (e.g. a plain word); TypeError = not text at all (e.g. a float)
    except (json.JSONDecodeError, TypeError):
        return data #in either case keep the cell exactly as it was read


# plot_optimization_convergence(): the "is the search still improving?" plot -- every evaluation's score
# plus the best-so-far curve. Useful for deciding whether to warm-start more n_calls.
# def: history table, optional existing matplotlib Axes to draw into; returns nothing (draws a plot).
def plot_optimization_convergence(history_df, ax=None):
    '''Plots the Bayesian-optimization search's progress: raw per-iteration score (light dots) and the
    running best score found so far (solid line). Works identically whether history_df is fresh from
    optimize_experimental_match() or reloaded from its saved CSV via load_optimization_history().'''
    # matplotlib terminology: a Figure is the whole window/image; an Axes is one plot panel inside it.
    # If no Axes was passed in, this function makes its own figure ("standalone"); otherwise it draws into
    # a panel supplied by a caller (e.g. show_optimization_report's side-by-side layout)
    standalone = ax is None
    # only create a new figure when not drawing into someone else's panel
    if standalone:
        # plt.subplots() creates a Figure and one Axes; figsize is (width, height) in inches
        fig, ax = plt.subplots(figsize=(7, 4))
    # cummax() = cumulative maximum: entry k is the largest score among iterations 0..k, i.e. the best
    # parameter set found up to that point -- this curve can only go up or stay flat
    best_so_far = history_df['score'].cummax()
    # scatter = individual dots (one per evaluation); s = marker size; zorder = drawing order (higher on top);
    # label = text used for this series in the legend
    ax.scatter(history_df['iteration'], history_df['score'], color='lightgray', s=25, zorder=2, label='each evaluation')
    # line plot of the best-so-far curve drawn over the dots; a plateau suggests the search has converged
    ax.plot(history_df['iteration'], best_so_far, color='tab:blue', linewidth=2, zorder=3, label='best so far')
    # horizontal-axis label
    ax.set_xlabel('Iteration')
    # vertical-axis label (note: describes the lexicographic score; log_prob scores are negative instead)
    ax.set_ylabel('Score (n_found + mean match probability)')
    # panel title
    ax.set_title('Optimization convergence')
    # draw the legend using the `label=` strings above; loc='best' lets matplotlib pick an empty corner
    ax.legend(fontsize=8, loc='best')
    # faint background grid (alpha = transparency, 0 invisible .. 1 opaque)
    ax.grid(alpha=0.3)
    # finishing touches only when this function owns the figure
    if standalone:
        # tight_layout() shrinks/moves elements so labels and titles do not overlap
        plt.tight_layout()
        # show the window without pausing the script (block=False), so the code keeps running
        plt.show(block=False)


# plot_train_val_summary(): two pairs of bars (train vs. validation) -- the overfitting check. If the
# validation bars are much lower than training, the parameters are tuned to the training structures only.
# def: per-structure table, optional Axes; draws a plot.
def plot_train_val_summary(per_structure_df, ax=None):
    '''Small summary comparing training vs. validation structures at the final parameters: fraction found and
    mean matched-cluster probability, side by side -- the direct check for whether the optimized regime
    generalizes (validation performing close to training) or overfits (validation clearly worse).'''
    # standalone if no panel was supplied
    standalone = ax is None
    # make our own figure in that case
    if standalone:
        # small single-panel figure
        fig, ax = plt.subplots(figsize=(5, 4))
    # groupby('train_val') splits rows into the 'train' and 'val' groups; agg(new=(column, function))
    # computes per group: mean of True/False 'found' = fraction found, mean probability, and number of rows
    summary = per_structure_df.groupby('train_val').agg(fraction_found=('found', 'mean'), mean_prob=('exp_cluster_prob', 'mean'), n=('name', 'count'))
    # reindex forces the row order train-then-val; dropna(how='all') removes a group that does not exist
    # (e.g. no validation set when val_fraction=0)
    summary = summary.reindex(['train', 'val']).dropna(how='all')
    # x positions 0, 1, ... for each group (np.arange is numpy's range that returns an array)
    x = np.arange(len(summary))
    # bar width; two bars per group side by side
    width = 0.35
    # left bar of each pair (shifted left by half a width): fraction of structures found
    ax.bar(x - width/2, summary['fraction_found'], width, label='fraction found', color='tab:green')
    # right bar of each pair: mean match probability
    ax.bar(x + width/2, summary['mean_prob'], width, label='mean match probability', color='tab:purple')
    # tick at the centre of each pair
    ax.set_xticks(x)
    # tick labels like 'train\n(n=15)' -- group name plus its structure count on a second line
    ax.set_xticklabels([f'{idx}\n(n={int(n)})' for idx, n in zip(summary.index, summary['n'])])
    # both quantities are fractions, so fix the y-range to 0..1 (with a little headroom)
    ax.set_ylim(0, 1.05)
    # y-axis label
    ax.set_ylabel('Fraction / probability')
    # panel title
    ax.set_title('Train vs. validation generalization')
    # legend for the two bar colours
    ax.legend(fontsize=8, loc='best')
    # horizontal grid lines only, to read off bar heights
    ax.grid(alpha=0.3, axis='y')
    # finish layout only for a standalone figure
    if standalone:
        # avoid overlaps
        plt.tight_layout()
        # non-blocking display
        plt.show(block=False)


# plot_per_structure_fit(): bar chart of each structure's match probability at the best parameters,
# blue = training, orange = validation, red x = never matched at all.
# def: per-structure table, optional Axes; draws a plot.
def plot_per_structure_fit(per_structure_df, ax=None):
    '''Bar chart of the matched-cluster probability for every experimental structure at the final (best)
    parameters, colored by whether it was in the training or validation set, with a red "x" marked over any
    structure that wasn't found at all -- the direct answer to "how well does the optimized regime fit each
    INDIVIDUAL structure", not just the aggregate.'''
    # True when the caller did not supply a panel to draw in
    standalone = ax is None
    # create our own figure in that case
    if standalone:
        # width grows with the number of structures (0.45 inch each, at least 6) so bars stay legible
        fig, ax = plt.subplots(figsize=(max(6, 0.45*len(per_structure_df)), 4.5))
    # one colour per structure: orange if it was held out for validation, blue if it was trained on
    colors = ['tab:orange' if t == 'val' else 'tab:blue' for t in per_structure_df['train_val']]
    # ax.bar(x positions, heights, ...) draws one bar per structure at x = 0, 1, 2, ...; height = probability
    # its matched cluster occurs; thin black edges separate neighbouring bars
    ax.bar(range(len(per_structure_df)), per_structure_df['exp_cluster_prob'], color=colors, edgecolor='black', linewidth=0.5)
    # boolean mask: astype(bool) ensures True/False values, `~` flips them, so not_found is True exactly for
    # structures that were never matched
    not_found = ~per_structure_df['found'].astype(bool)
    # .any() is True if at least one entry is True -- only draw markers if something was missed
    if not_found.any():
        # np.where(mask)[0] = the positions where mask is True; place a red x just above zero at each one
        # ([0.02]*k builds a list of k copies of 0.02 for the y-coordinates)
        ax.scatter(np.where(not_found)[0], [0.02]*int(not_found.sum()), marker='x', color='red', s=60, zorder=5)
    # one tick per bar
    ax.set_xticks(range(len(per_structure_df)))
    # label ticks with structure names, rotated so long names fit (90 degrees if many structures)
    ax.set_xticklabels(per_structure_df['name'], rotation=90 if len(per_structure_df) > 8 else 45, fontsize=7, ha='right')
    # y-axis label
    ax.set_ylabel('Matched-cluster probability')
    # panel title
    ax.set_title('Per-structure fit at final parameters')
    # build a custom legend by hand: these Rectangles are never drawn on the plot, they are just colour
    # swatches ("proxy artists") for the legend
    handles = [plt.Rectangle((0,0),1,1,color='tab:blue'), plt.Rectangle((0,0),1,1,color='tab:orange')]
    # legend text matching those two swatches
    labels = ['train', 'validation']
    # only add a legend entry for the red x if any were actually drawn
    if not_found.any():
        # a Line2D with marker 'x' and no line acts as the legend swatch for the red markers
        handles.append(plt.Line2D([0],[0], marker='x', color='red', linestyle='None', markersize=8))
        # its legend text
        labels.append('not found')
    # draw the legend from the hand-made handles/labels
    ax.legend(handles, labels, fontsize=8, loc='best')
    # finish layout only for a standalone figure
    if standalone:
        # avoid overlapping labels
        plt.tight_layout()
        # non-blocking display
        plt.show(block=False)


# plot_parameter_effects(): one small scatter panel per parameter (parameter value vs. score) to see which
# MC knobs actually matter and where good values lie.
# def: history table, optional list of parameter names, number of panel columns; draws a figure.
def plot_parameter_effects(history_df, param_names=None, ncols=4):
    '''One small scatter plot per optimized setting: every value that was tried (x) against the score it produced
    (y), with a running-average trend line. A quick, CSV-only way to see which settings mattered.
    Inputs:
        history_df: the optimization history table
        param_names: settings to plot (default: detected automatically)
        ncols: number of plot columns in the grid'''
    # no explicit list given -> detect parameter columns automatically
    if param_names is None:
        # every non-bookkeeping, non-prob_ column
        param_names = _param_names_from_history(history_df)

    # never ask for more grid columns than there are parameters
    ncols = min(ncols, len(param_names))
    # enough rows to fit all panels: ceil(n_params / ncols), e.g. 12 params / 4 cols -> 3 rows
    nrows = int(np.ceil(len(param_names) / ncols))
    # make an nrows x ncols grid of panels; `axes` is a 2-D numpy array of Axes indexed [row, col];
    # squeeze=False keeps it 2-D even when there is only one row or column, so indexing below always works
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2*ncols, 2.8*nrows), squeeze=False)

    # loop over parameters; i is the panel number, pname the column name
    for i, pname in enumerate(param_names):
        # i // ncols (integer division) = row, i % ncols (remainder) = column of panel i in the grid
        ax = axes[i // ncols, i % ncols]
        # .values turns a DataFrame column into a plain numpy array -- this parameter's value per evaluation
        x = history_df[pname].values
        # matching array of scores, same order as x
        y = history_df['score'].values
        # one semi-transparent dot per evaluation (alpha=0.6 so overlapping dots look darker)
        ax.scatter(x, y, color='tab:blue', alpha=0.6, s=20)
        # overlay a simple running-mean trend line once there are >= 5 points (enough to be meaningful)
        if len(x) >= 5: # (see note above: trend line needs >= 5 points)
            # np.argsort gives the indices that would sort x ascending (needed so the trend line runs left->right)
            order = np.argsort(x)
            # smoothing window: about a fifth of the points, but at least 3
            window = max(3, len(x)//5)
            # fancy indexing: x[order] reorders x by those indices; y is reordered the SAME way to keep pairs
            x_sorted, y_sorted = x[order], y[order]
            # pandas rolling(window).mean() = moving average over `window` neighbours; center=True centers the
            # window on each point; min_periods=1 still gives a value at the edges where the window is short
            running_mean = pd.Series(y_sorted).rolling(window, center=True, min_periods=1).mean()
            # red trend line: rising = higher values of this parameter tend to give better scores
            ax.plot(x_sorted, running_mean, color='tab:red', linewidth=1.5)
        # small axis labels so a dense grid stays readable
        ax.set_xlabel(pname, fontsize=8)
        # y-axis label
        ax.set_ylabel('score', fontsize=8)
        # smaller tick-number font
        ax.tick_params(labelsize=7)

    # hide any unused grid cells (e.g. 10 params in a 3x4 grid leaves 2 empty panels)
    for j in range(len(param_names), nrows*ncols): # (see note above)
        # axis('off') blanks that panel entirely
        axes[j // ncols, j % ncols].axis('off')

    # suptitle = a title for the whole figure, above all panels
    fig.suptitle('Per-parameter effect on score (every evaluated point)', fontsize=11)
    # tidy spacing between panels
    plt.tight_layout()
    # display without pausing the script
    plt.show(block=False)


# Every non-parameter column optimize_experimental_match() writes into its history CSV. Defined ONCE, here,
# because this list is what separates "a searched parameter" from "bookkeeping" for every consumer of a
# history DataFrame (_param_names_from_history() below, and through it plot_parameter_effects(),
# best_params_from_history()). Keeping the list in one place means bookkeeping columns such as elapsed_seconds
# are never mistaken for Monte Carlo settings. Anything added to the history record in
# optimize_experimental_match() belongs here too.

# _param_names_from_history(): figures out which history columns are the searched MC parameters.
# def: takes a history DataFrame; returns a list of column names.
def _param_names_from_history(history_df):
    '''Which columns of a history DataFrame are actually searched parameters: everything that is not
    bookkeeping (_HISTORY_BOOKKEEPING_COLUMNS) and not one of the per-structure prob_<name> match-probability
    columns (those are per-structure RESULTS of an evaluation, and since the score is computed from them,
    plotting score against them would show a guaranteed, meaningless "effect").'''
    # keep a column only if it is not bookkeeping AND does not start with 'prob_' (per-structure results);
    # column order is preserved
    return [c for c in history_df.columns if c not in _HISTORY_BOOKKEEPING_COLUMNS and not c.startswith('prob_')]


# _plot_structure_details(): for one structure, show the histogram of folded-state clusters and pictures of
# each cluster's representative fold. def: structure name + detail dict; draws figures, returns nothing.
def _plot_structure_details(name, detail):
    '''Draws one structure's cluster histogram (cluster_stats()) and its representative folds
    (show_probable_structures()) at the final settings. Needs live results from optimize_experimental_match() or
    match_experiment_multihinge(), because the per-run arrays are not saved to the CSV files.
    Inputs:
        name: structure label used in the plot title
        detail: dictionary with 'result' (an _evaluate_experimental_match() output), 'shapes', 'hingenum' and
            optionally 'experimental_overlap'
    '''
    # the raw simulation result dict (final hinge angles, energies, cluster labels, ...)
    r = detail['result']
    # header line in the console so text output lines up with the figure being shown
    print(f'\n--- {name}: cluster folded-state histogram ---')
    # cluster_stats (defined elsewhere in this module): counts how many simulations ended in each cluster
    # (folded state) and plots that frequency histogram; blocking=False keeps the script running
    cluster_stats(r['final_hinges'], r['clusternumber'], r['clustercenters'], r['cluster_labels'], r['final_e'],
                  plot=True, blocking=False, title=name)
    # second header for the structure pictures
    print(f'--- {name}: probable structures (cluster representatives, lowest-energy member of each, in energy order) ---')
    # show_probable_structures (defined elsewhere): draws the starting chain plus the lowest-energy member of
    # each cluster, ordered by energy; uses the real interface spacing (overlap) if one was given
    show_probable_structures(detail['hingenum'], detail['shapes'], r['ordered_centers'], blocking=False,
                              energies=r['energies'], vary_overlap_vals=detail.get('experimental_overlap', []))


# optimal_parameters(): convenience wrapper -- load both CSVs, return the best parameters, and print how well
# they did per structure. def: two CSV paths + options; returns a {name: value} dict.
def optimal_parameters(history_csv, per_structure_csv, dim_names=None, verbose=True):
    '''Loads a finished optimize_experimental_match() run from its two CSV files and returns the best settings.
    With verbose=True it also prints how those settings performed on every structure (training and held-out), so
    you can judge whether to trust them.
    Inputs:
        history_csv, per_structure_csv: the two CSV files the optimization saved
        dim_names: which history columns are settings (default: detected automatically)
        verbose: True prints the per-structure summary
    Outputs:
        best_params: dictionary {setting name: value}, ready to pass to the sweep / simulation functions'''
    # reload the search history
    history_df = load_optimization_history(history_csv)
    # reload the final per-structure results
    per_structure_df = load_per_structure_results(per_structure_csv)
    # best-scoring parameter combination from the history
    best_params = best_params_from_history(history_df, dim_names=dim_names)

    # printing section (skipped when verbose=False)
    if verbose:
        # the best score in the whole history (same row best_params came from)
        best_score = history_df['score'].max()
        # header line
        print(f'Best parameters (score={best_score:.3f}, from {len(history_df)} evaluations in {history_csv}):')
        # print each parameter
        for k, v in best_params.items():
            # one 'name: value' line
            print(f'  {k}: {v}')

        # header for the performance summary
        print(f'\nPerformance at these parameters, from {per_structure_csv}:')
        # summarize training and validation groups separately
        for tag in ('train', 'val'):
            # boolean-mask row selection: keep only rows whose train_val column equals this tag
            subset = per_structure_df[per_structure_df['train_val'] == tag]
            if len(subset) == 0:  # val_fraction=0 runs have no validation rows at all -- skip rather than print a misleading 0/0
                continue  # go to the next group
            # e.g. 'train: 12/15 found, mean match probability 0.084' (summing True/False counts the Trues)
            print(f'  {tag}: {subset["found"].sum()}/{len(subset)} found, mean match probability {subset["exp_cluster_prob"].mean():.3f}')
        # header for the per-structure listing
        print('\n  Per structure:')
        for _, row in per_structure_df.sort_values('exp_cluster_prob').iterrows():  # worst-matched first, so anything concerning is immediately visible rather than buried at the bottom
            # warning marker appended only for structures that were never matched
            flag = '' if row['found'] else '  <-- NOT FOUND'
            # :20s pads the name to 20 characters so the columns line up
            print(f'    {row["name"]:20s} ({row["train_val"]}): prob={row["exp_cluster_prob"]:.3f}{flag}')

    # the best-parameter dict (the printing above was only informational)
    return best_params


# best_params_from_history(): pull the best parameter combination back out of a saved history table.
# def: history DataFrame, optional parameter-name list; returns a {name: value} dict.
def best_params_from_history(history_df, dim_names=None):
    '''Returns the best-scoring row of an optimization history as a {setting: value} dictionary -- the same
    settings optimize_experimental_match() used for its final full-precision check. Integer settings (for example
    anneal_steps, max_reheat_rounds) are returned as real Python ints so they can be used with range().
    Inputs:
        history_df: the optimization history table
        dim_names: which columns are settings (default: every column except bookkeeping and per-structure columns)
    Outputs:
        dictionary {setting name: value}'''
    # default: detect the parameter columns automatically
    if dim_names is None:
        # every non-bookkeeping, non-prob_ column
        dim_names = _param_names_from_history(history_df)
    # idxmax() returns the row label of the highest score = the best evaluation
    best_idx = history_df['score'].idxmax()
    # dict comprehension: for each parameter column k, read the best row's value; integer columns become
    # Python int, others float (so e.g. max_reheat_rounds can be used in range() later)
    return {k: (int(history_df[k].iloc[best_idx]) if pd.api.types.is_integer_dtype(history_df[k]) else float(history_df[k].iloc[best_idx])) for k in dim_names}


# ------------------------------------------------------------------------------------------------------------
# PIPELINE ROLE: the "one slide" validation summary. Top row: four headline-number tiles. Bottom: a histogram
# of every hinge's simulated-minus-experimental angle error, with the acceptable tolerance window shaded.
# ------------------------------------------------------------------------------------------------------------
def plot_validation_at_a_glance(per_structure_df, history_df=None, figsize=(12, 6.6)):
    '''The single summary figure: four headline numbers on top, and underneath, the distribution of hinge-
    angle errors in plain degrees against the tolerance window the experiment allows.

    Inputs:
        per_structure_df: from load_per_structure_results() (or pd.read_csv of the _per_structure.csv)
        history_df: optional -- only used to report how many simulation settings were tried
    Outputs:
        dict of the headline numbers (handy for quoting in text)
    '''
    h = _v_hinge_table(per_structure_df)  # one row per hinge with errors and tolerances
    found = per_structure_df['found'].astype(bool)  # boolean mask: structure reproduced?
    n_struct, n_found = len(per_structure_df), int(found.sum())  # totals (summing booleans counts the Trues)
    is_val = per_structure_df['train_val'] == 'val'  # mask of held-out (validation) structures
    # Held-out count and how many of those were reproduced (`&` = element-wise AND of two masks).
    n_val, n_val_found = int(is_val.sum()), int((found & is_val).sum())
    hm = h.dropna(subset=['error'])  # only hinges that have a simulated angle (drop rows with NaN error)
    n_hinges, n_within = len(hm), int(hm['within'].sum())  # matched hinges and how many are within tolerance
    med_err = float(hm['abs_error'].median()) if len(hm) else np.nan  # typical (median) absolute error
    tol_vals = hm['tolerance'].dropna().unique()  # distinct tolerance values in use
    # If every hinge shares one tolerance, quote it as e.g. "±20°"; otherwise use a generic phrase.
    tol_txt = f'±{tol_vals[0]:.0f}°' if len(tol_vals) == 1 else 'their tolerance'

    # Collect the headline numbers to return to the caller.
    stats = dict(structures_reproduced=n_found, structures_total=n_struct,
                 hinges_within_tolerance=n_within, hinges_matched=n_hinges,
                 median_abs_error_deg=med_err, heldout_reproduced=n_val_found, heldout_total=n_val)

    with _v_rc():  # apply the shared validation style only inside this block
        fig = plt.figure(figsize=figsize)  # empty figure (size in inches)
        # Title + subtitle; the subtitle adds the number of tested settings only if history_df was given.
        _v_header(fig, 'Does the simulation reproduce the real folds?',
                  f'Validation against {n_struct} fabricated structures filmed in experiment'
                  + (f' · {len(history_df)} simulation settings tested during tuning' if history_df is not None else ''))
        # 2 x 4 grid: row 0 = four tiles, row 1 = histogram (taller); margins/spacing as figure fractions.
        gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.75], left=0.02, right=0.98, top=0.86, bottom=0.15,
                              hspace=0.42, wspace=0.08)

        # Tile definitions: (big number, small "/ total" suffix, bold label, explanatory note, number colour).
        # Green when everything was reproduced/within tolerance; the held-out tile uses the held-out colour.
        tiles = [
            (f'{n_found}', f' / {n_struct}', 'structures reproduced', 'simulation finds the experimental fold',
             _V_GOOD if n_found == n_struct else _V_INK),
            (f'{n_within}', f' / {n_hinges}', f'hinge angles within {tol_txt}', 'of the experimentally measured angle',
             _V_GOOD if n_within == n_hinges else _V_INK),
            (f'{med_err:.0f}°', '', 'typical angle error', 'median, simulation vs. experiment', _V_INK),
            (f'{n_val_found}', f' / {n_val}', 'held-out structures', 'reproduced, never used for tuning',
             _V_TEST),
        ]
        for i, (big, small, label, note, color) in enumerate(tiles):  # draw each tile in its own grid cell
            ax = fig.add_subplot(gs[0, i])  # cell in the top row, column i
            ax.set_axis_off()  # no ticks/frame: this axes is just a canvas
            # Rounded light-grey card filling the axes (transform=ax.transAxes -> coordinates are 0..1 of the axes).
            ax.add_patch(FancyBboxPatch((0.02, 0.02), 0.96, 0.96, boxstyle='round,pad=0,rounding_size=0.06',
                                        transform=ax.transAxes, facecolor=_V_PANEL, edgecolor='none'))
            # The big headline number; keep the Text object `t` to measure its width below.
            t = ax.text(0.08, 0.60, big, transform=ax.transAxes, fontsize=30, fontweight='bold', color=color, va='baseline')
            if small:  # "/ 20" set smaller and gray, directly after the big number
                fig.canvas.draw()  # force a render so the text's actual size on screen is known
                # Bounding box of the big number in pixels, converted back to axes fractions (inverted transform).
                bb = t.get_window_extent().transformed(ax.transAxes.inverted())
                # Place the small suffix starting exactly at the big number's right edge (bb.x1).
                ax.text(bb.x1, 0.60, small, transform=ax.transAxes, fontsize=15, color=_V_MUTED, va='baseline')
            ax.text(0.08, 0.33, label, transform=ax.transAxes, fontsize=10.5, fontweight='bold', color=_V_INK, va='center')  # label
            ax.text(0.08, 0.15, note, transform=ax.transAxes, fontsize=8.5, color=_V_INK_2, va='center', wrap=True)  # small note

        ax = fig.add_subplot(gs[1, :])  # histogram spans the whole bottom row
        tol = float(np.nanmax(hm['tolerance'])) if len(hm) else 20.0  # tolerance half-width to shade (default 20°)
        # Symmetric x-limit: at least 1.5x the tolerance, or the largest error rounded up to a multiple of 5, plus 5.
        lim = max(tol * 1.5, np.ceil(np.nanmax(hm['abs_error'].values, initial=0) / 5) * 5 + 5)
        ax.axvspan(-tol, tol, color=_V_GOOD_FILL, zorder=0, lw=0)  # green band = acceptable window
        ax.axvline(0, color=_V_GOOD, lw=1.2, zorder=1)  # vertical line at zero error = perfect agreement
        bins = np.arange(-lim, lim + 2.5, 2.5)  # histogram bin edges every 2.5°
        # stacked histogram so total bar height = all hinges, split by group
        # Boolean-mask selection: errors of training hinges, then of held-out hinges (.values -> numpy array).
        data = [hm.loc[hm['train_val'] == t, 'error'].values for t in ('train', 'val')]
        # ax.hist with a list of datasets and stacked=True piles the two groups in each bin, coloured by group.
        ax.hist(data, bins=bins, stacked=True, color=[_V_TRAIN, _V_TEST], edgecolor=_V_SURFACE, linewidth=1.5,
                label=[f'{_V_GROUP_LABEL["train"]} hinges', f'{_V_GROUP_LABEL["val"]} hinges'], zorder=2)
        ax.set_xlim(-lim, lim)  # symmetric range around zero
        ax.set_xlabel('Simulated angle − experimental angle (degrees)')  # x-axis meaning (signed error)
        ax.set_ylabel('Number of hinges')  # y-axis = counts
        ax.yaxis.grid(True, zorder=0)  # horizontal grid lines
        ax.set_axisbelow(True)  # draw grid behind the bars
        ax.set_title('How close is each simulated hinge angle to the experiment?', pad=10)  # panel title
        ymax = ax.get_ylim()[1]  # top of the y-axis, used to position annotations
        ax.text(0, ymax * 1.01, 'perfect agreement', ha='center', va='bottom', fontsize=8.5, color=_V_GOOD)  # label for zero line
        ax.text(-tol + lim * 0.01, ymax * 0.97, f'acceptable window ({tol_txt})', ha='left', va='top', fontsize=8.5, color=_V_GOOD)  # band label
        ax.text(-lim * 0.98, ymax * 0.55, 'simulation\nfolds less', ha='left', va='center', fontsize=8.5, color=_V_MUTED)  # meaning of negative errors
        ax.text(lim * 0.98, ymax * 0.55, 'simulation\nfolds more', ha='right', va='center', fontsize=8.5, color=_V_MUTED)  # meaning of positive errors
        # Legend above the top-right corner (bbox_to_anchor in axes fractions; 1.16 > 1 = above the axes).
        ax.legend(loc='upper right', bbox_to_anchor=(1.0, 1.16), ncol=2)
        if n_found < n_struct:  # some structures were never reproduced
            # Comma-separated readable names of the missing ones (~found = NOT found mask).
            missing = ', '.join(_v_pretty_name(n) for n in per_structure_df.loc[~found, 'name'])
            # Red footnote below the histogram so failures are not hidden.
            ax.text(0.0, -0.22, f'Not reproduced (no angles to compare): {missing}', transform=ax.transAxes,
                    fontsize=8.5, color=_V_BAD, ha='left', va='top')
        plt.show()  # display the figure (in a notebook, renders it inline)
    return stats  # headline numbers dict


# ------------------------------------------------------------------------------------------------------------
# PIPELINE ROLE: reshapes the per-structure results CSV (one row per structure with lists of hinge angles) into a
# tidy table with one row per hinge -- the basis of every hinge-angle error plot.
# ------------------------------------------------------------------------------------------------------------
def _v_hinge_table(per_structure_df):
    '''Flattens per_structure_df into one row per (structure, hinge): experimental angle, simulated angle
    (the matched simulated fold's representative value), signed error (circular-wrapped, degrees), and
    that hinge's tolerance. Structures that were not reproduced contribute rows with NaN simulated/error,
    so they stay visible downstream instead of silently disappearing.'''
    rows = []  # list of dicts, one per hinge
    # iterrows() yields (index, row Series) per structure; enumerate adds a running counter `order`.
    for order, (_, row) in enumerate(per_structure_df.iterrows()):
        # CSV cells store lists as JSON text; deserialize_complex_data turns them back into Python lists.
        exp_h = deserialize_complex_data(row['experimental_hinges'])  # measured hinge angles from the video
        tol = deserialize_complex_data(row['angle_var'])  # allowed tolerance per hinge (deg)
        center = deserialize_complex_data(row['exp_cluster_center'])  # matched simulated cluster's hinge angles
        found = bool(row['found']) and isinstance(center, list)  # reproduced only if flagged AND a center exists
        exp_h = list(exp_h) if isinstance(exp_h, list) else []  # guard against missing/garbled cells
        tol = list(tol) if isinstance(tol, list) else [np.nan] * len(exp_h)  # unknown tolerance -> NaN per hinge
        for j, e in enumerate(exp_h):  # each hinge j with experimental angle e
            sim = center[j] if (found and j < len(center)) else np.nan  # simulated angle, or NaN if not reproduced
            # One record: identifiers, both angles, signed wrapped error (_angular_diff keeps it in [-180, 180] so
            # 355 vs 5 counts as 10°, not 350°), and tolerance. Hinges are numbered from 1 for display.
            rows.append(dict(structure=row['name'], order=order, train_val=row['train_val'], found=found,
                              hinge=j + 1, experimental=float(e), simulated=float(sim),
                              error=float(_angular_diff(sim, e)) if np.isfinite(sim) else np.nan,
                              tolerance=float(tol[j]) if j < len(tol) else np.nan))
    df = pd.DataFrame(rows)  # list of dicts -> table
    df['abs_error'] = df['error'].abs()  # magnitude of the error (column-wise absolute value)
    df['within'] = df['abs_error'] <= df['tolerance']  # boolean column: True if inside the tolerance window
    return df  # one row per hinge


# Helper: the correct way to subtract two angles (or arrays of angles) given that angles wrap around at 360.
def _angular_diff(a, b):
    '''Signed shortest angular distance a-b, wrapped into [-180, 180] degrees -- hinge angles are mod-360, so
    a naive subtraction would overstate the error for a pair like 5 vs 355 (10 degrees apart, not 350).'''
    # np.asarray(..., dtype=float) turns lists / pandas columns / scalars into float numpy arrays so the
    # math works element-by-element. Shifting by +180, taking modulo 360 (%), then shifting back by -180
    # maps any difference into [-180, 180): e.g. 5 - 355 = -350 becomes +10, which is the true (shortest)
    # angular separation.
    return ((np.asarray(a, dtype=float) - np.asarray(b, dtype=float) + 180.0) % 360.0) - 180.0


# Shared style sheet: rcParams are matplotlib's global settings (fonts, colours, spines...). rc_context applies
# them only inside a `with` block, so the notebook's other plots are untouched.
def _v_rc():
    '''Shared matplotlib style for every validation figure (used as a context manager, so it never leaks
    into the rest of the notebook's plots).'''
    # Return the context manager with: chosen font, text/axis colours, no top/right spines, light grid, no legend
    # frames, white background, and 'tight' bounding box when saving (crops extra whitespace).
    return plt.rc_context({
        'font.family': [_v_font()],
        'font.size': 10,
        'text.color': _V_INK,
        'axes.labelcolor': _V_INK_2,
        'axes.edgecolor': _V_GRID,
        'axes.linewidth': 0.8,
        'axes.facecolor': _V_SURFACE,
        'axes.titlesize': 11,
        'axes.titleweight': 'bold',
        'axes.titlelocation': 'left',
        'axes.spines.top': False,
        'axes.spines.right': False,
        'xtick.color': _V_INK_2,
        'ytick.color': _V_INK_2,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'grid.color': _V_GRID,
        'grid.linewidth': 0.7,
        'grid.linestyle': '-',
        'legend.frameon': False,
        'legend.fontsize': 9,
        'figure.facecolor': _V_SURFACE,
        'savefig.facecolor': _V_SURFACE,
        'savefig.bbox': 'tight',
    })


# Font picker: returns the name of the first preferred sans-serif font available on this machine.
def _v_font():
    """First of Arial / Helvetica / Liberation Sans that is installed (one concrete name, so matplotlib never
    warns about the fallbacks that are missing and text keeps the font after the style context closes)."""
    from matplotlib import font_manager  # matplotlib's registry of installed fonts
    installed = {f.name for f in font_manager.fontManager.ttflist}  # set of all installed font family names
    # next(generator, default) returns the first match, or 'DejaVu Sans' (always shipped with matplotlib).
    return next((f for f in ('Arial', 'Helvetica', 'Liberation Sans') if f in installed), 'DejaVu Sans')


# Writes a figure-level title + takeaway subtitle at the top left.
def _v_header(fig, title, subtitle=None, y=0.995):
    '''Left-aligned bold title with a plain-language subtitle underneath -- the subtitle states the
    takeaway so a reader who only skims the header still gets the point.'''
    # fig.text places text in FIGURE fraction coordinates (0..1 of the whole figure); va='top' hangs it below y.
    fig.text(0.01, y, title, ha='left', va='top', fontsize=14, fontweight='bold', color=_V_INK)
    if subtitle:  # optional second line
        # Offset below the title scaled by figure height so the gap is a constant physical size (~6-inch baseline).
        fig.text(0.01, y - 0.045 * (6.0 / fig.get_figheight()), subtitle, ha='left', va='top', fontsize=10, color=_V_INK_2)


# Turns internal structure names into readable labels.
def _v_pretty_name(name, display_names=None):
    '''structure_12 -> "Structure 12" (or a user-supplied display name).'''
    if display_names and name in display_names:  # user gave an explicit name for this structure
        return display_names[name]  # use it as-is
    return str(name).replace('_', ' ').strip().capitalize()  # underscores -> spaces, first letter capitalized


# =====================================================================================================
# VALIDATION FIGURES (part 2): audience-friendly plots that compare the tuned Monte Carlo (MC) folding
# simulation against the folds measured in Kendra's experimental videos.
#
# Where this sits in the pipeline:
#   1. generate()/MC runs fold each chain of shapes many times (each run = one random folding trajectory).
#   2. The final hinge angles of all runs are CLUSTERED (grouped into distinct folded states / "folds").
#   3. optimize_experimental_match() tunes the MC settings (Bayesian optimization) so that one of those
#      clusters matches the experimentally measured hinge angles; it saves two CSVs:
#        * a per-structure table (one row per structure: was it reproduced, how often, matched angles...)
#        * a history table (one row per tried set of MC settings, with its score).
#   4. The functions below turn those two tables into figures for talks/papers.
#
# Vocabulary used below:
#   hinge   = a joint between two neighbouring shapes that can rotate (180 deg = flat/unfolded).
#   patch   = thin magnetized strip along one edge of a shape; patches attract and drive folding.
#   overlap = "experimental_overlap": measured interface spacing between neighbouring shapes in the device.
#   cluster = a group of simulated runs whose final hinge angles are nearly the same (one distinct fold);
#             its "center" is the representative (average) hinge-angle vector of that group.
#   tuning set ('train') vs held-out test ('val'): structures used to tune the settings vs. structures
#             kept aside to check that the tuned settings generalize.
# =====================================================================================================

# plot_fold_gallery: one small "card" per structure showing the experimental fold (black outline) on top of
# the simulation's matching fold (filled colour). Visual "did it work?" figure for a general audience.
def plot_fold_gallery(experimental_structures, per_structure_df, ncols=5, card_size=2.6, display_names=None,
                      show_patches=True, align=True, comps=False, comps_size=(2.75, 2.67), comps_ncols=4,
                      comps_fontsizes=(6.5, 6.0, 6.0)):
    '''The most intuitive figure for a fabrication audience: for every structure, the fold measured in the
    experiment (black outline) is drawn on top of the fold the simulation most often produces that matches
    it (filled). Where the two line up, the simulation reproduced the real structure.

    Inputs:
        experimental_structures: the same list of dicts used to run the validation (needs 'name', 'shapes',
            'experimental_hinges', 'experimental_overlap')
        per_structure_df: from load_per_structure_results() (or pd.read_csv of the _per_structure.csv)
        ncols: cards per row
        card_size: inches per card
        display_names: optional {name: 'Label'} to rename structures on the cards
        show_patches: draw each shape's magnetic patch edge as a thick line (black on the experimental fold,
            colored on the simulated one)
        align: rotate/shift the simulated fold as a rigid whole to best overlap the experimental one (default).
            Set False to anchor both on the first shape instead, as the simulation itself does.
        comps: if True, draw the compact comprehensive-exam version instead: exactly comps_size inches
            (width, height), each card headed by bold "Structure x" with "x% of runs" underneath, legend kept.
        comps_size: (width, height) in inches for comps mode; height None = automatic (square drawings)
        comps_ncols: cards per row in comps mode (4 leaves room for 6-6.5 pt headings)
        comps_fontsizes: (heading, '% of runs', legend) font sizes in pt for comps mode
    '''
    # Build a dictionary {structure name: its results row}. df.iterrows() yields (index, row) pairs; the "_"
    # discards the index. This lets us fetch any structure's simulation results by name in one step.
    lookup = {r['name']: r for _, r in per_structure_df.iterrows()}
    # List comprehension: keep only the experimental structures that actually have simulation results.
    structs = [s for s in experimental_structures if s['name'] in lookup]
    # Compact "comps" (comprehensive exam) layout requested? Then hand everything to the specialised helper.
    if comps:
        # Return whatever the compact version returns and skip the full-size layout below entirely.
        return _plot_fold_gallery_comps(structs, lookup, ncols=comps_ncols, size=comps_size, display_names=display_names,
                                        show_patches=show_patches, align=align, fontsizes=comps_fontsizes)
    n = len(structs)  # number of cards (structures) to draw
    # Rows needed for n cards at ncols per row: ceil rounds up so a partly-filled last row still gets space.
    nrows = int(np.ceil(n / ncols))

    # _v_rc() is a matplotlib "rc_context": inside this `with` block every plot uses the shared house style
    # (fonts, colours, no top/right spines); the style is automatically undone when the block ends.
    with _v_rc():
        # plt.subplots creates a figure and a grid of axes (one "ax" = one drawing panel). figsize is in
        # inches; each row gets a bit of extra height (x1.17) for the card titles, +1 inch for header/legend.
        # squeeze=False always returns a 2-D array of axes, even if there is only one row.
        fig, axes = plt.subplots(nrows, ncols, figsize=(card_size * ncols, card_size * 1.17 * nrows + 1.0), squeeze=False)
        # Add the bold figure title plus a one-line subtitle that explains how to read the cards; the
        # subtitle ending changes depending on whether the simulated fold is rigidly aligned to the experiment.
        _v_header(fig, 'Experiment vs. simulation, structure by structure',
                  'Black outline = fold measured in experiment.  Filled = matching fold found by the simulation'
                  + (' (overlaid where the two line up best).' if align else '.'))
        # axes.flat walks through the 2-D grid of panels as one flat sequence (row by row).
        for ax in axes.flat:
            # Hide axis lines/ticks on every panel: these are drawings, not graphs; unused panels stay blank.
            ax.set_axis_off()

        # Loop over structures; enumerate gives the position k (0, 1, 2, ...) together with the structure s.
        for k, s in enumerate(structs):
            ax = axes.flat[k]  # the k-th panel in reading order is this structure's card
            row = lookup[s['name']]  # this structure's simulation results (one row of per_structure_df)
            group = row['train_val']  # 'train' (used for tuning) or 'val' (held-out test structure)
            # Card colour by group (blue = tuning, maroon = held-out); .get falls back to blue if unknown.
            color = _V_GROUP_COLOR.get(group, _V_TRAIN)
            # Hinge angles of the simulated cluster that matched experiment. CSVs store lists as JSON text,
            # so deserialize_complex_data turns that text back into a Python list (no-op if already a list).
            center = deserialize_complex_data(row['exp_cluster_center'])
            # The structure counts as "reproduced" only if flagged found AND we have a real angle list.
            found = bool(row['found']) and isinstance(center, list)
            # Measured spacing between neighbouring shapes; dict.get returns [] if the key is missing.
            overlap = s.get('experimental_overlap', [])

            # Build the 2-D geometry folded to the EXPERIMENTAL hinge angles: a list of polygons (one Nx2
            # array of x,y corners per shape) and a list of 2x2 arrays (start/end of each magnetic patch).
            exp_polys, exp_patches = _v_fold_geometry(s['shapes'], overlap, s['experimental_hinges'])
            # np.vstack stacks arrays vertically: all polygon corners -> one big (M x 2) point array. Kept
            # in a list so we can later compute a zoom window that encloses everything drawn on this card.
            all_pts = [np.vstack(exp_polys)]
            # Only structures the simulation reproduced have a simulated fold to draw.
            if found:
                # Same geometry construction, but folded to the SIMULATED (matched cluster center) angles.
                sim_polys, sim_patches = _v_fold_geometry(s['shapes'], overlap, center)
                # Optional rigid alignment: only possible if every simulated polygon has the same number of
                # corners as its experimental partner (zip pairs them up; all() requires every pair to agree).
                if align and all(len(a) == len(b) for a, b in zip(sim_polys, exp_polys)):
                    # _v_best_fit (Kabsch algorithm) finds the rotation + shift (no stretching/mirroring) that
                    # best overlays all simulated points on the experimental ones; returns a function T(P).
                    # A rotation of the whole structure is not a folding difference, so we remove it.
                    T = _v_best_fit(np.vstack(sim_polys), np.vstack(exp_polys))
                    sim_polys = [T(P) for P in sim_polys]  # move every simulated shape with that same transform
                    sim_patches = [T(P) for P in sim_patches]  # ...and every simulated patch, so they stay attached
                # Add the simulated points to the zoom-window calculation.
                all_pts.append(np.vstack(sim_polys))
                # Draw each simulated shape as a filled polygon.
                for P in sim_polys:
                    # ax.add_patch adds a matplotlib shape object to the panel. _MplPolygon = matplotlib's
                    # Polygon (closed=True joins last corner to first). alpha = transparency so the
                    # experimental outline stays visible; zorder = stacking order (higher is drawn on top).
                    ax.add_patch(_MplPolygon(P, closed=True, facecolor=color, alpha=_V_SIM_ALPHA, edgecolor=color, lw=1.5, zorder=2, joinstyle='round'))
                # Optionally mark where the magnetic patches are on the simulated fold.
                if show_patches:
                    # Each P is a 2x2 array: rows = endpoints, columns = x, y.
                    for P in sim_patches:
                        # P[:, 0] means "all rows, column 0" = the x values; P[:, 1] = the y values.
                        # ax.plot draws a thick line segment between the two patch endpoints.
                        ax.plot(P[:, 0], P[:, 1], color=color, lw=2.6, solid_capstyle='round', zorder=3)
            # Experimental shapes: outline only (facecolor='none'), dark ink, drawn above the simulated fill.
            for P in exp_polys:
                # Thick black outline of one experimentally folded shape (zorder 4 = on top of the fill).
                ax.add_patch(_MplPolygon(P, closed=True, facecolor='none', edgecolor=_V_INK, lw=3, zorder=4, joinstyle='round'))
            # Experimental patches drawn as black thick lines, topmost layer.
            if show_patches:
                # Loop over each shape's patch edge in the experimental fold.
                for P in exp_patches:
                    # Black line between the patch's two endpoints (x values, y values).
                    ax.plot(P[:, 0], P[:, 1], color=_V_INK, lw=2.6, solid_capstyle='round', zorder=5)

            # Combine experimental (+ simulated) points into one array to frame the card.
            pts = np.vstack(all_pts)
            # Center of the bounding box: midpoint between max and min x, and between max and min y.
            cx, cy = (pts[:, 0].max() + pts[:, 0].min()) / 2, (pts[:, 1].max() + pts[:, 1].min()) / 2
            # np.ptp = "peak to peak" = max - min (the extent). Use the larger of width/height so the window
            # is square, halve it, add 8% plus 1 unit of margin so nothing touches the card border.
            half = max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])) / 2 * 1.08 + 1
            ax.set_xlim(cx - half, cx + half)  # visible x-range of this card
            ax.set_ylim(cy - half, cy + half)  # visible y-range (same size -> square window)
            ax.set_aspect('equal')  # 1 unit in x = 1 unit in y on screen, so shapes/angles are not distorted
            # Light rounded background "card". transform=ax.transAxes means coordinates are fractions of the
            # panel (0..1) instead of data units, so (0,0)-(1,1) is the whole panel; zorder 0 = behind all.
            ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle='round,pad=0,rounding_size=0.04', transform=ax.transAxes,
                                        facecolor=_V_PANEL, edgecolor='none', zorder=0))

            n_h = len(s['experimental_hinges'])  # number of movable hinges measured for this structure
            # Card title, e.g. "Structure 12" (or a custom display name); pad lifts it above the subtitle line.
            ax.set_title(_v_pretty_name(s['name'], display_names), fontsize=10.5, pad=16)
            # Reproduced structures get a numeric summary line under the title.
            if found:
                # Per-hinge error in degrees. center[:n_h] takes the first n_h simulated angles (slicing);
                # _angular_diff wraps the difference into [-180, 180] (so 5 vs 355 deg is 10, not 350); abs.
                err = np.abs(_angular_diff(center[:n_h], s['experimental_hinges']))
                # f-string summary: hinge count, worst hinge error (nanmax ignores NaN), and the percentage of
                # all simulated runs that ended up in this matching cluster (how often the real fold occurs).
                sub = f'{n_h} hinges · max error {np.nanmax(err):.0f}° · {100 * row["exp_cluster_prob"]:.1f}% of runs'
                # Write it just above the panel's top-left corner (axes-fraction coordinates 0, 1.015).
                # Grey subtitle text (colour constant _V_INK_2 defined with the other figure colours).
                ax.text(0, 1.015, sub, transform=ax.transAxes, fontsize=7.6, color=_V_INK_2, ha='left', va='bottom')
            # Structure was not reproduced by the simulation:
            else:
                # Bold red "not reproduced" label in the same position instead of the numeric summary.
                ax.text(0, 1.015, f'{n_h} hinges · not reproduced', transform=ax.transAxes, fontsize=7.6,
                        color=_V_BAD, fontweight='bold', ha='left', va='bottom')
            # Held-out structures (not used for tuning) get a small badge so viewers know they are a fair test.
            if group == 'val':
                # White bold text in a maroon rounded box (bbox) at the bottom-right corner of the card.
                ax.text(0.97, 0.04, 'held-out', transform=ax.transAxes, ha='right', va='bottom', fontsize=7.5,
                        color='white', fontweight='bold', bbox=dict(boxstyle='round,pad=0.25', facecolor=_V_TEST, edgecolor='none'))

        # Legend "handles": dummy artists (never drawn on a panel) that only define how each legend entry
        # looks. A polygon with a single point [[0, 0]] is invisible but carries the colour/label styling.
        handles = [_MplPolygon([[0, 0]], facecolor='none', edgecolor=_V_INK, lw=1.3, label='Experiment (measured fold)'),
                   _MplPolygon([[0, 0]], facecolor=_V_TRAIN, alpha=_V_SIM_ALPHA, edgecolor=_V_TRAIN, label='Simulation – tuning set'),
                   _MplPolygon([[0, 0]], facecolor=_V_TEST, alpha=_V_SIM_ALPHA, edgecolor=_V_TEST, label='Simulation – held-out test')]
        # Add a legend entry for the patch lines only if they were drawn.
        if show_patches:
            # Line2D([0], [0], ...) is a dummy line used only for its legend appearance.
            handles.append(Line2D([0], [0], color=_V_INK, lw=3.2, label='Magnetic patch edge'))
        # One figure-wide legend, all entries in one row (ncol=len(handles)), centred at the bottom.
        fig.legend(handles=handles, loc='lower center', ncol=len(handles), bbox_to_anchor=(0.5, 0.0))
        # tight_layout auto-spaces panels; rect=(left, bottom, right, top) in figure fractions reserves a
        # strip at the bottom for the legend and 0.75 inch at the top for the header (converted to a fraction).
        fig.tight_layout(rect=(0, 0.035, 1, 1 - 0.75 / fig.get_figheight()), h_pad=1.6, w_pad=0.8)
        plt.show()  # display the figure 


# ------------------------------------------------------------------------------------------------------------
# PIPELINE ROLE: a compact, print-sized version of the fold gallery (for a thesis/comps document): one small card
# per structure showing the experimental fold (black outline) overlaid with the simulated fold (filled, coloured by
# tuning vs held-out). Layout is computed in inches so fonts end up at exact point sizes on paper.
# ------------------------------------------------------------------------------------------------------------
# def (signature spans two lines): size = (width, height) inches; fontsizes = (heading, subline, legend) pt.
def _plot_fold_gallery_comps(structs, lookup, ncols=4, size=(2.75, 2.67), display_names=None, show_patches=True, align=True,
                             fontsizes=(6.5, 6.0, 6.0)):
    """Compact fold gallery for the comprehensive-exam document (plot_fold_gallery(..., comps=True)).
    The figure is exactly `size` inches (width, height). Each card keeps the regular gallery's heading format --
    bold "Structure x", left-aligned, with "x% of runs" (or "not reproduced") underneath -- and the legend is
    kept along the bottom. Fonts and line widths are true point sizes for that printed size.
    fontsizes: (heading, '% of runs' line, legend) in pt. Text size takes priority over drawing size: the
    default 4 columns leave room for 6-6.5 pt text, and the fold drawings shrink to fit what is left."""
    n = len(structs)  # number of structures (cards)
    ncols = max(1, min(ncols, n))  # never more columns than cards, never fewer than one
    nrows = int(np.ceil(n / ncols))  # rows needed (round up)
    W, H = size  # figure width and height in inches
    FS_NAME, FS_SUB, FS_LEG = fontsizes  # font sizes in points
    # Text heights below use pt / 72 to convert points to inches (1 inch = 72 pt), times ~1.2-1.45 line spacing.
    m = 0.02                                  # outer margin (in)
    legend_h = 0.06 + 2 * FS_LEG * 1.45 / 72                            # strip reserved for the two-row legend along the bottom (in)
    text_h = (FS_NAME + FS_SUB) * 1.22 / 72 + 0.02                            # height reserved above each drawing for the two heading lines (in)
    gap = 0.03                                # space between cards (in)
    cw = (W - 2 * m) / ncols  # card width (in)
    if H is None:                             # auto height: square drawing area in every card
        H = 2 * m + legend_h + nrows * (text_h + (cw - gap) + gap / 2)  # margins + legend + rows of (heading + square)
    ch = (H - 2 * m - legend_h) / nrows  # card height (in)
    lw_out, lw_fill, lw_patch = 0.45, 0.35, 0.9  # line widths (pt): experimental outline, simulated fill edge, patch

    with _v_rc():  # shared validation style
        fig = plt.figure(figsize=(W, H))  # exact printed size
        fig._v_exact_size = True               # marks this figure to be saved at its exact size (no tight cropping)
        for k, s in enumerate(structs):  # one card per experimental structure dict
            r, c = divmod(k, ncols)  # divmod -> (row, column) of card k in the grid
            x0 = m + c * cw  # card's left edge (in)
            y_top = H - m - r * ch  # card's top edge (in, measured from the figure bottom)
            row = lookup[s['name']]  # this structure's results row (from the per-structure CSV)
            color = _V_GROUP_COLOR.get(row['train_val'], _V_TRAIN)  # blue for tuning, maroon for held-out
            center = deserialize_complex_data(row['exp_cluster_center'])  # matched simulated hinge angles (list)
            found = bool(row['found']) and isinstance(center, list)  # was the experimental fold reproduced?
            overlap = s.get('experimental_overlap', [])  # measured overlap values at shared-patch interfaces

            # heading, same format as the full gallery: bold name, then the run share underneath (left-aligned)
            xl = (x0 + gap / 2) / W  # left text position as a figure fraction (inches / figure width)
            # Bold structure name just below the card top (positions converted inches -> figure fraction).
            fig.text(xl, (y_top - 0.008) / H, _v_pretty_name(s['name'], display_names), ha='left', va='top',
                     fontsize=FS_NAME, fontweight='bold', color=_V_INK)
            if found:  # reproduced: show what fraction of MC runs landed in the matching cluster
                # Reproduced: print the share of all simulated runs that ended in the experimental fold.
                fig.text(xl, (y_top - 0.008 - FS_NAME * 1.25 / 72) / H, f'{100 * float(row["exp_cluster_prob"]):.1f}% of runs', ha='left', va='top',
                         fontsize=FS_SUB, color='black')
            else:  # not reproduced: say so in red
                # Not reproduced: print that instead of a percentage.
                fig.text(xl, (y_top - 0.008 - FS_NAME * 1.25 / 72) / H, 'not reproduced', ha='left', va='top',
                         fontsize=FS_SUB, color=_V_BAD)

            # drawing
            ax_w, ax_h = cw - gap, ch - text_h - gap / 2  # drawing area size (in) below the heading
            # fig.add_axes([left, bottom, width, height]) places an axes at exact figure-fraction coordinates.
            ax = fig.add_axes([(x0 + gap / 2) / W, (y_top - text_h - ax_h) / H, ax_w / W, ax_h / H])
            ax.set_axis_off()  # pure drawing, no ticks
            # Experimental fold: geometry folded to the hinge angles measured in the video.
            exp_polys, exp_patches = _v_fold_geometry(s['shapes'], overlap, s['experimental_hinges'])
            all_pts = [np.vstack(exp_polys)]  # np.vstack stacks all outline arrays into one N x 2 array (for limits)
            if found:  # only a reproduced structure has a simulated fold to overlay
                sim_polys, sim_patches = _v_fold_geometry(s['shapes'], overlap, center)  # simulated fold geometry
                # Align only if both folds have matching vertex counts per shape (needed for point-to-point fitting).
                if align and all(len(a) == len(b) for a, b in zip(sim_polys, exp_polys)):
                    T = _v_best_fit(np.vstack(sim_polys), np.vstack(exp_polys))  # best rigid transform sim -> exp
                    sim_polys = [T(P) for P in sim_polys]  # move every simulated outline
                    sim_patches = [T(P) for P in sim_patches]  # and every simulated patch edge
                all_pts.append(np.vstack(sim_polys))  # include simulated points in the axis limits
                for P in sim_polys:  # draw simulated shapes as semi-transparent filled polygons
                    # Draw this simulated particle as a translucent filled polygon in the group colour.
                    ax.add_patch(_MplPolygon(P, closed=True, facecolor=color, alpha=_V_SIM_ALPHA, edgecolor=color, lw=lw_fill, zorder=2, joinstyle='round'))
                if show_patches:  # optionally mark magnetic patch edges of the simulated fold
                    for P in sim_patches:  # each patch is a 2x2 array (two points)
                        # Draw the simulated magnetic patch as a thick coloured line.
                        ax.plot(P[:, 0], P[:, 1], color=color, lw=lw_patch, solid_capstyle='round', zorder=3)
            for P in exp_polys:  # experimental shapes: black outlines on top (higher zorder), no fill
                # Draw this experimental particle as a black outline on top.
                ax.add_patch(_MplPolygon(P, closed=True, facecolor='none', edgecolor=_V_INK, lw=lw_out, zorder=4, joinstyle='round'))
            if show_patches:  # experimental patch edges in black
                for P in exp_patches:  # each patch edge
                    # Draw the experimental magnetic patch as a thick black line.
                    ax.plot(P[:, 0], P[:, 1], color=_V_INK, lw=lw_patch, solid_capstyle='round', zorder=5)

            pts = np.vstack(all_pts)  # every point drawn in this card
            # Centre of the bounding box (midpoint of min/max in x and y).
            pcx, pcy = (pts[:, 0].max() + pts[:, 0].min()) / 2, (pts[:, 1].max() + pts[:, 1].min()) / 2
            # Half-size of a square view: np.ptp = max - min ("peak to peak"); 6% padding plus 0.5 µm.
            half = max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])) / 2 * 1.06 + 0.5
            aspect = ax_w / ax_h               # fill the (slightly non-square) card without distorting shapes
            hx, hy = (half * aspect, half) if aspect >= 1 else (half, half / aspect)  # stretch the wider direction
            ax.set_xlim(pcx - hx, pcx + hx)  # centred x range
            ax.set_ylim(pcy - hy, pcy + hy)  # centred y range
            ax.set_aspect('equal', adjustable='box')  # 1 µm in x = 1 µm in y
            # Rounded light card background behind the drawing (zorder=0).
            ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle='round,pad=0,rounding_size=0.06', transform=ax.transAxes,
                                        facecolor=_V_PANEL, edgecolor='none', zorder=0))

        # Legend entries built by hand ("proxy artists"): dummy polygons styled like the experiment / simulation marks.
        handles = [_MplPolygon([[0, 0]], facecolor='none', edgecolor=_V_INK, lw=0.7, label='Experiment (measured fold)'),
                   _MplPolygon([[0, 0]], facecolor=_V_TRAIN, alpha=_V_SIM_ALPHA, edgecolor=_V_TRAIN, lw=0.4, label='Simulation – tuning set'),
                   _MplPolygon([[0, 0]], facecolor=_V_TEST, alpha=_V_SIM_ALPHA, edgecolor=_V_TEST, lw=0.4, label='Simulation – held-out test')]
        if show_patches:  # add a line entry for magnetic patch edges
            # Legend entry for the thick patch lines.
            handles.append(Line2D([0], [0], color=_V_INK, lw=1.4, label='Magnetic patch edge'))
        # key laid out in two rows; if it would be wider than the figure, the key text steps down until it fits
        fs_leg = FS_LEG  # start at the requested legend font size
        while True:  # shrink-to-fit loop
            # Figure-level legend centred at the bottom, bold text, compact spacing, no frame.
            leg = fig.legend(handles=handles, loc='lower center', ncol=int(np.ceil(len(handles) / 2)), bbox_to_anchor=(0.5, 0.0), prop={'size': fs_leg, 'weight': 'bold'},
                             handlelength=1.3, handleheight=0.8, handletextpad=0.35, columnspacing=0.9,
                             borderaxespad=0.15, frameon=False)
            fig.canvas.draw()  # render so the legend's real width is known
            # Width in pixels / dpi = inches; stop if it fits inside the margins or the font hit the 4.5 pt floor.
            if leg.get_window_extent().width / fig.dpi <= W - 2 * m or fs_leg <= 4.5:
                break  # legend fits (or can't shrink further)
            leg.remove()  # too wide: delete it...
            fs_leg -= 0.25  # ...and retry with slightly smaller text
        if fs_leg < FS_LEG:  # the font had to shrink
            # Tell the user via a Python warning (not an error) so they can widen the figure if they care.
            warnings.warn(f'fold gallery key reduced from {FS_LEG} pt to {fs_leg} pt to fit on one row at {W} in wide')
        plt.show()  # display the finished gallery


# ------------------------------------------------------------------------------------------------------------
# PIPELINE ROLE: re-creates the 2D picture of a structure folded to a given set of hinge angles (experimental or
# simulated), so the gallery can draw both folds as shapes.
# ------------------------------------------------------------------------------------------------------------
def _v_fold_geometry(shapes, overlap, target_hinges):
    """Builds one structure's 2D geometry folded to `target_hinges` (one angle per movable hinge, in
    hingenum order) using the same generate() -> vary_specific_overlap() -> rotate_once() sequence the
    notebook uses for its structure previews.
    Returns (list of Nx2 vertex loops, one per shape; list of 2x2 magnetic-patch edges, one per shape)."""
    # Build the flat chain (tuple unpacking across two lines thanks to the parentheses).
    (hinge_vec, shape_arr, sequence, linelist, patch_arr, shapes_, changed, hingenum, shape_ind,
     changes_dict, ps, pe, magvec) = generate(shapes)
    # Apply the experimentally measured overlaps at shared-patch (overlap) interfaces.
    shape_arr, patch_arr = vary_specific_overlap(shape_arr, shape_ind, ps, pe, changes_dict, list(overlap))
    # Work on copies (.copy()) so the originals are not modified while hinges are rotated one by one.
    p2, s2, h2 = patch_arr.copy(), shape_arr.copy(), hinge_vec.copy()
    for j, hingechoice in enumerate(hingenum):  # each movable hinge in order
        angle = float(target_hinges[j]) - h2[hingechoice]  # rotation needed = target - current (rotate_once is relative)
        p2, s2, h2 = rotate_once(p2, s2, ps, pe, linelist, h2, hingechoice, hingenum, angle)  # fold that hinge
    polys, patches, start = [], [], 0  # outputs and running column index
    for n_sides in linelist:  # one particle at a time
        end = start + 2 * n_sides  # this particle's columns are start..end-1 (2 per edge)
        polys.append(_v_chain_edges(s2[:, start:end]))  # ordered outline for filling
        # .T transposes 2x2 -> rows are points; .copy() detaches it from s2.
        patches.append(s2[:, start:start + 2].T.copy())  # first stored edge of every shape is its magnetic patch (same convention shapeplots() uses)
        start = end  # move to the next particle
    return polys, patches  # outlines and patch edges


# Geometry helper for drawing: converts a shape's unordered edge list into an ordered polygon outline.
def _v_chain_edges(seg_pts):
    """shape_arr stores each shape as a set of (start, end) edge point pairs that are NOT necessarily in
    walking order -- chain them into one ordered vertex loop so the shape can be drawn as a filled polygon."""
    # List of (start point, end point) tuples, one per edge (columns 2i and 2i+1).
    segs = [(seg_pts[:, 2 * i], seg_pts[:, 2 * i + 1]) for i in range(seg_pts.shape[1] // 2)]
    a, b = segs.pop(0)  # take the first edge out of the list as the starting piece
    loop = [a, b]  # ordered vertices so far
    while segs:  # until every edge has been attached
        tail = loop[-1]  # the current end of the chain
        # For each remaining edge, the distance from the tail to its nearer endpoint (np.hypot(*v) = length of v).
        d = [min(np.hypot(*(p - tail)), np.hypot(*(q - tail))) for p, q in segs]
        k = int(np.argmin(d))  # the edge that connects best
        p, q = segs.pop(k)  # remove it from the pool
        # Append its FAR endpoint (the near one coincides with the tail), whichever orientation it was stored in.
        loop.append(q if np.hypot(*(p - tail)) <= np.hypot(*(q - tail)) else p)
    if np.hypot(*(loop[-1] - loop[0])) < 0.5:  # last vertex duplicates the first (closed loop)
        loop = loop[:-1]  # drop the duplicate; the polygon patch closes itself
    return np.array(loop)  # N x 2 array of ordered vertices


# Alignment helper: rotates/translates the simulated fold onto the experimental one before overlaying them.
def _v_best_fit(moving, fixed):
    '''Rigidly lines up one set of points with another (rotation + shift only, no stretching or mirroring), using
    the least-squares Kabsch method. Used to overlay a simulated fold on the experimental one in the orientation
    where they agree best, because rotating the whole structure is not a folding difference.
    Inputs:
        moving: (N x 2) points to move (simulated fold)
        fixed: (N x 2) target points (experimental fold)
    Outputs:
        a small function f(P) that applies the same rotation + shift to any (N x 2) point array P'''
    mc_, fc_ = moving.mean(axis=0), fixed.mean(axis=0)  # centroids (mean over rows of the N x 2 point arrays)
    H = (moving - mc_).T @ (fixed - fc_)  # 2x2 cross-covariance matrix of the centred point sets
    U, _, Vt = np.linalg.svd(H)  # singular value decomposition, the core of the Kabsch algorithm
    d = np.sign(np.linalg.det(Vt.T @ U.T))  # -1 would mean a reflection; used to force a proper rotation
    R = Vt.T @ np.diag([1.0, d]) @ U.T  # optimal rotation matrix (no mirroring)
    # Return a function that applies the fit to any N x 2 point array (row vectors, hence R.T).
    return lambda P: (P - mc_) @ R.T + fc_


##################################################################################################################
# STAGE 7 -- SHAPE-COMPOSITION SWEEP (MANY RANDOM CHAINS)
##################################################################################################################
# With validated settings, the model is used to ask a design question: how does replacing squares with another
# shape change the folding? For each composition (10 squares, 9 squares + 1 other shape, ..., 0 squares) many random
# chains are generated (vary_shapes), each is fully studied by mod_multihinge_parallellel_powerful() (simulate +
# cluster), and the results are collected row by row in a pandas DataFrame (the "mainframe"), which is saved to and
# loaded from CSV with save_mainframe() / load_mainframe().
##################################################################################################################


# =====================================================================================================
# define_savedict(): PIPELINE ROLE
# Every "megasim" batch study below simulates many different chains and stores one ROW of results per chain
# in a pandas DataFrame ("mainframe"). This function builds the empty template for one such row: a Python
# dictionary whose keys are the column names and whose values all start as None (Python's "no value yet").
# mod_multihinge_parallellel_powerful() later fills in every key for one simulated chain.
# =====================================================================================================
# def: start of the function; it takes no inputs and just returns a fresh, empty template dictionary.
def define_savedict():
    """
    Function to define a dictionary template for storing simulation data.

    This dictionary will hold various attributes and results from simulations, 
    with keys corresponding to relevant parameters and values initialized to `None`.

    Returns:
        savedict: dict, a dictionary with predefined keys for simulation data, all initialized to `None`.
    """

    # List of column names representing keys for the dictionary.
    # Each key corresponds to a specific parameter or result from the simulation.
    # The SAME list (same names, same order) is repeated in define_mainframe() below, so that a filled savedict
    # can be dropped straight into one row of the DataFrame. If you add a key here, add it there too.
    # (Each '# ...' at the end of a list item is just an inline note; Python ignores it.)
    columnlist = [
        'shapes',             # The shapes dictionary describing the chain: {'shape 1': [type, orientation, length], ...}
        'length',             # Length of the chain = number of shapes in it
        'initial angle',      # Angle (deg) all hinges are rotated to when estimating the characteristic energy
        'std',                # Standard deviation (deg) of the Gaussian random hinge rotation tried at each MC move
        'E_ref',              # Reference energy: the "temperature-like" scale for accepting uphill MC moves at the start
        'E_low',              # Low-energy threshold estimated before the run (used to decide when annealing starts)
        'anneal steps',       # Number of annealing steps: how many steps E_ref is lowered over (slow "cooling")
        'hinge number',       # Number of movable hinges in the structure (joints that can rotate)
        'hinges',             # List of which junction indices are movable hinges
        '% squares',           # Fraction of shapes in the chain that are squares ('s')
        '% triangles',        # Fraction of shapes that are triangles ('t')
        '% kites',            # Fraction of shapes that are kites ('k')
        '% side convex 30',      # Fraction of side-assembled convex squares ('cs30') with a 30 deg convex angle
        '% top convex 30',       # Fraction of top-assembled convex squares ('cst30')
        '% top-side convex 30',  # Fraction of top-side-assembled convex squares ('tcss30')
        '% side-top convex 30',  # Fraction of side-top-assembled convex squares ('scst30')
        '% convex 30',           # Fraction of ALL 30-degree convex square variants combined
        '% side convex 45',      # Same four assembly variants, now for the 45-degree convex squares ...
        '% top convex 45',       # ... top-assembled ('cst45')
        '% top-side convex 45',  # ... top-side-assembled ('tcss45')
        '% side-top convex 45',  # ... side-top-assembled ('scst45')
        '% convex 45',           # ... and all 45-degree variants combined
        '% side convex 75',      # Same four assembly variants for the 75-degree convex squares ...
        '% top convex 75',       # ... top-assembled ('cst75')
        '% top-side convex 75',  # ... top-side-assembled ('tcss75')
        '% side-top convex 75',  # ... side-top-assembled ('scst75')
        '% convex 75',           # ... and all 75-degree variants combined
        'patch strengths',    # Magnetization values of the magnetic patches (magnetized strips on the edges)
        'patch numbers',      # Number of magnetic patches in the chain
        'final hinges',       # Hinge-angle vector representing each folded equilibrium cluster (one per cluster)
        'probability',        # Fraction of MC runs that ended up in each cluster (how likely each fold is)
        'energies',           # Magnetic energy associated with each cluster
        'hinge stds',         # Spread (standard deviation) of each hinge angle within each cluster
        'clusternumber',      # Number of distinct folded structures (clusters) found
        'anneal cutoff',      # Cutoff criterion that controls when the annealing (cooling) stage ends
        'equilibrium cutoff'  # Cutoff criterion that decides when a run counts as having reached equilibrium
    ]

    # Create a dictionary with keys from columnlist and initialize all values to None.
    # dict.fromkeys(keys, value) is a built-in shortcut that makes {key: value} for every key in the list.
    savedict = dict.fromkeys(columnlist, None)

    # Return the initialized dictionary template
    return savedict


# =====================================================================================================
# mod_multihinge_parallellel_powerful(): PIPELINE ROLE
# This is the "simulate ONE chain completely" function. Given a shapes dictionary it:
#   1. builds the geometry (generate), 2. estimates the energy scale for the Monte Carlo (MC) acceptance rule,
#   3. runs r_sims independent MC folding simulations in parallel (in batches of <=100),
#   4. groups ("clusters") the r_sims final folded states into distinct structures, and
#   5. writes everything (inputs + cluster results) into savedict, i.e. one row of the results table.
# Jargon:
#   hinge   = a junction between neighbouring shapes that is free to rotate (180 deg = lying flat).
#   patch   = a thin magnetized strip along a shape edge; patches attract/repel like tiny bar magnets (dipoles).
#   annealing = slowly lowering the energy scale E_ref (like cooling) so the chain settles into a low-energy fold.
#   cluster = a group of final states that look like the same folded structure.
#   descriptor = a fixed-length list of numbers summarising a final shape (here: distances between shape
#                centroids), used for clustering instead of raw hinge angles.
# =====================================================================================================
# def: the extra keyword arguments after savedict (joint_step_prob, reheat_*, ...) all have default values and
# are simply passed on to the worker MC routine; overlap_val=[] means "no user-specified overlaps".
def mod_multihinge_parallellel_powerful(moves, std, shapes, initial_angle, anneal_steps, r_sims, cluster_max, anneal_cutoff, equilibrium_cutoff, savedict, overlap_val = [],
                                         joint_step_prob=0.5, joint_attempts=5, reheat_std=1.0, reheat_E_ref=1e-4, reheat_moves=50, max_reheat_rounds=3,
                                         direction_decay_cutoff=15, max_refinement_deviation_deg=10.0, normalize_descriptor=True,
                                         hdbscan_sweep=False, hdbscan_defaults=None):
    '''The complete study of ONE chain in a single call: build it, simulate it many times, cluster the results,
    and store everything in one results row (savedict).

    Steps: generate() the geometry -> apply overlap_val if given (otherwise every run randomizes its overlap) ->
    count_shapes() -> initialize_energy() -> characteristic_energy() for E_ref / E_low -> run r_sims simulations
    with mod_multihinge_runrun_parallel() in batches of at most 100 -> _cluster_by_hinge_count() ->
    cluster_stats() -> fill savedict (composition, settings, representative folds, probabilities, energies).
    This is the function the composition sweep (mod_megasim_varyshapes()) calls for every random chain.
    Inputs:
        moves, std, initial_angle, anneal_steps, equilibrium_cutoff: MC settings
        shapes: the chain's shapes dictionary
        r_sims: number of simulations of this chain
        cluster_max: upper limit on the number of clusters
        anneal_cutoff: stored in the results row as a label only (not used in the simulation)
        savedict: the dictionary to fill (from define_savedict())
        overlap_val: optional list of fixed interface overlaps (um); empty = random per run
        joint_step_prob ... normalize_descriptor: refinement settings (see mod_multihinge_magrun_worker())
        hdbscan_sweep, hdbscan_defaults: clustering settings for 6+ hinge chains (fast defaults by default)
    Outputs:
        savedict: filled results row ('final hinges', 'probability', 'energies', 'hinge stds', 'clusternumber',
            composition percentages, ...)'''

    # Silence Python warnings for the rest of the run (KMeans clustering prints many harmless warnings that
    # would otherwise flood the output during large batch studies).
    warnings.filterwarnings('ignore')  # Ignore specific warning from Kmeans clustering

    # Generate initial shape and energy setup.
    # generate() turns the human-readable shapes dictionary into the numerical arrays the MC code works on:
    #   hinge_vec  = starting hinge angles (180 = flat), shape_arr = 2 x N array of x,y edge endpoints,
    #   sequence   = list of orientations ('A'/'B'), linelist = number of edges of each shape,
    #   patch_arr  = start/end points of the magnetic patches, hingenum = indices of the movable hinges,
    #   shape_ind / changes_dict = bookkeeping for where shapes overlap at their interfaces,
    #   patch_start_ind / patch_end_ind = which columns of shape_arr each patch starts/ends at,
    #   magvec     = magnetization strength of each patch. ('shapes' comes back normalized; 'changed' flags that.)
    hinge_vec, shape_arr, sequence, linelist, patch_arr, shapes, changed, hingenum, shape_ind, changes_dict, patch_start_ind, patch_end_ind, magvec = generate(shapes)
    # linelist has one entry per shape = its number of edges; list.count(3) counts the 3-edged shapes (triangles).
    triangles = linelist.count(3)  # Count the number of triangles in the shape configuration

    # Apply specific overlap settings if provided.
    # "Overlap interface" = in the real fabricated chains, neighbouring shapes slightly overlap where they join;
    # the overlap amount changes the geometry (and so which folds are possible). If the caller gave explicit
    # overlap values, apply them once here; otherwise each MC run gets a randomly varied overlap.
    if len(overlap_val) != 0:
        # Shift the shape edges by the requested overlaps and rebuild the patch coordinates to match.
        shape_arr, patch_arr = vary_specific_overlap(shape_arr, shape_ind, patch_start_ind, patch_end_ind, changes_dict, overlap_val)
        change_overlap = False  # Overlap values are specified, no need for random overlap changes
    # else: no overlaps were specified by the caller
    else:
        change_overlap = True  # Allow overlap to change randomly in the absence of specific values

    # Count the shapes in the configuration.
    # count_shapes() uses the shapely geometry library to count closed polygons; the MC code later compares
    # against this number to detect overlaps (if shapes overlap, shapely finds a different polygon count).
    polycount = count_shapes(shape_arr)

    # Initialize energy matrices.
    # These are precomputed helper matrices (masks, sign matrices, magnetization x length products) so the
    # magnetic dipole energy can be computed quickly with matrix operations at every MC step.
    mask_arr, v_xmat, h_xmat, v_ymat, h_ymat, Ml_mat = initialize_energy(magvec)

    # Calculate the reference and low energies for characteristic energy estimation.
    # characteristic_energy() rotates each movable hinge by a test angle and measures how much the magnetic
    # energy changes; the typical change sets the MC acceptance scale E_ref (how "hot" the system starts), and
    # E_low is the energy level the system must drop below before annealing begins. One value per hinge/direction.
    E_refs, E_lows = characteristic_energy(std, sequence, patch_arr, shape_arr, hinge_vec, linelist, patch_start_ind, patch_end_ind, hingenum,
                                           polycount, initial_angle, mask_arr, v_xmat, h_xmat, v_ymat,
                                           h_ymat, Ml_mat)

    # np.mean averages the per-hinge estimates into a single energy scale for the whole chain.
    E_ref_initial = np.mean(E_refs)  # Initial reference energy
    E_low = np.mean(E_lows)  # Initial low energy
    # Annealing lowers E_ref linearly: after anneal_steps steps of size anneal_rate, E_ref reaches zero.
    anneal_rate = E_ref_initial / anneal_steps  # Calculate annealing rate

    # Run Monte Carlo simulations to sample equilibrium configurations
    if r_sims <= 0:  # guard against the batching loop below silently never running at all
        # raise stops the function with an error message, rather than returning an empty/garbage result.
        raise ValueError(f'r_sims must be a positive number of simulations, got {r_sims}')
    start2 = time.time()  # Start timer for simulation (time.time() = current wall-clock time in seconds)
    remaining = r_sims  # how many simulations are still left to run
    # whether this is the first batch, to know whether to initialize final_hinges/final_e/final_descriptors
    # or append to them
    first_batch = True
    while remaining > 0:  # run in batches of at most 100 sims at a time -- works for ANY r_sims, not just multiples of 100
        # This batch's size: 100, or fewer if fewer than 100 are left (keeps memory/process pool usage bounded).
        sims = min(100, remaining)
        # Run `sims` independent MC folding simulations in parallel (one per CPU worker). Each returns:
        #   sub_final_hinges      = (sims x n_hinges) array of final hinge angles, one row per simulation,
        #   sub_final_e           = 1D array of each simulation's final magnetic energy,
        #   sub_final_descriptors = (sims x d) array of shape descriptors (centroid distances) for clustering.
        # All the keyword arguments (joint_step_prob, reheat_*, ...) tune the MC move scheme; see the worker docs.
        sub_final_hinges, sub_final_e, sub_final_descriptors = mod_multihinge_runrun_parallel(patch_arr, shape_arr, hinge_vec, hingenum, linelist, patch_start_ind, patch_end_ind, polycount, moves, std,E_ref_initial, E_low, anneal_rate, sims, mask_arr, v_xmat,
                                                    h_xmat, v_ymat,h_ymat, Ml_mat, shape_ind, changes_dict, anneal_steps, equilibrium_cutoff, change_overlap,
                                                    joint_step_prob=joint_step_prob, joint_attempts=joint_attempts, reheat_std=reheat_std, reheat_E_ref=reheat_E_ref,
                                                    reheat_moves=reheat_moves, max_reheat_rounds=max_reheat_rounds, direction_decay_cutoff=direction_decay_cutoff,
                                                    max_refinement_deviation_deg=max_refinement_deviation_deg, normalize_descriptor=normalize_descriptor)
        if first_batch:  # nothing collected yet, so the first batch's arrays simply become the running totals
            final_hinges = sub_final_hinges  # start the collection of final hinge angles
            final_e = sub_final_e  # start the collection of final energies
            final_descriptors = sub_final_descriptors  # start the collection of shape descriptors
            first_batch = False  # later batches must be appended instead
        # else: later batches are glued onto the end of what has been collected so far
        else:
            # np.vstack ("vertical stack") puts arrays on top of each other: new rows (simulations) go underneath.
            final_hinges = np.vstack((final_hinges, sub_final_hinges))
            # np.hstack ("horizontal stack") joins 1D arrays end to end -- energies are a flat 1D list.
            final_e  = np.hstack((final_e, sub_final_e))
            # Descriptors are 2D (one row per simulation), so they are vstacked like the hinges.
            final_descriptors = np.vstack((final_descriptors, sub_final_descriptors))
        remaining -= sims  # this batch is done; reduce the count still to run (loop ends when it hits 0)
    time2 = time.time() - start2  # Calculate time taken for simulations (elapsed seconds; kept for diagnostics)

    # Perform clustering analysis on the final simulation results -- in descriptor (shape) space, not raw
    # hinge-angle space. Clustering groups the r_sims final states into distinct folded structures.
    n_hinges = len(hingenum)  # decides which clustering pipeline runs -- see _cluster_by_hinge_count()
    # <=5 hinges: KMeans/cluster_num_fast(); >=6 hinges: HDBSCAN (a density-based clustering method; fixed default
    # settings unless hdbscan_sweep=True was explicitly passed). Returns the cluster centres (as hinge-angle
    # vectors), each simulation's cluster label (may include -1 = "noise", i.e. no cluster, in the >=6-hinge
    # case), and the number of clusters found.
    clustercenters, cluster_labels, clusternumber = _cluster_by_hinge_count(final_descriptors, final_hinges, final_e, n_hinges, cluster_max,
                                                                             hdbscan_sweep=hdbscan_sweep, hdbscan_defaults=hdbscan_defaults)  # <=5 hinges: KMeans/cluster_num_fast(); >=6 hinges: HDBSCAN (fixed defaults unless hdbscan_sweep=True was explicitly passed) -- cluster_labels may include -1 (noise) in the >=6-hinge case
    # cluster_stats() turns the cluster assignment into physics results: for each cluster, its probability
    # (fraction of runs that ended there), its energy, its hinge-angle spread (std), and the centres ordered
    # (typically most probable first). plot=False: no histogram figure during batch runs.
    clusternumbers, cluster_count, cluster_prob, energies, ordered_centers, all_stds = cluster_stats(final_hinges, clusternumber, clustercenters, cluster_labels, final_e, plot=False)

    # Categorize shape types to compute the shape-family percentages below.
    # shapes[key] is [type, orientation, length], so shapes[key][0] is the type code ('s', 't', 'cst45', ...).
    # This is a list comprehension: a compact for-loop that builds a list of all the type codes in chain order.
    type_codes = [shapes[key][0] for key in shapes]
    squares = type_codes.count('s')  # number of plain squares in the chain
    kites = type_codes.count('k')  # number of kites in the chain

    # Store simulation results into the provided savedict dictionary (one row of the final results table).
    savedict['shapes'] = shapes  # Store the shapes configuration
    savedict['length'] = len(shapes)  # Store the length of the shapes (number of shapes in the chain)
    savedict['initial angle'] = initial_angle  # Store the initial angle
    savedict['std'] = std  # Store the standard deviation of the Gaussian distribution of MC hinge moves
    savedict['E_ref'] = E_ref_initial  # Store the initial reference energy
    savedict['E_low'] = E_low  # Store the initial low energy
    savedict['anneal steps'] = anneal_steps  # Store the number of anneal steps
    savedict['hinge number'] = len(hingenum)  # Store the number of hinges
    # .tolist() converts the numpy array to a plain Python list (simpler to save/print in a DataFrame cell).
    savedict['hinges'] = hingenum.tolist()  # Store the hinges involved in the simulation
    savedict['% squares'] = squares / len(shapes)  # Store the fraction (0-1) of squares in the chain
    savedict['% triangles'] = triangles / len(shapes)  # Store the fraction of triangles in the chain
    savedict['% kites'] = kites / len(shapes)  # Store the fraction of kites in the chain
    # Loop over the three convex-square angles. Naming: cs = side convex, cst = top convex,
    # scst = side-top convex, tcss = top-side convex; the angle is appended (e.g. 'cst45').
    for a in (30, 45, 75):  # cs = side convex, cst = top convex, scst = side-top convex, tcss = top-side convex
        # f'cs{a}' is an f-string: Python inserts the value of a, e.g. 'cs30'. Count each variant exactly.
        side_convex = type_codes.count(f'cs{a}')
        top_convex = type_codes.count(f'cst{a}')  # number of top-assembled convex squares at this angle
        side_top_convex = type_codes.count(f'scst{a}')  # number of side-top variants at this angle
        top_side_convex = type_codes.count(f'tcss{a}')  # number of top-side variants at this angle
        total_convex = side_convex + top_convex + side_top_convex + top_side_convex  # all variants at this angle
        savedict[f'% side convex {a}'] = side_convex / len(shapes)  # Percentage of side-assembled convex squares at this angle
        savedict[f'% top convex {a}'] = top_convex / len(shapes)  # Percentage of top-assembled convex squares at this angle
        savedict[f'% top-side convex {a}'] = top_side_convex / len(shapes)  # Percentage of top-side-assembled convex squares at this angle
        savedict[f'% side-top convex {a}'] = side_top_convex / len(shapes)  # Percentage of side-top-assembled convex squares at this angle
        savedict[f'% convex {a}'] = total_convex / len(shapes)  # Percentage of all convex square configurations at this angle
    savedict['patch strengths'] = magvec  # Store the actual per-patch magnetization values used in the simulation
    savedict['patch numbers'] = len(patch_start_ind)  # Store the number of magnetic patches (one start index each)
    savedict['final hinges'] = ordered_centers  # Store the ordered equilibrium structures (hinge-angle vectors)
    savedict['probability'] = cluster_prob  # Store the probability distribution of clusters
    savedict['energies'] = energies  # Store the energies of each cluster
    savedict['hinge stds'] = all_stds  # Store the standard deviations of hinge angles in each cluster
    savedict['clusternumber'] = clusternumber  # Store the number of clusters
    savedict['anneal cutoff'] = anneal_cutoff  # Store the annealing cutoff energy
    savedict['equilibrium cutoff'] = equilibrium_cutoff  # Store the equilibrium cutoff energy

    return savedict  # Return the dictionary containing all the simulation results


# =====================================================================================================
# vary_shapes(): PIPELINE ROLE
# Builds a random chain with an EXACT composition (e.g. 3 triangles + 5 squares), shuffled into random order,
# with random orientations and lengths. Used by mod_megasim_varyshapes() to study how the fraction of a given
# shape affects which folded structures form.
# =====================================================================================================
# def: assembly_nums=None means "no fixed breakdown of convex-square assembly types" (choose them randomly).
def vary_shapes(shape_options, shape_nums, orientation_options, len_options, chain_len, assembly_nums=None):
    '''This function is intended to vary the sequence with specific ratios of shapes in order to determnine the effect that shape has on folding structure. It builds a flat list
    containing shape_nums[i] copies of each shape_options[i], then shuffles that list into random chain positions. Works for any number of shape_options entries.
    Inputs:
        shape_options: list of shapes allowed in the structure. Entries may be base convex-square codes ('cs30','cs45','cs75') or fully specific
            assembly variants ('cst30','scst45','tcss75', etc.) directly -- a variant given directly is used as-is, with no randomization.
        shape_nums: list of the same length as shape_options where each entry is the number of shapes in the chain of that respective shape. Must sum to chain_len.
        orientation_options: list of what orientations 'A' or 'B' are to be allowed
        len_options: list of allowable sidelengths of each shape
        chain_len: number of shapes in the chain
        assembly_nums: optional dict mapping a convex-square base code from shape_options (e.g. 'cs30') to a dict of {assembly variant: count}
            (e.g. {'cs30': 2, 'cst30': 3}) specifying exactly how many of that base code's shape_nums allotment should use each assembly type.
            The counts for a given base code must sum to that base code's entry in shape_nums. Any convex base code not given an entry here
            has its assembly type ('cs','cst','scst', or 'tcss') chosen at random for each instance.
    Outputs:
        Shapes: A dictionary object that holds the shape, orientation, and length of a shape under that shapes key. This can be used directly in the generate function to create the relevant shape and line arrays
    '''
    if len(shape_options) != len(shape_nums): #shape_nums must give an explicit count for every entry in shape_options
        raise ValueError('shape_options and shape_nums must be the same length')  # stop early with a clear error
    if sum(shape_nums) != chain_len: #the requested shape counts must fully account for every position in the chain
        raise ValueError(f'shape_nums must sum to chain_len ({chain_len}), got {sum(shape_nums)}')  # stop early

    convex_bases = ('cs30', 'cs45', 'cs75') #Base convex square codes that may need an assembly type chosen
    convex_assemblies = ('cs', 'cst', 'scst', 'tcss') #Possible assembly types for a convex square
    # "x or {}" returns {} when x is None (or empty), so assembly_nums is always a usable dictionary below.
    assembly_nums = assembly_nums or {}

    shapelist = [] #Build a flat, unshuffled list containing shape_nums[i] copies of each shape_options[i]
    for shape, count in zip(shape_options, shape_nums):  # walk each requested shape type with its count
        if shape in convex_bases and shape in assembly_nums: #Use the specified assembly breakdown for this convex base
            breakdown = assembly_nums[shape]  # e.g. {'cs30': 2, 'cst30': 3}
            if sum(breakdown.values()) != count:  # the breakdown must account for exactly `count` shapes
                # {shape!r} prints the value with quotes (its repr), making the error message unambiguous.
                raise ValueError(f'assembly_nums[{shape!r}] sums to {sum(breakdown.values())}, but shape_nums gives {shape!r} a count of {count}')
            for assembly, assembly_count in breakdown.items():  # .items() gives (key, value) pairs
                # [x] * n makes a list of n copies of x; += appends them onto shapelist.
                shapelist += [assembly] * assembly_count
        elif shape in convex_bases: #No breakdown given, so choose the assembly type at random for each instance
            angle = shape[2:]  # the angle part of the code, e.g. 'cs75' -> '75'
            # One independently random assembly prefix per copy, glued to the angle ('tcss' + '75' = 'tcss75').
            shapelist += [np.random.choice(convex_assemblies) + angle for _ in range(count)]
        else: #A non-convex shape, or a fully specific assembly variant given directly -- used as-is
            shapelist += [shape] * count  # add `count` copies of this shape code

    np.random.shuffle(shapelist) #Randomize the order of shapes in the chain (shuffles the list in place)

    shapes = {} #Initialize a dictionary object to hold the final shapes
    for i, shape in enumerate(shapelist): #For each shape in the shuffled list (enumerate gives index i too)
        infolist = [] #Initialize infolist ([type, orientation, length])
        orientation = np.random.choice(orientation_options) #Choose a random orientation for each shape in the structure
        length = np.random.choice(len_options) #Choose a random length for the shape from len_options
        infolist.append(shape) #Add the shape to the infolist
        infolist.append(orientation) #Add the orientation to the infolist
        infolist.append(int(length)) #Add the patch length to the infolist (as a plain Python int)
        shapes['shape ' + str(i+1)] = infolist #Add the infolist to the dictionary entry for the current shape

    return shapes  # the composition-controlled random chain


# =====================================================================================================
# define_mainframe(): PIPELINE ROLE
# Creates the big results table (a pandas DataFrame, i.e. a spreadsheet-like object) for a whole batch study:
# one ROW per simulated chain ('Sequence 1', 'Sequence 2', ...) and one COLUMN per savedict key. mod_megasim_varyshapes()
# then fills row after row with mainframe.loc[row_name] = savedict.
# l_sims/l_number_options = runs per chain length / list of chain lengths (length study);
# s_sims/s_number_options = runs per shape count / list of shape counts (shape-composition study).
# =====================================================================================================
# def: returns the empty DataFrame and the list of its row names.
def define_mainframe(l_sims, l_number_options, s_sims, s_number_options):
    '''Creates the empty results table for a batch study: one row per simulated chain ('Sequence 1',
    'Sequence 2', ...) and one column per savedict key.
    Inputs:
        l_sims, l_number_options: runs per chain length and the list of chain lengths (length study; 0 / [] if unused)
        s_sims, s_number_options: runs per composition point and the list of square counts (composition study)
    Outputs:
        mainframe: empty pandas DataFrame with the right rows and columns
        indexlist: the list of row names'''

    indexlist = []  # will hold the row labels 'Sequence 1', 'Sequence 2', ...

    # Total number of rows = (runs per length x number of lengths) + (runs per shape count x number of counts).
    for i in range(l_sims*len(l_number_options) + s_sims*len(s_number_options)): #for i in the range of all simulations (count all simulations)
        indexlist.append('Sequence ' + str(i+1)) #Create an index for each generated sequence starting with 'Sequence 1'
        # Column names for the table -- identical to define_savedict()'s keys, so a filled savedict lines up with
        # the columns. (Note: because of its indentation this list is re-created on every loop pass; harmless,
        # just redundant. If the loop never runs, columnlist would be undefined and the next line would fail.)
        columnlist = [
                'shapes',             # The shapes dictionary describing the chain
                'length',             # Length of the chain (number of shapes)
                'initial angle',      # Hinge angle used for the characteristic-energy estimate
                'std',                # Standard deviation of the random MC hinge rotations
                'E_ref',              # Reference (temperature-like) energy scale at the start of annealing
                'E_low',              # Low-energy threshold at which annealing begins
                'anneal steps',       # Number of annealing steps performed
                'hinge number',       # Number of movable hinges in the structure
                'hinges',             # Indices of the movable hinges
                '% squares',           # Fraction of squares in the chain
                '% triangles',        # Fraction of triangles in the chain
                '% kites',            # Fraction of kites in the chain
                '% side convex 30',      # Fraction of side-assembled 30-deg convex squares ('cs30')
                '% top convex 30',       # Fraction of top-assembled 30-deg convex squares ('cst30')
                '% top-side convex 30',  # Fraction of top-side-assembled 30-deg convex squares ('tcss30')
                '% side-top convex 30',  # Fraction of side-top-assembled 30-deg convex squares ('scst30')
                '% convex 30',           # Fraction of all 30-deg convex square variants
                '% side convex 45',      # Same breakdown for 45-deg convex squares: side ...
                '% top convex 45',       # ... top
                '% top-side convex 45',  # ... top-side
                '% side-top convex 45',  # ... side-top
                '% convex 45',           # ... all 45-deg variants combined
                '% side convex 75',      # Same breakdown for 75-deg convex squares: side ...
                '% top convex 75',       # ... top
                '% top-side convex 75',  # ... top-side
                '% side-top convex 75',  # ... side-top
                '% convex 75',           # ... all 75-deg variants combined
                'patch strengths',    # Magnetization values of the patches used in the simulation
                'patch numbers',      # Number of patches
                'final hinges',       # Hinge-angle vector of each equilibrium cluster (folded structure)
                'probability',        # Probability of each cluster (fraction of MC runs ending there)
                'energies',           # Energy of each cluster
                'hinge stds',         # Spread of hinge angles within each cluster
                'clusternumber',      # Number of clusters in the simulation results
                'anneal cutoff',      # Cutoff criteria for the annealing process
                'equilibrium cutoff'  # Cutoff criteria for equilibrium states
            ]
    # pd.DataFrame(columns=..., index=...) creates an empty table (all cells NaN) with these column and row names.
    mainframe = pd.DataFrame(columns = columnlist, index = indexlist) #create pandas dataframe to store all values

    return mainframe, indexlist  # the empty table and its row names (used as indexlist[count] when filling)


# =====================================================================================================
# mod_megasim_varyshapes(): PIPELINE ROLE
# Batch study "how does the NUMBER of a test shape affect folding?": shape_options[0] is the test shape; for
# each count i in shape_numbers the chain gets exactly i of it, and the rest of the chain is split among the
# other shapes by other_percentages. s_sims random chains are simulated per count; results go into mainframe.
# =====================================================================================================
# def: same pass-through MC arguments as above.
def mod_megasim_varyshapes(moves, std, initial_angle, anneal_steps, s_sims, r_sims, cluster_max, chain_len, shape_options, other_percentages, orientation_options,
                       len_options, shape_numbers, indexlist, mainframe, savedict, count, anneal_cutoff, equilibrium_cutoff,
                       joint_step_prob=0.5, joint_attempts=5, reheat_std=1.0, reheat_E_ref=1e-4, reheat_moves=50, max_reheat_rounds=3,
                       direction_decay_cutoff=15, max_refinement_deviation_deg=10.0, normalize_descriptor=True):
    '''Runs a shape-composition sweep: for each requested number of squares, builds s_sims random chains with that
    composition and studies each one with mod_multihinge_parallellel_powerful(), writing one row per chain into the
    results table (mainframe).

    For every entry in shape_numbers, vary_shapes() makes a random chain of chain_len particles with exactly that
    many squares; the remaining particles are filled with the other shapes in shape_options in the proportions
    given by other_percentages. A chain is regenerated if it has no movable hinge (it cannot fold) or if the same
    chain was already simulated at this composition; if a simulation raises an error, that chain is skipped and a
    new one is drawn.
    Inputs:
        moves, std, initial_angle, anneal_steps, equilibrium_cutoff, anneal_cutoff: MC settings
        s_sims: random chains per composition point
        r_sims: simulations per chain
        cluster_max: upper limit on the number of clusters
        chain_len: particles per chain
        shape_options: shape codes to use, squares first (e.g. ['s', 't'])
        other_percentages: how the non-square particles are split among the other shapes (percent)
        orientation_options, len_options: allowed orientations and side lengths
        shape_numbers: list of square counts to sweep (e.g. [10, 9, ..., 0])
        indexlist, mainframe: row names and empty table from define_mainframe()
        savedict: template results row from define_savedict()
        count: index of the next row of mainframe to fill
        joint_step_prob ... normalize_descriptor: refinement settings (see mod_multihinge_magrun_worker())
    Outputs:
        mainframe: the results table, now with one filled row per simulated chain
        count: index of the next empty row'''

    for i in shape_numbers: #For each count of the test-criterion shape
        other_counts = _split_composition(chain_len - i, other_percentages)  # split the remaining shapes among other_shapes per the requested percentages
        # [i] + other_counts joins two lists: the test-shape count first, then the counts of the other shapes.
        shape_nums = [i] + other_counts #create a list to feed to vary_shapes containing the composition of each shape
        shapelist = [] #Initialize shapelist to hold all sequences that have been tried
        print('Simulating Sequences with', i, shape_options[0])  # progress message
        print('')  # blank line in the log
        for j in range(s_sims):  # s_sims different random chains at this composition
            print('Simulation #',j)  # progress message (0-based count)
            while True: #This while statement makes sure that if there is an error, this trial is skipped and the code is repeated in order to not interrupt the code
                try: #Try generating a structure and simulating it folding
                    go_on = 0 #Initialize parameter to track whether a new structure needs to be generated or not
                    shapes = {} #Initialize shapes dictionary

                    while go_on == 0: #While the stopping criteria has not been met
                        shapes = vary_shapes(shape_options, shape_nums, orientation_options, len_options, chain_len) #Generate a random structure of desired shapes and length
                        hinges = hinges_from_shapes(shapes) #Cheaply check for movable hinges (also normalizes shapes in place, same as generate() does internally)
                        if str(shapes) in shapelist: #If the string of shapes can be found in shapelist, it already exists
                            go_on = 0 #try again
                        elif len(hinges) == 0: #If there are no hinges that can move
                            go_on = 0 #try again
                        else: #otherwise
                            go_on = 1 #continue with this sequence
                    #Run the Monte Carlo simulation, calculate all measurables, and save them into the dictionary
                    #(patch strengths/numbers are computed and stored inside mod_multihinge_parallellel_powerful from generate()'s own magvec, not from mval)
                    savedict = mod_multihinge_parallellel_powerful(moves, std, shapes, initial_angle, anneal_steps, r_sims, cluster_max, anneal_cutoff, equilibrium_cutoff, savedict,
                                                                    joint_step_prob=joint_step_prob, joint_attempts=joint_attempts, reheat_std=reheat_std, reheat_E_ref=reheat_E_ref,
                                                                    reheat_moves=reheat_moves, max_reheat_rounds=max_reheat_rounds, direction_decay_cutoff=direction_decay_cutoff,
                                                                    max_refinement_deviation_deg=max_refinement_deviation_deg, normalize_descriptor=normalize_descriptor)

                    break #end the while loop if there was no error
                except Exception: #if any error occurs within the loop
                    continue #continue the loop, i.e. try again

            shapelist.append(str(shapes)) #Add the successful structure to the shapelist
            mainframe.loc[indexlist[count]] = savedict #add the dictionary to the current entry of the dataframe
            count +=1 #increment the simulation counter

    return mainframe, count  # filled table and updated row counter


# =====================================================================================================
# _split_composition(): PIPELINE ROLE
# Helper for the "vary shapes" studies: after fixing how many of the test shape go in the chain, the rest
# of the chain positions are shared among the other shape types according to given percentages. Integers are
# needed (you cannot have 2.4 kites), so this rounds sensibly while keeping the total exactly right.
# =====================================================================================================
# def: leading underscore = "internal helper", not meant to be called directly by users.
def _split_composition(remaining, percentages):
    '''Splits `remaining` items among len(percentages) categories according to their relative
    percentages (need not sum to exactly 100 -- normalized internally), using the largest-remainder
    method so the result always sums to exactly `remaining`. Ties in the fractional remainder (e.g.
    splitting an odd number evenly between two categories) are broken at random rather than always
    favoring the same category.
    Inputs:
        remaining: total number of items to distribute (a non-negative integer)
        percentages: list of relative percentages/weights, one per category, in the order the
            counts should be returned in
    Outputs:
        counts: list of integer counts, same length/order as percentages, summing to remaining
    '''
    if len(percentages) == 0:  # nothing to distribute into
        if remaining != 0:  # but there ARE items left over -- that is an impossible request
            # Stop with a clear message: there are particles left to assign but no other shape types to assign them to.
            raise ValueError('remaining items to distribute but no categories were given to distribute them into')
        return []  # zero categories and zero items: the answer is simply an empty list

    total_pct = sum(percentages)  # normalize the given weights so they don't need to sum to exactly 100
    fractions = [p / total_pct for p in percentages]  # each category's share as a fraction that sums to 1
    raw_counts = [remaining * f for f in fractions]  # each category's exact (fractional) share
    counts = [int(np.floor(x)) for x in raw_counts]  # start with each category's rounded-down share
    deficit = remaining - sum(counts)  # how many leftover items still need to be handed out to reach the total

    # how far each category's floored share fell short (the fractional part that was thrown away)
    remainders = [raw_counts[j] - counts[j] for j in range(len(percentages))]
    # tiny random jitter so exact ties break randomly, not by category order; stored as (value, index) pairs
    jittered = [(remainders[j] + np.random.uniform(-1e-6, 1e-6), j) for j in range(len(percentages))]
    # Sort the pairs by their first element (the remainder); lambda is a tiny inline function picking pair[0].
    jittered.sort(key=lambda pair: pair[0], reverse=True)  # largest shortfall (plus jitter) first
    for _, j in jittered[:deficit]:  # hand the leftover items to the categories that were closest to rounding up
        counts[j] += 1  # give category j one extra item

    return counts  # integer counts per category, guaranteed to sum to `remaining`


# =====================================================================================================
# hinges_from_shapes: a cheap "which joints can bend?" check.
# Pipeline role: a structure is a chain of shapes. Between neighboring shapes there is either a rigid
# joint (the two shapes share one magnetic patch, so they move as one piece) or a HINGE (a flexible joint
# the Monte Carlo simulation is allowed to rotate). Before running an expensive simulation we often just
# want to know whether a chain has any hinges at all; this function answers that without building geometry.
# =====================================================================================================
def hinges_from_shapes(shapes):
    '''Finds which junctions of a chain are movable hinges WITHOUT building the full geometry -- a cheap check of
    whether a randomly generated chain can fold at all. It uses the same junction rules as the _step_* functions
    and first runs _normalize_shape_types() (which edits shapes in place, exactly as generate() would).
    Inputs:
        shapes: the shapes dictionary
    Outputs:
        hinges: list of hinge indices (index i-1 = the junction between shape i and shape i+1)'''
    # Normalize adjacent shape types exactly as generate() does, before checking hinge rules. For example a
    # 'cs30' that follows a 'cst30' is renamed 'tcss30' (and may get its orientation flipped). This edits the
    # dictionary in place. indexvec is the list of dictionary keys in chain order ('shape 1', 'shape 2', ...);
    # changed is True if any shape was renamed (not used here, but returned by the helper).
    indexvec, changed = _normalize_shape_types(shapes)
    hinges = []  # will collect the positions (0-indexed junction numbers) of every movable hinge found

    # A hinge always involves the shape immediately before it, so loop from the second shape (i = 1) onward;
    # junction number i-1 sits between shape i-1 and shape i.
    for i in range(1, len(shapes)):
        # Each dictionary value is a list [type code, orientation 'A'/'B', length]; grab the current one
        cur = shapes[indexvec[i]]
        prev = shapes[indexvec[i-1]]  # ...and the immediately preceding shape in the chain

        # Squares 's' and triangles 't' share the same hinge rule (cur[0] is the type code)
        if cur[0] in ('s', 't'):
            # True if the previous shape is a side-convex square or top-side-convex square of any angle;
            # those leave a free edge for the next shape to hinge onto even when orientations differ
            cs_v = prev[0] in ('cs30', 'cs45', 'cs75', 'tcss30', 'tcss45', 'tcss75')
            if cur[1] == prev[1]:  # same orientation (cur[1] is 'A' or 'B') as the previous shape -> hinge
                hinges.append(i-1)  # record the junction between shape i-1 and shape i as movable
            # Different orientation normally means a shared (rigid) patch, but next to a side-convex square
            # or a kite it still forms a hinge
            elif cs_v or prev[0] == 'k':
                hinges.append(i-1)  # record this junction as a hinge

        elif cur[0] == 'k':  # kite-shaped particle
            if prev[0] != 'k':  # any non-kite predecessor forms a hinge
                hinges.append(i-1)  # record hinge at this junction
            # Kite after kite: only a hinge if the two orientations match (otherwise they share a patch)
            elif prev[0] == 'k' and cur[1] == prev[1]:
                hinges.append(i-1)  # record hinge at this junction

        # Side-convex squares (cs) and side-top-convex squares (scst) share the same hinge rule
        elif cur[0] in ('cs30', 'cs45', 'cs75', 'scst30', 'scst45', 'scst75'):
            # _shape_angle strips the trailing number off the code, e.g. 'scst45' -> 45 (the convex angle)
            a = _shape_angle(cur[0])
            # f-strings build the two codes of the same angle "family", e.g. ('cs45', 'tcss45')
            same_family = (f'cs{a}', f'tcss{a}')
            if prev[0] not in same_family:  # a predecessor from outside this angle's cs/tcss family always forms a hinge
                hinges.append(i-1)  # record hinge at this junction
            elif prev[0] in same_family and cur[1] == prev[1]:  # a same-family predecessor only forms a hinge if orientations match
                hinges.append(i-1)  # record hinge at this junction

        elif cur[0] in ('cst30', 'cst45', 'cst75'):  # top-convex squares
            a = _shape_angle(cur[0])  # the convex angle (30, 45 or 75) of this shape
            # The 30-degree variant also treats a same-orientation triangle ('t') predecessor as hinge-forming;
            # the 45/75 variants only recognize a kite ('k') predecessor as a hinge partner.
            # Same rule as in _step_cst: a triangle -> cst30 junction is a hinge only for the same orientation.
            if prev[0] == 'k' or (a == 30 and prev[0] == 't' and cur[1] == prev[1]):
                hinges.append(i-1)  # record hinge at this junction

        elif cur[0] in ('tcss30', 'tcss45', 'tcss75'):  # top-side convex squares (renamed cs after a cst/scst)
            a = _shape_angle(cur[0])  # the convex angle (30, 45 or 75) of this shape
            if prev[0] == 'k':  # a kite before a tcss always forms a hinge
                hinges.append(i-1)  # record hinge at this junction
            elif a == 30 and prev[0] == 't' and cur[1] == prev[1]:  # NOTE: only the 30-degree variant recognizes a same-orientation triangle predecessor
                hinges.append(i-1)  # record hinge at this junction

    return hinges  # list of junction indices that the Monte Carlo is allowed to rotate


# save_mainframe: write the results table to "<current folder>/Simulation results/<title>.csv".
def save_mainframe(mainframe,title):
    '''This function takes the data stored from megasims in a pandas dataframe, serializes it, and stores it as a csv file
    Inputs:
        mainframe: a pandas dataframe holding all information about folding from the megasims
        title: desired name of the file
    Outputs:
        filename: the entire filename (including the path)
    '''

    #DataFrame.applymap(f) calls f on every individual cell and returns a new DataFrame of the results;
    #here it converts every list/dict/array cell into a JSON string (serializes the data)
    mainframe_serialized = mainframe.applymap(serialize_complex_data)
    #Identify the folder path: os.getcwd() is the current working folder; os.path.join adds the subfolder name
    #with the correct separator for the operating system
    path = os.path.join(os.getcwd(), "Simulation results")
    filename = os.path.join(path, title + ".csv") # Full path of the CSV file the DataFrame will be saved to
    os.makedirs(path, exist_ok=True) # Ensure that the directory exists (create it if needed; no error if it already does)
    mainframe_serialized.to_csv(filename) #write the table (including the 'Sequence N' row labels) to disk as CSV

    return filename #return the full path so the caller can later reload it with load_mainframe()


# load_mainframe: read a CSV written by save_mainframe() and rebuild the original table with real lists/arrays.
def load_mainframe(filename):
    '''This function loads the saved data from a csv file, deserializes it, and reformats it into a pandas dataframe
    Inputs:
        filename: the entire filename (including the path)
    Outputs:
        mainframe: pandas dataframe holding all folding data from megasims
    '''
    #read in the data; index_col=0 tells pandas the first CSV column holds the row labels ('Sequence 1', ...)
    mainframe_serialized = pd.read_csv(filename,index_col=0)
    #Convert every JSON-text cell back into Python lists/dicts (deserialize it), cell by cell with applymap
    mainframe = mainframe_serialized.applymap(deserialize_complex_data)

    return mainframe #the restored results table


##################################################################################################################
# STAGE 8 -- ANALYZE THE SWEEP (SIZE, COMPACTION, SYMMETRY)
##################################################################################################################
# For every chain in a mainframe and every one of its equilibrium folds, analyze_dataset() rebuilds the folded
# geometry and measures: end-to-end distance, radius of gyration (Rg, how spread out the structure is; the
# "area" version treats each particle as a filled shape), the change of each from the flat chain (dRg = how much
# the chain compacted), and a mirror-symmetry score. weighted_avg_and_std() averages each measure over the folds,
# weighted by how often each fold occurs.
##################################################################################################################


# Parallel driver: splits the rows of the results table across CPU cores using Python's multiprocessing.
def analyze_dataset(mainframe, row_min=0, row_max=None, num_workers=None, chunksize=4):
    '''Analyzes simulated structures in parallel: runs analyze_structure() on every row in
    mainframe.iloc[row_min:row_max] across a pool of worker processes and returns those rows with the metric
    columns appended (see _ANALYSIS_METRICS for what each column means).
    Results are matched back to rows by position, not index label, since sweep files can repeat labels
    (e.g. 'Sequence 1'-'Sequence 50' once per composition point).
    Must be called from inside an `if __name__ == '__main__':` block when run as a script (multiprocessing
    re-imports the calling file in each worker on macOS/Windows).
    Inputs:
        mainframe: dataframe from load_mainframe() (deserialized, so 'shapes'/'final hinges'/'probability'
                   are dicts/lists rather than JSON strings)
        row_min, row_max: positional slice of rows to analyze (row_max=None means through the last row)
        num_workers: number of worker processes (None uses every available CPU core)
        chunksize: rows sent to a worker at a time; larger reduces overhead, smaller balances load better
    Outputs:
        analyzed_mainframe: the selected rows with all original columns plus the per-state metric arrays,
                            'avg <metric>', 'std <metric>', and 'analysis error' ('' when every metric succeeded)
    '''
    # .iloc selects rows by POSITION (not label); .copy() so adding columns doesn't touch the original table
    analyzed_mainframe = mainframe.iloc[row_min:row_max].copy()
    # one plain dict per row (iterrows yields (label, row) pairs; `_` discards the label) -> cheap to send to workers
    tasks = [row.to_dict() for _, row in analyzed_mainframe.iterrows()]
    if num_workers is None:  # no worker count given
        num_workers = mp.cpu_count()  # use every CPU core

    with mp.Pool(processes=num_workers) as pool:  # start a pool of worker processes (closed automatically after the block)
        output = pool.map(analyze_structure, tasks, chunksize=chunksize)  # map preserves task order, so output[i] belongs to row i

    # all new column names: raw per-state metrics, then avg_ and std_ versions, then the error column
    metric_cols = list(_ANALYSIS_METRICS) + ['avg ' + n for n in _ANALYSIS_METRICS] + ['std ' + n for n in _ANALYSIS_METRICS] + ['analysis error']
    for col in metric_cols:  # build and attach one new column at a time
        values = np.empty(len(output), dtype=object)  # filled element by element so per-state arrays stay one per cell, even when they all share a length
        for i, results in enumerate(output):  # each worker's result dict, in row order
            values[i] = results[col]  # pick this column's value for row i
        analyzed_mainframe[col] = values  # positional assignment
        if col.startswith(('avg ', 'std ')):  # the averaged columns hold single numbers
            analyzed_mainframe[col] = analyzed_mainframe[col].astype(float)  # store them as real floats (sortable, plottable)

    failed = analyzed_mainframe['analysis error'] != ''  # boolean mask: True for rows where some metric failed
    if failed.any():  # at least one failure
        # report how many failed and show the first one (np.argmax on a boolean array finds the first True)
        print(f'analyze_dataset: {failed.sum()} of {len(analyzed_mainframe)} structures had a metric fail, e.g. row {np.argmax(failed.values)}: {analyzed_mainframe["analysis error"][failed].iloc[0]}')

    return analyzed_mainframe  # the analyzed rows with all new descriptor columns


# Work done by ONE worker process for ONE row (one simulated sequence) of the results table.
def analyze_structure(row):
    '''Worker for analyze_dataset(): computes every metric in _ANALYSIS_METRICS for each equilibrium state of
    one simulated structure, plus each metric's probability-weighted average and standard deviation.
    Takes only its own row (not the whole dataframe) so each task is cheap to send to a worker process.
    Inputs:
        row: dict of one row's (deserialized) values; needs 'shapes', 'final hinges', and 'probability'
    Outputs:
        results: dict mapping each new column name to its value. Each metric is computed independently, so if
                 one fails only that metric is NaN; 'analysis error' lists any failures ('' if none).
    '''
    results = {}  # new column name -> value for this row
    errors = []  # text descriptions of anything that failed
    try:  # rebuild the flat starting structure; if this fails, nothing else can be computed
        shapes = copy.deepcopy(row['shapes'])  # generate() normalizes shape types in place; keep the stored dict untouched
        # rebuild every geometry/bookkeeping array of the unfolded structure from its shapes dict
        hinge_vec, shape_arr, sequence, linelist, patch_arr, shapes, changed, hinges, shape_ind, changes_dict, patch_start_ind, patch_end_ind, magvec = generate(shapes)
        ordered_centers = np.array(row['final hinges'], dtype=float)  # (states x movable hinges) final hinge angles
        probs = np.array(row['probability'], dtype=float)  # probability of each equilibrium state
    except Exception as err:  # the structure itself couldn't be rebuilt, so no metric can be computed
        ordered_centers = None  # sentinel telling the loop below to skip every metric
        errors.append(f'generate: {type(err).__name__}: {err}')  # record the error type and message

    for name, metric_func in _ANALYSIS_METRICS.items():  # compute each descriptor in turn
        # start all three outputs as NaN (chained tuple assignment), so a failure leaves NaN behind
        results[name], results['avg ' + name], results['std ' + name] = np.nan, np.nan, np.nan
        if ordered_centers is None:  # structure couldn't be rebuilt
            continue  # leave this metric as NaN
        try:  # isolate failures: one broken metric doesn't stop the others
            # every metric function takes the same 8 arguments and returns one value per equilibrium state
            vec = metric_func(ordered_centers, patch_arr, shape_arr, hinge_vec, linelist, hinges, patch_start_ind, patch_end_ind)
            results[name] = vec  # per-state values (stored as an array in a single table cell)
            results['avg ' + name], results['std ' + name] = weighted_avg_and_std(vec, probs)  # probability-weighted mean and std
        except Exception as err:  # this metric crashed
            errors.append(f'{name}: {type(err).__name__}: {err}')  # record which metric and why

    results['analysis error'] = '; '.join(errors)  # all errors as one string ('' if everything worked)
    return results  # sent back to the main process


# ===========================================================================================================
# SHAPE DESCRIPTORS OF FOLDED STATES
# After clustering, each equilibrium fold is summarized by its hinge angles (one row of ordered_centers). The
# functions below rebuild the actual 2D geometry of each fold by rotating the flat starting chain hinge by
# hinge, then measure how compact it is: end-to-end distance and radius of gyration (Rg). Both are normalized
# by the flat (unfolded) value, so 1 = as extended as the flat chain and values near 0 = very compact.
# These scalar "descriptors" can be compared directly with the same quantities measured in experiment videos.
# ===========================================================================================================

# end_to_end: normalized distance between the two ends of the magnetic patch chain for every equilibrium fold.
def end_to_end(ordered_centers,patch_arr_init,shape_arr_init,hinge_vec_init,linelist,hinges,patch_start_ind,patch_end_ind):
    '''This function determines the end-to-end distance from the first point of the first patch to the last point of the last patch.
    Inputs:
        ordered_centers: The mxn numpy array containing the final hinge positions of the clustercenters where m is the number of equilibrium states and n is the number of hinges
                          This comes directly from cluster_stats
        patch_arr_init: the initial patch_arr for the sequence before any MC simulation
        shape_arr_init: the initial shape_arr for the sequence before any MC simulation
        hinge_vec_init: the initial vector containing hinges before any MC simulation
        linelist: the list containing the number of lines in each structure
        hinges: list of hinge locations (often called as hingenum)
        patch_start_ind: list of column indices in shape_arr where each magnetic patch starts (from generate())
        patch_end_ind: list of column indices in shape_arr where each magnetic patch ends (from generate())
    Outputs:
        e2e_vec: a vector of end-to-end distances for each equilibrium structure in ordered_centers
    '''
    #Initialize vector to hold end to end distance for each equilibrium structure. np.shape(arr)[0] is the number
    #of rows of ordered_centers (= number of equilibrium folds); np.zeros makes an array of that many zeros
    e2e_vec = np.zeros(np.shape(ordered_centers)[0])
    #Calculate the initial (flat) end-to-end distance. patch_arr[:,-1] means "all rows (x and y), last column",
    #i.e. the final patch point; the chain's first patch point sits at the origin (0,0), so the vector length
    #(np.linalg.norm = sqrt(x^2+y^2)) of that last point is the end-to-end distance
    e2e_init  = np.linalg.norm(patch_arr_init[:,-1])

    for i in range(np.shape(ordered_centers)[0]): #For each equilibrium structure (each cluster center)
        #Make deepcopies of relevant vectors/arrays. copy.deepcopy creates a fully independent copy, so rotating
        #the copy never alters the original flat chain, which must be reused as the start point for every fold
        hinge_vec = copy.deepcopy(hinge_vec_init) #working copy of all hinge angles
        patch_arr = copy.deepcopy(patch_arr_init) #working copy of magnetic patch coordinates
        shape_arr = copy.deepcopy(shape_arr_init) #working copy of shape edge coordinates
        #Rotate the hinges one hinge at a time
        for j in range(len(hinges)): #For every movable hinge in the final structure
            #The angle by which to rotate is the difference between the final angle and the current (initial) angle;
            #ordered_centers[i,j] is row i (this fold), column j (this hinge)
            angle = ordered_centers[i,j] - hinge_vec[hinges[j]]
            hingechoice = hinges[j] #Select the hinge to rotate (its index along the chain)
            #Rotate everything on one side of the chosen hinge about it (translate hinge to origin, rotate, translate
            #back), updating the patch and shape coordinates and the stored hinge angle to the final position
            patch_arr,shape_arr,hinge_vec = rotate_once(patch_arr,shape_arr,patch_start_ind,patch_end_ind,linelist,hinge_vec,hingechoice, hinges, angle)
        #the end to end distance is the distance from the origin (first patch point) to the last point in the array
        e2e_final = np.linalg.norm(patch_arr[:,-1])
        e2e = e2e_final/e2e_init #Normalize the final end-to-end distance to the initial (flat) end-to-end distance
        e2e_vec[i] = e2e #store that value in the vector at this fold's position

    return e2e_vec #one normalized end-to-end value per equilibrium fold


# delta_end_to_end: how much each fold has contracted, as 1 - (normalized end-to-end distance).
def delta_end_to_end(ordered_centers,patch_arr_init,shape_arr_init,hinge_vec_init,linelist,hinges,patch_start_ind,patch_end_ind):
    '''This function determines the change in (normalized) end-to-end distance relative to the unrotated reference structure.
    Inputs:
        ordered_centers: The mxn numpy array containing the final hinge positions of the clustercenters where m is the number of equilibrium states and n is the number of hinges
                          This comes directly from cluster_stats
        patch_arr_init: the initial patch_arr for the sequence before any MC simulation
        shape_arr_init: the initial shape_arr for the sequence before any MC simulation
        hinge_vec_init: the initial vector containing hinges before any MC simulation
        linelist: the list containing the number of lines in each structure
        hinges: list of hinge locations (often called as hingenum)
        patch_start_ind: list of column indices in shape_arr where each magnetic patch starts (from generate())
        patch_end_ind: list of column indices in shape_arr where each magnetic patch ends (from generate())
    Outputs:
        delta_e2e: a vector of change in end-to-end distances for each equilibrium structure in ordered_centers
    '''

    #The final end-to-end vector holds all values of the (normalized) end-to-end distance in the final state
    e2ef = end_to_end(ordered_centers,patch_arr_init,shape_arr_init,hinge_vec_init,linelist,hinges,patch_start_ind,patch_end_ind)

    #end_to_end() already normalizes by the unrotated reference distance, so that reference is exactly 1.
    #Subtracting a numpy array from a number works element by element; 0 = no change, larger = more contraction
    delta_e2e = 1-e2ef

    return delta_e2e #one contraction value per equilibrium fold


# find_Rg: radius of gyration (root-mean-square distance of points from their center) of each fold, treating the
# structure as an equally weighted cloud of the segment endpoints stored in shape_arr. Normalized by the flat Rg.
def find_Rg(ordered_centers,patch_arr_init,shape_arr_init,hinge_vec_init,linelist,hinges,patch_start_ind,patch_end_ind):
    '''calculate the actual 2D geometric radius of gyration of the structure. This is independent from mass of the structure
    #Inputs:
        ordered_centers: The mxn numpy array containing the final hinge positions of the clustercenters where m is the number of equilibrium states and n is the number of hinges
                         This comes directly from cluster_stats
        patch_arr_init: the initial patch_arr for the sequence before any MC simulation
        shape_arr_init: the initial shape_arr for the sequence before any MC simulation
        hinge_vec_init: the initial vector containing hinges before any MC simulation
        linelest: the list containing the number of lines in each structure
        hinges: list of hinge locations (often called as hingenum)
        patch_start_ind: list of column indices in shape_arr where each magnetic patch starts (from generate())
        patch_end_ind: list of column indices in shape_arr where each magnetic patch ends (from generate())
    #Outputs:
        #Rg_vec: a vector of radii of gyration for each equilibrium structure in ordered_centers
    '''

    #Initialize the vector to hold radii of gyration based on the number of equilibrium states in the structure
    Rg_vec = np.zeros(np.shape(ordered_centers)[0])
    #The 'total mass' is taken from the total number of edges (sum of linelist). Since this is a 2D geometric
    #calculation, the radius of gyration is weighted by number of points rather than physical weight
    #located at that point. (Note: shape_arr actually stores 2 endpoints per edge, i.e. 2*total_M points, so this
    #is a constant normalization factor; it cancels out when dividing by Rg_initial below.)
    total_M = np.sum(linelist)
    #x-coordinate of the 2D geometric center: shape_arr_init[0,:] is the whole first row (all x values);
    #sum them and divide by the number of columns (np.shape(arr)[1]) to get their mean
    COMx_init = np.sum(shape_arr_init[0,:])/np.shape(shape_arr_init)[1]
    #y-coordinate of the 2D geometric center: same idea using the second row (all y values)
    COMy_init = np.sum(shape_arr_init[1,:])/np.shape(shape_arr_init)[1]
    #np.array([[COMx_init],[COMy_init]]) is a 2x1 column; subtracting it from the 2xN array shifts every point
    #("broadcasting"), giving each point's offset from the center. norm(..., axis=0) takes the length of each
    #column, i.e. each point's distance from the center
    r_vec_init = np.linalg.norm(shape_arr_init - np.array([[COMx_init], [COMy_init]]), axis=0)
    #Rg = sqrt(sum of squared distances / mass) for the flat chain; used to normalize every folded Rg
    Rg_initial = np.sqrt(np.sum(np.square(r_vec_init))/total_M)

    for i in range(np.shape(ordered_centers)[0]): #For each equilibrium structure
        #Make copies of relevant vectors/arrays (.copy() gives an independent array so the flat originals survive)
        hinge_vec = hinge_vec_init.copy() #working hinge angles
        patch_arr = patch_arr_init.copy() #working patch coordinates
        shape_arr = shape_arr_init.copy() #working shape coordinates
        for j in range(len(hinges)): #For every movable hinge in the final structure
            #The angle by which to rotate is the difference between the final angle and the initial angle
            angle = ordered_centers[i,j] - hinge_vec[hinges[j]]
            hingechoice = hinges[j] #Select the hinge to rotate
            #Rotate the hinge to the final position (geometry of the chain is updated in place of the copies)
            patch_arr,shape_arr,hinge_vec = rotate_once(patch_arr, shape_arr, patch_start_ind, patch_end_ind, linelist, hinge_vec, hingechoice, hinges, angle)

        #The x-coordinate of the folded structure's geometric center: mean of all x-coordinates
        COMx = np.sum(shape_arr[0,:])/np.shape(shape_arr)[1]
        #The y-coordinate of the folded structure's geometric center: mean of all y-coordinates
        COMy = np.sum(shape_arr[1,:])/np.shape(shape_arr)[1]

        #subtract the center from every point in shape_arr and take each point's distance (column-wise norm)
        r_vec = np.linalg.norm(shape_arr - np.array([[COMx], [COMy]]), axis=0)
        #Sum of squared distances (moment of inertia) divided by the point count, square-rooted, gives Rg;
        #dividing by Rg_initial normalizes it so a flat chain gives 1 and a compact fold gives a smaller number
        Rg_vec[i] = np.sqrt(np.sum(np.square(r_vec))/total_M)/Rg_initial

    return Rg_vec #one normalized radius of gyration per equilibrium fold


# delta_Rg: compaction of each fold measured by the point-cloud Rg, as 1 - (normalized Rg).
def delta_Rg(ordered_centers,patch_arr_init,shape_arr_init,hinge_vec_init,linelist,hinges,patch_start_ind,patch_end_ind):
    '''Determine the change in the radius of gyration from the initial state of the structure to the each folded equilibrium state
    Inputs:
        ordered_centers: The mxn numpy array containing the final hinge positions of the clustercenters where m is the number of equilibrium states and n is the number of hinges
                         This comes directly from cluster_stats
        patch_arr_init: the initial patch_arr for the sequence before any MC simulation
        shape_arr_init: the initial shape_arr for the sequence before any MC simulation
        hinge_vec_init: the initial vector containing hinges before any MC simulation
        linelest: the list containing the number of lines in each structure
        hinges: list of hinge locations (often called as hingenum)
        patch_start_ind: list of column indices in shape_arr where each magnetic patch starts (from generate())
        patch_end_ind: list of column indices in shape_arr where each magnetic patch ends (from generate())
    Outputs:
        delta_Rg: a vector of change in radii of gyration for each equilibrium structure in ordered_centers
    '''

    #The final radius of gyration vector holds all values of the (normalized) radius of gyration in the final state
    Rgf = find_Rg(ordered_centers,patch_arr_init,shape_arr_init,hinge_vec_init,linelist,hinges,patch_start_ind,patch_end_ind)
    #find_Rg() already normalizes by the initial (unrotated) radius of gyration, so that reference is exactly 1
    delta_Rg_vec = 1-Rgf

    return delta_Rg_vec #one compaction value per fold


# find_Rg_area: like find_Rg, but with the physically realistic filled-plate mass model; normalized by flat Rg.
def find_Rg_area(ordered_centers,patch_arr_init,shape_arr_init,hinge_vec_init,linelist,hinges,patch_start_ind,patch_end_ind):
    '''calculate the radius of gyration of the structure using a physically realistic filled-lamina mass
    model: each shape is treated as a uniform-density 2D plate (mass proportional to its true polygon
    area) rather than an unweighted point cloud of its outline vertices, unlike find_Rg().
    #Inputs:
        ordered_centers: The mxn numpy array containing the final hinge positions of the clustercenters where m is the number of equilibrium states and n is the number of hinges
                         This comes directly from cluster_stats
        patch_arr_init: the initial patch_arr for the sequence before any MC simulation
        shape_arr_init: the initial shape_arr for the sequence before any MC simulation
        hinge_vec_init: the initial vector containing hinges before any MC simulation
        linelest: the list containing the number of lines in each structure
        hinges: list of hinge locations (often called as hingenum)
        patch_start_ind: list of column indices in shape_arr where each magnetic patch starts (from generate())
        patch_end_ind: list of column indices in shape_arr where each magnetic patch ends (from generate())
    #Outputs:
        #Rg_vec: a vector of radii of gyration (normalized by the initial, unrotated Rg) for each equilibrium structure in ordered_centers
    '''

    Rg_vec = np.zeros(np.shape(ordered_centers)[0]) #one slot per equilibrium fold
    #Rg of the flat starting chain, the normalization reference; "_" discards the unneeded total-area output
    Rg_initial, _ = _assembly_radius_of_gyration(shape_arr_init, linelist)

    for i in range(np.shape(ordered_centers)[0]): #For each equilibrium structure
        hinge_vec = hinge_vec_init.copy() #fresh copy of the flat hinge angles for this fold
        patch_arr = patch_arr_init.copy() #fresh copy of the flat patch coordinates
        shape_arr = shape_arr_init.copy() #fresh copy of the flat shape coordinates
        for j in range(len(hinges)): #For every movable hinge in the final structure
            #The angle by which to rotate is the difference between the final angle and the initial angle
            angle = ordered_centers[i,j] - hinge_vec[hinges[j]]
            hingechoice = hinges[j] #Select the hinge to rotate
            #Rotate the hinge to the final position
            patch_arr,shape_arr,hinge_vec = rotate_once(patch_arr, shape_arr, patch_start_ind, patch_end_ind, linelist, hinge_vec, hingechoice, hinges, angle)

        Rg, _ = _assembly_radius_of_gyration(shape_arr, linelist) #area-weighted Rg of the rebuilt folded geometry
        Rg_vec[i] = Rg/Rg_initial #normalize so the flat chain = 1, compact folds < 1

    return Rg_vec #normalized area-weighted Rg for each fold


# _assembly_radius_of_gyration: area-weighted Rg of the whole chain in its current (possibly folded) geometry.
def _assembly_radius_of_gyration(shape_arr, linelist):
    '''Computes the 2D radius of gyration of the whole assembly, treating every shape as a filled,
    uniform-areal-density 2D lamina (mass = shape area) rather than an unweighted point cloud, taken
    about the assembly's own area-weighted center of mass.
    Returns (Rg, total_mass) where total_mass is the summed area of all shapes.'''
    #Recover each shape's ordered corner list from the edge-segment storage in shape_arr (one (n,2) array per shape)
    polygons = _shape_polygon_vertices(shape_arr, linelist)
    areas = np.zeros(len(polygons)) #one area ("mass") per shape
    centroids = np.zeros((len(polygons), 2)) #one (x,y) centroid per shape, stored as rows of an (N,2) array
    #enumerate gives both the index i and the item verts while looping over the shapes
    for i, verts in enumerate(polygons):
        area, centroid = _polygon_area_and_centroid(verts) #shoelace area (signed) and centroid of this shape
        areas[i] = abs(area) #take abs() because the sign only reflects clockwise vs counter-clockwise corner order
        centroids[i] = centroid #store this shape's centroid in row i
    total_M = np.sum(areas) #total mass of the assembly = total area (uniform density)
    #areas[:,None] reshapes the length-N vector into an (N,1) column so it multiplies each centroid row by its area;
    #summing down the rows (axis=0) and dividing by total area gives the area-weighted center of mass
    COM = np.sum(centroids*areas[:,None], axis=0)/total_M #area-weighted center of mass of the whole assembly
    total_I = 0.0 #running total of the second moment of area of all shapes about the assembly COM
    for verts in polygons: #loop over each shape's corner list
        #parallel-axis handled directly by shifting each shape's own vertices to the assembly COM before integrating
        total_I += abs(_polygon_moment_about_point(verts, COM))
    Rg = np.sqrt(total_I/total_M) #Rg^2 = (second moment)/(mass), the definition of radius of gyration
    return Rg, total_M #return both the radius of gyration and the total area


# ===========================================================================================================
# AREA-WEIGHTED (FILLED-LAMINA) RADIUS OF GYRATION
# find_Rg above treats the structure as a cloud of outline points. Physically, each particle is a solid flat
# plate, so a more realistic Rg weights each shape by its area and integrates over its interior. The helpers
# below use the "shoelace" formulas, which compute area, centroid and second moment of a polygon directly from
# its ordered corner coordinates.
# ===========================================================================================================

# _polygon_moment_about_point: polar second moment of area (2D analogue of moment of inertia) of one polygon.
def _polygon_moment_about_point(verts, about_point):
    '''Polar second moment of area (integral of |r|^2 dA over the polygon's interior, uniform areal
    density = 1) about `about_point`, via the standard shoelace-based polygon moment formula.
    Shares the same winding-direction sign convention as _polygon_area_and_centroid's area, so its
    sign always matches that area's sign for a given polygon -- callers should take abs() of both.'''
    #Shift the (n,2) corner array so about_point becomes the origin (numpy subtracts the 2-vector from every row)
    v = verts - about_point
    x = v[:,0] #v[:,0] = every row, column 0 -> all x-coordinates of the corners
    y = v[:,1] #all y-coordinates of the corners
    #np.roll(x, -1) shifts the array left by one (wrapping around), so x1[k] is the NEXT corner's x;
    #pairing each corner with the next one walks along every edge of the polygon, including the closing edge
    x1 = np.roll(x, -1)
    y1 = np.roll(y, -1) #next corner's y-coordinate, same trick
    #2D cross product of consecutive corners = twice the signed area of the triangle (origin, corner k, corner k+1)
    cross = x*y1 - x1*y
    #Shoelace moment formula: sum over edges of cross*(Ixx+Iyy terms)/12 gives the integral of r^2 over the area
    return np.sum(cross*(x**2 + x*x1 + x1**2 + y**2 + y*y1 + y1**2))/12.0


# delta_Rg_area: compaction of each fold using the area-weighted Rg, as 1 - (normalized Rg).
def delta_Rg_area(ordered_centers,patch_arr_init,shape_arr_init,hinge_vec_init,linelist,hinges,patch_start_ind,patch_end_ind):
    '''Determine the change in the filled-lamina radius of gyration (find_Rg_area) from the initial state
    of the structure to each folded equilibrium state.
    Inputs:
        ordered_centers: The mxn numpy array containing the final hinge positions of the clustercenters where m is the number of equilibrium states and n is the number of hinges
                         This comes directly from cluster_stats
        patch_arr_init: the initial patch_arr for the sequence before any MC simulation
        shape_arr_init: the initial shape_arr for the sequence before any MC simulation
        hinge_vec_init: the initial vector containing hinges before any MC simulation
        linelest: the list containing the number of lines in each structure
        hinges: list of hinge locations (often called as hingenum)
        patch_start_ind: list of column indices in shape_arr where each magnetic patch starts (from generate())
        patch_end_ind: list of column indices in shape_arr where each magnetic patch ends (from generate())
    Outputs:
        delta_Rg: a vector of change in radii of gyration for each equilibrium structure in ordered_centers
    '''

    #Normalized area-weighted Rg of every equilibrium fold
    Rgf = find_Rg_area(ordered_centers,patch_arr_init,shape_arr_init,hinge_vec_init,linelist,hinges,patch_start_ind,patch_end_ind)
    #find_Rg_area() already normalizes by the initial (unrotated) radius of gyration, so that reference is exactly 1
    delta_Rg_vec = 1-Rgf

    return delta_Rg_vec #one compaction value per fold


# ---------------------------------------------------------------------------------------------------------
# find_symmetry_area: one of the per-state analysis metrics (see _ANALYSIS_METRICS near the end of this
# section). For each equilibrium state it (1) re-folds the flat starting structure hinge by hinge to that
# state's final angles, (2) carries a vertical "line of symmetry" along with the folding, and (3) scores the
# folded state by the IoU of its filled area with its own reflection across that line.
# ---------------------------------------------------------------------------------------------------------
def find_symmetry_area(ordered_centers,patch_arr_init,shape_arr_init,hinge_vec_init,linelist,hinges,patch_start_ind,patch_end_ind,plot=False):
    '''Gives every equilibrium fold of a chain a mirror-symmetry score between 0 and 1.

    A line of symmetry is placed through the middle of the flat chain and carried along as the chain is refolded
    to each equilibrium fold (translate_symmetry_to_origin / rotate_symmetry / translate_symmetry_back). The whole
    folded structure is then reflected across that line, and the score is the overlap of the structure with its
    mirror image: intersection area / union area (1 = perfectly mirror-symmetric, 0 = no overlap).
    Inputs:
        ordered_centers: (folds x junctions) hinge angles of each equilibrium fold (from cluster_stats())
        patch_arr_init, shape_arr_init, hinge_vec_init: the flat starting geometry
        linelist: number of edges of each particle
        hinges: movable hinge indices
        patch_start_ind, patch_end_ind: patch column indices (from generate())
        plot: True draws each fold, its reflection and the symmetry line
    Outputs:
        symmetryscore_vec: one score per equilibrium fold'''

    #Create an initial line of symmetry that will be rotated and translated with the structure to determine a final symmetry score
    # normcst = x-coordinate of the very last patch endpoint ([0, -1] = row 0 (x), last column), i.e. roughly the
    # total length of the flat chain. Dividing every coordinate by it makes the geometry dimensionless (length ~1).
    normcst = patch_arr_init[0,-1]
    # np.shape(ordered_centers)[0] = number of rows = number of equilibrium states; one score slot per state
    symmetryscore_vec = np.zeros(np.shape(ordered_centers)[0]) #Initialize symmetry score vector with length equal to the number of equilibrium states for the sequence
    max_y = 10 #Determine an initial value for the maximum in y. 10 works well (half-length of the symmetry line)
    # np.linspace(start, stop, num) returns num evenly spaced values: here [-10, 0, 10]
    symmetry_y_vec0 = np.linspace(-max_y,max_y,3)#Create a vector of 3 y-values -y_max,0, and +y_max
    # The line is stored like shape_arr: row 0 = x values, row 1 = y values, one column per point (3 points)
    symmetry_vec0 = np.zeros((2,3))#create a 2x3 vector of zeros. This will be the line of symmetry
    # [1,:] means "row 1, every column": fill the y-row with (-10, 0, 10)
    symmetry_vec0[1,:] = symmetry_y_vec0 #input the y-values (-10,0,10)
    # x-position of the vertical symmetry line in the FLAT (unfolded) chain, chosen at the middle shape (by count)
    symmetry_x = _initial_symmetry_x(shape_arr_init, linelist) # starting line of symmetry: through the middle PARTICLE (by count), see _initial_symmetry_x()
    # Assigning a single number to [0,:] "broadcasts" it: all 3 x-values become symmetry_x -> a vertical line
    symmetry_vec0[0,:] = symmetry_x #Place all x-value into the line of symmetry

    #Calculate symmetry for each equilibrium structure
    for i in range(np.shape(ordered_centers)[0]): #For every equilibrium structure (row i of ordered_centers)
        #make deepcopies of relevant vectors that will need to be reused
        # copy.deepcopy makes a fully independent copy, so folding state i never alters the flat starting
        # arrays (plain assignment would just create a second name for the SAME array in memory).
        hinge_vec = copy.deepcopy(hinge_vec_init)  # fresh hinge angles (all at their flat starting values)
        patch_arr = copy.deepcopy(patch_arr_init)/normcst  # fresh patch endpoints, rescaled to dimensionless units
        shape_arr = copy.deepcopy(shape_arr_init)/normcst  # fresh shape outlines, same rescaling
        sym_vec = copy.deepcopy(symmetry_vec0)/normcst  # fresh vertical symmetry line, same rescaling

        # Re-fold the flat structure one movable hinge at a time until it matches equilibrium state i
        for j in range(len(hinges)):#For each hinge with the ability to move
            # ordered_centers[i,j] = final angle of movable hinge j in state i; hinges[j] = that hinge's index
            # in hinge_vec. The rotation needed is final minus current angle (degrees; 180 = flat).
            angle = ordered_centers[i,j] - hinge_vec[hinges[j]] #The angle by which to rotate is the difference between the final angle and the initial angle
            hingechoice = hinges[j]#Select the hinge to rotate (hinge k joins shape k and shape k+1)

            # Rightmost x of the shape just LEFT of this hinge, measured in the flat starting structure.
            # `_, x_before = ...` unpacks the (x_min, x_max) tuple and discards x_min with the throwaway name `_`.
            _, x_before = _shape_block_x_extent(shape_arr_init, linelist, hingechoice) # rightmost x of the particle just LEFT of this hinge (scan all its points; convex squares do not store their rightmost point last)
            # Leftmost x of the shape just RIGHT of this hinge (keep x_min, discard x_max)
            x_after, _ = _shape_block_x_extent(shape_arr_init, linelist, hingechoice+1) # leftmost x of the particle just RIGHT of this hinge (again scanning all of its points)

            # rotate() swings every shape to the RIGHT of the hinge; the symmetry line must swing with them only
            # if it sits on the right-hand side of this hinge.
            if symmetry_vec0[0,1] > x_before: #If the line of symmetry comes after the chosen hinge
                movit = True #set movit boolean = True. This means that the line of symmetry will need to be moved
            else:  # line lies on (or left of) the left shape: it stays with the stationary part
                movit = False #set movit = False meaning that the line of symmetry will not be moved

            # If the line also lies before the right shape starts, it sits exactly in the hinge gap between the
            # two shapes; then it should bisect the fold, i.e. rotate by only half the hinge angle.
            if symmetry_vec0[0,1] < x_after: #If the line of symmetry is on the hinge (in the small gap between the hinge)
                halfit = True #set halfit boolean= True meaning that the rotation of the line of symmetry will be halved
            else:  # line lies inside a shape, not in a hinge gap
                halfit = False #set halfit= False meaning that the rotation will proceed normally

            # Shift the symmetry line by the same offset that brings this hinge to the origin (rotations are
            # done about the origin, so the pivot must be moved there first)
            sym_vec = translate_symmetry_to_origin(sym_vec,shape_arr,linelist,hingechoice) #Translate the symmetry line along with the rest of the structure. The line of symmetry does not move to the origin, it just moves with the
                                                                                    #rest of the structure
            # Shift the shapes and patches so the chosen hinge sits at the origin (the pivot for rotate())
            patch_arr, shape_arr = translate_to_origin(patch_arr,shape_arr,linelist,hingechoice) # move this hinge to the origin with the same reference point rotate() pivots about, so the symmetry line follows the structure exactly
            if movit == True: #If the line of symmetry needs to rotate
                sym_vec = rotate_symmetry(sym_vec,angle,halfit) #Rotate the line of symmetry appropriately (full or half angle)
            # Rotate all shapes/patches right of the hinge by `angle` about the origin and update hinge_vec
            patch_arr, shape_arr, hinge_vec = rotate(shape_arr, patch_start_ind, patch_end_ind, linelist, hinge_vec, hingechoice, hinges, angle) #Rotate the structure about that hinge

        # All hinges done: shift everything back to the standard reference frame
        sym_vec = translate_symmetry_back(sym_vec,patch_arr) #Translate the line of symmetry back with the rest of the structure
        patch_arr, shape_arr = translate_back(patch_arr,shape_arr) #Translate the rest of the structure back so that the leftmost point of the first cube is at the origin

        # .argsort() returns the column ORDER that would sort the x-row; indexing with it ([:, order]) reorders
        # all columns (both x and y rows together) so the points run left to right along the line
        sym_vec = sym_vec[:, sym_vec[0, :].argsort()] #sort the columns of sym_vec in order of increasing x value
        A,B,C = reflect_params(sym_vec) #Create reflection parameters (line Ax+By+C=0, A^2+B^2=1)

        structure = _structure_polygon(shape_arr, linelist) #Turn the folded structure's line segments into one filled shapely geometry
        mirrored = _reflect_polygon_across_line(structure, A, B, C) #Reflect that whole filled geometry across the line of symmetry
        symmetryscore_vec[i] = _iou_score(structure, mirrored) #Score by how much area overlaps with its own reflection, instead of point matching

        if plot: #Toggleable visualization: the structure and its reflection as overlapping filled regions, plus the line of symmetry
            plt.figure(figsize=(5,4))  # new figure window; figsize is (width, height) in inches
            _plot_shapely_geom(structure, color='tab:blue', alpha=0.4, label='structure')  # original, translucent blue
            _plot_shapely_geom(mirrored, color='tab:red', alpha=0.4, label='reflected structure')  # mirror, translucent red
            # plt.plot(xs, ys, 'g--') draws a green dashed line through the symmetry-line points
            plt.plot(sym_vec[0,:], sym_vec[1,:], 'g--', linewidth=2, label='line of symmetry')
            # gca() = "get current axes"; equal aspect makes 1 unit in x look as long as 1 unit in y (no distortion)
            plt.gca().set_aspect('equal', adjustable='box')
            plt.title(f'find_symmetry_area: state {i}, IoU={symmetryscore_vec[i]:.3f}')  # f-string; :.3f = 3 decimals
            plt.legend(fontsize=7, loc='best')  # legend built from the label= arguments; 'best' avoids covering data
            plt.show()  # display the figure

        gc.collect()  # force Python's garbage collector to free memory from this state's temporary geometries

    return symmetryscore_vec  # one IoU symmetry score per equilibrium state


# _initial_symmetry_x: x-position where the line of symmetry starts on the flat chain (middle shape or middle gap).
def _initial_symmetry_x(shape_arr_init, linelist):
    '''x-position of the starting line of symmetry of the flat chain, chosen by particle COUNT: the center of the
    middle particle for an odd number of particles, or the gap between the two middle particles for an even number.
    (Particles have different widths, so simply halving the total length would not land on the middle particle.)'''
    n_shapes = len(linelist) #number of shapes in the chain (one linelist entry per shape)
    if n_shapes % 2 == 1: #odd shape count (% is the remainder): the line starts at the center of the single middle shape
        mid_idx = n_shapes//2 #// is integer division; e.g. 5//2 = 2, the 0-based index of the middle shape
        x_min, x_max = _shape_block_x_extent(shape_arr_init, linelist, mid_idx) #left/right edges of the middle shape
        return (x_min+x_max)/2 #its horizontal center
    else: #even shape count: the line starts exactly between the two middle shapes
        left_idx = n_shapes//2 - 1 #index of the left one of the two middle shapes
        right_idx = n_shapes//2 #index of the right one
        _, x_left_edge = _shape_block_x_extent(shape_arr_init, linelist, left_idx) #right edge of the left middle shape
        x_right_edge, _ = _shape_block_x_extent(shape_arr_init, linelist, right_idx) #left edge of the right middle shape
        return (x_left_edge+x_right_edge)/2 #midpoint of the gap/hinge between them


# ===========================================================================================================
# SYMMETRY-LINE HELPERS
# find_symmetry_area() measures how mirror-symmetric a fold is. They draw
# a "line of symmetry" through the middle of the flat chain, then carry that line along as the chain folds
# (translating/rotating it exactly like the structure), and finally reflect one half of the fold across it to
# compare with the other half. The functions below are the building blocks for that.
# ===========================================================================================================

# _shape_block_x_extent: leftmost and rightmost x-coordinate of one shape in the flat starting chain.
def _shape_block_x_extent(shape_arr_init, linelist, shape_idx):
    '''Returns (x_min, x_max) of shape number `shape_idx`'s (0-indexed) own column block in shape_arr_init.
    Scans the actual points in that block rather than assuming any particular stored column is the
    leftmost/rightmost -- segment storage order varies by shape type (e.g. the 6-sided cs/cst/scst/tcss
    family loops back near its own start rather than ending at its rightmost edge), so this is the only
    reliable way to find a shape's true extent. Used by both the movit/halfit hinge-side check and
    _initial_symmetry_x below.'''
    #First column of this shape: every earlier shape uses 2 columns (start+end point) per edge, so add up their
    #edge counts and multiply by 2
    start = sum(linelist[k] for k in range(shape_idx))*2
    #One past the last column of this shape (same sum, now including this shape's own edges)
    end = sum(linelist[k] for k in range(shape_idx+1))*2
    block = shape_arr_init[0, start:end] #row 0 (x values), columns start..end-1 -> all x-coordinates of this shape
    return np.min(block), np.max(block) #smallest and largest x = the shape's left and right edges


# translate_symmetry_to_origin: shift the symmetry line by the same amount the structure is shifted when the
# chosen hinge is moved to the origin before a rotation (step 1 of translate -> rotate -> translate back).
def translate_symmetry_to_origin(sym_vec,shape_arr,linelist,hingechoice):
    '''This function is essential for find_symmetry_area to work. It moves the line of symmetry to the origin along with the rest of the structure so that it can be rotated
    Inputs:
        sym_vec: (array) the line of symmetry (xs,ys)
        shape_arr: (numpy array) the array containing the points of all shapes
        linelist: (list) contains the number of lines in each shape
        hingechoice: hinge about which the system is rotating
    Outputs:
        sym_vec: the symmetry vector moved with the rest of the structure'''

    #sym_vec = copy.deepcopy(sym_vec_init) #Create a deepcopy of the initial symmetry vector so as not to modify it
    #(Old, disabled line kept for reference: sym_vec is now modified in place instead of copied.)
    #Column index in shape_arr of the hinge point: the first point of the shape just after hinge `hingechoice`
    #(sum of edges of shapes 0..hingechoice, times 2 columns per edge).
    # Use exactly the same reference point as translate_to_origin(), so the symmetry line is shifted by the same
    # amount as the structure and stays attached to the true hinge.
    index = sum(linelist[i] for i in range(hingechoice+1))*2
    #the symmetry vector will have to be moved in both the x and y direction by the amount of the current x and y
    #components of the chosen hinge; built as a 2x1 column so it can be subtracted from every point of sym_vec
    xy_trans = np.array(([shape_arr[0,index]],[shape_arr[1,index]]))
    #subtract the x and y values from the symmetry line to move it with the rest of the structure
    #(-= modifies the array in place; the 2x1 column is broadcast across all of sym_vec's columns)
    sym_vec -= xy_trans

    return sym_vec #the shifted line of symmetry


# rotate_symmetry: rotate the symmetry line about the origin (where the active hinge now sits) -- step 2.
def rotate_symmetry(sym_vec, angle,halfit):
    '''This function rotates the line of symmetry with the rest of the structure as it folds. It is essential for fins_symmetry
    Inputs:
        sym_vec: (nummpy array) the line of symmetry to be rotated
        angle: The angle by which to rotate the line of symmetry
        halfit: boolean value determining if the angle of rotation needs to be halved (if the line of symmetry is in the middle of a hinge)
    #Outputs:
        sym_vec: rotated line of symmetry'''

    #sym_vec = copy.deepcopy(sym_vec_init) #Make a deepcopy of the symmetry line so as not to modify it (disabled)
    #If the symmetry line runs through the very hinge being bent, it must stay the bisector of that hinge,
    #so it only turns by half of the hinge's rotation
    if halfit == True:
        angle /= 2 #half the angle
    angle = angle*np.pi/180 #convert angle from degrees to radians (numpy's sin/cos expect radians)
    #Build the standard 2D counter-clockwise rotation matrix [[cos, -sin], [sin, cos]]
    rotation_matrix =np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    #np.matmul = matrix multiplication; (2x2) @ (2xN) rotates every point (column) of the line of symmetry at once
    sym_vec = np.matmul(rotation_matrix,sym_vec)

    return sym_vec #the rotated line of symmetry


# translate_symmetry_back: step 3, shift the line by the same amount the structure is shifted when it is moved
# back so that the first shape's first point sits at the origin again.
def translate_symmetry_back(sym_vec,shape_arr):
    '''This function is essential for find_symmetry_area to work. It moves the line of symmetry along with the rest of the structure. Note that the structure rotates such that the leftmost point of the first shape's patch
    is located at the origin
    Inputs:
        sym_vec: (numpy array) the line of symmetry (xs,ys)
        shape_arr: (numpy array) the array containing the points of all shapes
    Outputs:
        sym_vec: the symmetry vector moved with the rest of the structure'''

    #The amount by which to translate is just the current location of the leftmost point of the first shape
    #(column 0 of shape_arr), as a 2x1 column vector
    xy_trans = np.array(([shape_arr[0,0]],[shape_arr[1,0]]))
    sym_vec -= xy_trans #perform the translation on the line of symmetry (in place, broadcast over all its points)

    return sym_vec #line of symmetry in the same frame as the translated-back structure


# reflect_params: coefficients of the line Ax + By + C = 0 through the symmetry line, scaled so A^2 + B^2 = 1.
# With this normalization, the signed distance of a point (x,y) from the line is simply A*x + B*y + C, and its
# mirror image is (x,y) - 2*(A*x+B*y+C)*(A,B) -- exactly what is needed to reflect one half of a fold.
def reflect_params(sym_vec):
    '''This function creates parameters that allow points to be reflected across a line. Detail for how this is done can be found here https://stackoverflow.com/questions/8954326/how-to-calculate-the-mirror-point-along-a-line
    Inputs:
        sym_vec: nx2 array where n is the number of points. This is the line of symmetry
    Outputs:
        Anorm: y reflection parameter
        Bnorm: x reflection parameter
        Cnorm: x,y reflection parameter
    '''
    y1 = sym_vec[1,0] #y of the first point on the line (row 1 = y, column 0)
    y2 = sym_vec[1,2] #y of the third point (column 2), far enough along to define the line's direction
    x1 = sym_vec[0,0] #x of the first point (row 0 = x)
    x2 = sym_vec[0,2] #x of the third point
    A = y2 - y1 #coefficient A of Ax+By+C=0: the line's normal vector is (A, B) = (dy, -dx)
    B = -(x2 - x1) #coefficient B (minus the x-change along the line)
    C = -A * x1 - B * y1 #C chosen so that the first point satisfies A*x1 + B*y1 + C = 0
    M = np.sqrt(A**2 + B**2) #length of the normal vector (A, B)
    Anorm = A / M #normalized A
    Bnorm = B / M #normalized B
    Cnorm = C / M #normalized C (so A*x+B*y+C is now a true signed distance)

    return Anorm, Bnorm, Cnorm #the three normalized line coefficients


# _structure_polygon: merge all shapes of a (folded) structure into one shapely geometry covering its filled
# area, so areas of overlap between the original and reflected structures can be computed for symmetry scoring.
def _structure_polygon(shape_arr, linelist):
    '''Builds a single shapely geometry representing the whole folded structure's filled area, reusing
    the same polygonize/unary_union technique count_shapes()/check_overlap() already use to turn
    shape_arr's line segments into polygons.'''
    #shape_arr.T (transpose) turns the 2xN array into N rows of (x,y) points, the format shapely expects.
    #sp.LineString draws one path through all points; sp.unary_union splits it into separate non-overlapping
    #line pieces at every crossing; polygonize finds every closed loop in those pieces and returns them as
    #polygons; list(...) collects them
    polys = list(polygonize(sp.unary_union(sp.LineString(shape_arr.T))))
    return unary_union(polys) #merge all polygons into a single (multi)polygon covering the whole structure


# ---------------------------------------------------------------------------------------------------------
# SECTION OVERVIEW: area-based symmetry scoring of folded structures.
# After the MC simulation and clustering, each sequence has a few "equilibrium states" (cluster centers =
# typical sets of final hinge angles). The functions below rebuild each folded state, find its line of
# symmetry, mirror the whole filled structure across that line, and score how well the mirror image
# overlaps the original (1 = perfectly mirror-symmetric, 0 = no overlap at all).
# Geometry is handled with shapely (a 2D polygon library; imported here as `sp`) and plotted with matplotlib.
# ---------------------------------------------------------------------------------------------------------

# Helper: mirror an entire shapely shape across a straight line. Used by find_symmetry_area() below.
# The line is written as A*x + B*y + C = 0 (the "general form" of a line); (A, B) is its unit normal vector.
def _reflect_polygon_across_line(geom, A, B, C):
    '''Reflects a shapely geometry across the line Ax+By+C=0 (A,B assumed unit-normalized, as
    reflect_params() returns). Built as a single affine transform rather than reflecting individual
    points, so it applies to the whole filled shape at once:
        x' = x*(1-2A^2) - y*(2AB)   - 2AC
        y' = -x*(2AB)   + y*(1-2B^2) - 2BC
    which is the standard matrix form of point-reflection-across-a-line applied to every vertex of geom.'''
    # Entries of the 2x2 reflection matrix [[a, b], [d, e]] = I - 2*n*n^T, where n = (A, B) is the unit normal.
    a = 1 - 2*A*A  # top-left entry: how much x' depends on x
    b = -2*A*B  # top-right entry: how much x' depends on y
    d = -2*A*B  # bottom-left entry: how much y' depends on x (matrix is symmetric, so d == b)
    e = 1 - 2*B*B  # bottom-right entry: how much y' depends on y
    # Translation part: for a line that doesn't pass through the origin (C != 0), the mirror image is also shifted
    xoff = -2*A*C  # shift added to every x' coordinate
    yoff = -2*B*C  # shift added to every y' coordinate
    # shapely's affine_transform takes [a, b, d, e, xoff, yoff] and applies x'=a*x+b*y+xoff, y'=d*x+e*y+yoff
    # to every vertex at once, returning a new (mirrored) geometry; the original geom is not modified.
    return affine_transform(geom, [a, b, d, e, xoff, yoff])


# Helper: Intersection-over-Union ("IoU", also called the Jaccard index) of two filled shapes.
# IoU = (area covered by BOTH) / (area covered by EITHER). It is 1 for identical shapes, 0 for disjoint ones,
# and is the actual symmetry score: structure vs. its own mirror image.
def _iou_score(geom1, geom2):
    '''Intersection-over-union (Jaccard index) between two shapely geometries, in [0,1]. Used by
    find_symmetry_area() to score how much a structure's filled area overlaps with its own reflection.'''
    # An empty geometry has zero area, so the ratio would be meaningless (and could divide by zero)
    if geom1.is_empty or geom2.is_empty:
        return 0.0  # treat "nothing to compare" as zero symmetry
    # make_valid repairs polygons whose boundary crosses itself (shapely refuses set operations on those)
    geom1 = sp.make_valid(geom1)  # tightly folded structures can produce slightly self-intersecting polygons; make_valid repairs them (no change if already valid)
    geom2 = sp.make_valid(geom2)  # same repair for the mirrored geometry
    union_area = geom1.union(geom2).area  # .union() merges both shapes; .area is the total covered area (denominator)
    if union_area == 0:  # degenerate case (e.g. shapes with no area at all): avoid dividing by zero
        return 0.0  # no area -> report zero symmetry
    # .intersection() keeps only the region both shapes cover; dividing by the union gives IoU in [0, 1]
    return geom1.intersection(geom2).area/union_area


# Helper: draw a filled shapely shape onto the current matplotlib figure (only used for the optional plots).
def _plot_shapely_geom(geom, color, alpha, label=None):
    '''Fills a shapely Polygon/MultiPolygon on the current matplotlib axes; used by find_symmetry_area()'s
    toggleable plot=True output to show the structure and its reflection as overlapping filled regions.'''
    if geom.is_empty:  # nothing to draw
        return  # exit early without plotting
    # A MultiPolygon (several disconnected pieces) exposes its pieces via .geoms; a single Polygon does not,
    # so wrap it in a one-element list. Either way `polys` is a list we can loop over.
    polys = list(geom.geoms) if hasattr(geom, 'geoms') else [geom]
    first = True  # only the first piece gets a legend label, so the legend shows one entry per geometry
    for poly in polys:  # draw each separate polygon piece
        if not hasattr(poly, 'exterior'):  # skip non-polygon leftovers (e.g. stray lines/points from make_valid)
            continue  # go to the next piece
        x, y = poly.exterior.xy  # outer boundary of the polygon as two coordinate sequences (all x's, all y's)
        # plt.fill draws a filled polygon through those points; alpha (0-1) sets transparency so the structure
        # and its reflection can be seen overlapping (the overlap shows as a blended color)
        plt.fill(x, y, color=color, alpha=alpha, label=(label if first else None))
        first = False  # later pieces get label=None so they don't add duplicate legend entries


# ---------------------------------------------------------------------------------------------------------
# SECTION: batch analysis of simulation results. Each simulated sequence has several equilibrium states, each
# with a probability (how often the MC runs ended in that cluster). The code below computes shape
# "descriptors" (numbers summarizing a folded structure: end-to-end distance, radius of gyration, symmetry)
# for every state, plus their probability-weighted mean and spread, in parallel over many CPU cores.
# ---------------------------------------------------------------------------------------------------------

# Weighted statistics: states that occur more often (higher probability) count more in the mean/std.
def weighted_avg_and_std(values, weights):
    '''Returns the weighted average and weighted standard deviation of values. The weights are normalized
    internally, so they only need to be proportional (e.g. cluster probabilities that don't sum exactly to 1).
    Inputs:
        values: 1D array of values (e.g. one metric for each equilibrium state)
        weights: 1D array of weights the same length as values (e.g. each state's probability)
    Outputs:
        average: weighted mean
        std: weighted standard deviation
    '''
    average = np.average(values, weights=weights)  # sum(w*x)/sum(w)
    variance = np.average((values - average)**2, weights=weights)  # weighted mean of squared deviations
    return average, np.sqrt(variance)  # standard deviation = square root of the variance


# Per-state metric columns added by analyze_dataset(). Each one also gets an 'avg <name>' and 'std <name>'
# column holding its probability-weighted mean and standard deviation across that structure's equilibrium states.
# Dictionary: column name -> function that computes it. Every function has the same argument list, so they can
# all be called the same way in a loop.
_ANALYSIS_METRICS = {
    'e2e': end_to_end,                    # end-to-end distance, normalized to the unfolded structure
    'de2e': delta_end_to_end,             # 1 - e2e
    'Rg': find_Rg,                        # point-cloud radius of gyration, normalized to the unfolded structure
    'dRg': delta_Rg,                      # 1 - Rg
    'Rg area': find_Rg_area,              # filled-area radius of gyration, normalized to the unfolded structure
    'dRg area': delta_Rg_area,            # 1 - Rg area
    'symmetry': find_symmetry_area,       # IoU of the folded structure with its reflection across its line of symmetry
}


##################################################################################################################
# STAGE 9 -- PAIR ENERGIES WITH THE FINITE-STRIP MAGNET MODEL
##################################################################################################################
# A more detailed magnetic model used to explain WHY some particle pairs bind more strongly than others. Each patch
# is treated as a uniformly magnetized thin strip (length L, film thickness t, height h) whose two end faces carry
# magnetic "surface charge"; the energy is the Coulomb-like interaction of all those charged faces. pair_energy_table()
# computes the energy of every two-particle combination in the same-side (AA, hinged) and opposite-side (AB, shared
# patch) configurations, and can test how stable each pair is against a small rotation.
# plot_pair_stability_heatmap() draws the result as the pair-stability figure.
##################################################################################################################


# ============================================================================================================
# Finite-strip magnetostatics
# Each magnetic patch is a uniformly magnetized thin strip: length L along the patch, film thickness t in the
# plane (perpendicular to the patch, into its particle), and height h out of the plane. Uniform magnetization
# has no volume charge, so the strip's entire field comes from surface charge sigma = M·n on its two end faces:
# -q on the face where the magnetization enters (patch start) and +q where it leaves (patch end), each spread
# uniformly over a t x h rectangle, with q = Ms·t·h (the pole strength stored in _M_VAL_DICT). The energy is
# the Coulomb-like energy of all those face charges, U = k Σ_i<j q_i q_j <1/r>_ij + Σ_i U_self,i, k = µ0/4π.
# (Analogy: treat each patch end like a small charged plate in electrostatics; like poles repel, unlike attract,
# and the folded structure the MC finds is the arrangement that makes this total energy low.)
# ============================================================================================================

K_MU0_4PI = 1e-7  # µ0/4π (T·m/A), the prefactor k of the magnetic "Coulomb law" between poles


KT_298 = 1.380649e-23 * 298  # thermal energy at 298 K (J) = Boltzmann constant * T, for expressing energies in kT


# Gauss-Legendre quadrature: a numerical integration rule that evaluates the integrand at 8 special points (nodes)
# in [-1, 1] with matching weights. leggauss(8) returns (nodes, weights); computed once and reused.
_GL8 = np.polynomial.legendre.leggauss(8)


# Builds the full pair-energy table. "AA" = both shapes in the same orientation ('A'), joined flat at a hinge;
# "AB" = second shape flipped (orientation 'B'), which usually lets the two shapes share one magnetic patch
# (a rigid joint) and slide into each other by an "overlap" distance at that shared-dipole interface.
def pair_energy_table(shapeslist=('s', 't', 'k', 'cs30', 'cs45', 'cs75'), length=10, overlap=1.0, model='finite', a=0.5, inset=(10 - 9.3) / 2,
                      film_thickness=None, patch_height=None, max_overlap=3.0, stability_step=None,
                      moment_source='comsol', squid_moment=1.08e-13, patch_side='inside'):
    '''Computes the energy of every two-shape pair from shapeslist in both the AA (same orientation, hinged,
    flat at 180 degrees) and AB (opposite orientation) configurations, as one staircase-shaped table.

    Same-shape pairs (e.g. s-s) have both an AA and an AB value, so the two triangles cannot share one main
    diagonal. The table is therefore n x (n+1): row i holds AB energies in columns 0..i and AA energies in
    columns i+1..n. Column k is AB with shapeslist[k] and AA with shapeslist[k-1], and its label names both.
    AB pairs that share a dipole are overlapped by `overlap`; AB pairs that form a hinge instead cannot overlap,
    so their energy is computed flat with no overlap applied.
    Inputs:
        shapeslist: shape-type codes to pair with each other
        length: side length used for every shape
        overlap: overlap distance (µm) applied at each AB shared-dipole interface, or 'relax' (model='strip' only) to
                 let each AB pair slide along its shared edge to the overlap with the lowest energy, between 0 and
                 max_overlap. The relaxed overlap of each pair is stored in configs[(row, col)]['overlap'].
        model: 'strip' for strip_magnetic_energy() (exact uniformly magnetized strips; each particle keeps its own
               patch, so AB patches stack instead of merging), 'finite' for finite_charge_energy(), or 'point' for
               energy_math()
        a: charge radius (µm) passed to finite_charge_energy(); ignored when model='point'
        inset: distance (µm) each patch is shortened at both ends, applied to every configuration after any
               overlap. The default (10 - 9.3)/2 = 0.35 comes from the measured 9.3 µm dipole length on a 10 µm
               edge (the same numbers vary_overlap() uses). AA patch tips then sit about 2*inset apart instead of
               touching, while an AB merged patch keeps spanning the overlap. Use inset=0 for full-length patches.
        film_thickness, patch_height: magnetic film thickness t and out-of-plane height h (µm); required for model='strip'
        max_overlap: upper bound (µm) of the search when overlap='relax'
        stability_step: if given (degrees, model='strip' only), also test each pair's local stability: shape 2 is
               rotated rigidly by +stability_step and -stability_step about a pivot and the energy change per degree
               is recorded in configs[(row, col)]['stability'] (see pivot_stability()). The pivot is the hinge for
               AA pairs and for AB pairs that form a hinge, and the leftmost point of shape 2 (the one touching
               shape 1 when several tie) for AB pairs that share a dipole. See plot_pair_stability_heatmap().
        moment_source: where each patch's moment m (A·m^2) comes from; it is always divided by that patch's
               length L to give the pole strength q = m / L (A·m) used by every energy model:
               'comsol' (default): the per-patch moments in _PATCH_MOMENT_DICT, so q differs by shape and slot
               'squid': the single SQUID moment `squid_moment`, measured on a square's 10 µm patch, so every
                        patch of every shape gets the square's q = squid_moment / L_square
        squid_moment: the SQUID-measured moment (A·m^2) of one square patch; used only when moment_source='squid'
        patch_side: (model='strip' only) which side of the particle edge the magnetic film occupies: 'inside'
               (default, the original model: the film's thickness t lies inside the particle's footprint) or
               'outside' (the film sits on the particle's surface, extending t outward from the edge, as a deposited
               film really does). Used for the energies, the overlap relaxation and the stability test alike, and
               stored in configs[(row, col)]['patch_side'].
    Outputs:
        energy_df: n x (n+1) DataFrame of pair energies (J)
        configs: dict mapping (row, col) to that pair's shape_arr, linelist, patch_arr, config ('AA'/'AB'),
                 and hinged flag (used by the heatmap plots). With model='strip' each entry also holds 'overlap',
                 'strips', 'own_energy' (each particle's energy on its own, J), 'pull_apart' (J): the energy needed to
                 separate the two particles to infinity, (U_1 + U_2) - U_pair, positive when they attract (get it as a
                 table), the strip parameters, 'moment_source', and 'stability' when
                 stability_step is set.
        cannot_overlap: list of (first shape, second shape) AB pairs that hinge instead of sharing a dipole
    '''
    # Choose the pole strengths q = m / L the patches get for this call. generate() reads the module-level
    # _M_VAL_DICT for every patch, so it is swapped for the duration of the call and restored afterwards.
    global _M_VAL_DICT
    # Choose where the patch moments come from.
    if moment_source == 'comsol':
        q_dict = _pole_strengths_from_moments(_PATCH_MOMENT_DICT)  # each COMSOL moment divided by its own patch length
    # SQUID option: give every patch the pole strength of the SQUID-measured square patch.
    elif moment_source == 'squid':
        q_square = _pole_strengths_from_moments({'s': [squid_moment]})['s'][0]  # SQUID moment / square patch length
        q_dict = {code: [q_square] * len(slots) for code, slots in _PATCH_MOMENT_DICT.items()}  # same q on every patch
    else:
        # Any other value is a typo: stop with a clear message.
        raise ValueError(f"moment_source must be 'comsol' or 'squid', got {moment_source!r}")
    saved_m_vals = _M_VAL_DICT  # remember the module default so it is restored afterwards
    # Temporarily make generate() use these pole strengths (the original dictionary is restored at the end).
    _M_VAL_DICT = q_dict
    try:  # try/finally guarantees the module default is restored even if something below raises
        shapeslist = list(shapeslist)  # turn the tuple default into a list so it can be indexed/handled uniformly
        n = len(shapeslist)  # number of shape types = number of table rows
        # Column labels for the n+1 "staircase" columns: first is AB only, middle ones are AA (previous shape) and
        # AB (this shape) sharing one column, the last is AA only. List comprehension builds the middle labels.
        columnslist = [f'AB {shapeslist[0]}'] + [f'AA {shapeslist[k-1]} | AB {shapeslist[k]}' for k in range(1, n)] + [f'AA {shapeslist[-1]}']
        energy_arr = np.full((n, n + 1), np.nan)  # NaN = not filled / not applicable (np.full makes an array of one value)
        configs = {}  # will hold the geometry of every computed pair, keyed by its (row, col) table cell

        # Every cell of the staircase table: (row, col, configuration, first shape, second shape)
        #   AA (upper triangle incl. diagonal, shifted one column right): row shape then column shape, both A
        #   AB (lower triangle incl. diagonal): column shape (A) then row shape (B)
        # Two list comprehensions (double for-loops in one line) joined with +; the trailing \ continues the line.
        cells = [(i, j + 1, 'AA', shapeslist[i], shapeslist[j]) for i in range(n) for j in range(i, n)] + \
                [(i, j, 'AB', shapeslist[j], shapeslist[i]) for i in range(n) for j in range(i + 1)]

        relax = isinstance(overlap, str)  # True if overlap was given as text (only 'relax' is allowed)
        # Input validation: 'relax' needs the strip model, because the overlap is optimized on strip energies
        if relax and (overlap != 'relax' or model != 'strip'):
            raise ValueError("overlap must be a number, or 'relax' together with model='strip'")  # reject bad combination
        # The strip model needs the physical film dimensions to compute the magnetic charges
        if model == 'strip' and (film_thickness is None or patch_height is None):
            raise ValueError("model='strip' needs film_thickness and patch_height (µm)")  # reject missing parameters
        # Stability tests rotate shape 2 alone, which only makes sense if each particle keeps its own patches
        if stability_step is not None and model != 'strip':
            # reject: stability requires the strip model
            raise ValueError("stability_step needs model='strip': the other models merge AB patches across both particles, so shape 2 cannot be rotated on its own")

        if patch_side != 'inside' and model != 'strip':  # only the strip model gives the film a thickness
            # the 'outside' film placement only exists in the strip model
            raise ValueError("patch_side='outside' needs model='strip'")
        cannot_overlap = []  # AB pairs that end up joined by a hinge instead of a shared patch
        for i, col, config, shape_a, shape_b in cells:  # loop over every table cell, unpacking its 5-tuple
            # Build the shapes dict generate() expects: {name: [shape code, orientation 'A' or 'B', side length]}.
            # config[0] / config[1] are the first / second letters of 'AA' or 'AB' = the two orientations.
            shapes = {'shape 1': [shape_a, config[0], length], 'shape 2': [shape_b, config[1], length]}
            # generate() builds the flat two-shape structure and returns all its geometry/bookkeeping arrays
            # (hinge angles, outlines, patches, which hinges can move, interfaces where patches are shared, etc.)
            hinge_vec, shape_arr, sequence, linelist, patch_arr, shapes, changed, hingenum, shape_ind, changes_dict, ps, pe, magvec = generate(shapes)
            hinged = config == 'AB' and len(hingenum) > 0  # an AB pair that still has a movable hinge (no shared patch)
            # Number of shared-dipole "overlap interfaces" (places where two shapes share a patch and can overlap)
            n_interfaces = sum(len(v) for v in changes_dict.values())
            used_overlap = 0.0  # overlap actually applied to this pair (stays 0 for AA and hinged AB)
            if hinged:  # hinged pair: no shared-dipole interface to overlap
                cannot_overlap.append((shape_a, shape_b))  # record it so the caller knows this AB pair hinges
            elif config == 'AB':  # AB pair sharing a patch: apply the overlap at the interface
                if relax:  # find the overlap that minimizes the energy instead of using a fixed value
                    templates = _strip_templates(shapes)  # precompute per-shape strip geometry once (speeds up repeated calls)
                    # Energy as a function of overlap o. The default argument `base=(...)` freezes this iteration's
                    # arrays into the function (avoids the classic late-binding bug of closures inside loops).
                    def ab_energy(o, base=(shape_arr, patch_arr, linelist, shape_ind, ps, pe, changes_dict, shapes, templates, n_interfaces)):
                        sa, pa, ll, si, p_s, p_e, cd, shp, tmpl, n_int = base  # unpack the frozen arrays
                        sa, _ = vary_specific_overlap(sa, si, p_s, p_e, cd, [o] * n_int)  # slide shapes together by o at every interface
                        # energy of this overlapped geometry under the exact strip model (returned to the optimizer)
                        return strip_magnetic_energy(structure_strips(shp, sa, ll, inset=inset, templates=tmpl, patch_side=patch_side), film_thickness, patch_height)
                    # scipy's 1D bounded minimizer searches o in [0, max_overlap]; .x is the best overlap found
                    used_overlap = optimize.minimize_scalar(ab_energy, bounds=(0, max_overlap), method='bounded', options=dict(xatol=1e-3)).x
                else:  # fixed overlap supplied by the user
                    used_overlap = overlap  # use it directly
                # Actually move the shapes together by used_overlap at every interface (also updates the patches)
                shape_arr, patch_arr = vary_specific_overlap(shape_arr, shape_ind, ps, pe, changes_dict, [used_overlap] * n_interfaces)
            if model == 'strip':  # exact strip-energy model: each particle keeps its own magnetic strip(s)
                strips = structure_strips(shapes, shape_arr, linelist, inset=inset, patch_side=patch_side)  # one strip per patch per particle
                energy_arr[i, col] = strip_magnetic_energy(strips, film_thickness, patch_height)  # store energy (J) in the table
                # Save everything needed to redraw/inspect this pair later (heatmaps, stability plots)
                # each particle's energy on its own; their sum minus the pair energy = energy to pull them apart
                own = [strip_magnetic_energy([s_ for s_ in strips if s_['shape'] == k], film_thickness, patch_height) for k in (0, 1)]
                # Remember this pair's geometry and settings so the heatmap can draw it later.
                configs[(i, col)] = dict(shape_arr=shape_arr, linelist=linelist, patch_arr=strips_to_patch_arr(strips), config=config,
                                         hinged=hinged, overlap=used_overlap, strips=strips, own_energy=own,
                                         pull_apart=sum(own) - energy_arr[i, col], inset=inset,
                                         film_thickness=film_thickness, patch_height=patch_height, length=length,
                                         moment_source=moment_source, patch_side=patch_side)
                if stability_step is not None:  # optional local-stability test
                    if config == 'AA' or hinged:  # pairs joined by a hinge pivot about that hinge
                        # columns 0 .. 2*linelist[0]-1 belong to shape 1, so column 2*linelist[0] is shape 2's first point;
                        # .copy() so later edits to shape_arr don't change the stored pivot
                        pivot = shape_arr[:, 2 * linelist[0]].copy()  # the hinge: shape 2's first point, as translate_to_origin()/rotate_once() use
                        pivot_kind = 'hinge'  # label used in tables/plots
                    else:  # AB pair sharing a patch: no hinge, so pivot about the corner where the shapes touch
                        pivot = _contact_leftmost_point(shape_arr, linelist)  # contact corner of shape 2
                        pivot_kind = 'leftmost point of shape 2'  # label used in tables/plots
                    # rotate shape 2 by +/- stability_step degrees and measure the energy change per degree
                    stab = pivot_stability(shapes, shape_arr, linelist, pivot, film_thickness, patch_height, inset=inset,
                                           step=stability_step, patch_side=patch_side)
                    stab['pivot_kind'] = pivot_kind  # remember which kind of pivot was used
                    configs[(i, col)]['stability'] = stab  # attach the stability result to this cell
                continue  # strip model is done for this cell; skip the patch-based models below
            patch_arr = inset_patches(patch_arr, inset)  # (finite/point models) shorten patches to the real dipole length
            if model == 'finite':  # end charges treated as small blobs of radius a
                energy_arr[i, col] = finite_charge_energy(patch_arr, magvec, a)  # store energy in the table
            elif model == 'point':  # the original point-charge dipole model used inside the MC simulation
                # initialize_energy returns several helper matrices; the * unpacks that tuple into separate arguments
                energy_arr[i, col] = energy_math(patch_arr, *initialize_energy(magvec))
            else:  # unknown model name
                raise ValueError(f"model must be 'strip', 'finite' or 'point', got {model!r}")  # !r shows the value with quotes
            # Save the geometry for later plotting
            configs[(i, col)] = dict(shape_arr=shape_arr, linelist=linelist, patch_arr=patch_arr, config=config, hinged=hinged)

        # Wrap the numpy table in a pandas DataFrame with readable row (shape) and column (AA/AB) labels
        energy_df = pd.DataFrame(energy_arr, index=shapeslist, columns=columnslist)
        return energy_df, configs, cannot_overlap  # table, per-cell geometry, list of hinged AB pairs
    finally:
        _M_VAL_DICT = saved_m_vals  # restore the module default


# Helper: precompute each particle's geometry on its own (template) so structure_strips() can just move copies
# into place, instead of calling generate() again for every hinge angle.
def _strip_templates(shapes):
    '''One-time geometry for structure_strips(): each shape generated alone (generate() never merges patches
    within a single shape), with its shape outline, patch endpoints, pole strengths, and centroid.'''
    templates = []  # one dict per particle, in the same order as the shapes dict
    for key in shapes:  # keys like 'shape 1', 'shape 2', ...
        code, orientation, side = shapes[key]  # e.g. ('s', 'A', 10): shape code, patch orientation, side (µm)
        out = generate({'shape 1': [code, orientation, side]})  # build that particle alone
        shape_arr, patch_arr, magvec = out[1], out[4], out[12]  # outline edges, patch endpoints, patch values
        # Store outline, patches, pole strength per patch (every other magvec entry, as floats), and the centroid
        # (mean of all outline points, axis=1 averages across columns -> one x, y point) used to tell "inside".
        templates.append(dict(shape_arr=shape_arr, patch_arr=patch_arr, q=np.asarray(magvec[0::2], dtype=float),
                              centroid=shape_arr.mean(axis=1)))
    return templates  # list of per-particle geometry dicts


# ------------------------------------------------------------------------------------------------------------
# PIPELINE ROLE: the physical magnetic energy of a configuration. Lower energy = more favourable fold. Used by
# pair_energy_table() / pivot_stability() to compare how strongly particle pairs bind.
# ------------------------------------------------------------------------------------------------------------
def strip_magnetic_energy(strips, film_thickness, patch_height, return_parts=False):
    '''Magnetostatic energy (J) of a set of uniformly magnetized strips, from the exact charge on their end faces.
    Each strip contributes -q on its start face and +q on its end face; each face is a t x h rectangle standing
    on the strip's end, extending a film thickness t into the particle (or outward from its edge, for strips built
    with structure_strips(..., patch_side='outside')) and h out of the plane.
        U = Σ_faces k q_i^2 I(t,h) / (2 t^2 h^2)  +  Σ_{i<j} k q_i q_j <1/r>_ij
    Inputs:
        strips: output of structure_strips()
        film_thickness: t, magnetic film thickness (µm)
        patch_height: h, out-of-plane height of the magnetic film (µm)
        return_parts: if True, also return the self and interaction parts separately
    Outputs:
        U (J), or (U, U_self, U_interaction) if return_parts
    '''
    t, h = film_thickness * 1e-6, patch_height * 1e-6  # convert µm -> m for SI energies
    P, N, Q = [], [], []  # per face: position (m), inward direction, signed pole strength (A·m)
    for s in strips:  # every strip has two charged end faces
        # Start face carries -q (magnetization enters), end face carries +q (magnetization leaves).
        for point, sign in ((s['start'], -1.0), (s['end'], 1.0)):
            P.append(np.asarray(point, dtype=float) * 1e-6)  # face location in metres
            # face extends from P along N by thickness t: into the particle, or outward if patch_side='outside'
            N.append(np.asarray(s.get('face_dir', s['inward']), dtype=float))
            Q.append(sign * s['q'])  # signed charge on this face
    Q = np.array(Q)  # list -> numpy array so we can square/sum it in one go
    # Self-energy of every face: same rectangle size for all, so it is k * Σ q^2 * (rectangle integral) / (2 t^2 h^2).
    U_self = K_MU0_4PI * np.sum(Q**2) * _rect_self_integral(t, h) / (2 * t**2 * h**2)
    U_int = 0.0  # interaction energy accumulator
    for i in range(len(Q)):  # every face i...
        for j in range(i + 1, len(Q)):  # ...paired with every later face j (each pair counted once)
            # Coulomb-like pair energy k q_i q_j <1/r>; opposite signs (N-S) give negative (attractive) energy.
            U_int += K_MU0_4PI * Q[i] * Q[j] * _face_pair_average(P[i], N[i], P[j], N[j], t, h)
    U = U_self + U_int  # total magnetostatic energy (J)
    # Conditional expression: return the 3-tuple if parts were requested, otherwise just the total.
    return (U, U_self, U_int) if return_parts else U


# Helper: exact self-interaction integral of a uniformly charged rectangle (one patch end face, t x h). This is the
# energy a pole has with itself; it is a constant per face but needed so the absolute energy is correct.
def _rect_self_integral(a, b):
    '''Exact ∫∫ dA dA' / |r - r'| over one a x b rectangle with itself. The self-energy of charge q spread
    uniformly over that rectangle is k q^2 * this / (2 a^2 b^2).'''
    d = np.sqrt(a * a + b * b)  # length of the rectangle's diagonal
    # Known analytic formula for the rectangle's self-"potential" integral, built from its sides and diagonal.
    return (2 / 3) * (a**3 + b**3 - d**3) + 2 * a * b * b * np.arcsinh(a / b) + 2 * a * a * b * np.arcsinh(b / a)


# Core numerical routine: the average 1/r between two face rectangles (two patch ends). This is the
# interaction term <1/r>_ij in the strip energy, evaluated for every pair of poles in the structure.
def _face_pair_average(P1, n1, P2, n2, t, h):
    '''<1/r> between two uniformly charged vertical face rectangles (in-plane segments P + s*n, s in [0, t], both
    spanning heights 0..h), i.e. (1/t^2) ∫∫ _face_kernel(|r1(s1) - r2(s2)|) ds1 ds2. Gauss-Legendre throughout:
    8 points per face when the faces are more than 2t apart, 4 sub-intervals each when closer, and intervals graded
    toward the closest points when they touch or cross (the integrand's log singularity). Adaptive quadrature is used
    only for two parallel faces lying on top of each other, where the singularity runs along a whole line.'''
    # Find how close the two faces' in-plane footprints get (each face is a segment of length t along n).
    s_star, u_star, gap = _closest_params(P1, n1 * t, P2, n2 * t)
    # Far apart (more than two face widths): the integrand is smooth, one 8-point interval per face is plenty.
    if gap > 2 * t:
        e1 = e2 = np.array([0.0, t])  # single interval [0, t] for both faces
    # Moderately close: split each face into 4 equal sub-intervals (5 edges) for extra accuracy.
    elif gap > 0.02 * t:
        e1 = e2 = np.linspace(0, t, 5)  # np.linspace(0, t, 5) -> 5 evenly spaced edges from 0 to t
    # Touching or crossing faces: the kernel is (log-)singular at the contact point.
    else:
        # Are the two faces parallel? (2D cross product of their directions ~ 0.)
        parallel = abs(n1[0] * n2[1] - n1[1] * n2[0]) < 1e-9
        # Parallel AND on the same line (P2 - P1 has no component along the perpendicular [-n1y, n1x]): the faces
        # overlap along a segment, so the singularity is along a whole line and fixed rules struggle.
        if parallel and abs(np.dot(P2 - P1, np.array([-n1[1], n1[0]]))) < 1e-9 * t:  # same line: overlap along a segment
            # lambda defines a small anonymous function: the kernel at positions s1 on face 1 and s2 on face 2.
            f = lambda s2, s1: _face_kernel(np.linalg.norm(P1 + s1 * n1 - P2 - s2 * n2), h)
            # scipy's dblquad integrates adaptively over s1, s2 in [0, t]; [0] keeps the value (drops error est.);
            # dividing by t^2 turns the integral into an average.
            return integrate.dblquad(f, 0, t, 0, t, epsabs=0, epsrel=1e-6)[0] / t**2
        # Otherwise grade the sub-intervals toward the closest points on each face (s_star, u_star are 0..1 fractions).
        e1, e2 = _graded_edges(t, s_star * t), _graded_edges(t, u_star * t)
    s1, w1 = _gl_nodes(e1)  # quadrature positions/weights along face 1
    s2, w2 = _gl_nodes(e2)  # quadrature positions/weights along face 2
    # 2D coordinates of all face-1 nodes: P1[:, None] makes a 2x1 column; np.outer(n1, s1) is 2 x len(s1); adding
    # them (broadcasting) gives a 2 x len(s1) array of points.
    A = P1[:, None] + np.outer(n1, s1)
    B = P2[:, None] + np.outer(n2, s2)  # same for face 2
    # All pairwise distances at once: A[:, :, None] - B[:, None, :] has shape 2 x n1 x n2 (every node pair), and
    # the norm over axis 0 (the x/y axis) gives an n1 x n2 distance matrix.
    rho = np.linalg.norm(A[:, :, None] - B[:, None, :], axis=0)
    # Weighted double sum = double integral; w1[:, None] * w2[None, :] is the matrix of weight products. Divide by
    # t^2 to average over both faces' widths.
    return (w1[:, None] * w2[None, :] * _face_kernel(rho, h)).sum() / t**2


# Helper: closest approach between two 2D line segments. Used to decide how carefully to integrate between two
# faces -- faces that nearly touch need more quadrature points near the touching spot.
def _closest_params(P1, D1, P2, D2):
    '''Parameters (s, u) in [0, 1] of the closest points between segments P1 + s*D1 and P2 + u*D2 in the plane,
    and the distance between them.'''
    # 2D cross product (z-component) of the two direction vectors; zero means the segments are parallel.
    cross = D1[0] * D2[1] - D1[1] * D2[0]
    diff = P2 - P1  # vector from the start of segment 1 to the start of segment 2
    # Treat as non-parallel only if |cross| is not negligible relative to the segment lengths (scale-aware test).
    if abs(cross) > 1e-15 * np.linalg.norm(D1) * np.linalg.norm(D2):  # non-parallel: an interior crossing is closest
        # Solve P1 + s*D1 = P2 + u*D2 for s (Cramer's rule with the 2D cross product).
        s = (diff[0] * D2[1] - diff[1] * D2[0]) / cross
        # ...and for u, the position along segment 2 of the infinite lines' intersection.
        u = (diff[0] * D1[1] - diff[1] * D1[0]) / cross
        # If the intersection lies within both segments (0..1), the segments actually cross: distance 0.
        if 0 <= s <= 1 and 0 <= u <= 1:
            return s, u, 0.0  # crossing point parameters and zero gap
    candidates = []  # otherwise the closest pair involves an endpoint of one segment
    # Try both endpoints of segment 1 (s = 0 and s = 1) against segment 2.
    for s_end in (0.0, 1.0):
        X = P1 + s_end * D1  # the endpoint itself
        # Project X onto segment 2's line (dot product / squared length) and clamp to [0, 1] with np.clip so the
        # foot of the perpendicular stays on the segment.
        u = np.clip(np.dot(X - P2, D2) / np.dot(D2, D2), 0, 1)
        # Store (distance, s, u) so min() below compares by distance first.
        candidates.append((np.linalg.norm(X - (P2 + u * D2)), s_end, u))
    # Same thing with the endpoints of segment 2 projected onto segment 1.
    for u_end in (0.0, 1.0):
        X = P2 + u_end * D2  # endpoint of segment 2
        s_ = np.clip(np.dot(X - P1, D1) / np.dot(D1, D1), 0, 1)  # clamped projection onto segment 1
        candidates.append((np.linalg.norm(X - (P1 + s_ * D1)), s_, u_end))  # (distance, s, u)
    # min() of tuples compares the first element (distance) -> the closest of the four candidates.
    d, s, u = min(candidates)
    return s, u, d  # parameters of the closest points and the gap between them


# Helper: the averaged inverse distance between two vertical lines of charge (the out-of-plane height of a face).
# Integrating over the height analytically turns a 3D problem into a 2D one in the plane.
def _face_kernel(rho, h):
    '''<1/r> between two vertical line charges of height h whose in-plane separation is rho, averaged over
    both heights: (1/h^2) ∫0^h∫0^h dz dz' / sqrt(rho^2 + (z - z')^2) = (2/h^2)[h asinh(h/rho) - sqrt(h^2 + rho^2) + rho].
    Tends to 1/rho for rho >> h and grows only logarithmically as rho -> 0. Same length units in and 1/length out.'''
    # np.maximum works element-wise on arrays: replace any separation smaller than a tiny floor by that floor, so
    # h/rho never divides by zero when two points coincide (the true integral stays finite there anyway).
    rho = np.maximum(rho, 1e-12 * h)
    # Closed-form result of the double height integral (see docstring); works on whole arrays of rho at once.
    return (2 / h**2) * (h * np.arcsinh(h / rho) - np.sqrt(h**2 + rho**2) + rho)


# Helper: build sub-interval boundaries that crowd toward the point s_star, where touching faces make the kernel
# blow up (logarithmically). Small intervals there keep the quadrature accurate.
def _graded_edges(t, s_star, levels=10):
    '''Interval edges on [0, t] refined geometrically toward s_star, where the integrand is (mildly) singular.'''
    pts = [0.0, t, s_star]  # always include both ends of the face and the singular point itself
    # Go left of s_star (sign -1, distance available = s_star) and right of it (sign +1, distance t - s_star).
    for side_len, sign in ((s_star, -1), (t - s_star, 1)):
        # Add points at distances side_len * 1, 1/2, 1/4, ... from s_star: a geometric grading.
        pts += [s_star + sign * side_len * 0.5**k for k in range(levels)]
    # Clip to [0, t] and np.unique both sorts and removes duplicate edges (e.g. when s_star is at an end).
    return np.unique(np.clip(pts, 0, t))


# Helper: map the 8-point rule onto many sub-intervals so a long or tricky integral is split into pieces.
def _gl_nodes(edges):
    '''8-point Gauss-Legendre nodes and weights on each interval between consecutive edges.'''
    x, w = _GL8  # standard nodes x in [-1, 1] and weights w
    # For each interval [a, b] (edges[:-1] are the left ends, edges[1:] the right ends), linearly rescale the
    # nodes from [-1, 1] into [a, b]; np.concatenate joins all intervals' nodes into one flat array.
    nodes = np.concatenate([(a + b) / 2 + (b - a) / 2 * x for a, b in zip(edges[:-1], edges[1:])])
    # Weights must be scaled by the interval half-width (the Jacobian of that rescaling).
    weights = np.concatenate([(b - a) / 2 * w for a, b in zip(edges[:-1], edges[1:])])
    return nodes, weights  # integral ≈ sum(weights * f(nodes))


# ------------------------------------------------------------------------------------------------------------
# PIPELINE ROLE: converts a (possibly folded) structure into a list of individual magnetic strips with their
# current positions, pole strengths and inward directions -- the input to strip_magnetic_energy() and
# the pair-energy tables. Works for any configuration the MC / hinge rotation has produced.
# ------------------------------------------------------------------------------------------------------------
def structure_strips(shapes, shape_arr, linelist, inset=0.0, templates=None, patch_side='inside'):
    '''Splits a structure into one strip per magnetic patch per particle -- never merged across particles, unlike
    generate()'s patch_arr -- placed wherever shape_arr has put each particle (after overlap, folding, etc.).
    Each particle's single-shape geometry is moved rigidly onto its block of shape_arr (rotation + translation
    found from its first edge, then checked against every vertex).
    Inputs:
        shapes: the (normalized) shapes dict returned by generate()
        shape_arr, linelist: the structure's current geometry, as from generate()/vary_specific_overlap()/rotate_once()
        inset: distance (µm) each strip is shortened at both ends (see inset_patches())
        templates: optional output of _strip_templates(shapes), to skip regenerating shapes on repeated calls
        patch_side: which side of the particle edge the magnetic film occupies, i.e. which way its end faces extend
               by the film thickness t in strip_magnetic_energy():
               'inside' (default, the original model): from the edge into the particle's footprint
               'outside': from the edge outward, as a film deposited on the particle's surface really sits
    Outputs:
        strips: list of dicts, one per patch: 'start', 'end' (µm, magnetization runs start -> end), 'q' (pole
                strength, A·m), 'inward' (unit in-plane normal pointing into the particle), 'face_dir' (unit
                in-plane direction the end faces extend along: 'inward' for patch_side='inside', -'inward' for
                'outside'), 'shape' (particle index)
    '''
    if patch_side not in ('inside', 'outside'):  # reject anything else
        # any other value is a typo: stop with a clear message
        raise ValueError(f"patch_side must be 'inside' or 'outside', got {patch_side!r}")
    face_sign = 1.0 if patch_side == 'inside' else -1.0  # +inward = film inside the particle, -inward = on its surface
    if templates is None:  # caller did not pass precomputed templates
        templates = _strip_templates(shapes)  # build them now (slower; pass templates in loops to avoid this)
    strips = []  # output list, one dict per magnetic strip
    col = 0  # running column index into shape_arr where the current particle's edges begin
    # enumerate gives (particle index k, its template dict).
    for k, tmpl in enumerate(templates):
        # Each edge is 2 columns (start, end), so particle k occupies 2*linelist[k] columns; arr[:, a:b] takes all
        # rows (x and y) of columns a..b-1 -> this particle's current outline.
        block = shape_arr[:, col:col + 2 * linelist[k]]
        col += 2 * linelist[k]  # advance to the next particle's first column
        src = tmpl['shape_arr']  # the same particle in its original, unfolded placement
        # Direction of the first edge in the template (v_src) and in the current structure (v_dst).
        v_src, v_dst = src[:, 1] - src[:, 0], block[:, 1] - block[:, 0]
        # Rotation angle between them: arctan2(y, x) gives each vector's angle; the difference is the rotation.
        theta = np.arctan2(v_dst[1], v_dst[0]) - np.arctan2(v_src[1], v_src[0])
        # Standard 2x2 rotation matrix for angle theta.
        R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        # Translation that carries the rotated first template vertex onto the current first vertex
        # (`@` is matrix multiplication, same as np.matmul).
        shift = block[:, 0] - R @ src[:, 0]
        # Sanity check: rotating+shifting ALL template points must reproduce the current outline (np.allclose
        # compares within a tolerance); shift[:, None] makes it a column so it adds to every column.
        if not np.allclose(R @ src + shift[:, None], block, atol=1e-6):
            # If not, the particle was distorted or columns are misaligned -- stop rather than give wrong energies.
            raise ValueError(f'shape {k + 1} in shape_arr is not a rigid copy of its single-shape geometry')
        # Shorten the template patches by `inset` at both ends, then move them with the same rigid transform.
        patches = R @ inset_patches(tmpl['patch_arr'], inset) + shift[:, None]
        centroid = R @ tmpl['centroid'] + shift  # where the particle's centre now is
        # One strip per patch: patches has 2 columns per patch, so // 2 (integer division) gives the count.
        for p in range(patches.shape[1] // 2):
            start, end = patches[:, 2 * p], patches[:, 2 * p + 1]  # endpoints (magnetization points start -> end)
            along = (end - start) / np.linalg.norm(end - start)  # unit vector along the strip
            normal = np.array([-along[1], along[0]])  # perpendicular unit vector (rotate `along` by +90°)
            # If the normal points away from the centroid (negative dot product with centre-minus-midpoint)...
            if np.dot(centroid - (start + end) / 2, normal) < 0:
                normal = -normal  # point into the particle
            # Record the strip: geometry, pole strength of this patch, inward normal (the face's thickness
            # direction), and which particle it belongs to.
            strips.append(dict(start=start, end=end, q=tmpl['q'][p], inward=normal, face_dir=face_sign * normal, shape=k))
    return strips  # list of strip dicts for the whole structure


# ---------------------------------------------------------------------------------------------------------
# SECTION: two-shape "pair energy" tables. These functions build every possible pair of shapes, compute the
# magnetic energy of each pair in the AA and AB arrangements, and optionally test whether each pair is a
# local energy minimum (stable) against a small rotation. They help explain which neighbor combinations the
# MC simulation (and the experiments) favor.
# ---------------------------------------------------------------------------------------------------------

# Helper: shorten every magnetic patch at both ends. Physically, the deposited magnetic strip (dipole) is a bit
# shorter than the particle edge it sits on, so neighboring patches don't actually touch tip-to-tip at a hinge.
def inset_patches(patch_arr, inset):
    '''Shortens every magnetic patch by `inset` at each end, moving both endpoints inward along the patch.
    Represents the real magnetic dipole being shorter than the shape edge it sits on, so patches of neighboring
    shapes no longer touch tip to tip at a hinge.
    Inputs:
        patch_arr: 2x(2m) array of patch start/end points (from generate() or vary_specific_overlap())
        inset: distance (µm) to remove from each end of every patch; 0 returns an unchanged copy
    Outputs:
        patch_arr: the shortened 2x(2m) patch array
    '''
    # Make a float copy so the caller's array is never modified (copy=True) and fractional shifts are allowed
    patch_arr = np.array(patch_arr, dtype=float, copy=True)
    # Columns come in pairs (start, end) per patch, so step through column indices 0, 2, 4, ... (step of 2)
    for c in range(0, patch_arr.shape[1], 2):
        # [:, c] = both rows (x and y) of column c, i.e. one 2D point. end - start = vector along the patch.
        direction = patch_arr[:, c+1] - patch_arr[:, c]
        length = np.linalg.norm(direction)  # np.linalg.norm = Euclidean length sqrt(dx^2 + dy^2) of the patch
        if inset * 2 >= length:  # trimming both ends would make the patch vanish or flip direction
            raise ValueError(f'inset {inset} is too large for a patch of length {length:.3g}')  # stop with a clear message
        unit = direction / length  # unit vector (length 1) pointing from patch start to patch end
        patch_arr[:, c] += unit * inset  # move the start point forward along the patch by `inset`
        patch_arr[:, c+1] -= unit * inset  # move the end point backward along the patch by `inset`
    return patch_arr  # the shortened patches


# Helper for plotting: pack the strips back into generate()-style patch array form.
def strips_to_patch_arr(strips):
    '''2x(2m) patch array (start, end per strip) for plotting strips with shapeplots(mag_vecs=...).'''
    # np.column_stack glues 1D vectors as columns: inner call makes a 2x2 [start | end] per strip, outer call
    # joins all strips side by side into one 2 x (2m) array.
    return np.column_stack([np.column_stack((s['start'], s['end'])) for s in strips])


# Helper: choose the pivot for the stability test of an AB pair that shares a patch -- the corner of shape 2
# that touches shape 1 (rotating about that contact point is the physically natural way for it to tip).
def _contact_leftmost_point(shape_arr, linelist, tol=1e-6):
    '''Leftmost vertex of shape 2 in a two-shape structure. When several vertices share the leftmost x (e.g. a
    square's two left corners), returns the one closest to shape 1 -- the corner the two particles touch at.'''
    # Slicing [:, :k] keeps both rows and the first k columns. Each edge uses 2 columns (start, end), so
    # shape 1 owns the first 2*linelist[0] columns and shape 2 the next 2*linelist[1] columns.
    first = shape_arr[:, :2 * linelist[0]]
    second = shape_arr[:, 2 * linelist[0]:2 * (linelist[0] + linelist[1])]  # shape 2's column block
    x_min = second[0].min()  # smallest x-value among shape 2's points (row 0 = x)
    # Boolean mask: second[0] <= x_min + tol is True for columns at (or within tol of) the leftmost x;
    # using it as a column index keeps only those columns -> all tied leftmost candidate points
    candidates = second[:, second[0] <= x_min + tol]
    # shape 1's edges as a shapely MultiLineString; first[:, c:c+2].T is one edge as [[x0,y0],[x1,y1]] (.T transposes)
    shape1_lines = sp.MultiLineString([first[:, c:c + 2].T for c in range(0, first.shape[1], 2)])
    # distance from each candidate point to shape 1's outline
    distances = [shape1_lines.distance(sp.Point(candidates[:, k])) for k in range(candidates.shape[1])]
    # np.argmin gives the position of the smallest distance -> the candidate actually touching shape 1
    return candidates[:, int(np.argmin(distances))].copy()


# Local stability test: is this two-shape arrangement a local energy minimum? Nudge shape 2 by a small angle
# each way about a pivot; if the energy rises both ways (where motion is possible), the pair is stable.
def pivot_stability(shapes, shape_arr, linelist, pivot, film_thickness, patch_height, inset=(10 - 9.3) / 2, step=1.0,
                    patch_side='inside'):
    '''Local stability of a two-shape structure: rotates shape 2 rigidly about `pivot` by +step (counterclockwise)
    and -step (clockwise) and reports how the strip energy changes. A direction where the particles would collide
    (check_overlap) is marked blocked. The pair is "stable" if the energy rises in every direction it can move,
    "unstable" if it falls in at least one, and "locked" if both directions are blocked.
    Inputs:
        shapes: normalized shapes dict (from generate())
        shape_arr, linelist: the two-shape geometry to test (after any overlap)
        pivot: (x, y) point (µm) shape 2 rotates about
        film_thickness, patch_height, inset: strip parameters (see strip_magnetic_energy(), structure_strips())
        step: rotation tested in each direction (degrees)
        patch_side: 'inside' or 'outside' -- which side of the edge the magnetic film sits (see structure_strips())
    Outputs:
        dict with 'pivot', 'step', 'E0' (J), 'dE_ccw' and 'dE_cw' (energy change per degree, J/degree; NaN if that
        direction is blocked), 'blocked_ccw', 'blocked_cw', 'min_slope' (smallest of the unblocked slopes, J/degree)
        and 'status' ('stable', 'unstable' or 'locked')
    '''
    pivot = np.asarray(pivot, dtype=float)  # make sure the pivot is a float numpy array (x, y)
    templates = _strip_templates(shapes)  # precomputed per-shape strip geometry, reused for all three energies
    polycount = count_shapes(shape_arr)  # number of separate shapes; check_overlap uses it to detect collisions
    # Reference energy E0 of the untouched configuration
    E0 = strip_magnetic_energy(structure_strips(shapes, shape_arr, linelist, inset=inset, templates=templates, patch_side=patch_side), film_thickness, patch_height)
    start, stop = 2 * linelist[0], 2 * (linelist[0] + linelist[1])  # column range of shape 2 in shape_arr
    result = dict(pivot=pivot, step=step, E0=E0)  # results dictionary, filled in below
    for name, sign in (('ccw', 1.0), ('cw', -1.0)):  # test counterclockwise (+) then clockwise (-)
        a = np.deg2rad(sign * step)  # rotation angle converted from degrees to radians
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])  # standard 2D rotation matrix
        trial = shape_arr.copy()  # independent copy so the original geometry is untouched
        # Rotate only shape 2 about the pivot: shift so pivot is at origin, multiply by R (the @ operator is
        # matrix multiplication, same as np.matmul), shift back. pivot[:, None] turns the length-2 vector into a
        # 2x1 column so it is subtracted from every column (numpy "broadcasting").
        trial[:, start:stop] = R @ (trial[:, start:stop] - pivot[:, None]) + pivot[:, None]
        blocked = check_overlap(trial, polycount)  # True if the rotated shape 2 now overlaps shape 1 (collision)
        result['blocked_' + name] = bool(blocked)  # record whether this direction is physically possible
        if blocked:  # can't move this way, so no meaningful energy slope
            result['dE_' + name] = np.nan  # NaN marks "blocked"
        else:  # allowed move: compute the new energy
            # finite-strip energy of the rotated pair (same film placement as the table)
            E = strip_magnetic_energy(structure_strips(shapes, trial, linelist, inset=inset, templates=templates, patch_side=patch_side), film_thickness, patch_height)
            result['dE_' + name] = (E - E0) / step  # energy change per degree (positive = energy goes up = restoring)
    # Keep only the slopes of unblocked directions (np.isnan detects the NaN placeholders)
    slopes = [result[k] for k in ('dE_ccw', 'dE_cw') if not np.isnan(result[k])]
    result['min_slope'] = min(slopes) if slopes else np.nan  # the weakest direction decides stability
    # Verdict: no free direction -> locked; weakest slope > 0 -> stable (energy rises any way it moves); else unstable
    result['status'] = 'locked' if not slopes else ('stable' if result['min_slope'] > 0 else 'unstable')
    return result  # dict of stability info for this pair


# Alternative energy model: instead of point poles (which give infinite energy when two poles touch), each pole is a
# smeared "blob" of radius a. This keeps the energy finite and makes touching patches equivalent to one merged patch.
def finite_charge_energy(patch_arr, magvec, a=0.5):
    '''Energy of the patch end-charges treated as blobs of radius a (µm) instead of points. Counts every
    pair of charges (including the two ends of the same patch) plus each charge's own +q²/2a, so a
    merged patch and two patches whose tips touch give the same energy.'''
    k = 1e-7  # mu0 / 4pi in SI units
    # Signed pole strengths: (-1)**[0,1,2,...] = [+1,-1,+1,...], so patch start = +M, patch end = -M
    # (same sign pattern as mask_arr)
    q = magvec * (-1.0) ** np.arange(len(magvec))
    P = patch_arr * 1e-6  # convert pole positions from um to m
    a = a * 1e-6  # convert blob radius from um to m
    # P[:, :, None] - P[:, None, :] uses broadcasting to build a 2 x n x n array of all coordinate differences;
    # squaring and summing over axis 0 (x and y) gives squared distances. Adding a^2 "softens" the distance so it
    # never reaches zero.
    r = np.sqrt(((P[:, :, None] - P[:, None, :]) ** 2).sum(axis=0) + a ** 2)  # softened distance between every pair of charges
    iu = np.triu_indices(len(q), 1)  # (row, col) indices of the upper triangle above the diagonal: each pair once
    # Self-energy of every blob (q^2 / 2a) plus the pairwise energies q_i q_j / r_ij (np.outer(q, q) is the n x n
    # table of all q_i*q_j products), all times mu0/4pi
    return k * (np.sum(q ** 2) / (2 * a) + np.sum(np.outer(q, q)[iu] / r[iu]))


# Publication-style heatmap of the pair stability test: one colored square per shape pair, with a small drawing
# of the pair, its pivot, and the verdict. Uses many matplotlib layout tricks, explained line by line below.
def plot_pair_stability_heatmap(energy_df, configs, units='kT', title=None, show=True,
                                colors=('#C43C37', '#CFE227', '#74C9E8'), figsize=(5, 4), font='Arial',
                                base_fontsize=7, cell_text='min', show_directions=False):
    '''Heatmap of the stability test stored by pair_energy_table(..., stability_step=...), laid out as a
    publication figure. Each cell is colored by its smallest energy slope among the directions shape 2 can move
    (diverging map: colors[0] = energy falls in some direction, unstable; colors[1] = zero slope; colors[2] = energy
    rises every way it can move, stable; light gray: both directions blocked). Each cell shows the configuration
    with its pivot (green ring), its AA/AB tag and the slope value.
    Inputs:
        energy_df, configs: outputs of pair_energy_table(model='strip', stability_step=...)
        units: 'kT' or 'J'
        title: optional plot title (None for a figure panel; put the description in the caption)
        show: if True, calls plt.show()
        colors: (unstable, neutral, stable) hex colors of the diverging colormap
        figsize: figure size in inches (width, height); fonts are sized for the 5 x 4 in default
        font: font family for all text (falls back to a metric-compatible sans if missing)
        base_fontsize: axis / colorbar font size in pt; in-cell text is scaled down from it
        cell_text: 'min' (smallest slope), 'both' (ccw and cw slopes) or 'none'
        show_directions: what unstable cells print under the slope about which way shape 2 rotates about its pivot:
               False: nothing
               True or 'all': every direction that lowers the energy, 'CW', 'CCW' or 'CW or CCW' (unstable_directions())
               'steepest': only the direction in which the energy falls fastest, i.e. the most negative slope -- the
                           same min_slope printed in the cell (steepest_direction())
    Outputs:
        fig, ax, slope_df (the smallest slope per cell, in units per degree)
    Save with fig.savefig('name.pdf') -- set plt.rcParams['pdf.fonttype'] = 42 first to keep text editable.
    '''
    # SymLogNorm: color scale that is linear near zero and logarithmic far from it (handles +/- values spanning
    # many orders of magnitude); to_rgb converts a color into (r, g, b) numbers between 0 and 1
    from matplotlib.colors import SymLogNorm, to_rgb
    from matplotlib.patches import Rectangle  # filled rectangle shape, used for gray "blocked" cells
    from matplotlib.ticker import FixedLocator, FuncFormatter  # control where colorbar ticks go and how they're printed
    from matplotlib import font_manager  # lets us query which fonts are installed on this computer

    scale = KT_298 if units == 'kT' else 1.0  # divide energies by kT (thermal energy at 298 K) or leave in joules
    n_rows, n_cols = energy_df.shape  # table dimensions (n shapes x n+1 staircase columns)
    slope = np.full((n_rows, n_cols), np.nan)  # one minimum slope per cell; NaN where there's no result
    for (i, col), c in configs.items():  # loop over every computed pair
        if 'stability' in c:  # only cells that had the stability test
            slope[i, col] = c['stability']['min_slope'] / scale  # weakest-direction slope in the chosen units
    if np.all(np.isnan(slope)):  # nothing to plot at all
        # The table was built without stability_step, so there is nothing to plot: stop with instructions.
        raise ValueError('no stability results found -- run pair_energy_table(..., stability_step=1.0) first')
    limit = np.nanmax(np.abs(slope))  # largest |slope| ignoring NaNs; color scale runs symmetrically -limit..+limit
    # Build a custom colormap that blends smoothly through the three given colors (unstable -> neutral -> stable)
    cmap = LinearSegmentedColormap.from_list('stability', list(colors))
    cmap.set_bad('white')  # "bad" (masked/NaN) cells will be drawn white
    linthresh = max(1.0, limit * 1e-3)  # below this |value| the color scale is linear (avoids log(0) problems)
    norm = SymLogNorm(linthresh=linthresh, vmin=-limit, vmax=limit, base=10)  # maps slope values to 0..1 for the colormap

    fs = base_fontsize  # short name for the main font size (pt)
    fs_cell = fs - 1.5  # slightly smaller font for text written inside cells
    ink_dark, ink_light = '#1d2430', 'white'  # text colors: dark for light backgrounds, white for dark ones

    # Small helper (nested function) choosing a readable text color for a cell based on its background color
    def ink_for(value):
        '''Dark ink on light cells, white ink on dark cells (relative luminance of the cell color).'''
        if np.isnan(value):  # blank/blocked cells are light
            return ink_dark  # so use dark text
        # cmap(norm(value)) = the cell's RGBA color; convert each sRGB channel to linear light (standard formula)
        r, g, b = [ch / 12.92 if ch <= 0.04045 else ((ch + 0.055) / 1.055) ** 2.4 for ch in to_rgb(cmap(norm(value)))]
        # Relative luminance (perceived brightness); dark background (< 0.12) gets white text
        return ink_light if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.12 else ink_dark

    # Helper formatting a slope for display: 'blocked' for NaN, otherwise a signed value with exactly one
    # decimal place (so every cell prints the same way), using a true typographic minus sign instead of a hyphen
    def fmt(v):
        return 'blocked' if np.isnan(v) else f'{v / scale:+.1f}'.replace('-', '−')  # +.1f: always show sign, 1 decimal place

    installed = {f.name for f in font_manager.fontManager.ttflist}  # set of names of all installed fonts
    # one concrete family name (first one installed), so text keeps the font after the rc context closes
    # and matplotlib doesn't warn about fallback fonts that aren't on this machine
    # next(generator, default) returns the first font in the list that is installed, else 'DejaVu Sans'
    family = next((f for f in [font, 'Arial', 'Helvetica', 'Liberation Sans'] if f in installed), 'DejaVu Sans')
    if family != font:  # requested font wasn't available
        warnings.warn(f'{font} not found; using {family}')  # tell the user which substitute is used
    families = [family]  # matplotlib expects a list of font families
    # rc = temporary matplotlib style settings: font, math-text font (for k$_B$T labels), proper minus signs,
    # default font size, and thin axis lines (publication look)
    rc = {'font.family': families,
          'mathtext.fontset': 'custom', 'mathtext.rm': family, 'axes.unicode_minus': True,
          'font.size': fs, 'axes.linewidth': 0.6}
    with plt.rc_context(rc):  # apply those settings only inside this `with` block
        fig = plt.figure(figsize=figsize)  # empty figure of the requested size (inches)
        W, H = figsize  # figure width and height in inches
        # fixed margins in inches -> square cells sized to the space that is left
        left, right_cbar, bottom, top = 0.42, 0.78, 0.34, 0.08 + (0.28 if title else 0.0)
        # cell side length: largest square that fits both horizontally and vertically
        cell = min((W - left - right_cbar) / n_cols, (H - bottom - top) / n_rows)
        grid_w, grid_h = cell * n_cols, cell * n_rows  # total size of the heatmap grid (inches)
        x0 = left + (W - left - right_cbar - grid_w) / 2  # left edge of grid, centered in the available width
        y0 = bottom + (H - bottom - top - grid_h) / 2  # bottom edge of grid, centered in the available height
        # fig.add_axes([left, bottom, width, height]) places a plotting area using FRACTIONS of the figure size,
        # hence the division by W and H
        ax = fig.add_axes([x0 / W, y0 / H, grid_w / W, grid_h / H])
        cax = fig.add_axes([(x0 + grid_w + 0.10) / W, y0 / H, 0.2 / W, grid_h / H])  # thin axes for the colorbar, right of grid

        # imshow draws a 2D array as a grid of colored squares; masked_invalid hides NaN cells (drawn as "bad" = white)
        mesh = ax.imshow(np.ma.masked_invalid(slope), cmap=cmap, norm=norm, aspect='equal')
        for (i, col), c in configs.items():  # both directions blocked: gray
            if 'stability' in c and np.isnan(slope[i, col]):  # tested, but no free direction -> 'locked'
                # imshow puts cell centers at integer coords, so the cell spans col-0.5..col+0.5; zorder=0.5 puts it behind drawings
                ax.add_patch(Rectangle((col - 0.5, i - 0.5), 1, 1, color='#d9dbde', zorder=0.5))

        # two-line column labels ('AA s | AB t' -> 'AA s' over 'AB t') so they fit horizontally under each cell
        ax.set_xticks(range(n_cols))  # one tick at the center of each column
        # Column labels, with ' | ' turned into a line break so the two-part labels stack.
        ax.set_xticklabels([str(c).replace(' | ', '\n') for c in energy_df.columns], fontsize=fs - 0.5, linespacing=1.1)
        ax.set_yticks(range(n_rows))  # one tick at the center of each row
        ax.set_yticklabels(energy_df.index, fontsize=fs)  # row labels = shape names
        # "minor" ticks at the cell borders (half-integers) are used only to draw grid lines between cells
        ax.set_xticks(np.arange(-0.5, n_cols), minor=True)
        ax.set_yticks(np.arange(-0.5, n_rows), minor=True)  # same for row borders
        ax.grid(which='minor', color='white', linewidth=1.0)  # white separator lines between cells
        ax.tick_params(which='both', length=0, pad=2)  # hide the little tick marks themselves
        for spine in ax.spines.values():  # spines = the 4 border lines of the axes box
            spine.set_visible(False)  # remove them for a cleaner look

        lw_particle, lw_strip = 1.5, 2.2  # line widths: particle outlines thinner, magnetic strips thicker
        for (i, col), c in configs.items():  # draw the contents of each cell
            if 'stability' not in c:  # cell without stability data
                continue  # leave it empty
            st = c['stability']  # this pair's stability result
            ink = ink_for(slope[i, col])  # readable text/arrow color for this cell's background
            # inset_axes creates a tiny sub-plot; with transform=ax.transData its box is given in DATA coordinates
            # (cell units), so [col-0.44, i-0.26, 0.88, 0.50] places it inside cell (i, col)
            if show_directions:  # leave room at the bottom of the cell for the direction line
                # smaller drawing box when a direction line is shown
                inset_ax = ax.inset_axes([col - 0.44, i - 0.28, 0.88, 0.44], transform=ax.transData)
            else:
                # full-size drawing box
                inset_ax = ax.inset_axes([col - 0.44, i - 0.26, 0.88, 0.50], transform=ax.transData)
            pts = c['shape_arr']  # outline segments of the two shapes (2 x N, start/end column pairs)
            for k in range(0, pts.shape[1], 2):  # each edge = columns k (start) and k+1 (end)
                # pts[0, k:k+2] = the two x-values, pts[1, k:k+2] = the two y-values -> draw one edge
                inset_ax.plot(pts[0, k:k + 2], pts[1, k:k + 2], color='black', alpha=0.55, lw=lw_particle, solid_capstyle='round')
            for s in c['strips']:  # each magnetic strip (patch) of each particle
                p0, p1 = np.asarray(s['start']), np.asarray(s['end'])  # strip endpoints
                inset_ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color='black', lw=lw_strip, solid_capstyle='round', zorder=3)  # thick strip line
                # annotate('' , xy=end, xytext=start, arrowprops=...) draws just an arrowhead showing the magnetization direction
                inset_ax.annotate('', xy=p1, xytext=p0, zorder=4,
                                  arrowprops=dict(arrowstyle='-|>', color=ink, lw=0, mutation_scale=4.5, shrinkA=0, shrinkB=0))
            # green ring at the pivot; *st['pivot'] unpacks (x, y) into two arguments; 'o' = circle marker.
            # markerfacecolor='none' leaves the middle hollow so the strip tips at the pivot stay visible.
            # inset_ax.plot(*st['pivot'], 'o', ms=10, markerfacecolor='none', markeredgecolor='#00A651', markeredgewidth=2, zorder=10)
            inset_ax.set_aspect('equal')  # undistorted drawing of the shapes
            inset_ax.axis('off')  # hide the inset's own axes, ticks and frame

            tag = 'AB' if c['hinged'] else c['config']  # configuration label shown in the cell
            # ax.text(x, y, string, ...) writes text at data coords; top-left corner of the cell gets the tag
            ax.text(col - 0.45, i - 0.36, tag, fontsize=fs_cell, color=ink, fontweight='bold', va='center', ha='left')
            ax.text(col + 0.45, i - 0.36, st['status'], fontsize=fs_cell, color=ink, va='center', ha='right')  # verdict, top-right
            if show_directions == 'steepest':  # only the fastest-falling direction (matches the printed min slope)
                # 'CW', 'CCW' or ''
                dirs = steepest_direction(st)
            elif show_directions in (True, 'all'):  # every direction that lowers the energy
                # every energy-lowering direction
                dirs = unstable_directions(st)
            # directions turned off
            elif show_directions in (False, None):
                # nothing to print
                dirs = ''
            else:
                # any other value is a typo: stop with a clear message
                raise ValueError(f"show_directions must be False, True, 'all' or 'steepest', got {show_directions!r}")
            y_val = i + (0.27 if dirs else 0.36)  # move the slope up when a direction line goes under it
            if cell_text == 'min':  # show only the weakest-direction slope at the bottom of the cell
                # bold weakest-direction slope
                ax.text(col, y_val, fmt(st['min_slope']), fontsize=fs_cell, color=ink, fontweight='bold', va='center', ha='center')
            elif cell_text == 'both':  # show both the ccw and cw slopes
                # bold 'ccw / cw' slopes
                ax.text(col, y_val, f"{fmt(st['dE_ccw'])} / {fmt(st['dE_cw'])}", fontsize=fs_cell - 0.5,
                        color=ink, fontweight='bold', va='center', ha='center')
            if dirs:  # direction(s) shape 2 can rotate to lower the energy, under the slope
                # rotation direction at the bottom of the cell
                ax.text(col, i + 0.42, dirs, fontsize=fs_cell - 1, color=ink, va='center', ha='center')

        cbar = fig.colorbar(mesh, cax=cax)  # colorbar (legend for the colors) drawn in the reserved cax area
        # Powers of ten from linthresh up to limit, e.g. [1, 10, 100] -> nice tick positions on the log-like scale
        decades = [10 ** p for p in range(int(np.floor(np.log10(linthresh))), int(np.floor(np.log10(limit))) + 1)]
        cbar.set_ticks([-d for d in decades[::-1]] + [0] + decades)  # symmetric ticks: -100,-10,-1,0,1,10,100 ([::-1] reverses)
        # Print tick labels compactly (:g) with a typographic minus; lambda v, _: is a tiny inline function
        cbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'.replace('-', '−')))
        cbar.ax.yaxis.set_minor_locator(FixedLocator([]))  # no minor ticks on the colorbar
        cbar.ax.tick_params(labelsize=fs - 0.5, length=2, width=0.5, pad=1.5)  # small, thin colorbar ticks
        cbar.outline.set_linewidth(0.5)  # thin border around the colorbar
        unit_lbl = 'k$_B$T' if units == 'kT' else 'J'  # $...$ is matplotlib math text (k with subscript B)
        # Colorbar label; double braces {{-1}} produce literal braces inside an f-string (superscript -1)
        cbar.set_label(f'Min. energy slope ({unit_lbl} deg$^{{-1}}$)', fontsize=fs, labelpad=2)
        if title:  # optional title
            ax.set_title(title, fontsize=fs + 1, loc='left', pad=4)  # left-aligned above the grid
        fig.canvas.draw()  # render now, while the temporary rc settings (fonts) are still active
    if show:  # optionally display
        plt.show()  # show the finished figure
    # Return the figure, the heatmap axes, and the plotted slopes as a labeled pandas table
    return fig, ax, pd.DataFrame(slope, index=energy_df.index, columns=energy_df.columns)


# The single direction in which the energy FALLS FASTEST (most negative slope = the min_slope shown in each cell).
def steepest_direction(st, rtol=1e-6):
    '''Direction shape 2 rotates to lower the energy fastest, from a pivot_stability() result: the unblocked
    direction with the most negative slope (the same slope stored as min_slope). Returns 'CW', 'CCW',
    'CW or CCW' if both fall equally fast (within rtol), or '' if neither lowers the energy.'''
    falls = {lbl: st[key] for lbl, key in (('CW', 'dE_cw'), ('CCW', 'dE_ccw'))
             if not np.isnan(st[key]) and st[key] < 0}  # only unblocked directions whose energy falls
    if not falls:  # stable or locked
        # neither direction lowers the energy
        return ''
    steepest = min(falls.values())  # most negative slope
    best = [lbl for lbl, v in falls.items() if np.isclose(v, steepest, rtol=rtol, atol=0)]  # ties -> both
    # 'CW', 'CCW' or 'CW or CCW'
    return ' or '.join(best)


# Which way(s) shape 2 can rotate to LOWER the energy, from a pivot_stability() result.
def unstable_directions(st):
    '''Directions shape 2 can rotate about its pivot that lower the energy, from a pivot_stability() result:
    'CW', 'CCW', 'CW or CCW', or '' if neither does (stable or locked). Blocked directions never count.
    CCW = positive rotation angle in the shape's own x-y coordinates (the same frame as the cell drawings).'''
    dirs = [lbl for lbl, key in (('CW', 'dE_cw'), ('CCW', 'dE_ccw'))
            if not np.isnan(st[key]) and st[key] < 0]  # unblocked direction whose energy falls
    return ' or '.join(dirs)  # '', 'CW', 'CCW' or 'CW or CCW'


def pair_pull_apart_table(energy_df, configs, units='kT', reference_shape='average', B_mT=1.0):
    '''Energy needed to pull each pair infinitely far apart, (U_1 + U_2) - U_pair, as a staircase DataFrame laid
    out like energy_df. Positive = the particles attract (bound); larger = harder to separate. Because each
    particle's own energy is the same together or apart and every interaction vanishes at infinite separation,
    this subtraction is the infinite-separation limit exactly, and it does not depend on the path taken.
    Needs pair_energy_table(model='strip', ...).
    units: 'kT' (thermal energy at 298 K), 'J', or 'field': in units of |m·B| with the moment aligned with a field
           of B_mT. A value of 1 then means the pair's binding equals the energy that field can give one particle.
           Or 'equivalent_field': the bond expressed as a field strength in mT, E_pull / |m_avg|, i.e. the field whose
           energy |m_avg|B (m_avg = average of the two particles' total moments) equals the energy to pull the pair
           apart. The same information as units='field', but read directly against an experimental field: a value of
           4 mT means a 2.5 mT field's energy is 2.5/4 of the bond.
           Or 'field_energy': the same numbers as 'equivalent_field', presented as an energy in units of |m_avg|·(1 mT)
           rather than as a field, to make clear it is the theoretical bond energy on a field-energy scale and not a
           predicted field at which the pair breaks (a uniform field exerts no net force, and a free-floating dimer
           simply rotates as a whole to align with it).
           Or 'dipolar': divided by each pair's own dipole energy scale (µ0/4π)|m1||m2|/d³, with m1, m2 the two particles'
           total moments and d the particle size (side length). This is the energy two point dipoles with those
           moments would have one particle size apart. The ratio does not depend on how strongly the film is
           magnetized (both scale as q²), so it measures how well the particles' patches mate: a "stickiness index".
    reference_shape (units='field' only): 'average' (default) uses, for each cell, the average of its two particles'
           |m·B|, with each moment taken from that particle's own strips; a shape code such as 's' instead uses one
           fixed particle of that shape for every cell (see field_energy_scale()).'''
    # J per display unit (None = computed per cell below)
    scale, _ = _energy_units(configs, units, reference_shape, B_mT)
    # empty table with the same staircase layout as energy_df
    table = pd.DataFrame(np.nan, index=energy_df.index, columns=energy_df.columns)
    # every filled cell of the staircase
    for (i, col), c in configs.items():
        # only the strip model stores pull-apart energies
        if 'pull_apart' not in c:
            # stop with instructions
            raise ValueError("pull-apart energies need pair_energy_table(model='strip', ...)")
        # start from the common scale
        cell_scale = scale
        if cell_scale is None:  # per-cell scales
            # |total moment| of particle 1 (k=0) and particle 2 (k=1)
            moments = [np.linalg.norm(total_moment([s_ for s_ in c['strips'] if s_['shape'] == k])) for k in (0, 1)]
            # dipole-dipole energy scale of the two particles one particle size apart
            if units == 'dipolar':
                # particle size in metres
                d = c.get('length', 10) * 1e-6
                # (mu0/4pi) |m1||m2| / d^3
                cell_scale = K_MU0_4PI * moments[0] * moments[1] / d**3
            # express the bond as the field (mT) with the same energy
            elif units in ('equivalent_field', 'field_energy'):
                cell_scale = np.mean(moments) * 1e-3  # energy of the average moment in 1 mT, so the result is in mT
            else:  # units='field', reference_shape='average'
                # |m_avg| x B (J)
                cell_scale = np.mean(moments) * B_mT * 1e-3
        # pull-apart energy of this pair in the chosen units
        table.iloc[i, col] = c['pull_apart'] / cell_scale
    # staircase DataFrame of pull-apart energies
    return table


def _energy_units(configs, units, reference_shape, B_mT):
    '''Scale (J per unit) and label for units 'kT', 'J' or 'field' (|m·B| of one reference_shape in B_mT).'''
    # thermal energy at room temperature
    if units == 'kT':
        # 1 kT = 4.11e-21 J
        return KT_298, 'kT'
    # plain joules
    if units == 'J':
        # no conversion needed
        return 1.0, 'J'
    if units == 'equivalent_field':  # per-cell scale, applied in pair_pull_apart_table()
        # None = the scale differs from cell to cell and is applied later
        return None, 'the field (mT) whose energy |m_avg|B equals the bond'
    if units == 'field_energy':  # per-cell scale, applied in pair_pull_apart_table(); same numbers as 'equivalent_field'
        # per-cell scale again, applied later
        return None, '|m_avg|·(1 mT)'
    if units == 'dipolar':  # per-cell scale, applied in pair_pull_apart_table()
        # per-cell dipole energy scale, applied later
        return None, 'the two particles\' dipole energy, (µ0/4π)|m1||m2|/d³'
    # energy a field can give one particle
    if units == 'field':
        if reference_shape == 'average':  # per-cell scale, applied in pair_pull_apart_table()
            # per-cell: average of the pair's own two particles
            return None, f'|m·B| averaged over the two particles, at {B_mT:g} mT'
        # use the same inset the pair table was built with
        inset = next(iter(configs.values())).get('inset', (10 - 9.3) / 2)
        # one fixed particle of reference_shape sets the scale for every cell
        return field_energy_scale(reference_shape, B_mT, inset=inset), f'|m·B| of one {reference_shape} at {B_mT:g} mT'
    # any other value is a typo: stop with a clear message
    raise ValueError(f"units must be 'kT', 'J', 'field', 'equivalent_field', 'field_energy' or 'dipolar', got {units!r}")


# Heatmap of the pair-energy table: each cell is colored by how much higher its energy is than the best
# (lowest-energy) pair, and shows a picture of that pair. Quick visual answer to "which pairs bind strongest?".
def field_energy_scale(reference_shape='s', B_mT=1.0, inset=(10 - 9.3) / 2, length=10):
    '''Magnetic energy |m·B| (J) of one particle of `reference_shape` with its total moment aligned with a field of
    B_mT (mT): |Σ m_i| |B|, where m_i = q (end - start) for each of its strips after the inset. A natural unit for
    comparing magnetic pair energies with what an applied field can do to a single particle.'''
    # a one-particle 'chain' of the reference shape
    shapes = {'shape 1': [reference_shape, 'A', length]}
    # build its geometry (copy so the dictionary passed in is not changed)
    out = generate(copy.deepcopy(shapes))
    # turn its patches into finite strips, shortened by the inset at each end
    strips = structure_strips(out[5], out[1], out[3], inset=inset)
    # |total moment| x field (mT -> T): the energy of the moment aligned with the field (J)
    return np.linalg.norm(total_moment(strips)) * B_mT * 1e-3


# Net magnetic moment of the whole structure (used for the free-rotation Zeeman energy below).
def total_moment(strips):
    '''Vector sum of the strips' moments, Σ q (end - start) (A·m^2).'''
    # Each term is a 2-vector; Python's sum() adds them element-wise because they are numpy arrays.
    return sum(s['q'] * (np.asarray(s['end']) - np.asarray(s['start'])) * 1e-6 for s in strips)


def plot_pair_energy_heatmap(energy_df, configs, title=None, show=True, show_energy=None, quantity='energy', units='kT',
                             reference_shape='average', B_mT=None, center_on=None, robustness=None,
                             colors=('#C43C37', '#CFE227', '#74C9E8')):
    '''Plots a pair_energy_table() result as a heatmap, each cell showing its configuration drawn by shapeplots()
    and its AA/AB tag.
    quantity='energy' (default): cells are colored by relative energy (E - E_min) / |E_min| (0 at the lowest-energy
        configuration; works for positive or negative energies), shown bold at the bottom right, with the total
        energy in joules at the top right if show_energy.
    quantity='peel_field' (model='strip' only): cells are colored by the smallest uniform field (mT, worst-case
        direction) that can start peeling shape 2 off a fixed shape 1 (see pair_peel_table()); shown for stacked AB
        contacts only.
    quantity='pull_apart' (model='strip' only): cells are colored by the energy needed to pull the two particles
        infinitely far apart, (U_1 + U_2) - U_pair (see pair_pull_apart_table()), shown bold in `units`; darker =
        more strongly bound. This removes each particle's own energy, so cells can be compared across pairs.
        show_energy then adds the total energy at the top right, in the same units.
    quantity='torque_ratio' (model='strip' only): every cell, AA and AB alike, colored by how strongly the pair
        resists shape 2 being turned about its pivot divided by the torque energy |m2|B of a uniform field of B_mT
        (default 2.5 mT); see pair_torque_ratio_table(). Diverging colors centered at 1: blue above (the bond resists
        more than the field can turn), red below.
    quantity='detach' (model='strip' only): exp(-E_pull / |m_avg·B|) at B_mT (default 2.5 mT), see pair_detach_table();
        darker red = more likely to come apart.
    Inputs:
        energy_df, configs: the first two outputs of pair_energy_table()
        title: plot title (a default is chosen from `quantity`)
        show: if True, calls plt.show(); set False to keep editing or save the figure yourself
        show_energy: if True, also prints each cell's total energy (default: True for 'energy' only)
        quantity: 'energy', 'pull_apart', 'peel_field', 'torque_ratio' or 'detach'
        units: for quantity='pull_apart': 'kT' (default), 'J', 'field' to divide by |m·B| at a field of B_mT,
               'equivalent_field' for the field (mT) whose energy matches the bond, 'field_energy' for the same
               numbers shown as an energy in units of |m_avg|·(1 mT), or 'dipolar' to divide by each pair's dipole
               energy scale (see pair_pull_apart_table())
        reference_shape: for units='field': 'average' (default) divides each cell by the average |m·B| of its own two
               particles; a shape code such as 's' divides every cell by one particle of that shape
        B_mT: field strength in mT (default 1.0 for units='field', 2.5 for 'torque_ratio' and 'detach')
        center_on: optional, for quantity='pull_apart': (row, col) of a reference cell, e.g. (0, 0) = square-square AB.
               Cells then show their value divided by the reference's, on diverging colors centered at 1.
        robustness: optional output of pair_robustness_sweep(); adds each cell's flag at the top right
               (▲ above the reference in every parameter setting, ▼ below in every setting, ≈ depends, ● reference)
        colors: (unfavorable, middle, favorable) hex colors, the same palette as plot_pair_stability_heatmap(). Blue is
               always the favorable end: lowest energy, strongest bond to pull apart, largest peel field, lowest detach
               value; diverging quantities (torque_ratio, center_on) put colors[1] at 1, blue above, red below
    Outputs:
        fig, ax: the matplotlib figure and heatmap axes
        values_df: DataFrame of the numbers shown in bold
    '''
    # colour scaling with a fixed centre value
    from matplotlib.colors import TwoSlopeNorm
    # table -> plain array
    energy_arr = energy_df.to_numpy(dtype=float)
    # staircase size
    n_rows, n_cols = energy_arr.shape
    # default: print totals only for the plain energy map
    if show_energy is None:
        # True only for quantity='energy'
        show_energy = quantity == 'energy'
    # default field strength
    if B_mT is None:
        # 2.5 mT for torque/detach, 1 mT otherwise
        B_mT = 2.5 if quantity in ('torque_ratio', 'detach') else 1.0
    # diverging colours only for ratio quantities
    diverging = False
    # default number format in the cells
    fmt = lambda v: f'{v:.3g}'
    # --- relative pair energy ---
    if quantity == 'energy':
        # lowest-energy pair
        E_min = np.nanmin(energy_arr)
        # 0 at the best pair
        rel_arr = (energy_arr - E_min) / abs(E_min)
        # colour-bar start and label
        vmin, cbar_label = 0, r'Relative energy  $(E - E_{min}) / |E_{min}|$'
        # how totals are printed
        total_text = lambda v: f'{v:.4g} J'
        # default title
        if title is None:
            # title text
            title = 'Pair energies: AB on/below the staircase, AA above'
    # --- field needed to peel the pair apart ---
    elif quantity == 'peel_field':
        # peel field (mT) of every cell
        rel_arr = pair_peel_table(energy_df, configs).to_numpy(dtype=float)
        for (i, col), c in configs.items():  # peeling only applies to stacked AB contacts; hinged pairs rotate freely about their hinge (folding), which is not separation
            # hinged pair
            if c['config'] == 'AA' or c['hinged']:
                # no peel value
                rel_arr[i, col] = np.nan
        # colour-bar start and label
        vmin, cbar_label = 0, 'Smallest uniform field that can peel shape 2 off a fixed shape 1 (mT)'
        # totals in kT
        total_text = lambda v: f'total {v / KT_298:.3g} kT'
        # default title
        if title is None:
            # title text
            title = 'Field needed to peel each pair apart (worst-case field direction): AB on/below the staircase, AA above'
    # --- energy to pull the pair apart (Figure S9) ---
    elif quantity == 'pull_apart':
        # unit conversion and label
        scale, unit_label = _energy_units(configs, units, reference_shape, B_mT)
        # pull-apart energy of every cell in those units
        rel_arr = pair_pull_apart_table(energy_df, configs, units=units, reference_shape=reference_shape, B_mT=B_mT).to_numpy(dtype=float)
        # colour-bar start (0, or lower if any pair repels) and label
        vmin, cbar_label = min(0, np.nanmin(rel_arr)), f'Energy to pull the pair infinitely far apart\n(in units of {unit_label})'
        # totals in kT, or in the chosen unit
        total_text = (lambda v: f'total {v / KT_298:.3g} kT') if scale is None else (lambda v: f'total {v / scale:.3g}')
        # cell number format for kT / J
        fmt = (lambda v: f'{v:,.0f} kT') if units == 'kT' else ((lambda v: f'{v:.3g} J') if units == 'J' else fmt)
        # show as a field
        if units == 'equivalent_field':
            # e.g. '4.1 mT'
            fmt = lambda v: f'{v:.2g} mT'
        # show as a field energy
        if units == 'field_energy':
            # e.g. '4.1 |m|·mT'
            fmt = lambda v: f'{v:.2g} |m|·mT'
            # longer label explaining the unit
            cbar_label = ('Theoretical energy to separate the pair\n'
                          r'in units of $|\bar{m}|\cdot$(1 mT), the field energy of one particle per mT')
        # optionally show every cell relative to one reference pair
        if center_on is not None:
            # value of the reference cell
            ref_value = rel_arr[tuple(center_on)]
            # ratio to the reference
            rel_arr = rel_arr / ref_value
            # colours centred at 1
            diverging = True
            # e.g. '1.25×'
            fmt = lambda v: f'{v:.2f}×'
            # name of the reference cell
            ref_name = f'{energy_df.columns[center_on[1]]}, row {energy_df.index[center_on[0]]}'
            # label mentioning the reference
            cbar_label = f'Pull-apart energy ({unit_label})\nrelative to the reference cell ({ref_name})'
        # default title
        if title is None:
            # title text
            title = 'Energy to pull each pair apart: AB on/below the staircase, AA above'
            # different title for the field-energy scale
            if units == 'field_energy':
                # title text
                title = ('Theoretical energy to pull each pair apart, on a field-energy scale (not a predicted breaking field)\n'
                         'AB on/below the staircase, AA above')
    # --- bond torque versus field torque ---
    elif quantity == 'torque_ratio':
        # ratio for every cell
        rel_arr = pair_torque_ratio_table(energy_df, configs, B_mT=B_mT).to_numpy(dtype=float)
        # colours centred at 1
        diverging = True
        # number format
        fmt = lambda v: f'{v:.2g}'
        # totals in kT
        total_text = lambda v: f'total {v / KT_298:.3g} kT'
        # colour-bar label
        cbar_label = f'Resistance to turning shape 2  ÷  field torque |m2|B at {B_mT:g} mT\n(>1: bond resists more; <1: field can turn it; <0: turns with no field)'
        # default title
        if title is None:
            # title text
            title = f'Bond torque versus a {B_mT:g} mT field (worst-case direction): AB on/below the staircase, AA above'
    # --- detach weighting ---
    elif quantity == 'detach':
        # exp(-E_pull / field energy) of every cell
        rel_arr = pair_detach_table(energy_df, configs, B_mT=B_mT).to_numpy(dtype=float)
        # colour scale starts at 0
        vmin = 0
        # number format
        fmt = lambda v: f'{v:.2g}'
        # totals in kT
        total_text = lambda v: f'total {v / KT_298:.3g} kT'
        # colour-bar label
        cbar_label = f'exp(-E_pull / |m_avg·B|) at {B_mT:g} mT\n(higher = bond smaller next to the field energy)'
        # default title
        if title is None:
            # title text
            title = f'How the bond compares with a {B_mT:g} mT field: AB on/below the staircase, AA above'
    else:
        # unknown quantity: stop with a clear message
        raise ValueError(f"quantity must be 'energy', 'pull_apart', 'peel_field', 'torque_ratio' or 'detach', got {quantity!r}")

    # Same three colors as plot_pair_stability_heatmap(): colors[0] red = unfavorable, colors[1] = middle,
    # colors[2] blue = favorable. Low-is-good quantities ('energy', 'detach') run blue -> red as the value rises.
    favorable_high = list(colors)  # red at the low end, blue at the high end
    favorable_low = list(colors)[::-1]  # blue at the low end, red at the high end
    if diverging:  # centered at 1: blue above (bond wins), red below
        # red -> yellow -> blue
        cmap = LinearSegmentedColormap.from_list('pair_div', favorable_high)
        # data range
        lo, hi = np.nanmin(rel_arr), np.nanmax(rel_arr)
        # put the middle colour exactly at 1
        norm = TwoSlopeNorm(vmin=min(lo, 1 - 1e-6), vcenter=1.0, vmax=max(hi, 1 + 1e-6))
    elif quantity == 'detach':  # higher = more likely to come apart = unfavorable
        # blue (low) -> red (high)
        cmap = LinearSegmentedColormap.from_list('pair_detach', favorable_low)
        # detach weights lie between 0 and 1
        norm = plt.Normalize(vmin=0, vmax=1)
    elif quantity == 'energy':  # relative energy 0 = lowest-energy (most favorable) pair
        # blue (lowest energy) -> red
        cmap = LinearSegmentedColormap.from_list('pair_energy', favorable_low)
        # linear colour scale over the data
        norm = plt.Normalize(vmin=vmin, vmax=np.nanmax(rel_arr))
    else:  # 'pull_apart', 'peel_field': higher = harder to separate = favorable
        # red (weak) -> blue (strong)
        cmap = LinearSegmentedColormap.from_list('pair_bond', favorable_high)
        # linear colour scale over the data
        norm = plt.Normalize(vmin=vmin, vmax=np.nanmax(rel_arr))
    # empty cells (NaN) are white
    cmap.set_bad('white')

    # about 1.75 inch per cell
    fig, ax = plt.subplots(figsize=(1.75 * n_cols + 1.6, 1.75 * n_rows))
    # the coloured grid (NaN cells masked)
    mesh = ax.imshow(np.ma.masked_invalid(rel_arr), cmap=cmap, norm=norm, aspect='equal')
    # one tick per column
    ax.set_xticks(range(n_cols))
    # column labels, tilted
    ax.set_xticklabels(energy_df.columns, rotation=30, ha='right', fontsize=10)
    # one tick per row
    ax.set_yticks(range(n_rows))
    # row labels (shape codes)
    ax.set_yticklabels(energy_df.index, fontsize=11)
    # minor ticks on the cell borders
    ax.set_xticks(np.arange(-0.5, n_cols), minor=True)
    # same for rows
    ax.set_yticks(np.arange(-0.5, n_rows), minor=True)
    # white lines between cells
    ax.grid(which='minor', color='white', linewidth=2)
    # hide tick marks
    ax.tick_params(which='both', length=0)
    # remove the frame
    for spine in ax.spines.values():
        # hide this frame edge
        spine.set_visible(False)

    # draw each pair in its cell
    for (i, col), c in configs.items():
        # picture of the pair
        img = _config_image(c['shape_arr'], c['linelist'], c['patch_arr'])
        inset = ax.inset_axes([col - 0.42, i - 0.30, 0.84, 0.62], transform=ax.transData)  # centered in the cell, room left for the labels
        # draw the picture
        inset.imshow(img)
        # no axes around it
        inset.axis('off')
        # configuration label
        tag = 'AB, hinged' if c['hinged'] else c['config']
        # label in the top-left corner
        ax.text(col - 0.45, i - 0.36, tag, fontsize=7.5, color='#3a3f47', va='center', ha='left')
        # peel maps need special wording
        if quantity == 'peel_field':
            # hinged pairs fold instead of peeling
            if c['config'] == 'AA' or c['hinged']:
                # explain the empty cell
                value = 'hinge: folds, no peel'
            else:
                # 'locked' when both directions are blocked
                value = 'locked' if np.isnan(rel_arr[i, col]) else f'{rel_arr[i, col]:.2g} mT'
        else:
            # the formatted number, or 'blocked'
            value = 'blocked' if np.isnan(rel_arr[i, col]) else fmt(rel_arr[i, col])
        # bold value in the bottom-right corner
        ax.text(col + 0.45, i + 0.40, value, fontsize=8.5, color='#1d2430', va='center', ha='right', fontweight='bold')
        # optional robustness flag
        if robustness is not None:
            # flag in the top-right corner
            ax.text(col + 0.45, i - 0.36, robustness['flag'].iloc[i, col], fontsize=10, color='#1d2430', va='center', ha='right')
        # otherwise optionally the total energy
        elif show_energy:
            # total in the top-right corner
            ax.text(col + 0.45, i - 0.36, total_text(energy_arr[i, col]), fontsize=7.5, color='#3a3f47', va='center', ha='right')

    # colour bar beside the grid
    cbar = fig.colorbar(mesh, ax=ax, fraction=0.035, pad=0.02)
    # its label
    cbar.set_label(cbar_label, fontsize=10.5)
    # explain the robustness symbols
    if robustness is not None:
        # second title line
        title = title + '\n▲ above the reference in every parameter setting · ▼ below in every setting · ≈ depends on the parameters'
    # left-aligned title
    ax.set_title(title, fontsize=12, loc='left')
    # tidy spacing
    fig.tight_layout()
    # display now if asked
    if show:
        # show the figure
        plt.show()

    # the numbers shown in bold, as a table
    values_df = pd.DataFrame(rel_arr, index=energy_df.index, columns=energy_df.columns)
    # figure, axes and values
    return fig, ax, values_df


def pair_peel_table(energy_df, configs, film_thickness=None, patch_height=None, step=0.05):
    '''Peel threshold (mT, worst-case field direction) for every cell of a pair_energy_table(model='strip') result,
    laid out like energy_df. Also stores each cell's peel_threshold() result in configs[(row, col)]['peel'].
    Read it as: a uniform field weaker than this, at any angle, cannot start peeling shape 2 off a fixed shape 1.'''
    # empty staircase table
    table = pd.DataFrame(np.nan, index=energy_df.index, columns=energy_df.columns)
    # every filled cell
    for (i, col), cfg in configs.items():
        # needs the strip model
        if 'strips' not in cfg:
            # stop with instructions
            raise ValueError("peel thresholds need pair_energy_table(model='strip', ...)")
        # film thickness: from the table unless given
        t = cfg['film_thickness'] if film_thickness is None else film_thickness
        # patch height: from the table unless given
        h = cfg['patch_height'] if patch_height is None else patch_height
        # compute and store this cell's peel result
        cfg['peel'] = peel_threshold(cfg, t, h, step=step)
        # worst-case peel field (mT)
        table.iloc[i, col] = cfg['peel']['B_c_mT']
    # staircase DataFrame of peel fields
    return table


def peel_threshold(cfg, film_thickness, patch_height, step=0.05, block_probe=10.0):
    '''Smallest uniform field (mT) that can start peeling shape 2 off shape 1 (held fixed) for one pair_energy_table()
    cell, assuming the worst-case field direction (perpendicular to shape 2's moment, turning it the way it can move).
    For each direction shape 2 can rotate about the pivot without colliding, the bond's resistance is the initial
    energy slope dU/dtheta (J/rad, from a rotation of `step` degrees); the threshold is that slope divided by |m2|.
    A direction counts as blocked if a rotation of `block_probe` degrees makes the particles collide; this is checked
    with a larger angle than `step` because generate() leaves a 0.005 µm gap between touching particles, which a
    tiny rotation can close without registering as a collision.
    A threshold of 0 means the pair is already unstable in that direction with no field at all.
    Outputs: dict with 'B_c_mT' (smallest over allowed directions; NaN if both are blocked), per-direction
             'B_c_ccw_mT'/'B_c_cw_mT', 'slope_ccw'/'slope_cw' (J/rad), 'm2' (|moment of shape 2|, A·m^2) and 'pivot'.'''
    # point shape 2 rotates about
    pivot = _pair_pivot(cfg)
    # reference region count for the collision test
    polycount = count_shapes(cfg['shape_arr'])
    # energy of the bound pair (J)
    U0 = strip_magnetic_energy(cfg['strips'], film_thickness, patch_height)
    # |total moment| of shape 2 (A m^2)
    m2 = np.linalg.norm(total_moment([s for s in cfg['strips'] if s['shape'] == 1]))
    # results dictionary
    out = dict(pivot=pivot, m2=m2)
    # test both rotation directions
    for name, sign in (('ccw', 1.0), ('cw', -1.0)):
        # a larger probe rotation collides -> this direction is blocked
        if check_overlap(_rotate_shape2(cfg, pivot, sign * block_probe)[0], polycount):
            # no slope or threshold for a blocked direction
            out['slope_' + name], out['B_c_' + name + '_mT'] = np.nan, np.nan
            # go to the other direction
            continue
        # small trial rotation
        shape_arr, strips = _rotate_shape2(cfg, pivot, sign * step)
        # energy change per radian (J/rad)
        slope = (strip_magnetic_energy(strips, film_thickness, patch_height) - U0) / np.deg2rad(step)
        # store the slope
        out['slope_' + name] = slope
        # field (mT) whose torque on shape 2 matches that slope; 0 if already unstable
        out['B_c_' + name + '_mT'] = max(slope, 0.0) / m2 * 1e3
    # thresholds of the unblocked directions
    allowed = [out[k] for k in ('B_c_ccw_mT', 'B_c_cw_mT') if not np.isnan(out[k])]
    # worst case = the weaker direction (NaN if both blocked)
    out['B_c_mT'] = min(allowed) if allowed else np.nan
    # all per-direction results
    return out


# ============================================================================================================
# Peeling a pair apart with a uniform field (particle 1 held fixed)
# A uniform field exerts no net force on a particle, only a torque m x B that turns its moment toward the field.
# With particle 1 fixed, that torque rotates particle 2 about the point where the two touch (the same pivot the
# stability test uses). The pair's magnetic energy resists with an initial slope dU/dtheta (per radian) at contact;
# a field of strength B at angle alpha to particle 2's moment supplies |m2| B sin(alpha). The bound state survives
# while the field's torque is below the bond's: worst case (field perpendicular to m2), B_c = (dU/dtheta) / |m2|.
# ============================================================================================================

def _pair_pivot(cfg):
    '''Pivot used for a pair_energy_table() cell: the hinge for AA and hinged-AB pairs, otherwise the leftmost point of
    shape 2 touching shape 1 (same rule as stability_step).'''
    # the stability test already chose a pivot: reuse it
    if 'stability' in cfg:
        # as a float array
        return np.asarray(cfg['stability']['pivot'], dtype=float)
    # hinged pairs turn about the hinge
    if cfg['config'] == 'AA' or cfg['hinged']:
        # first point of shape 2 = the hinge
        return cfg['shape_arr'][:, 2 * cfg['linelist'][0]].copy()
    # rigid AB pairs: the left-most point where shape 2 touches shape 1
    return _contact_leftmost_point(cfg['shape_arr'], cfg['linelist'])


def _rotate_shape2(cfg, pivot, theta_deg):
    '''Rotates shape 2 of a pair_energy_table() cell rigidly about pivot by theta_deg (counterclockwise positive).
    Returns (shape_arr, strips) for the rotated geometry.'''
    # degrees -> radians
    a = np.deg2rad(theta_deg)
    # 2x2 rotation matrix (counter-clockwise)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    # edge counts of the two particles
    ll = cfg['linelist']
    # columns of shape_arr that belong to shape 2
    start, stop = 2 * ll[0], 2 * (ll[0] + ll[1])
    # copy so the stored geometry is not changed
    shape_arr = cfg['shape_arr'].copy()
    # rotate shape 2's points about the pivot (shift, rotate, shift back)
    shape_arr[:, start:stop] = R @ (shape_arr[:, start:stop] - pivot[:, None]) + pivot[:, None]
    # rotated strip list
    strips = []
    # every magnetic strip of the pair
    for s in cfg['strips']:
        # only strips on shape 2 move
        if s['shape'] == 1:
            # copy the strip with its ends and inward direction rotated
            s = dict(s, start=R @ (np.asarray(s['start']) - pivot) + pivot, end=R @ (np.asarray(s['end']) - pivot) + pivot,
                     inward=R @ np.asarray(s['inward']))
            if 'face_dir' in s:  # keep the film side consistent with the rotated particle
                # rotate the film direction too
                s['face_dir'] = R @ np.asarray(s['face_dir'])
        # keep the (rotated or unchanged) strip
        strips.append(s)
    # rotated geometry and strips
    return shape_arr, strips


def pair_torque_ratio_table(energy_df, configs, B_mT=2.5, step=0.05):
    '''For every cell of a pair_energy_table(model='strip') result: how strongly the pair resists shape 2 being turned
    about its pivot (the hinge for AA and hinged-AB pairs, the contact corner for stacked AB pairs), relative to the
    torque a uniform field of B_mT can put on shape 2. In each direction shape 2 can rotate without colliding, the
    ratio is (dU/dtheta at the bound state, J/rad) / (|m2| B, J/rad); the table holds the smaller of the two.
        > 1: the pair's magnetic energy resists rotation more strongly than the field can turn shape 2
        0-1: a field of this strength at the worst angle can turn shape 2
        < 0: shape 2 turns that way even with no field (e.g. an AA hinge that folds)
    Equivalent to (peel threshold) / B_mT, but kept signed so negative slopes are not clipped to zero.'''
    pair_peel_table(energy_df, configs, step=step)  # fills configs[...]['peel'] with slopes and |m2|
    # empty staircase table
    table = pd.DataFrame(np.nan, index=energy_df.index, columns=energy_df.columns)
    # mT -> T
    B = B_mT * 1e-3
    # every filled cell
    for (i, col), cfg in configs.items():
        # slopes and |m2| stored by pair_peel_table()
        peel = cfg['peel']
        # bond resistance / field torque in each unblocked direction
        ratios = [peel['slope_' + d] / (peel['m2'] * B) for d in ('ccw', 'cw') if not np.isnan(peel['slope_' + d])]
        # weaker direction (NaN if both blocked)
        table.iloc[i, col] = min(ratios) if ratios else np.nan
    # staircase DataFrame of torque ratios
    return table


def pair_detach_table(energy_df, configs, B_mT=2.5):
    '''Boltzmann-style weighting of how likely each pair is to come apart, using the field's energy as the size of
    the disturbance: exp(-E_pull / |m_avg·B|), where E_pull is the energy to pull the pair infinitely far apart and
    |m_avg·B| the average of its two particles' field energy at B_mT. Near 1: the bond is small next to what the
    field can do (likely to come apart); near 0: the bond dominates. A heuristic for ranking, not a calculated rate:
    a field is not random noise, so this only says how the bond compares with the field's energy scale.'''
    # bond energy in units of the field energy of the pair's average particle
    x = pair_pull_apart_table(energy_df, configs, units='field', reference_shape='average', B_mT=B_mT)
    # Boltzmann-style weight: near 1 = likely to come apart
    return np.exp(-x)


# Helper for plot_pair_energy_heatmap(): render one configuration to an in-memory picture so it can be pasted
# inside a heatmap cell.
def _config_image(shape_arr, linelist, patch_arr):
    '''Draws one configuration with shapeplots() and returns it as an RGBA image array (transparent background).'''
    shapeplots(shape_arr, linelist, mag_vecs=patch_arr, show=False, figsize=(3, 3))  # library's standard structure plot, not shown
    fig = plt.gcf()  # gcf = "get current figure" (the one shapeplots just made)
    fig.gca().axis('off')  # hide its axes
    buf = io.BytesIO()  # an in-memory "file" (avoids writing a temporary file to disk)
    # save as PNG into the buffer; bbox_inches='tight' crops whitespace
    fig.savefig(buf, format='png', dpi=150, transparent=True, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)  # close the figure to free memory (many cells -> many figures otherwise)
    buf.seek(0)  # rewind the buffer to its start so it can be read back
    return plt.imread(buf)  # read the PNG back as a numpy array (height x width x 4 RGBA)
