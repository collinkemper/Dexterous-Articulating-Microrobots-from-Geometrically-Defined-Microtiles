"""The 20 experimental structures used in Validation_prep.ipynb (copied from its structure-definition cell).
Keep in sync with the notebook if you edit structures there."""
import numpy as np
experimental_structures = [
    # ---- PLACEHOLDER EXAMPLE 1 -- replace with your real structure ----
    # (this shapes dict has 2 movable hinges and 2 overlap interfaces -- checked via the
    # mc.generate(shapes)/hingenum snippet above before writing the arrays below; do the same for your
    # own structures rather than guessing the lengths)
    dict(
        name='structure_1',
        shapes={"shape 1": ["s", "A", 10], "shape 2": ["s", "B", 10], "shape 3": ["s", "B", 10], "shape 4": ["s", "B", 10],
                "shape 5": ["s", "A", 10],"shape 6": ["s", "A", 10], "shape 7": ["s", "B", 10]},
        experimental_hinges=np.array([99, 133, 269]),  # length must match len(hingenum) for this shapes dict (2 here)
        experimental_overlap=[.5, 1.5, .1],  # length must match this shapes dict's total interface count (2 here) -- see vary_specific_overlap docstring
        angle_var=np.array([20, 20, 20]),  # e.g. +/-10 degrees of experimental measurement uncertainty per hinge
    ),
   
    dict(
        name='structure_2',
        shapes={"shape 1": ["s", "A", 10], "shape 2": ["s", "A", 10], "shape 3": ["s", "A", 10], "shape 4": ["s", "B", 10],
                "shape 5": ["s", "B", 10],"shape 6": ["s", "B", 10]},
        experimental_hinges=np.array([260, 275, 70, 125]),  # 3 movable hinges for this sequence
        experimental_overlap=[4],  # only 1 interface for this sequence
        angle_var=np.array([20, 20, 20, 20]),
    ),

    dict(
        name='structure_3',
        shapes={"shape 1": ["s", "A", 10], "shape 2": ["s", "B", 10], "shape 3": ["s", "A", 10], "shape 4": ["s", "A", 10],
                "shape 5": ["s", "A", 10],"shape 6": ["s", "A", 10], "shape 7": ["s", "A", 10]},
        experimental_hinges=np.array([269, 221, 190, 360]),  # 3 movable hinges for this sequence
        experimental_overlap=[.5, 2.5],  # only 1 interface for this sequence
        angle_var=np.array([20, 20, 20, 20]),
    ),
    #Pick back up here
    dict(
            name='structure_4',
            shapes = {"shape 1": ["s", "B", 10], "shape 2": ["s", "A", 10], "shape 3": ["s", "B", 10], "shape 4": ["s", "A", 10],"shape 5": ["s", "B", 10],
                      "shape 6": ["s", "A", 10], "shape 7": ["s", "B", 10], "shape 8": ["s", "B", 10], "shape 9": ["s", "A", 10], "shape 10": ["s", "A", 10],
                      "shape 11": ["s", "A", 10],"shape 12": ["s", "B", 10],"shape 13": ["s", "B", 10], "shape 14": ["s", "A", 10], "shape 15": ["s", "B", 10],
                      "shape 16": ["s", "B", 10], "shape 17": ["s", "A", 10], "shape 18": ["s", "B", 10],"shape 19": ["s", "A", 10],"shape 20": ["s", "B", 10],
                      "shape 21": ["s", "B", 10], "shape 22": ["s", "A", 10], "shape 23": ["s", "A", 10], "shape 24": ["s", "B", 10], "shape 25": ["s", "A", 10],
                      "shape 26": ["s", "B", 10],"shape 27": ["s", "A", 10]},
            experimental_hinges=np.array([91,180,305,91,180,97,258]),  # 3 movable hinges for this sequence
            experimental_overlap=[.5,4.9,4.9,3,2.5,.5,.1,.1,.5,3,.1,2.5,1,.1,6,1,1,3,1.5],  # only 1 interface for this sequence
            angle_var=np.array([20, 20, 20, 20, 20, 20, 20]),
        ),

    dict(
        name='structure_5',
        shapes = {"shape 1": ["s", "A", 10], "shape 2": ["s", "B", 10], "shape 3": ["s", "B", 10], "shape 4": ["s", "A", 10],"shape 5": ["s", "A", 10],
                  "shape 6": ["s", "B", 10], "shape 7": ["s", "B", 10], "shape 8": ["s", "A", 10], "shape 9": ["s", "B", 10], "shape 10": ["s", "A", 10],
                  "shape 11": ["s", "A", 10],"shape 12": ["s", "B", 10],"shape 13": ["s", "A", 10], "shape 14": ["s", "B", 10], "shape 15": ["s", "A", 10],
                  "shape 16": ["s", "B", 10], "shape 17": ["s", "A", 10], "shape 18": ["s", "A", 10]},
        experimental_hinges=np.array([90, 256, 98, 263, 181]),  # 3 movable hinges for this sequence
        experimental_overlap=[0, 4, 1.5, 1, .5, 1, 2, 3.5, 3, 1.5, .5, 5],  # only 1 interface for this sequence
        angle_var=np.array([20, 20, 20, 20, 20]),
    ),

    dict(
        name = 'structure_6',
        shapes = {"shape 1": ["s", "A", 10], "shape 2": ["s", "B", 10], "shape 3": ["s", "B", 10], "shape 4": ["s", "A", 10],"shape 5": ["s", "B", 10],
                  "shape 6": ["s", "B", 10], "shape 7": ["s", "A", 10], "shape 8": ["s", "B", 10], "shape 9": ["s", "B", 10]},
        experimental_hinges=np.array([94, 83, 37]),  # 3 movable hinges for this sequence
        experimental_overlap=[.5,1,-1.5,.5,1.5],  # only 1 interface for this sequence
        angle_var=np.array([20, 20, 20]),
    ),

    dict(
        name = 'structure_7',
        shapes = {"shape 1": ["s", "B", 10], "shape 2": ["s", "A", 10], "shape 3": ["s", "A", 10], "shape 4": ["s", "B", 10],"shape 5": ["s", "B", 10],
                  "shape 6": ["s", "B", 10]},
        experimental_hinges=np.array([180, 56, 176]),  # 3 movable hinges for this sequence
        experimental_overlap=[.5, 3],  # only 1 interface for this sequence
        angle_var=np.array([20, 20, 20]),
    ),

    dict(
        name = 'structure_8',
        shapes = {"shape 1": ["s", "A", 10], "shape 2": ["s", "A", 10], "shape 3": ["s", "B", 10], "shape 4": ["s", "B", 10],"shape 5": ["s", "B", 10],
                  "shape 6": ["s", "A", 10], "shape 7": ["s", "B", 10], "shape 8": ["s", "A", 10], "shape 9": ["s", "B", 10], "shape 10": ["s", "A", 10],
                  "shape 11": ["s", "A", 10],"shape 12": ["s", "B", 10],"shape 13": ["s", "B", 10], "shape 14": ["s", "A", 10], "shape 15": ["s", "B", 10],
                  "shape 16": ["s", "A", 10], "shape 17": ["s", "B", 10]},
        experimental_hinges=np.array([330, 140, 89, 264, 95]),  # 3 movable hinges for this sequence
        experimental_overlap=[1, 4,0.5,7,1.5,0.5,4,.5,1,9,1],  # only 1 interface for this sequence
        angle_var=np.array([20, 20, 20, 20, 20]),
    ),

    dict(
        name = 'structure_9',
        shapes = {"shape 1": ["s", "B", 10], "shape 2": ["s", "B", 10], "shape 3": ["s", "B", 10], "shape 4": ["s", "A", 10],"shape 5": ["s", "B", 10],
                  "shape 6": ["s", "A", 10], "shape 7": ["s", "A", 10], "shape 8": ["s", "A", 10], "shape 9": ["s", "B", 10],"shape 10": ["s", "A", 10]},
        experimental_hinges=np.array([180, 55, 305, 180]),  # 3 movable hinges for this sequence
        experimental_overlap=[2,.5,1,.5,.5],  # only 1 interface for this sequence
        angle_var=np.array([20, 20, 20, 20]),
    ),

    dict(
        name = 'structure_10',
        shapes = {"shape 1": ["s", "A", 10], "shape 2": ["s", "A", 10], "shape 3": ["s", "B", 10], "shape 4": ["s", "A", 10],"shape 5": ["s", "B", 10],
                  "shape 6": ["s", "A", 10], "shape 7": ["s", "A", 10], "shape 8": ["s", "A", 10], "shape 9": ["s", "B", 10]},
        experimental_hinges=np.array([334, 210, 284]),  # 3 movable hinges for this sequence
        experimental_overlap=[1,1,1,1,5],  # only 1 interface for this sequence
        angle_var=np.array([20, 20, 20]),
    ),

    dict(
        name = 'structure_11',
        shapes = {"shape 1": ["t", "A", 10], "shape 2": ["s", "A", 10], "shape 3": ["t", "A", 10], "shape 4": ["t", "A", 10]},
        experimental_hinges=np.array([267, 265, 275]),  # 3 movable hinges for this sequence
        experimental_overlap=[],  # only 1 interface for this sequence
        angle_var=np.array([20, 20, 20]),
    ),

    dict(
        name = 'structure_12',
        shapes = {"shape 1": ["s", "A", 10], "shape 2": ["s", "B", 10], "shape 3": ["tcss30", "A", 10], "shape 4": ["s", "A", 10], "shape 5": ["s", "B", 3],
                  "shape 6": ["s", "B", 10], "shape 7": ["tcss75", "A", 10], "shape 8": ["t", "A", 10], "shape 9": ["t", "B", 10]},
        experimental_hinges=np.array([293, 157, 275]),  # 3 movable hinges for this sequence
        experimental_overlap=[8.2, 0.3, 0.25, 8.5, 0.25],  # only 1 interface for this sequence
        angle_var=np.array([20, 20, 20]),
    ),

    dict(
        name = 'structure_13',
        shapes = {"shape 1": ["cst30", "A", 10], "shape 2": ["tcss30", "B", 10], "shape 3": ["t", "A", 10], "shape 4": ["cst30", "B", 10], "shape 5": ["cst45", "A", 10], "shape 6": ["t", "B", 10],
                "shape 7": ["t", "B", 10], "shape 8": ["cst30", "A", 10]},
        experimental_hinges=np.array([260, 90]),  # 3 movable hinges for this sequence
        experimental_overlap=[2, 2.5, 6.5, 0.5, 8],  # only 1 interface for this sequence
        angle_var=np.array([20, 20])
        ),

    dict(
        name = 'structure_14',
        shapes = {"shape 1": ["t", "B", 10], "shape 2": ["t", "A", 10], "shape 3": ["t", "B", 10], "shape 4": ["cs45", "A", 10], "shape 5": ["s", "A", 10], "shape 6": ["t", "B", 10],
                "shape 7": ["cs75", "B", 10]},
        experimental_hinges=np.array([135, 297, 76]),  # 3 movable hinges for this sequence
        experimental_overlap=[0.5, 0.2, 8.5],  # only 1 interface for this sequence
        angle_var=np.array([20, 20, 20])
    ),

    dict(
        name = 'structure_15',
        shapes = {"shape 1": ["s", "B", 10], "shape 2": ["t", "A", 10], "shape 3": ["cst75", "B", 10], "shape 4": ["s", "A", 10], "shape 5": ["s", "B", 10], "shape 6": ["t", "A", 10],
                "shape 7": ["t", "B", 10], "shape 8": ["t", "B", 10], "shape 9": ["tcss30", "A", 10], "shape 10": ["s", "A", 10]},
        experimental_hinges=np.array([80, 300]),  # 3 movable hinges for this sequence
        experimental_overlap=[0.5, 0.5, 1, 7, 1, 1, 0.5],  # only 1 interface for this sequence
        angle_var=np.array([20, 20])
        ),

    dict(
        name = 'structure_16',
        shapes = {"shape 1": ["t", "A", 10], "shape 2": ["t", "A", 10], "shape 3": ["t", "A", 10], "shape 4": ["t", "B", 10], "shape 5": ["t", "B", 10]},
        experimental_hinges=np.array([276, 274, 47]),  # 3 movable hinges for this sequence
        experimental_overlap=[8.5],  # only 1 interface for this sequence
        angle_var=np.array([20, 20, 20])
        ),

    dict(
        name = 'structure_17',
        shapes = {"shape 1": ["cs75", "A", 10], "shape 2": ["cs75", "A", 10], "shape 3": ["s", "A", 10]},
        experimental_hinges=np.array([158, 345]),  # 3 movable hinges for this sequence
        experimental_overlap=[],  # only 1 interface for this sequence
        angle_var=np.array([20, 20])
        ),

    dict(
        name = 'structure_18',
        shapes = {"shape 1": ["s", "A", 10], "shape 2": ["cs30", "A", 10], "shape 3": ["t", "B", 10], "shape 4": ["cst45", "A", 10], "shape 5": ["t", "B", 10]},
        experimental_hinges=np.array([299, 115]),  # 3 movable hinges for this sequence
        experimental_overlap=[3.5, 6.5],  # only 1 interface for this sequence
        angle_var=np.array([20, 20])
        ),

    dict(
        name = 'structure_19',
        shapes = {"shape 1": ["t", "A", 10], "shape 2": ["s", "A", 10], "shape 3": ["t", "B", 10], "shape 4": ["s", "B", 10], "shape 5": ["cst75", "A", 10],
                "shape 6": ["cst30", "B", 10], "shape 7": ["cst45", "A", 10], "shape 8": ["t", "B", 10]},
        experimental_hinges=np.array([347, 83]),  # 3 movable hinges for this sequence
        experimental_overlap=[0.1, 2, 0.5, 1, 1.5],  # only 1 interface for this sequence
        angle_var=np.array([20, 20])
        ),

    dict(
        name = 'structure_20',
        shapes = {"shape 1": ["s", "B", 10], "shape 2": ["scst75", "B", 10], "shape 3": ["t", "A", 10], "shape 4": ["t", "A", 10], "shape 5": ["cst45", "B", 10]},
        experimental_hinges=np.array([51, 254]),  # 3 movable hinges for this sequence
        experimental_overlap=[9.7, 1.5],  # only 1 interface for this sequence
        angle_var=np.array([20, 20])
        )   
]