"""Convert archive/notebooks/Violon_*.ipynb into runnable scripts in scripts/pipeline/.

Usage (from anywhere): python scripts/pipeline/make_scripts.py [notebook_dir]
Each script is named after its notebook (the "radical"), e.g.
Violon_4.0_Cmn2FFD.ipynb -> Violon_4.0_Cmn2FFD.py, and its figures are saved as
results/Figures/Violon_4.0_Cmn2FFD__NN_<name>.png.
"""
import glob
import os
import re
import sys

import nbformat
from nbconvert import PythonExporter

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
src_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "archive", "notebooks")

HEADER = '''import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bootstrap
_bootstrap.setup(os.path.splitext(os.path.basename(__file__))[0])
'''

for nb_path in sorted(glob.glob(os.path.join(src_dir, "Violon_*.ipynb"))):
    stem = os.path.splitext(os.path.basename(nb_path))[0]
    body, _ = PythonExporter().from_notebook_node(nbformat.read(nb_path, as_version=4))
    notes = []
    # heavy / result-overwriting switches: off unless PIPELINE_RECOMPUTE=1
    body, n = re.subn(r"^(\s*Process\w*\s*=\s*)(True|False)\b.*$",
                      r"\1_bootstrap.recompute()  # notebook had \2; see PIPELINE_RECOMPUTE in _bootstrap.py",
                      body, flags=re.M)
    if n:
        notes.append(f"{n} Process switch(es) -> recompute()")
    # 'import swd' gives an empty namespace package; the functions live here
    body, n = re.subn(r"^(\s*)import swd\s*$", r"\1import swd.spherical_processing as swd", body, flags=re.M)
    if n:
        notes.append(f"{n} 'import swd' fixed")
    # result file renamed since this notebook was written (same keys Cmn_all/freqs)
    body, n = re.subn(r"CmnOptimization_Results\.npz", "CmnO15_Optimization_Results.npz", body)
    if n:
        notes.append(f"{n} stale CmnOptimization_Results.npz -> CmnO15_...")
    # geotools.sph2cart(angles, radius=1): the old keyword was R
    body, n = re.subn(r"sph2cart\(([^,()]+),\s*R\s*=", r"sph2cart(\1, radius=", body)
    if n:
        notes.append(f"{n} sph2cart(R=) -> radius=")
    # a complex SH_center makes the field-point angles complex -> scipy sph_harm fails
    body, n = re.subn(r"(SH_center=np\.array\(\[0, 0, 0\], dtype=)complex\)", r"\1float)", body)
    if n:
        notes.append(f"{n} SH_center dtype complex -> float")
    # tW is no longer stored in ViolinsFRFsAndRIs.npz: rebuild it from the frequency axis
    body, n = re.subn(r"np\.load\('\./\.\./results/ViolinsFRFsAndRIs\.npz'\)\['tW'\]",
                      "(lambda f: np.arange(2*(len(f)-1))/(2*f[-1]))(np.load('./../results/ViolinsFRFsAndRIs.npz')['frq'])", body)
    if n:
        notes.append(f"{n} tW rebuilt from frq")
    # insert header after the '# coding: utf-8' line
    body = body.replace("# coding: utf-8\n", "# coding: utf-8\n\n" + HEADER, 1)
    out = os.path.join(HERE, stem + ".py")
    with open(out, "w") as f:
        f.write(body)
    print(f"{stem}.py", "; ".join(notes))
