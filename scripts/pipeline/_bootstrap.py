"""Runtime shim for scripts generated from the Violon_* notebooks.

Call ``_bootstrap.setup(<radical>)`` before anything else. It
  * forces the headless Agg backend and chdir's to <repo>/scripts, so the
    notebooks' relative paths ('./../results', '../src/Meshes', ...) still work;
  * puts <repo>/libs and <repo>/scripts on sys.path;
  * stubs get_ipython()/display() so notebook-only calls do not crash;
  * saves EVERY figure to <repo>/results/Figures/<radical>__<NN>_<name>.<ext>
    (explicit savefig calls are redirected there; figures that are only
    plt.show()n / closed / left open are saved automatically).

The notebooks' heavy "Process = True/False" switches become recompute():
off by default, so existing results/*.npz are never overwritten. Turn on with
PIPELINE_RECOMPUTE=1 (all scripts) or PIPELINE_RECOMPUTE=<name>[,<name>] (scripts
whose radical contains one of the names).
"""
import atexit
import builtins
import os
import re
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FIG_DIR = os.path.join(REPO, "results", "Figures")
_RC = os.environ.get("PIPELINE_RECOMPUTE", "0")


def recompute():
    """True if the heavy 'Process' steps of the running script should be executed."""
    return _RC in ("1", "all") or any(n and n in (_radical or "") for n in _RC.split(","))


_radical = None
_counter = 0


class _FakeIPython:
    def run_line_magic(self, *a, **k): pass
    def run_cell_magic(self, *a, **k): pass
    def system(self, *a, **k): pass
    def __getattr__(self, name):
        return lambda *a, **k: None


def _slug(text, maxlen=60):
    text = re.sub(r"\\[a-zA-Z]+", " ", text)          # latex commands
    text = re.sub(r"[^0-9A-Za-z]+", "_", text).strip("_")
    return text[:maxlen].strip("_")


def _fig_title(fig):
    sup = getattr(fig, "_suptitle", None)
    if sup is not None and sup.get_text():
        return sup.get_text()
    for ax in fig.axes:
        if ax.get_title():
            return ax.get_title()
    for ax in fig.axes:          # no title: describe the figure by its axis labels
        labels = [getattr(ax, f"get_{a}label")() for a in "yxz" if hasattr(ax, f"get_{a}label")]
        labels = [l for l in labels if l]
        if labels:
            return "_vs_".join(labels)
    return ""


def _target(fig, hint=None, ext="png"):
    global _counter
    _counter += 1
    name = _slug(hint) if hint else ""
    name = name or _slug(_fig_title(fig)) or "fig"
    return os.path.join(FIG_DIR, f"{_radical}__{_counter:02d}_{name}.{ext}")


def setup(radical):
    global _radical
    _radical = radical
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

    os.makedirs(FIG_DIR, exist_ok=True)
    os.chdir(os.path.join(REPO, "scripts"))
    for p in (os.path.join(REPO, "scripts"), os.path.join(REPO, "libs")):
        if p not in sys.path:
            sys.path.insert(0, p)

    builtins.get_ipython = lambda: _FakeIPython()
    builtins.display = lambda *a, **k: None
    matplotlib.rcParams["figure.max_open_warning"] = 0

    orig_savefig = Figure.savefig

    def savefig(self, fname, *a, **k):
        if isinstance(fname, (str, os.PathLike)):
            base, ext = os.path.splitext(os.fspath(fname))
            ext = ext.lstrip(".") or k.get("format") or "png"
            # an explicit save supersedes the automatic one
            for f in getattr(self, "_pipeline_auto", []):
                if os.path.exists(f):
                    os.remove(f)
            self._pipeline_auto = []
            out = _target(self, hint=os.path.basename(base), ext=ext)
            self._pipeline_saved = True
            print(f"[figure] {out}")
            return orig_savefig(self, out, *a, **k)
        return orig_savefig(self, fname, *a, **k)

    Figure.savefig = savefig

    def save_unsaved(figs=None):
        for num in (plt.get_fignums() if figs is None else figs):
            fig = plt.figure(num)
            if getattr(fig, "_pipeline_saved", False) or not fig.axes:
                continue
            out = _target(fig)
            orig_savefig(fig, out)
            fig._pipeline_saved = True
            fig._pipeline_auto = [out]
            print(f"[figure] {out}")

    orig_show, orig_close = plt.show, plt.close

    def show(*a, **k):
        save_unsaved()

    def close(fig=None):
        if fig is None:
            save_unsaved([plt.gcf().number]) if plt.get_fignums() else None
        elif fig == "all":
            save_unsaved()
        elif isinstance(fig, int):
            if fig in plt.get_fignums():
                save_unsaved([fig])
        elif hasattr(fig, "number") and fig.number in plt.get_fignums():
            save_unsaved([fig.number])
        return orig_close(fig) if fig is not None else orig_close()

    plt.show, plt.close = show, close
    atexit.register(save_unsaved)
