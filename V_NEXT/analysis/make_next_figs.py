"""Redraw the two figures that print the old 'human ceiling' label, with the new
label in green. Runs the unmodified src/make_figs.py code with only those labels
and the output folder substituted; paper/figs is not touched."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC); os.chdir(SRC)
s = open(os.path.join(SRC, "make_figs.py"), encoding="utf-8").read()
G = "#008000"
def sub(a, b):
    global s
    assert s.count(a) == 1, a
    s = s.replace(a, b)
sub('FIG = os.path.join(ROOT, "paper", "figs")', 'FIG = %r' % os.path.join(HERE, "..", "manuscript", "figs"))
sub('ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")', 'ROOT = %r' % ROOT)
sub('sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))', 'pass')
sub('["single annotator\\n(ceiling)", "best annotator\\npair"]', '["single annotator\\n(reference level)", "best annotator\\npair"]')
sub('ax[2].set_title("(c) the human ceiling")',
    'ax[2].set_title("(c) the single-annotator reference level", color=%r); ax[2].get_yticklabels()[0].set_color(%r)' % (G, G))
sub('ax.text(cr + .005, -.01, "human ceiling", fontsize=5.6, color=C_GREY', 'ax.text(cr + .005, .09, "reference level", fontsize=5.6, color=%r' % G)
ns = {"__name__": "make_figs_next", "__file__": os.path.join(SRC, "make_figs.py")}
exec(compile(s, "make_figs_next", "exec"), ns)
ns["fig_disagreement"]()
ns["fig_dissociation"](revision=True)
