"""Build the tables and macros that the second-round revision adds or changes.
Reads exp12_second_review.json and the submitted result files; writes only into
V_NEXT/manuscript, so copy paper/tables to V_NEXT/manuscript/tables first.
Everything new or changed in a table is set in green (\\nxt)."""
import json, os, re
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
MS = os.path.join(HERE, "..", "manuscript")
T = os.path.join(MS, "tables")
D = json.load(open(os.path.join(HERE, "exp12_second_review.json")))
S8 = json.load(open(os.path.join(ROOT, "results", "exp8_specificity.json")))["rows"]
E = json.load(open(os.path.join(ROOT, "results", "exp3b_indist.json")))
NLI = "NLI-bidirectional (min)"; DS = "LLM-judge (deepseek-chat, k=5)"; LL = "LLM-judge (Llama-3.3-70B, k=5)"
SIM = ["BERTScore-CamemBERTv2", "BERTScore-CamemBERTv2-Recall", "BERTScore-FlauBERT", "LaBSE",
       "Sentence-CamemBERT", "Para-mUSE-mpnet", "mE5-base"]
ORDER = [NLI, "NLI-bwd (no omission)", "NLI-fwd (no hallucination)", DS, LL] + SIM
SHORT = {DS: r"Judge: DeepSeek-chat ($K{=}5$)", LL: r"Judge: Llama-3.3-70B ($K{=}5$)"}
f = lambda v: ("%.3f" % v).replace("-0.000", "0.000")
g = lambda s: r"\nxt{%s}" % s
nm = lambda k: SHORT.get(k, k)

# Table 5: rewording cell loses selectivity, gains its own margin
rows = []
for k in ORDER:
    r = S8[k]
    rows.append(" & ".join([nm(k), f(r["neutral"]["flip_margin_paired"]), f(r["neutral"]["drop"]), f(r["neutral"]["selectivity"]),
                            g(f(r["paraphrase"]["flip_margin_paired"])), f(r["paraphrase"]["drop"])]) + r" \\")
open(os.path.join(T, "specificity.tex"), "w").write(
    "\\setlength{\\tabcolsep}{3.5pt}\n\\begin{tabular}{lrrrrr}\n\\toprule\n"
    "& \\multicolumn{3}{c}{neutral edit} & \\multicolumn{2}{c}{" + g("rewording") + "} \\\\\n"
    "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\n"
    "Metric & \\textsc{LexFlip} margin & drop & select. & " + g("\\textsc{LexFlip} margin") + " & drop \\\\\n\\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")

# New table: analyses conditioned on the jurist's labels
rows = []
for k in ORDER:
    p, w, a = D["paraphrase"][k], D["wellformed"][k], D["families"][k]
    dd = p["diff_change_minus_keep"]
    rows.append(" & ".join([nm(k), f(p["keep"]["drop"]), f(p["change"]["drop"]),
                            "%s [%s, %s]" % (f(dd["value"]), f(dd["ci"][0]), f(dd["ci"][1])),
                            f(w["wellformed"]), f(w["problematic"]),
                            "%s [%s, %s]" % (f(w["diff"]), f(w["diff_ci"][0]), f(w["diff_ci"][1])),
                            f(a["full"]), f(a["no_families"])]) + r" \\")
open(os.path.join(T, "audit_conditioned.tex"), "w").write(
    "\\setlength{\\tabcolsep}{3.2pt}\n\\begin{tabular}{lrrcrrcrr}\n\\toprule\n"
    "& \\multicolumn{3}{c}{drop on audited rewordings} & \\multicolumn{3}{c}{margin on audited edits} & \\multicolumn{2}{c}{margin on full set} \\\\\n"
    "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-9}\n"
    "Metric & keep & change & change $-$ keep [$95\\%$ CI] & accept. & unidiom. & unidiom. $-$ accept. [$95\\%$ CI] & all & without scope, class \\\\\n"
    "& ($n{=}16$) & ($n{=}19$) & & ($n{=}79$) & ($n{=}33$) & & ($n{=}373$) & ($n{=}" + str(373 - D["n_families_removed"]) + "$) \\\\\n\\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")

# Table 13: add r on the clean retrain
names = [("JudgeBERT (repro)|vary=both", "Scalar"), ("JudgeBERT-DA (repro)|vary=both", "DA"),
         ("JudgeBERT-DA+LexFlip|vary=both", "DA+LexFlip")]
rows = []
for key, lab in names:
    recs = E[key]
    def m(a, b):
        v = [x[a][b] for x in recs]; v = [x for x in v if not np.isnan(x)]
        return np.mean(v) if v else float("nan")
    F = lambda x, pct=False: "--" if np.isnan(x) else ("%.0f" % (100 * x) if pct else "%.2f" % x)
    r = [x["r"] for x in recs]
    rows.append(" & ".join([lab, str(len(recs)), g("%.3f$_{\\pm%.2f}$" % (np.mean(r), np.std(r, ddof=1))),
                            F(m("frjudge", "ident_mean")), F(m("frjudge", "unrel_mean")), F(m("frjudge", "ident_pass_99"), 1),
                            F(m("frjudge", "ident_pass_9"), 1), F(m("frjudge", "margin_frac")),
                            F(m("statute", "ident_mean")), F(m("statute", "ident_pass_99"), 1),
                            F(m("statute", "ident_pass_9"), 1), F(m("statute", "margin_frac"))]) + r" \\")
open(os.path.join(T, "indist.tex"), "w").write(
    "\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{lrrrrrrrrrrr}\n\\toprule\n"
    "& & & \\multicolumn{5}{c}{held-out \\textsc{FrJudge} originals} & \\multicolumn{4}{c}{statutory probes} \\\\\n"
    "\\cmidrule(lr){4-8}\\cmidrule(lr){9-12}\n"
    "Model & seeds & " + g("test $r$") + " & ident. & unrel. & $\\geq$9.9 & $\\geq$9 & margin & ident. & $\\geq$9.9 & $\\geq$9 & margin \\\\\n"
    "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")

# Rename the ceiling in the printed tables
LAB = "single-annotator reference level"
def sub(fn, old, new):
    p = os.path.join(T, fn); s = open(p, encoding="utf-8").read()
    assert s.count(old) == 1, (fn, old); open(p, "w", encoding="utf-8").write(s.replace(old, new))
sub("ceiling.tex", r"\textbf{Mean (ceiling)}", r"\textbf{Mean (\nxt{reference level})}")
sub("baselines.tex", r"\textbf{Human ceiling} (one annotator)", r"\nxt{\textbf{Single-annotator reference level}}")
sub("models.tex", r"\textbf{Human ceiling}", r"\nxt{\textbf{Single-annotator reference level}}")
sub("glossary.tex", "Human ceiling & The correlation one annotator reaches with the mean of the other four. It shows how well a single expert agrees with the panel.",
    r"\nxt{Single-annotator reference level} & The correlation one annotator reaches with the mean of the other four. It shows how well a single expert agrees with the panel. \nxt{It is not an upper bound: the target mixes two rater populations, and a trivial length feature exceeds it.}")

# English glosses for Table 2
GL = ["The Soci\\'et\\'e may [must] refuse an indemnity, reduce it, suspend it or stop paying it in the following cases: 1.",
      "Where there are no pedestrian signals, a pedestrian must [may] comply with the traffic lights.",
      "The lights referred to in paragraph 2\\textdegree{} are not [are] required for any vehicle wider than 2.03 metres.",
      "It is not due before [after] the seventh day following the day of the accident, except in the case provided for in the third paragraph of section 57.",
      "Payment by the Soci\\'et\\'e assigns to it all [certain] of the claimant's rights without restriction.",
      "The insurer [The insured] issues the certificate of insurance no later than twenty-one days after the application for insurance.",
      "Two cyclists may ride side by side on a bicycle street, except [including] if they are riding against traffic."]
p = os.path.join(T, "examples_rev.tex"); s = open(p, encoding="utf-8").read()
it = iter(GL)
s, n = re.subn(r"(\\footnotesize \$s'\$: [^\n]*?) \\\\\n", lambda m: m.group(1) + " \\\\[1pt]\n\\footnotesize \\nxt{\\emph{Gloss:} " + next(it) + "} \\\\\n", s)
assert n == 7
open(p, "w", encoding="utf-8").write(s)

# macros
P, W, A, Q, C = D["paraphrase"], D["wellformed"], D["families"], D["proportions"], D["clean_retrain"]
N = {}
def rng(vals): return "%.3f" % min(vals), "%.3f" % max(vals)
N["nxSimKeepLo"], N["nxSimKeepHi"] = rng([P[k]["keep"]["drop"] for k in SIM])
N["nxSimChangeLo"], N["nxSimChangeHi"] = rng([P[k]["change"]["drop"] for k in SIM])
N["nxSimDiffMax"] = "%.3f" % max(abs(P[k]["diff_change_minus_keep"]["value"]) for k in SIM)
for mac, k in [("Nli", NLI), ("Ds", DS), ("Ll", LL)]:
    p = P[k]; w = W[k]; a = A[k]
    N["nx%sKeep" % mac] = f(p["keep"]["drop"]); N["nx%sChange" % mac] = f(p["change"]["drop"])
    N["nx%sKeepLo" % mac], N["nx%sKeepHi" % mac] = f(p["keep"]["ci"][0]), f(p["keep"]["ci"][1])
    N["nx%sDiff" % mac] = f(p["diff_change_minus_keep"]["value"])
    N["nx%sDiffLo" % mac], N["nx%sDiffHi" % mac] = f(p["diff_change_minus_keep"]["ci"][0]), f(p["diff_change_minus_keep"]["ci"][1])
    N["nx%sParaMargin" % mac] = f(p["all"]["margin"])
    N["nx%sAll" % mac] = f(w["all112"]); N["nx%sGood" % mac] = f(w["wellformed"]); N["nx%sBad" % mac] = f(w["problematic"])
    N["nx%sWDiff" % mac] = f(w["diff"]); N["nx%sWDiffLo" % mac], N["nx%sWDiffHi" % mac] = f(w["diff_ci"][0]), f(w["diff_ci"][1])
    N["nx%sWithin" % mac] = f(w["within_rule_diff"])
    N["nx%sNoFam" % mac] = f(a["no_families"])
N["nxSimWDiffMax"] = "%.3f" % max(abs(W[k]["diff"]) for k in SIM)
N["nxSimBadMax"] = "%.3f" % max(W[k]["problematic"] for k in SIM)
N["nxSimExclMax"] = "%.3f" % max(abs(W[k]["wellformed"] - W[k]["all112"]) for k in SIM)
N["nxSimFamMax"] = "%.3f" % max(abs(A[k]["shift"]) for k in SIM)
N["nxFamMax"] = "%.3f" % max(abs(A[k]["shift"]) for k in ORDER)
N["nxFamRemoved"] = str(D["n_families_removed"])
N["nxWithinN"] = str(W[NLI]["within_rule_n"])
pc = lambda v: "%.0f" % (100 * v)
for mac, k in [("TOne", "tier1"), ("TTwo", "tier2"), ("Neu", "neutral"), ("Par", "paraphrase")]:
    N["nx%sLo" % mac], N["nx%sHi" % mac] = pc(Q[k]["ci"][0]), pc(Q[k]["ci"][1])
for mac, k in [("Scalar", "Scalar"), ("Da", "DA"), ("Dalf", "DA+LexFlip")]:
    N["nx%sR" % mac] = "%.3f" % C[k]["mean"]; N["nx%sSd" % mac] = "%.3f" % C[k]["sd"]
N["nxDaLoss"] = "%.3f" % (C["Scalar"]["mean"] - C["DA"]["mean"])
N["nxDalfLoss"] = "%.3f" % (C["Scalar"]["mean"] - C["DA+LexFlip"]["mean"])
S = C["Scalar"]["r"]
N["nxDaSeedsLower"] = str(sum(a < b for a, b in zip(C["DA"]["r"], S)))
N["nxDalfSeedsLower"] = str(sum(a < b for a, b in zip(C["DA+LexFlip"]["r"], S)))
N["nxDalfMarginSeeds"] = str(C["DA+LexFlip"]["seeds_margin_frjudge"])
N["nxBertRaw"] = "%.3f" % D["bertscore_edit_mean"]["raw"]
N["nxBertNorm"] = "%.3f" % D["bertscore_edit_mean"]["minmax"]
with open(os.path.join(MS, "numbers_next.tex"), "w") as o:
    o.write("%% Generated by V_NEXT/analysis/make_next_tables.py\n")
    for k in sorted(N):
        assert k.isalpha(), k
        o.write("\\newcommand{\\%s}{%s}\n" % (k, N[k]))
for k in sorted(N): print(k, N[k])
