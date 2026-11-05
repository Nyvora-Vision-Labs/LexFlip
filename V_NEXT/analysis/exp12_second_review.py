"""Second-round review of JCLLT #12050: analyses that condition on the jurist's labels.

No model is run. Everything is recomputed from cached scores and audit labels:
results/exp4_raw.pkl, results/exp8_raw.pkl, the judge caches, audit/expert_labels.json.

Writes V_NEXT/analysis/exp12_second_review.json.
Run: PYTHONDONTWRITEBYTECODE=1 python3 V_NEXT/analysis/exp12_second_review.py
"""
import csv, json, os, pickle, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(os.path.join(ROOT, "src"))
import probes as P
import exp8_specificity as X8
import gen_paraphrases as G

B = 2000
RES = os.path.join(ROOT, "results")
SIM = ["BERTScore-CamemBERTv2", "BERTScore-CamemBERTv2-Recall", "BERTScore-FlauBERT", "LaBSE",
       "Sentence-CamemBERT", "Para-mUSE-mpnet", "mE5-base"]
NLI = "NLI-bidirectional (min)"
DS, LL = "LLM-judge (deepseek-chat, k=5)", "LLM-judge (Llama-3.3-70B, k=5)"
ORDER = [NLI, "NLI-bwd (no omission)", "NLI-fwd (no hallucination)", DS, LL] + SIM


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(max(0, c - h)), float(min(1, c + h))]


def main():
    rng = np.random.default_rng(12050)
    base = dict(pickle.load(open(os.path.join(RES, "exp4_raw.pkl"), "rb")))
    base[DS] = np.load(os.path.join(RES, "cache", "llm_judge_exp4.npy"))
    base[LL] = X8.judge_scores(P.ALL, "exp4", X8.LLAMA)
    raw8 = pickle.load(open(os.path.join(RES, "exp8_raw.pkl"), "rb"))
    s8 = json.load(open(os.path.join(RES, "exp8_specificity.json")))["rows"]

    labels = json.load(open(os.path.join(ROOT, "audit", "expert_labels.json")))["labels"]
    key = {r["item"]: r for r in csv.DictReader(open(os.path.join(ROOT, "audit", "audit_key.csv")))}
    for l in labels:
        l["i"] = int(key[l["item"]]["source_index"])

    pa_idx = np.array([i for i, _ in G.load()])
    pos = {int(i): j for j, i in enumerate(pa_idx)}
    par = [l for l in labels if l["cell"] == "paraphrase"]
    groups = {"keep": "Non", "change": "Oui", "uncertain": "Incertain"}
    lex = [l for l in labels if l["cell"] == "lexflip"]
    good = np.array([l["i"] for l in lex if l["q1"] >= 3])
    badf = np.array([l["i"] for l in lex if l["q1"] <= 2])
    assert len(good) == 79 and len(badf) == 33 and len(par) == 44

    rules = np.array(P.RULES)
    bugs = np.array(json.load(open(os.path.join(RES, "lexflip_generator_bugs.json"))))
    fam = np.isin(rules, ["scope_all_to_some", "vehicle_class"])
    bugm = np.zeros(P.n, bool); bugm[bugs] = True

    out = dict(paraphrase={}, wellformed={}, families={}, n_families_removed=int(fam.sum()),
               n_families_or_bugs_removed=int((fam | bugm).sum()), rule_counts={})
    for r in sorted(set(P.RULES)):
        out["rule_counts"][r] = int((rules == r).sum())

    for name in ORDER:
        i_, e_, u_ = P.split3(base[name])
        den = i_.mean() - u_.mean()
        x = np.asarray(raw8["paraphrase"][name], float)
        # sanity: reproduce the submitted Table 5
        drop_all = (i_[pa_idx].mean() - x.mean()) / den
        flip_all = (i_[pa_idx] - e_[pa_idx]).mean() / den
        assert abs(drop_all - s8_get(s8, name)["drop"]) < 1e-9, name
        rec = dict(all=dict(n=len(pa_idx), margin=float(flip_all), drop=float(drop_all),
                            selectivity=float(flip_all - drop_all)))
        sub = {}
        for g, lab in groups.items():
            ii = np.array([l["i"] for l in par if l["q2"] == lab])
            jj = np.array([pos[int(a)] for a in ii])
            sub[g] = (ii, jj)
            rec[g] = dict(n=len(ii), margin=float((i_[ii] - e_[ii]).mean() / den),
                          drop=float((i_[ii] - x[jj]).mean() / den))
        ik, jk = sub["keep"]; ic, jc = sub["change"]
        bk, bc, bd = [], [], []
        for _ in range(B):
            a = rng.integers(0, P.n, P.n); b = rng.integers(0, P.n, P.n)
            d_ = i_[a].mean() - u_[b].mean()
            k1 = rng.integers(0, len(ik), len(ik)); k2 = rng.integers(0, len(ic), len(ic))
            vk = (i_[ik[k1]] - x[jk[k1]]).mean() / d_
            vc = (i_[ic[k2]] - x[jc[k2]]).mean() / d_
            bk.append(vk); bc.append(vc); bd.append(vc - vk)
        rec["keep"]["ci"] = np.percentile(bk, [2.5, 97.5]).tolist()
        rec["change"]["ci"] = np.percentile(bc, [2.5, 97.5]).tolist()
        rec["diff_change_minus_keep"] = dict(value=rec["change"]["drop"] - rec["keep"]["drop"],
                                             ci=np.percentile(bd, [2.5, 97.5]).tolist())
        out["paraphrase"][name] = rec

        # well-formed against unidiomatic edited sentences, audited sample only
        mg = lambda idx: float((i_[idx] - e_[idx]).mean() / den)
        ai = np.concatenate([good, badf])
        w = dict(all112=mg(ai), wellformed=mg(good), problematic=mg(badf))
        bg, bb, bdf = [], [], []
        for _ in range(B):
            a = rng.integers(0, P.n, P.n); b = rng.integers(0, P.n, P.n)
            d_ = i_[a].mean() - u_[b].mean()
            g_ = good[rng.integers(0, len(good), len(good))]
            h_ = badf[rng.integers(0, len(badf), len(badf))]
            vg = (i_[g_] - e_[g_]).mean() / d_; vb = (i_[h_] - e_[h_]).mean() / d_
            bg.append(vg); bb.append(vb); bdf.append(vb - vg)
        w["wellformed_ci"] = np.percentile(bg, [2.5, 97.5]).tolist()
        w["problematic_ci"] = np.percentile(bb, [2.5, 97.5]).tolist()
        w["diff"] = w["problematic"] - w["wellformed"]
        w["diff_ci"] = np.percentile(bdf, [2.5, 97.5]).tolist()
        # the same contrast inside each rule, so that rule mix cannot produce it
        tot, wt = 0.0, 0
        for r in sorted(set(rules[ai])):
            gg = good[rules[good] == r]; hh = badf[rules[badf] == r]
            if len(gg) and len(hh):
                k = len(gg) + len(hh)
                tot += k * (mg(hh) - mg(gg)); wt += k
        w["within_rule_diff"] = tot / wt; w["within_rule_n"] = wt
        out["wellformed"][name] = w

        # whole set, after removing every family with unidiomatic output
        full = float((i_ - e_).mean() / den)
        keep = ~fam
        m2 = float((i_[keep] - e_[keep]).mean() / den)
        keep3 = ~(fam | bugm)
        m3 = float((i_[keep3] - e_[keep3]).mean() / den)
        out["families"][name] = dict(full=full, no_families=m2, no_families_or_bugs=m3,
                                     shift=m2 - full, shift_bugs=m3 - full)

    out["proportions"] = {k: dict(k=a, n=b, ci=wilson(a, b)) for k, a, b in
                          [("tier1", 81, 85), ("tier2", 21, 27), ("lexflip", 102, 112),
                           ("neutral", 44, 44), ("paraphrase", 16, 44)]}

    E = json.load(open(os.path.join(RES, "exp3b_indist.json")))
    out["clean_retrain"] = {}
    for k, lab in [("JudgeBERT (repro)|vary=both", "Scalar"), ("JudgeBERT-DA (repro)|vary=both", "DA"),
                   ("JudgeBERT-DA+LexFlip|vary=both", "DA+LexFlip")]:
        r = [x["r"] for x in E[k]]
        out["clean_retrain"][lab] = dict(r=r, mean=float(np.mean(r)), sd=float(np.std(r, ddof=1)),
                                         seeds_margin_frjudge=int(sum(not np.isnan(x["frjudge"]["margin_frac"]) for x in E[k])),
                                         seeds_margin_statute=int(sum(not np.isnan(x["statute"]["margin_frac"]) for x in E[k])))
    bert = base["BERTScore-CamemBERTv2"]
    i_, e_, u_ = P.split3(bert)
    lo, hi = np.min(bert), np.max(bert)
    out["bertscore_edit_mean"] = dict(raw=float(e_.mean()), minmax=float((e_.mean() - lo) / (hi - lo)))
    json.dump(out, open(os.path.join(HERE, "exp12_second_review.json"), "w"), indent=1, default=float)

    f3 = lambda v: "%6.3f" % v
    print("PARAPHRASE: drop (all297 keep16 change19 uncertain9) margin297 | diff[CI]")
    for n in ORDER:
        r = out["paraphrase"][n]
        print("%-32s" % n[:32], f3(r["all"]["drop"]), f3(r["keep"]["drop"]), f3(r["change"]["drop"]), f3(r["uncertain"]["drop"]),
              "m", f3(r["all"]["margin"]), "| keep ci", ["%.3f" % c for c in r["keep"]["ci"]], "diff", f3(r["diff_change_minus_keep"]["value"]),
              ["%.3f" % c for c in r["diff_change_minus_keep"]["ci"]])
    print("WELLFORMED: all112 good79 bad33 diff[CI] withinrule")
    for n in ORDER:
        r = out["wellformed"][n]
        print("%-32s" % n[:32], f3(r["all112"]), f3(r["wellformed"]), f3(r["problematic"]), f3(r["diff"]), ["%.3f" % c for c in r["diff_ci"]], f3(r["within_rule_diff"]), r["within_rule_n"])
    print("FAMILIES removed", out["n_families_removed"], out["n_families_or_bugs_removed"])
    for n in ORDER:
        r = out["families"][n]
        print("%-32s" % n[:32], f3(r["full"]), f3(r["no_families"]), f3(r["no_families_or_bugs"]), f3(r["shift"]), f3(r["shift_bugs"]))
    print(json.dumps(out["proportions"])); print(json.dumps(out["clean_retrain"])); print(out["bertscore_edit_mean"]); print(out["rule_counts"])


def s8_get(s8, name):
    return s8[name]["paraphrase"]


if __name__ == "__main__":
    main()
