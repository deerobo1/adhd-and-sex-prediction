"""Build the project website (index.html) from the notebook's outputs.

Every result on the page is read from outputs/ or from the printed output of
the executed run_all.ipynb; none is typed here. Re-run after each notebook
run, from the repository folder:  python website/build_site.py
Standard library only, so any Python 3.9+ works.
"""
import csv
import html
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent     # website/
REPO = HERE.parent
OUT = REPO / "outputs"
NOTEBOOK = REPO / "run_all.ipynb"

FINAL = "ADHD LightGBM (M + G), sex tangent average"   # frozen 6 Dec 2026
AVERAGE_SEX = "LR, ADHD metadata + connectome, sex tangent average"
PREVIOUS = "LR, metadata + connectome"
TANGENT_SEX = "LR, ADHD metadata + connectome, sex tangent"
TANGENT, AVERAGE = "LR, tangent-space connectome", "LR, tangent space, average of both"
FLOOR = "Dummy: always positive"
METADATA = "Logistic regression, metadata, tuned thresholds"
PER_TARGET = "LR, per target: ADHD metadata, sex + connectome"
# Context only, not comparable with cross-validation: Kaggle private leaderboard, read 22 Nov 2026.
LEADERBOARD = {"1st place": 0.821, "20th place": 0.802}
LO, HI = 0.66, 0.84                         # chart scale (project score)

esc = html.escape


def read(name):
    with open(OUT / name, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


table1 = read("table1.csv")
SCORE, ADHD_F1, SEX_F1 = "Project score (mean of the two)", "ADHD F1 (weighted)", "Sex F1 (weighted)"
row = {r["Model"]: r for r in table1}
num = lambda m, col=SCORE: float(row[m][col].split(" ")[0])
sd = lambda m, col=SCORE: float(row[m][col].split(" ")[-1])
folds = {}
for r in read("cv_fold_scores.csv"):
    folds.setdefault(r["model"], {})[int(r["fold"])] = r
by_sex = {r["model"]: r for r in read("adhd_recall_by_sex.csv")}
table2 = read("table2.csv") if (OUT / "table2.csv").exists() else None
# Holdout runs logged by the notebook: (date and time, holdout project score, model).
runs = re.findall(r"^(\S+ \S+)\s+holdout project score ([\d.]+)\s+model: (.+?)\s+seed:",
                  (OUT / "run_log.txt").read_text(encoding="utf-8"), flags=re.M) if (OUT / "run_log.txt").exists() else []
# The one Kaggle late submission of the frozen model (written by hand from the Kaggle CLI; not a notebook output).
KAGGLE_FILE = HERE / "kaggle_late_submission.json"
kaggle = json.loads(KAGGLE_FILE.read_text(encoding="utf-8")) if KAGGLE_FILE.exists() else None

# Facts the notebook printed in its last run.
text = "\n".join("".join(o.get("text", "")) for c in json.load(open(NOTEBOOK, encoding="utf-8"))["cells"]
                 if c["cell_type"] == "code" for o in c.get("outputs", []) if o.get("output_type") == "stream")


def printed(pattern):
    m = re.search(pattern, text)
    assert m, f"not found in the notebook output: {pattern}"
    return m.groups()


run_started, = printed(r"Run started\s*:\s*([\d-]+ [\d:]+)")
python, = printed(r"Python\s*:\s*([\d.]+)")
versions, = printed(r"numpy / pandas / scikit-learn: ([^\n]+)")
n_dev, n_holdout, n_test = printed(r"Development set: (\d+) children \| holdout: (\d+) \| Kaggle test: (\d+)")
shuffle_adhd, shuffle_sex = printed(r"Mean shuffled-label AUC: \{'auc_ADHD_Outcome': ([\d.]+), 'auc_Sex_F': ([\d.]+)\}")
final_adhd, final_sex = printed(r"Final configuration on shuffled labels, out-of-fold AUC: "
                                r"\{'ADHD_Outcome': ([\d.]+), 'Sex_F': ([\d.]+)\}")
minutes, = printed(r"Notebook finished in ([\d.]+) min")


def compare(base, cand):
    diffs = [float(folds[cand][k]["project_score"]) - float(folds[base][k]["project_score"]) for k in folds[base]]
    mean = sum(diffs) / len(diffs)
    won = sum(d > 0 for d in diffs)
    return mean, won, mean > 0 and won >= 4


PAIRS = ([(METADATA, "LR, metadata + profile features"), (METADATA, "LR, metadata + site and scan location"),
          (METADATA, PREVIOUS), (METADATA, PER_TARGET)]
         + [(PER_TARGET, m) for m in row if m.startswith("Per target")]
         + [("LR, metadata + connectome, no class weights", "Metric rule: metadata + connectome"),
            ("Per target, no class weights", "Metric rule: per target"),
            ("Joint 4-class LR, metadata + connectome", "Metric rule: joint 4-class LR"),
            ("LR, connectome only", TANGENT), (TANGENT, "LR, tangent space, unstandardised"), (TANGENT, AVERAGE),
            (PREVIOUS, TANGENT_SEX), (TANGENT_SEX, AVERAGE_SEX)]
         + [(PREVIOUS, m) for m in row if m.endswith("engineered connectome, tuned thresholds")]
         + [(AVERAGE_SEX, FINAL)])
PAIRS = [p for p in PAIRS if p[0] in row and p[1] in row]
gain, won_final, _ = compare(PREVIOUS, FINAL)

pos = lambda v: max(0.0, min(100.0, (v - LO) / (HI - LO) * 100))


def dot_rows():
    out = []
    for m in sorted(row, key=lambda m: -num(m)):
        mean, s = num(m), sd(m)
        cls = "row final" if m == FINAL else "row"
        off = mean < LO
        label = esc(m) + (" <b>(final)</b>" if m == FINAL else "")
        mark = ('<i class="off">◂</i>' if off else
                f'<i class="sd" style="left:{pos(mean - s):.2f}%;width:{pos(mean + s) - pos(mean - s):.2f}%"></i>'
                f'<i class="dot" style="left:{pos(mean):.2f}%"></i>')
        out.append(f'<div class="{cls}"><span class="lab">{label}</span><span class="trk">'
                   f'<i class="ref" style="left:{pos(num(FLOOR)):.2f}%"></i>{mark}</span>'
                   f'<span class="val">{esc(row[m][SCORE])}</span></div>')
    return "\n".join(out)


def ticks():
    vals = [round(LO + 0.02 * i, 2) for i in range(1, int((HI - LO) / 0.02) + 1)]
    return "".join(f'<i class="tk{" alt" if i % 2 else ""}" style="left:{pos(v):.2f}%">{v:.2f}</i>'
                   for i, v in enumerate(vals))


def dumbbells():
    lo, hi = 0.74, 0.84
    p = lambda v: (v - lo) / (hi - lo) * 100
    out = []
    for k in sorted(folds[FINAL]):
        a, b = float(folds[PREVIOUS][k]["project_score"]), float(folds[FINAL][k]["project_score"])
        out.append(f'<div class="row"><span class="lab">Fold {k + 1}</span><span class="trk">'
                   f'<i class="bar" style="left:{p(a):.2f}%;width:{p(b) - p(a):.2f}%"></i>'
                   f'<i class="dot grey" style="left:{p(a):.2f}%"></i><i class="dot" style="left:{p(b):.2f}%"></i>'
                   f'</span><span class="val">{a:.3f} → <b>{b:.3f}</b></span></div>')
    return "\n".join(out)


def table1_html():
    heads = ["Model", "ADHD F1", "Sex F1", "Project score", "ADHD acc.", "Sex acc."]
    cols = ["Model", ADHD_F1, SEX_F1, SCORE, "ADHD accuracy", "Sex accuracy"]
    body = "".join(
        f'<tr{" class=final" if r["Model"] == FINAL else ""}>'
        + "".join(f'<td data-l="{h}">{esc(r[c])}</td>' for h, c in zip(heads, cols)) + "</tr>"
        for r in table1)
    return "<thead><tr>" + "".join(f"<th>{h}</th>" for h in heads) + f"</tr></thead><tbody>{body}</tbody>"


def decisions_html():
    body = ""
    for base, cand in PAIRS:
        mean, won, keep = compare(base, cand)
        delta = f"{mean:+.3f}".replace("+0.000", "0.000").replace("-0.000", "0.000")
        body += (f'<tr{" class=final" if cand == FINAL else ""}><td data-l="Change">{esc(cand)}</td>'
                 f'<td data-l="Against">{esc(base)}</td><td data-l="Δ score">{delta}</td>'
                 f'<td data-l="Folds won">{won} of 5</td><td data-l="Kept">{"yes" if keep else "no"}</td></tr>')
    return ("<thead><tr><th>Change</th><th>Against</th><th>Δ score</th><th>Folds won</th><th>Kept</th></tr></thead>"
            f"<tbody>{body}</tbody>")


def table2_html():
    if not table2:
        return (f'<p class="note">Not scored yet. The {n_holdout} held-out children open once, after the model is '
                "frozen; the three proof runs then repeat that score.</p>")
    r = table2[0]
    assert r["Model"] == FINAL, "table2.csv was not written by the final model"
    rows = "".join(f"<tr><td>{esc(k)}</td><td>{esc(v)}</td></tr>" for k, v in r.items() if k != "Model")
    return (f'<p class="note">The final model, refitted on all {n_dev} development children and scored once on the '
            f"{n_holdout} held-out children: project score {esc(r['Project score'])}, against "
            f"{esc(row[FINAL][SCORE])} in cross-validation.</p>"
            '<div class="scroll"><table class="t2"><thead><tr><th>Measure</th><th>Held out</th></tr></thead>'
            f"<tbody>{rows}</tbody></table></div>")


s = by_sex[FINAL]
proof = [r for r in runs if r[2] == FINAL][-3:]
fill = {
    "TITLE_FINDING": f"Tangent-space features for sex and LightGBM for ADHD lift the cross-validated score from "
                     f"{num(PREVIOUS):.3f} to {num(FINAL):.3f}",
    "FINAL_SCORE": esc(row[FINAL][SCORE]), "GAIN": f"{gain:+.3f}", "WON": str(won_final),
    "PREV": f"{num(PREVIOUS):.3f}", "SEX_F1": f"{num(FINAL, SEX_F1):.3f}", "SEX_PREV": f"{num(PREVIOUS, SEX_F1):.3f}",
    "ADHD_F1": f"{num(FINAL, ADHD_F1):.3f}", "ADHD_NOTE": f"up from {num(PREVIOUS, ADHD_F1):.3f}; always predicting ADHD gives {num(FLOOR, ADHD_F1):.3f}",
    "FINAL_DESC": f"ADHD from LightGBM on M + G, sex from the average of two T models; refitted on all {n_dev} "
                  "development children",
    "HOLD_LEDE": (f"the {n_holdout} held-out children were opened once, after the model was frozen, and gave a "
                  f"project score of {table2[0]['Project score']}" if table2
                  else f"the {n_holdout} held-out children stay locked until the model is frozen"),
    "REPEAT": (f"three fresh runs of the frozen notebook ({proof[0][0]} to {proof[-1][0]}) logged the same holdout "
               f"project score, {proof[0][1]}" if len(proof) == 3 and len({r[1] for r in proof}) == 1 else
               "two fresh runs on 29 Nov gave identical tables and submission.csv; three proof runs follow the freeze"),
    "KAGGLE_NOTE": (f"One late submission of the frozen model on {kaggle['date']} scored {kaggle['private']:.3f} on the "
                    f"private and {kaggle['public']:.3f} on the public leaderboard, below the holdout's "
                    f"{table2[0]['Project score']}: Kaggle's test children were enrolled in later years than ours and "
                    "almost all at a study site that supplied few of ours, so some drop is expected. It is a second "
                    "result, used for no decision." if kaggle and table2 else
                    "A comparable figure will come from one late submission of the frozen model."),
    "STATUS": ("The model was frozen on 6 December 2026, and the holdout was then scored once."
               if table2 else "Results are provisional until the model is frozen and the holdout is scored."),
    "FLOOR": f"{num(FLOOR):.3f}", "N_DEV": n_dev, "N_HOLD": n_holdout,
    "N_TEST": n_test, "N_ROWS": str(len(table1)), "DOT_ROWS": dot_rows(), "TICKS": ticks(),
    "REF_POS": f"{pos(num(FLOOR)):.2f}", "DUMBBELLS": dumbbells(), "TABLE1": table1_html(),
    "DECISIONS": decisions_html(), "TABLE2": table2_html(),
    "BASE_05": f"{num('Logistic regression, metadata (baseline)'):.3f}", "BASE_TUNED": f"{num(METADATA):.3f}",
    "TANGENT_SEX": f"{num(TANGENT, SEX_F1):.3f}", "AVERAGE_SEX": f"{num(AVERAGE, SEX_F1):.3f}",
    "RAW_SEX": f"{num('LR, connectome only', SEX_F1):.3f}",
    **{key: f"{float(s[col]):.3f}" for key, col in [("REC_G", "adhd_recall_girls"), ("REC_B", "adhd_recall_boys"),
                                                     ("FPR_G", "adhd_fpr_girls"), ("FPR_B", "adhd_fpr_boys")]},
    "LESS": s["folds_girls_found_less"],
    "SHUF_A": shuffle_adhd, "SHUF_S": shuffle_sex, "FIN_A": final_adhd, "FIN_S": final_sex,
    "PYTHON": python, "VERSIONS": esc(versions), "MINUTES": f"{float(minutes):.0f}", "RUN": run_started,
    "LB": " and ".join(f"{k} {v:.3f}" for k, v in LEADERBOARD.items()),
}
page = (HERE / "template.html").read_text(encoding="utf-8")
for key, value in fill.items():
    page = page.replace("{{" + key + "}}", value)
assert "{{" not in page, re.findall(r"\{\{\w+\}\}", page)
(HERE / "index.html").write_text(page, encoding="utf-8")
print("wrote", HERE / "index.html", f"({len(page):,} characters)")
