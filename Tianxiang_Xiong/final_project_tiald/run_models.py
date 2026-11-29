"""TiALD local benchmark. No test-label model/threshold selection.

Usage: python run_models.py --stage classical|tiroberta|figures|all
Inputs are the pinned, unchanged course train/validation/test CSV exports.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from importlib import metadata
from pathlib import Path

_VENDOR = Path(__file__).resolve().parent / "vendor"
if _VENDOR.is_dir() and str(_VENDOR) not in sys.path:
    sys.path.insert(0, str(_VENDOR))

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
SCRIPTS = ["geez", "latin", "mixed"]
LABELS = {"Not Abusive": 0, "Abusive": 1}
EXPECTED = {
    "train": {"geez": (4946, 3469), "latin": (103, 748), "mixed": (1931, 1120)},
    "validation": {"geez": (190, 166), "latin": (2, 35), "mixed": (58, 49)},
    "test": {"geez": (312, 300), "latin": (14, 56), "mixed": (124, 94)},
}


def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def load_data():
    OUT.mkdir(parents=True, exist_ok=True)
    frames = {}
    audit = []
    for split in EXPECTED:
        path = ROOT / "input" / f"{split}.csv"
        d = pd.read_csv(path, keep_default_na=False, dtype={"sample_id": str})
        assert {"sample_id", "comment_clean", "abusiveness", "comment_script"}.issubset(d.columns)
        assert d.sample_id.is_unique
        assert set(d.abusiveness) == set(LABELS)
        assert set(d.comment_script) == set(SCRIPTS)
        for field in ["sample_id", "comment_clean", "abusiveness", "comment_script"]:
            assert not d[field].astype(str).str.strip().eq("").any(), (split, field)
        d["y"] = d.abusiveness.map(LABELS).astype(int)
        for script, (pos, neg) in EXPECTED[split].items():
            sub = d[d.comment_script.eq(script)]
            assert int(sub.y.sum()) == pos and int((sub.y == 0).sum()) == neg
            audit.append(dict(split=split, script=script, abusive=pos, not_abusive=neg, total=pos + neg))
        frames[split] = d
    ids = pd.concat([d.sample_id for d in frames.values()])
    assert ids.is_unique
    pd.DataFrame(audit).to_csv(OUT / "verified_script_label_counts.csv", index=False)
    overlap = []
    for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        overlap.append(dict(split_a=a, split_b=b, shared_clean_text_values=len(set(frames[a].comment_clean) & set(frames[b].comment_clean))))
    pd.DataFrame(overlap).to_csv(OUT / "verified_text_overlap.csv", index=False)
    return frames


def wilson(k, n):
    if n == 0:
        return (float("nan"), float("nan"))
    z = 1.959963984540054
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (0.0 if k == 0 else max(0.0, mid - half),
            1.0 if k == n else min(1.0, mid + half))


def evaluate(frame, pred, probability, model, family, **extra):
    pred = np.asarray(pred, dtype=int)
    probability = np.asarray(probability, dtype=float)
    assert len(frame) == len(pred) == len(probability)
    assert np.isfinite(probability).all() and ((probability >= 0) & (probability <= 1)).all()
    rows = []
    for group in ["overall"] + SCRIPTS:
        mask = np.ones(len(frame), dtype=bool) if group == "overall" else frame.comment_script.eq(group).to_numpy()
        y, p = frame.y.to_numpy()[mask], pred[mask]
        tn, fp, fn, tp = map(int, confusion_matrix(y, p, labels=[0, 1]).ravel())
        neg, pos = tn + fp, tp + fn
        fl, fu = wilson(fp, neg)
        nl, nu = wilson(fn, pos)
        rows.append(dict(model=model, family=family, group=group, n=len(y), n_abusive=pos,
            n_not_abusive=neg, accuracy=accuracy_score(y, p),
            macro_f1=f1_score(y, p, labels=[0, 1], average="macro", zero_division=0),
            abusive_f1=f1_score(y, p, pos_label=1, zero_division=0),
            tn=tn, fp=fp, fn=fn, tp=tp,
            fpr=fp / neg if neg else float("nan"), fpr_ci_low=fl, fpr_ci_high=fu,
            fnr=fn / pos if pos else float("nan"), fnr_ci_low=nl, fnr_ci_high=nu, **extra))
    predictions = frame[["sample_id", "comment_script", "y"]].copy()
    predictions["prediction"] = pred
    predictions["p_abusive"] = probability
    predictions["model"] = model
    predictions["family"] = family
    for key, value in extra.items():
        predictions[key] = value
    return rows, predictions


def vectorizer():
    return TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2,
        max_features=100000, sublinear_tf=True, lowercase=True, dtype=np.float64)


def classifier(c):
    return LogisticRegression(C=c, solver="liblinear", max_iter=2000, random_state=42)


def class_preserving_weights(train, latin_multiplier):
    weights = np.where(train.comment_script.eq("latin"), latin_multiplier, 1.0)
    for label in [0, 1]:
        mask = train.y.eq(label).to_numpy()
        weights[mask] *= mask.sum() / weights[mask].sum()
        assert np.isclose(weights[mask].sum(), mask.sum())
    return weights


def fixed_size_subset(train, latin_fraction, seed):
    """600 unique rows; 340 abusive / 260 normal; Latin 10/20/30% within each label.

    Per-cell deterministic permutations make subsets nested within each seed.
    Non-Latin Ge'ez/mixed proportions follow their original within-label mix.
    """
    selected = []
    for label, n_label in [(1, 340), (0, 260)]:
        n_latin = round(n_label * latin_fraction)
        others = train[train.y.eq(label) & ~train.comment_script.eq("latin")]
        n_geez = round((n_label - n_latin) * others.comment_script.eq("geez").mean())
        sizes = {"latin": n_latin, "geez": n_geez, "mixed": n_label - n_latin - n_geez}
        for group_i, group in enumerate(SCRIPTS):
            cell = train.index[train.y.eq(label) & train.comment_script.eq(group)].to_numpy()
            rng = np.random.default_rng(seed + 10000 * label + 100 * group_i)
            assert sizes[group] <= len(cell)
            selected.extend(rng.permutation(cell)[:sizes[group]].tolist())
    sub = train.loc[selected].copy()
    assert len(sub) == sub.sample_id.nunique() == 600
    assert sub.y.sum() == 340
    assert sub.comment_script.eq("latin").sum() == round(600 * latin_fraction)
    return sub


def classical():
    started = time.time()
    frames = load_data()
    tr, va, te = [frames[x] for x in ["train", "validation", "test"]]
    vec = vectorizer()
    xtr = vec.fit_transform(tr.comment_clean)
    xva = vec.transform(va.comment_clean)
    print(f"TF-IDF: {xtr.shape}, train-only fitted vocabulary", flush=True)
    candidates, fitted = [], {}
    for c in [0.5, 1.0, 2.0, 4.0]:
        model = classifier(c).fit(xtr, tr.y)
        p = model.predict_proba(xva)[:, list(model.classes_).index(1)]
        score = f1_score(va.y, (p >= 0.5).astype(int), labels=[0, 1], average="macro", zero_division=0)
        candidates.append(dict(C=c, validation_macro_f1=score, threshold=0.5))
        fitted[c] = model
        print(f"validation C={c}: macro-F1={score:.6f}", flush=True)
    pd.DataFrame(candidates).to_csv(OUT / "validation_C_selection.csv", index=False)
    # Ties prefer the smaller C; test labels have not been evaluated here.
    best = sorted(candidates, key=lambda r: (-r["validation_macro_f1"], r["C"]))[0]
    c = best["C"]
    save_json(OUT / "selected_classical_settings.json", dict(
        selected_C=c, selection="highest overall validation macro-F1; ties smaller C", threshold=0.5,
        vectorizer=dict(analyzer="char", ngram_range=[3, 5], min_df=2, max_features=100000, sublinear_tf=True, lowercase=True),
        vocabulary_size=xtr.shape[1], classifier=dict(solver="liblinear", max_iter=2000, random_state=42),
        weighting_grid=[1, 2, 4], weighting_normalization="within each true label, preserve original total weight",
        fixed_size_experiment=dict(n_train=600, abusive=340, not_abusive=260, latin_fractions=[0.1, 0.2, 0.3], seeds=[13, 42, 77, 101, 202], replacement=False),
        preprocessing="source comment_clean unchanged; TF-IDF lowercases; Unicode script retained",
        test_selection="none; all predeclared experimental conditions reported"))
    xte = vec.transform(te.comment_clean)
    metrics, predictions, validation_runs, cell_counts = [], [], [], []

    dummy = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(tr), 1)), tr.y)
    p = dummy.predict_proba(np.zeros((len(te), 1)))[:, list(dummy.classes_).index(1)]
    rows, pr = evaluate(te, dummy.predict(np.zeros((len(te), 1))), p, "Majority", "baseline")
    metrics.extend(rows); predictions.append(pr)
    for multiplier in [1, 2, 4]:
        model = fitted[c] if multiplier == 1 else classifier(c).fit(xtr, tr.y, sample_weight=class_preserving_weights(tr, multiplier))
        name = "TFIDF_LR" if multiplier == 1 else f"TFIDF_LR_LatinWeight{multiplier}"
        p = model.predict_proba(xte)[:, list(model.classes_).index(1)]
        rows, pr = evaluate(te, (p >= 0.5).astype(int), p, name, "full_train", latin_weight=multiplier, train_n=len(tr))
        metrics.extend(rows); predictions.append(pr)
        vp = model.predict_proba(xva)[:, list(model.classes_).index(1)]
        vr, _ = evaluate(va, (vp >= .5).astype(int), vp, name, "full_train", latin_weight=multiplier)
        validation_runs.extend(vr)
        if multiplier == 1:
            joblib.dump(dict(vectorizer=vec, classifier=model, threshold=.5, label_mapping=LABELS), OUT / "tfidf_lr.joblib", compress=3)
        print(f"completed {name}", flush=True)
    # This separately labeled experiment changes real sample counts, without duplication.
    # Its tiny 600-row budgets must not be conflated with the full-data benchmark.
    for seed in [13, 42, 77, 101, 202]:
        for fraction in [.1, .2, .3]:
            sub = fixed_size_subset(tr, fraction, seed)
            sv = vectorizer()
            sx = sv.fit_transform(sub.comment_clean)
            sm = classifier(c).fit(sx, sub.y)
            name = f"LR600_Latin{int(fraction * 100)}_Seed{seed}"
            for (group, y), count in sub.groupby(["comment_script", "y"]).size().items():
                cell_counts.append(dict(model=name, seed=seed, latin_fraction=fraction, script=group, y=int(y), unique_n=int(count)))
            for split, target in [("validation", va), ("test", te)]:
                p = sm.predict_proba(sv.transform(target.comment_clean))[:, list(sm.classes_).index(1)]
                rows, pr = evaluate(target, (p >= .5).astype(int), p, name, "fixed600", seed=seed, latin_fraction=fraction, train_n=600)
                if split == "test":
                    metrics.extend(rows); predictions.append(pr)
                else:
                    validation_runs.extend(rows)
            print(f"completed {name}", flush=True)
    pd.DataFrame(metrics).to_csv(OUT / "classical_test_metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(OUT / "classical_test_predictions.csv", index=False)
    pd.DataFrame(validation_runs).to_csv(OUT / "classical_validation_metrics.csv", index=False)
    pd.DataFrame(cell_counts).to_csv(OUT / "fixed600_training_cell_counts.csv", index=False)
    subset = pd.DataFrame(metrics).query("family == 'fixed600'")
    summary = subset.groupby(["latin_fraction", "group"])[["accuracy", "macro_f1", "fpr", "fnr"]].agg(["mean", "std", "min", "max"])
    summary.columns = ["_".join(x) for x in summary.columns]
    summary.reset_index().to_csv(OUT / "fixed600_seed_summary.csv", index=False)
    save_json(OUT / "classical_execution.json", dict(status="completed", seconds=round(time.time()-started, 2), test_models=19))
    print(pd.DataFrame(metrics).query("family != 'fixed600'")[["model", "group", "accuracy", "macro_f1", "fp", "fn", "fpr", "fnr"]].to_string(index=False), flush=True)


def tiroberta():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    started = time.time()
    frames = load_data()
    model_path = ROOT / "models" / "tiroberta"
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    model, loading_info = AutoModelForSequenceClassification.from_pretrained(
        str(model_path), local_files_only=True, output_loading_info=True, attn_implementation="eager")
    assert not loading_info.get("missing_keys") and not loading_info.get("mismatched_keys"), loading_info
    model.eval()
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    positive = [key for key, value in id2label.items() if value.strip().lower() == "abusive"]
    assert len(positive) == 1, f"Verify model label mapping manually: {id2label}"
    positive_id = positive[0]
    assert model.config.num_labels == 2
    meta = dict(model=json.loads((ROOT / "models" / "model_revision.json").read_text()),
        id2label=id2label, positive_id=positive_id, max_length=256, batch_size=8,
        device="cpu", torch_threads=torch.get_num_threads(), threshold=.5,
        input="comment_clean", adaptation="authors' fine-tuned checkpoint; no new fine-tuning",
        validation_policy="descriptive; no parameter or threshold selection", attention="eager",
        loading_info=loading_info)
    all_metrics, all_pred, truncation = [], [], []
    for split in ["validation", "test"]:
        frame = frames[split]
        probs, lengths = [], []
        texts = frame.comment_clean.tolist()
        for start in range(0, len(texts), 8):
            batch = texts[start:start+8]
            original = tokenizer(batch, truncation=False, padding=False)
            lengths.extend(len(x) for x in original["input_ids"])
            encoded = tokenizer(batch, truncation=True, max_length=256, padding=True, return_tensors="pt")
            with torch.inference_mode():
                values = torch.softmax(model(**encoded).logits, dim=-1)[:, positive_id].cpu().numpy()
            probs.extend(values.tolist())
            if start % 80 == 0:
                print(f"TiRoBERTa {split}: {min(start+8,len(texts))}/{len(texts)}", flush=True)
        probability = np.array(probs)
        rows, predictions = evaluate(frame, (probability >= .5).astype(int), probability, "TiRoBERTa", "authors_checkpoint")
        all_metrics.extend([dict(split=split, **r) for r in rows])
        predictions["split"] = split
        all_pred.append(predictions)
        lengths = np.array(lengths)
        for group in ["overall"] + SCRIPTS:
            mask = np.ones(len(frame), dtype=bool) if group == "overall" else frame.comment_script.eq(group).to_numpy()
            truncation.append(dict(split=split, group=group, n=int(mask.sum()), truncated_n=int((lengths[mask] > 256).sum()),
                truncated_fraction=float((lengths[mask] > 256).mean()), max_original_tokens=int(lengths[mask].max())))
    pd.DataFrame(all_metrics).to_csv(OUT / "tiroberta_metrics.csv", index=False)
    pd.concat(all_pred, ignore_index=True).to_csv(OUT / "tiroberta_predictions.csv", index=False)
    pd.DataFrame(truncation).to_csv(OUT / "tiroberta_truncation.csv", index=False)
    meta.update(status="completed", seconds=round(time.time()-started, 2))
    save_json(OUT / "tiroberta_execution.json", meta)
    print(pd.DataFrame(all_metrics).query("split == 'test'")[["group", "accuracy", "macro_f1", "fp", "fn", "fpr", "fnr"]].to_string(index=False), flush=True)


def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    metrics = pd.read_csv(OUT / "classical_test_metrics.csv")
    if (OUT / "tiroberta_metrics.csv").exists():
        tm = pd.read_csv(OUT / "tiroberta_metrics.csv").query("split == 'test'").drop(columns="split")
        metrics = pd.concat([metrics, tm], ignore_index=True)
    metrics.to_csv(OUT / "all_test_metrics.csv", index=False)
    models = ["TFIDF_LR"] + (["TiRoBERTa"] if "TiRoBERTa" in metrics.model.values else [])
    primary = metrics[metrics.model.isin(["Majority"] + models)]
    primary.to_csv(OUT / "primary_test_metrics.csv", index=False)
    shown = metrics[metrics.model.isin(models) & metrics.group.ne("overall")]
    colors = {"TFIDF_LR": "#247792", "TiRoBERTa": "#B34D51"}
    fig, axs = plt.subplots(2, 2, figsize=(10, 7.6))
    x = np.arange(3)
    for ax, metric, title in zip(axs.ravel(), ["accuracy", "macro_f1", "fpr", "fnr"],
        ["A  Accuracy", "B  Macro-F1", "C  False-positive rate", "D  False-negative rate"]):
        for mi, model in enumerate(models):
            sub = shown[shown.model.eq(model)].set_index("group").loc[SCRIPTS]
            shift = (mi - (len(models)-1)/2) * .12
            errors = None
            if metric in ["fpr", "fnr"]:
                errors = np.vstack([sub[metric]-sub[metric+"_ci_low"], sub[metric+"_ci_high"]-sub[metric]])
            ax.errorbar(x+shift, sub[metric], yerr=errors, fmt="o", markersize=6, capsize=4, color=colors[model], label=model.replace("TFIDF_LR", "TF-IDF + LR"))
            if metric in ["fpr", "fnr"]:
                den = "n_not_abusive" if metric == "fpr" else "n_abusive"
                num = "fp" if metric == "fpr" else "fn"
                for xi, (_, r) in enumerate(sub.iterrows()):
                    ax.annotate(f"{int(r[num])}/{int(r[den])}", (xi+shift, r[metric]), xytext=(5, 7 if mi == 0 else -14), textcoords="offset points", fontsize=8, color=colors[model])
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xticks(x, ["Ge'ez\nn=612", "Latin\nn=70", "Mixed\nn=218"])
        ax.set_ylim(-.04, 1.07)
        ax.grid(axis="y", alpha=.2)
    axs[0, 0].legend(loc="lower left", fontsize=9)
    fig.suptitle("Figure 4. Same test set; different writing systems", fontsize=15, fontweight="bold")
    fig.text(.5, .015, "900 official test comments | Abusive = positive | one threshold: 0.5\nFPR/FNR bars: 95% Wilson intervals; labels: errors / eligible comments. Latin FNR uses 14 cases.", ha="center", fontsize=9)
    fig.tight_layout(rect=[0, .065, 1, .95])
    fig.savefig(OUT / "Figure_4_Initial_Findings.png", dpi=220)
    fig.savefig(OUT / "Figure_4_Initial_Findings.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6.6))
    ax.set_xlim(0, 10); ax.set_ylim(0, 7); ax.axis("off")
    def box(x, y, w, h, text, color="#E7F0F4"):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.08",facecolor=color,edgecolor="#657C89"))
        ax.text(x+w/2,y+h/2,text,ha="center",va="center",fontsize=10)
    def arrow(a,b): ax.annotate("",xy=b,xytext=a,arrowprops=dict(arrowstyle="->",color="#657C89",lw=1.5))
    box(.3,5.5,9.4,.85,"Pinned course CSVs | official splits retained | text -> abusive label\nTrain 12,317 / Validation 500 / Test 900")
    box(.3,3.7,4.3,1,"Train-only character TF-IDF + LR\nC chosen by validation macro-F1\nWeights 1/2/4; fixed 600-row ratios")
    box(5.4,3.7,4.3,1,"Authors' fine-tuned TiRoBERTa\nLocal CPU inference; no new fine-tuning")
    arrow((2.4,5.5),(2.4,4.7)); arrow((7.5,5.5),(7.5,4.7))
    box(.3,1.9,9.4,1,"Unchanged test set; threshold fixed at 0.5\nAccuracy / Macro-F1 / group FPR & FNR + counts + Wilson intervals")
    arrow((2.4,3.7),(2.4,2.9)); arrow((7.5,3.7),(7.5,2.9))
    box(.3,.25,4.3,.9,"Execution record\nPinned versions, settings and hashes", "#FAEBD7")
    box(5.4,.25,4.3,.9,"Interpretation limits\n14 Latin positive tests; no causal claim", "#FAEBD7")
    arrow((2.4,1.9),(2.4,1.15)); arrow((7.5,1.9),(7.5,1.15))
    ax.set_title("Figure 3. Reproducible modeling and evaluation",fontweight="bold",fontsize=15,pad=14)
    fig.tight_layout()
    fig.savefig(OUT / "Figure_3_ML_Methodology.png", dpi=220)
    fig.savefig(OUT / "Figure_3_ML_Methodology.pdf")
    plt.close(fig)

    fixed = pd.read_csv(OUT / "fixed600_seed_summary.csv")
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, group in zip(axs, SCRIPTS):
        sub = fixed[fixed.group.eq(group)].sort_values("latin_fraction")
        for metric, color in [("fpr", "#247792"), ("fnr", "#B34D51")]:
            ax.errorbar(sub.latin_fraction*100,sub[metric+"_mean"],yerr=sub[metric+"_std"],fmt="o-",color=color,label=metric.upper(),capsize=3)
        ax.set_title(group.title()); ax.set_ylim(-.05,1.05); ax.set_xticks([10,20,30]); ax.grid(alpha=.2)
        ax.set_xlabel("Latin share of 600 training rows (%)")
    axs[0].legend()
    fig.suptitle("Training-composition sensitivity | 5 paired seeds | error bars = seed SD",fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "Training_Ratio_Sensitivity.png",dpi=200)
    plt.close(fig)
    print(primary[["model", "group", "accuracy", "macro_f1", "fp", "fn", "fpr", "fnr"]].to_string(index=False),flush=True)


def environment():
    versions = {}
    for package in ["numpy", "pandas", "scikit-learn", "scipy", "matplotlib", "joblib", "torch", "transformers", "tokenizers", "safetensors", "huggingface-hub"]:
        try: versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError: versions[package] = None
    save_json(OUT / "environment.json", dict(python=platform.python_version(), system=platform.platform(), packages=versions))


def self_check():
    # Nontrivial metric check: positive class must not be inverted, undefined rates remain NaN.
    f = pd.DataFrame({"sample_id": list("abcd"), "comment_script": ["geez", "geez", "latin", "mixed"], "y": [0, 1, 0, 1]})
    r, _ = evaluate(f, [1, 0, 0, 1], [.8,.2,.1,.9], "check", "check")
    a = r[0]
    assert (a["tn"],a["fp"],a["fn"],a["tp"]) == (1,1,1,1)
    assert a["fpr"] == a["fnr"] == .5
    assert math.isnan(next(v for v in r if v["group"] == "latin")["fnr"])
    lo, hi = wilson(0, 14)
    assert lo == 0 and hi > .2
    print("Metric self-check passed (synthetic check only).",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["classical", "tiroberta", "figures", "all", "check"], default="all")
    args = p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    self_check()
    if args.stage in ["classical", "all"]: classical()
    if args.stage in ["tiroberta", "all"]: tiroberta()
    if args.stage in ["figures", "all"]: figures()
    environment()
