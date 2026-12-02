"""h_opaque_region_built_by_reading を確かめる: 名前を無意味にした式の文字列を通すとき、中点が成員に落ちる度合いは、読む層で上がるか。

仮説（exp.yaml、#1055）: v_raise([layer_choice, opaque_expression], midpoint_membership)。
  #1054（h_region_built_by_reading、反証）では、表示語を通すと、T は層 0（入力の埋め込み）で最も高く（0.624）、
  表示語の字の重なりの T（0.624）と同じだった。#963（h_region_by_opaque_expression、支持）では、式の文字列を通すと層 8 で 0.681。
  式の文字列でも層 0 で決まっているのか、読む層で上がるのかを問う。

手順（#1054 の geo_region_built_by_reading と同じ。違うのは、モデルに通す文字列だけ）:
  通す文字列は #963 の render（geo_region_by_opaque_expression から読み込む）。表示語は通さない。
  「を前に置き、文字列のトークン位置の平均で読む。読む層: 0・1・2・4・8・14・20・28。
  概念・群・式の特徴・T・帰無は #960 の関数。
  比べ: D = T(層 8) − T(層 0)。D の帰無は群ごとの符号反転、2000 回、default_rng(0)。
  記録だけ: 通した文字列そのものの字の 2-gram の重なりを物差しにした T_text（層ごと）。
    モデルに見える字の重なりが、式の特徴の重なりとどれだけ重なるかの目安。
判定（事前に決める）:
  支持: D ≥ 0.03 かつ p ≤ 0.05。
  そうでなければ反証。

開示（結果を見る前に分かっていること）:
  - 層 8 の値は #963 と同じ読み方なので、0.681 前後になる見込み。
  - 文字列は長い（最長 294 字）ので、括弧・キーなど形の記号が平均に多く入る。
  - 文字列が同じ概念は同じベクトルになる（#963 と同じ。759 の概念から 511 通り）。
  - 群の大きさは偏る。D の帰無の実効の数は群の数（40 余り）。
使い方:
  python exp/experiments/geo_opaque_region_built_by_reading.py
"""
import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "exp/experiments/results/geo_opaque_region_built_by_reading.json"
LAYERS = (0, 1, 2, 4, 8, 14, 20, 28)
LO, HI = 0, 8
N_NULL = 2000


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def vectors(g1, words):
    tok = g1.AutoTokenizer.from_pretrained(g1.MODEL)
    model = g1.AutoModelForCausalLM.from_pretrained(g1.MODEL, dtype=torch.float32)
    model.eval()
    p = len(tok("「", add_special_tokens=False)["input_ids"])
    out = {L: {} for L in LAYERS}
    with torch.no_grad():
        for w in words:
            ids = tok("「" + w, add_special_tokens=False, return_tensors="pt")["input_ids"]
            assert ids.shape[1] > p, w
            hs = model(ids, output_hidden_states=True).hidden_states
            for L in LAYERS:
                out[L][w] = hs[L][0, p:].mean(0).double()
    return out


def main():
    g1 = load("geo1", "exp/experiments/geo_axis_readout_midpoint.py")
    g2 = load("geo2", "exp/experiments/geo_region_by_expression.py")
    g3 = load("geo3", "exp/experiments/geo_region_by_opaque_expression.py")
    N = g2.system()
    concepts = sorted(q for q, n in N.items() if isinstance(n, dict)
                      and isinstance(n.get("extends"), str) and isinstance(n.get("display"), str))
    disp = {q: g3.render(N, q) for q in concepts}
    feat = {q: g2.features(N, q) for q in concepts}
    groups = {}
    for q in concepts:
        groups.setdefault(N[q]["extends"], []).append(q)
    groups = {g: ms for g, ms in sorted(groups.items()) if len(ms) >= g2.MIN_GROUP}
    SF = g2.simmats(groups, feat)
    ST = g2.simmats(groups, {q: g2.bigrams(disp[q]) for q in concepts})
    vec = vectors(g1, sorted(set(disp.values())))
    idx = {q: i for i, q in enumerate(concepts)}
    summary = {"n_concepts": len(concepts), "n_groups": len(groups),
               "n_texts": len(set(disp.values())), "n_pairs": sum(len(ms) * (len(ms) - 1) // 2 for ms in groups.values())}
    per_group, sums = {}, {}
    for L in LAYERS:
        X = torch.stack([vec[L][disp[q]] for q in concepts])
        X = X - X.mean(0, keepdim=True)
        tab = g2.nearest_table(groups, X, idx)
        T, per = g2.stat(groups, tab, SF)
        nl = g2.null(groups, tab, SF, 0)
        summary[f"T_L{L}"] = T
        summary[f"null_mean_L{L}"] = sum(nl) / len(nl)
        summary[f"p_L{L}"] = sum(1 for v in nl if v >= T) / len(nl)
        per_group[f"L{L}"] = per
        summary[f"T_text_L{L}"], _ = g2.stat(groups, tab, ST)
        sums[L] = {g: per[g] * len(tab[g]) for g in groups}
        cnt = sum(len(tab[g]) for g in groups)
    gs = list(groups)
    diff = np.array([sums[HI][g] - sums[LO][g] for g in gs])
    D = float(diff.sum() / cnt)
    rng = np.random.default_rng(0)
    nl = [float((diff * rng.choice([-1.0, 1.0], size=len(gs))).sum() / cnt) for _ in range(N_NULL)]
    summary["D"] = D
    summary["p_D"] = sum(1 for v in nl if v >= D) / len(nl)
    j = "support" if D >= 0.03 and summary["p_D"] <= 0.05 else "refute"
    rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    OUT.write_text(json.dumps({"_source": "exp/experiments/geo_opaque_region_built_by_reading.py", "_commit": rev, "model": g1.MODEL,
                               "summary": summary, "judgment": {"h_opaque_region_built_by_reading": j},
                               "groups": per_group}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    print(json.dumps({"h_opaque_region_built_by_reading": j}))


if __name__ == "__main__":
    main()
