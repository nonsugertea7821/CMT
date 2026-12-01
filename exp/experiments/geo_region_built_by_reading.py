"""h_region_built_by_reading を確かめる: 中点が成員に落ちる度合いは、語を読む途中の層で上がるか。

仮説（exp.yaml、#1052）: v_raise(layer_choice, midpoint_membership)。
  読み: 式の近さに沿った配置（区画）は、語のトークンの入力埋め込みの段ではまだ弱く、語を読む層を経て作られる。
  #1051 では、語のトークンの入力埋め込みの平均だけを入れて層 8 で読むと T = 0.542、語を入れて層 8 で読むと 0.615 だった。
  語そのものの層 0（入力の埋め込み）は測っていなかった。

手順（#960 の geo_region_by_expression と同じ物差し。違うのは読む層だけ）:
  モデル Qwen/Qwen2.5-1.5B-Instruct（ローカルのキャッシュ、float32、CPU、学習しない。重みはダウンロードしない）。
  「w を通し、w のトークン位置の平均で読む（#960 と同じ）。読む層: 0（入力の埋め込み）・1・2・4・8・14・20・28。
  概念・上位概念の群（4 つ以上）・式の特徴・中点の位置の得点・統計量 T・帰無は #960 の関数をそのまま読み込む。
  各層の T と、その帰無（概念と特徴の対応を群の中で入れ替える、2000 回、numpy の default_rng(0)）を記録する。
  比べ: D = T(層 8) − T(層 0)。
  D の帰無: 群ごとに、二つの層のラベルを入れ替える（群の組の pct の和の差の符号を反転する）。2000 回、default_rng(0)。p = D_null ≥ D の割合。
判定（事前に決める）:
  支持: D ≥ 0.03 かつ p ≤ 0.05。
  そうでなければ反証。
  層 1・2・4・14・20・28 は記録だけ（どの層で上がるかの形を見る）。

開示（結果を見る前に分かっていること）:
  - 層 8 の値は #960・#1051 と同じ読み方なので、0.615 前後になる見込み。
  - 層 0 は語のトークンの入力埋め込みの平均そのもの。#1051 の「入口だけ」は、これを一つの入力として層 8 まで通した値（0.542）で、層 0 の値とは違う。
  - 群の大きさは偏る（ontology.quality が組の大半）。D の帰無は群を単位にするので、実効の数は群の数（40 余り）。
  - 表示語が同じ概念は同じベクトルになる（#960 と同じ）。
使い方:
  python exp/experiments/geo_region_built_by_reading.py
"""
import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "exp/experiments/results/geo_region_built_by_reading.json"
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
    N = g2.system()
    concepts = sorted(q for q, n in N.items() if isinstance(n, dict)
                      and isinstance(n.get("extends"), str) and isinstance(n.get("display"), str))
    disp = {q: N[q]["display"] for q in concepts}
    feat = {q: g2.features(N, q) for q in concepts}
    groups = {}
    for q in concepts:
        groups.setdefault(N[q]["extends"], []).append(q)
    groups = {g: ms for g, ms in sorted(groups.items()) if len(ms) >= g2.MIN_GROUP}
    SF = g2.simmats(groups, feat)
    vec = vectors(g1, sorted(set(disp.values())))
    idx = {q: i for i, q in enumerate(concepts)}
    summary = {"n_concepts": len(concepts), "n_groups": len(groups),
               "n_pairs": sum(len(ms) * (len(ms) - 1) // 2 for ms in groups.values())}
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
    OUT.write_text(json.dumps({"_source": "exp/experiments/geo_region_built_by_reading.py", "_commit": rev, "model": g1.MODEL,
                               "summary": summary, "judgment": {"h_region_built_by_reading": j},
                               "groups": per_group}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    print(json.dumps({"h_region_built_by_reading": j}))


if __name__ == "__main__":
    main()
