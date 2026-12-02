"""h_region_beyond_text_overlap を確かめる: 通した文字列の字の重なりを除いても、中点が成員に落ちる度合いは偶然より上に残るか。

仮説（exp.yaml、#1058）: v_immune(midpoint_membership, label_token_positions)。
  #1054・#1056 で、区画の偏り T は層 0（入力の埋め込み）ですでに決まり、
  通した文字列の字の重なりを物差しにした T_text（約 0.80）がモデルの T（約 0.68）より高かった。
  モデルの偏りが、字の重なりを超えて式の近さを持つかを問う。

手順（#1056 の geo_opaque_region_built_by_reading と同じ文字列・群・式の特徴・中点の最近成員。違うのは物差しだけ）:
  通す文字列は #963 の render。「を前に置き、文字列のトークン位置の平均で読む。読む層: 0・8。
  残りの物差し R: 群ごとに、成員の対（対角を除く）について、式の特徴の Jaccard（SF）を、
    通した文字列の字の 2-gram の Jaccard（ST）に最小二乗で直線回帰し、その残差を R とする（対角は 0）。
    R は、字の重なりから直線で予測できる分を除いた、式の近さ。
  T_res(L) = #960 の T を、物差しを R にして取り直したもの（中点の最近成員はモデルの層 L から選ぶ）。偶然なら 0.5。
  帰無: R の成員の並びを群ごとに入れ替える（#960 の null と同じ）、2000 回、default_rng(0)。
  対照（記録だけ）: 中点の最近成員を、モデルではなく字の 2-gram の有無のベクトル（余弦）で選んだ T_res_text。
    残差が字の重なりを除けていれば、0.5 に近くなる見込み。
判定（事前に決める）:
  支持: T_res(層 8) ≥ 0.53 かつ p ≤ 0.05。
  そうでなければ反証。
  ほかの値（T_res(層 0)、T(層 8)、T_res_text）は記録だけ。

開示（結果を見る前に分かっていること）:
  - 直線の回帰で除くので、字の重なりと式の近さの非線形の関係は残りうる。対照の T_res_text がそれの目安。
  - 回帰は群ごとに行う。成員が 4 の群では対が 6 しかなく、残差は粗い。
  - 文字列が同じ概念は同じベクトルになる（#963 と同じ）。
  - 群の大きさは偏る。実効の数は群の数（40 余り）。
使い方:
  python exp/experiments/geo_region_beyond_text_overlap.py
"""
import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "exp/experiments/results/geo_region_beyond_text_overlap.json"
LAYERS = (0, 8)
JUDGE = 8
BAR = 0.53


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


def residual(SF, ST):
    R = {}
    for g in SF:
        n = SF[g].shape[0]
        iu = ~np.eye(n, dtype=bool)
        x, y = ST[g][iu], SF[g][iu]
        A = np.stack([np.ones_like(x), x], 1)
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        M = np.zeros((n, n))
        M[iu] = y - A @ coef
        R[g] = M
    return R


def measure(g2, groups, tab, S):
    T, per = g2.stat(groups, tab, S)
    nl = g2.null(groups, tab, S, 0)
    return T, sum(nl) / len(nl), sum(1 for v in nl if v >= T) / len(nl), per


def main():
    g1 = load("geo1", "exp/experiments/geo_axis_readout_midpoint.py")
    g2 = load("geo2", "exp/experiments/geo_region_by_expression.py")
    g3 = load("geo3", "exp/experiments/geo_region_by_opaque_expression.py")
    N = g2.system()
    concepts = sorted(q for q, n in N.items() if isinstance(n, dict)
                      and isinstance(n.get("extends"), str) and isinstance(n.get("display"), str))
    disp = {q: g3.render(N, q) for q in concepts}
    feat = {q: g2.features(N, q) for q in concepts}
    bg = {q: g2.bigrams(disp[q]) for q in concepts}
    groups = {}
    for q in concepts:
        groups.setdefault(N[q]["extends"], []).append(q)
    groups = {g: ms for g, ms in sorted(groups.items()) if len(ms) >= g2.MIN_GROUP}
    SF = g2.simmats(groups, feat)
    ST = g2.simmats(groups, bg)
    R = residual(SF, ST)
    idx = {q: i for i, q in enumerate(concepts)}
    summary = {"n_concepts": len(concepts), "n_groups": len(groups),
               "n_texts": len(set(disp.values())), "n_pairs": sum(len(ms) * (len(ms) - 1) // 2 for ms in groups.values())}
    per_group = {}
    vocab = {b: i for i, b in enumerate(sorted(set().union(*bg.values())))}
    B = torch.zeros(len(concepts), len(vocab), dtype=torch.float64)
    for q in concepts:
        for b in bg[q]:
            B[idx[q], vocab[b]] = 1.0
    tab = g2.nearest_table(groups, B, idx)
    T, nm, p, per = measure(g2, groups, tab, R)
    summary.update({"T_res_text": T, "null_mean_res_text": nm, "p_res_text": p})
    per_group["res_text"] = per
    vec = vectors(g1, sorted(set(disp.values())))
    for L in LAYERS:
        X = torch.stack([vec[L][disp[q]] for q in concepts])
        X = X - X.mean(0, keepdim=True)
        tab = g2.nearest_table(groups, X, idx)
        T, nm, p, per = measure(g2, groups, tab, R)
        summary.update({f"T_res_L{L}": T, f"null_mean_res_L{L}": nm, f"p_res_L{L}": p})
        per_group[f"res_L{L}"] = per
        summary[f"T_L{L}"], _ = g2.stat(groups, tab, SF)
        summary[f"T_text_L{L}"], _ = g2.stat(groups, tab, ST)
    j = "support" if summary[f"T_res_L{JUDGE}"] >= BAR and summary[f"p_res_L{JUDGE}"] <= 0.05 else "refute"
    rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    OUT.write_text(json.dumps({"_source": "exp/experiments/geo_region_beyond_text_overlap.py", "_commit": rev, "model": g1.MODEL,
                               "summary": summary, "judgment": {"h_region_beyond_text_overlap": j},
                               "groups": per_group}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    print(json.dumps({"h_region_beyond_text_overlap": j}))


if __name__ == "__main__":
    main()
