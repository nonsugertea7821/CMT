"""h_identifier_point_by_token_positions（#991 の登録）を確かめる: 点の重なりは、どのトークン位置を読むかで解けるか。

仮説（exp.yaml）:
  h_identifier_point_by_token_positions: v_rely(syntax.identifier, label_token_positions)
    読み: 識別子がモデルの中で別の点になるかは、どのトークン位置を読むかに頼る。
前段: #988 の d3（式を二段展開、760 概念で 760 通りの文）。語の平均で読むと、層 8 で 10 概念が
  ほかの概念と余弦 0.999 以上になった（h_identifier_unique_by_region 反証）。区画は式に沿った（差 0.148、p 0）。
  #782 は、書き替えた語を最後のトークンで読むと、平均より類の区画が少し戻った（rec 0.086、判定なし）。

手順:
  文字列は #988 の d3 と同じ（geo_region_by_depth.render を depth 3 で使う）。モデル・層・群・特徴・統計量 T・
  帰無（2000 回、default_rng(0)）も #988 と同じ（geo_region_by_depth の関数をそのまま使う）。
  違うのは読み方。一度の順伝播で、文のトークンについて次の二つをとる。
    mean: 文のトークンの平均（#988 と同じ）。
    last: 文の最後のトークン。
  読み方ごと・層ごと（8・14・20）に:
    n_shared_point: ほかの概念との余弦（全体の平均を引いたあと）が 0.999 以上の概念の数。
    T, null_mean, p, gap = T − null_mean。
  記録だけ: 層 8 の mean で重なった概念の組（余弦 0.999 以上）と、その組の last での余弦。
  途中保存: 文ごとのベクトルを results の .partial.pt に貯め、止まったらそこから続ける（結果ファイルとは別）。
判定（事前に決める。層 8 だけで）:
  確かめ: mean の n_shared_point が #988 と同じ 10 になること（違えば、判定の前に開示する）。
  支持: last の n_shared_point = 0、かつ last の gap ≥ 0.05、かつ last の p ≤ 0.05。
  反証: last の n_shared_point ≥ mean の n_shared_point（読む位置を変えても重なりが減らない）。
  どちらでもなければ判定なし（未検証のまま）。
開示（結果を見る前に分かっていること）:
  - d3 の文はどれも「}」で終わるので、最後のトークンの字面はほぼ同じ。最後のトークンの状態は、因果の注意で
    文全体を読んだあとの要約になる。字面が同じことで、last ではむしろ点が寄る見込みもある。
  - last は 1 トークンなので、平均より揺れが大きい。0.999 の線は同じにする。
  - #988 の結果ファイルは上書きしない。この実験は別の名前で書く。
使い方:
  python exp/experiments/geo_point_by_token_position.py
"""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "exp/experiments/results/geo_point_by_token_position.json"
PART = ROOT / "exp/experiments/results/geo_point_by_token_position.partial.pt"
READS = ("mean", "last")
LINE = 0.999


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def vectors(g1, words):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(g1.MODEL)
    model = AutoModelForCausalLM.from_pretrained(g1.MODEL, dtype=torch.float32)
    model.eval()
    p = len(tok("「", add_special_tokens=False)["input_ids"])
    got = torch.load(PART) if PART.exists() else {}
    with torch.no_grad():
        for i, w in enumerate(words):
            if w in got:
                continue
            ids = tok("「" + w, add_special_tokens=False, return_tensors="pt")["input_ids"]
            q = ids.shape[1]
            assert q > p, w
            hs = model(ids, output_hidden_states=True).hidden_states
            got[w] = {L: {"mean": hs[L][0, p:q].mean(0).double(), "last": hs[L][0, q - 1].double()} for L in g1.LAYERS}
            if (i + 1) % 20 == 0:
                PART.parent.mkdir(parents=True, exist_ok=True)
                torch.save(got, PART)
                print(f"{i + 1}/{len(words)}", flush=True)
    PART.parent.mkdir(parents=True, exist_ok=True)
    torch.save(got, PART)
    return got


def main():
    assert not OUT.exists(), f"{OUT.name} はもう記録してある（走らせ直さない）"
    dp = load("depth", "exp/experiments/geo_region_by_depth.py")
    g1 = dp.first()
    N = dp.system()
    concepts = sorted(q for q, n in N.items() if isinstance(n, dict)
                      and isinstance(n.get("extends"), str) and isinstance(n.get("display"), str))
    text = {q: dp.render(N, q, 3) for q in concepts}
    feat = {q: dp.features(N, q) for q in concepts}
    groups = {}
    for q in concepts:
        groups.setdefault(N[q]["extends"], []).append(q)
    groups = {g: ms for g, ms in sorted(groups.items()) if len(ms) >= dp.MIN_GROUP}
    words = sorted(set(text.values()))
    vec = vectors(g1, words)
    idx = {q: i for i, q in enumerate(concepts)}
    summary = {"n_concepts": len(concepts), "n_texts": len(words), "n_groups": len(groups)}
    pairs = {}
    S8 = {}
    for r in READS:
        for L in g1.LAYERS:
            X = torch.stack([vec[text[q]][L][r] for q in concepts])
            X = X - X.mean(0, keepdim=True)
            T, nm, p, _ = dp.measure(groups, X, idx, feat)
            Xn = torch.nn.functional.normalize(X, dim=1)
            S = Xn @ Xn.T
            S.fill_diagonal_(-2)
            summary[f"n_shared_point_{r}_L{L}"] = int((S.max(1).values >= LINE).sum())
            summary[f"T_{r}_L{L}"], summary[f"null_mean_{r}_L{L}"], summary[f"p_{r}_L{L}"] = T, nm, p
            summary[f"gap_{r}_L{L}"] = T - nm
            if L == g1.JUDGE:
                S8[r] = S
    J = g1.JUDGE
    hit = (S8["mean"] >= LINE).nonzero().tolist()
    for i, j in hit:
        if i < j:
            pairs[f"{concepts[i]} / {concepts[j]}"] = {"cos_mean": float(S8["mean"][i, j]), "cos_last": float(S8["last"][i, j])}
    summary["reproduced_mean_L8"] = summary[f"n_shared_point_mean_L{J}"] == 10
    nm_, nl_ = summary[f"n_shared_point_mean_L{J}"], summary[f"n_shared_point_last_L{J}"]
    if nl_ == 0 and summary[f"gap_last_L{J}"] >= 0.05 and summary[f"p_last_L{J}"] <= 0.05:
        verdict = "support"
    elif nl_ >= nm_:
        verdict = "refute"
    else:
        verdict = "none"
    rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    OUT.write_text(json.dumps({"_source": "exp/experiments/geo_point_by_token_position.py", "_commit": rev, "model": g1.MODEL,
                               "rows": {"summary 要約": summary}, "judgment": {"h_identifier_point_by_token_positions": verdict},
                               "shared_pairs_mean_L8": pairs}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    print(json.dumps(pairs, ensure_ascii=False))
    print(verdict)


if __name__ == "__main__":
    main()
