"""h_dedicated_token_anchors_region を確かめる: 語の後ろに概念専用の入口（トークン）を一つ置き、そこで読むと、中点が成員に落ちる度合いは上がるか。

仮説（exp.yaml、#982）: v_raise(dedicated_token, midpoint_membership)。
  読み: 概念に専用の固定した入口を与えると、それが足場になり、まわりの式が示す区画への落ち方が上がる。
  #960（h_region_by_expression、支持）では、表示語を通し、語のトークン位置の平均で読んで、層 8 で T = 0.615（帰無 0.500）だった。
  ここでは同じ物差しで、読む場所だけを変える。

手順（#960 の geo_region_by_expression と同じ。違うのは、モデルへの入れ方と読む位置だけ）:
  モデル Qwen/Qwen2.5-1.5B-Instruct（ローカルのキャッシュ、float32、CPU、学習しない。重みはダウンロードしない）。
  層 8・14・20、判定は層 8。概念・上位概念の群（4 つ以上）・式の特徴・中点の位置の得点・統計量 T・帰無は #960 の関数をそのまま読み込む。
  条件（どれも「を前に置き、表示語 w を入れる。入力は埋め込みの列で与える）:
    word      w のトークン位置の平均で読む（#960 と同じ。再現の確かめ）。
    word_last w の最後のトークンで読む（読む位置が一つの点であることの対照）。
    word_tok  w の後ろに専用の入口を一つ足し、そこで読む。
              専用の入口の埋め込みは、w のトークンの入力埋め込みの平均（E12 の tok0 と同じ初期値。学習しない）。
    tok_only  「の後ろに専用の入口だけを置き、そこで読む（語なし。記録だけ）。
  比べ: D = T(word_tok) − T(word_last)。専用の入口と、語の最後のトークンは、どちらも一つの点で、語を読み終えた後の位置にある。
    違いは、専用の入口がもう一段あること（語の全体を受けた入口）。
  D の帰無: 群ごとに、二つの条件のラベルを入れ替える（群の組の pct の差の符号を反転する）。2000 回、numpy の default_rng(0)。p = D_null ≥ D の割合。
  各条件の T の帰無（概念と特徴の対応を群の中で入れ替える、2000 回、default_rng(0)）も記録する。
判定（事前に決める。層 8 だけで）:
  支持: D ≥ 0.03 かつ p ≤ 0.05。
  そうでなければ反証。

開示（結果を見る前に分かっていること）:
  - 専用の入口は学習していない。埋め込みは語のトークンの平均なので、新しい情報は入らない。測れるのは「入口の位置を一つ足すこと」の効き目まで。
    学習した専用の入口（E12 の型）は CPU で概念ごとに重く、ここでは測らない。反証でも、学習した入口の効き目は否定しない。
  - 群の大きさは偏る（ontology.quality が組の大半）。D の帰無は群を単位に符号を入れ替えるので、実効の数は群の数（40 余り）で、大きい群に重い。
  - word_last は、#782（h_midpoint_by_token_position、Draft のまま）が読んだ「語の最後のトークン」と同じ読み方。その結果のファイルは main にない。
  - 表示語が同じ概念は同じベクトルになる（#960 と同じ）。
使い方:
  python exp/experiments/geo_region_by_dedicated_token.py
"""
import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "exp/experiments/results/geo_region_by_dedicated_token.json"
CONDS = ("word", "word_last", "word_tok", "tok_only")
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
    E = model.get_input_embeddings()
    pre = tok("「", add_special_tokens=False, return_tensors="pt")["input_ids"]
    p = pre.shape[1]
    out = {c: {L: {} for L in g1.LAYERS} for c in CONDS}
    with torch.no_grad():
        ep = E(pre)[0]
        for w in words:
            ids = tok("「" + w, add_special_tokens=False, return_tensors="pt")["input_ids"]
            assert ids.shape[1] > p and ids[0, :p].tolist() == pre[0].tolist(), w
            ew = E(ids)[0]
            d = ew[p:].mean(0, keepdim=True)
            seqs = {"word": torch.cat([ew]), "word_tok": torch.cat([ew, d]), "tok_only": torch.cat([ep, d])}
            hs = {k: model(inputs_embeds=v[None], output_hidden_states=True).hidden_states for k, v in seqs.items()}
            for L in g1.LAYERS:
                out["word"][L][w] = hs["word"][L][0, p:].mean(0).double()
                out["word_last"][L][w] = hs["word"][L][0, -1].double()
                out["word_tok"][L][w] = hs["word_tok"][L][0, -1].double()
                out["tok_only"][L][w] = hs["tok_only"][L][0, -1].double()
    return out


def pct_sums(g2, groups, tab, S):
    res = {}
    for g in groups:
        T, _ = g2.stat({g: groups[g]}, {g: tab[g]}, {g: S[g]})
        res[g] = (T * len(tab[g]), len(tab[g]))
    return res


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
    per_group = {}
    for L in g1.LAYERS:
        sums = {}
        for c in CONDS:
            X = torch.stack([vec[c][L][disp[q]] for q in concepts])
            X = X - X.mean(0, keepdim=True)
            tab = g2.nearest_table(groups, X, idx)
            T, per = g2.stat(groups, tab, SF)
            nl = g2.null(groups, tab, SF, 0)
            summary[f"T_{c}_L{L}"] = T
            summary[f"null_mean_{c}_L{L}"] = sum(nl) / len(nl)
            summary[f"p_{c}_L{L}"] = sum(1 for v in nl if v >= T) / len(nl)
            sums[c] = pct_sums(g2, groups, tab, SF)
            per_group.setdefault(f"L{L}", {})[c] = per
        gs = list(groups)
        diff = np.array([sums["word_tok"][g][0] - sums["word_last"][g][0] for g in gs])
        tot = sum(sums["word_tok"][g][1] for g in gs)
        D = float(diff.sum() / tot)
        rng = np.random.default_rng(0)
        nl = [float((diff * rng.choice([-1.0, 1.0], size=len(gs))).sum() / tot) for _ in range(N_NULL)]
        summary[f"D_L{L}"] = D
        summary[f"p_D_L{L}"] = sum(1 for v in nl if v >= D) / len(nl)
    J = g1.JUDGE
    j = "support" if summary[f"D_L{J}"] >= 0.03 and summary[f"p_D_L{J}"] <= 0.05 else "refute"
    rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    OUT.write_text(json.dumps({"_source": "exp/experiments/geo_region_by_dedicated_token.py", "_commit": rev, "model": g1.MODEL,
                               "summary": summary, "judgment": {"h_dedicated_token_anchors_region": j},
                               "groups": per_group}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    print(json.dumps({"h_dedicated_token_anchors_region": j}))


if __name__ == "__main__":
    main()
