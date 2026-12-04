"""E68: 使い方をまたぐ一貫性は、新しい意味の用例が自分の領域を持つかで決まるか（h_ambiguity_is_region_choice）。

仮説（exp.yaml）: v_depend(cross_usage_consistency, midpoint_membership)。
  読み: 同じ語の新しい意味（プロジェクトの意味）の用例の隠れ状態が、ふつうの意味の用例と分かれた一かたまりになっている
  概念ほど、再定義を置いたとき四つの使い方がそろって従う。

系列:
  E58 は、G2c の 24 概念で、定義を直前に置いた（near）とき、四つの使い方（apply・para・explain・recite）が
  そろって従う概念を数えた（1.5B で 11 概念、joint 0.458）。どの概念がそろうかを何が決めるかは測っていない。
  E17 は、data/sense_pairs_ja.json（同じ 24 語、新しい意味の文 3・ふつうの意味の文 3）で、意味の差の向きを測った。
  中点の検査（geo_cross_genus_midpoint ほか）は、手で作った語の集まりで測ってきた。概念ごとの用例の集まりで、
  一貫性と並べて測るのは初めて。

モデル: Qwen/Qwen2.5-1.5B-Instruct（float32。E17・E58 と同じ）。判定はこのモデルだけ。
  Qwen/Qwen3-4B（bfloat16。E58 と同じ）も同じ手順で記録する（判定には使わない。E58 で 4B の非一貫は 7 概念しかない）。
  学習はしない。前向きだけ。

状態: 語 c の文 t ごとに、E17 と同じ word_state（チャットの雛形で t を利用者の発話として通し、層 8 の出力で、
  最後に現れる c のトークン位置の平均）。24 語 × 6 文 = 144 状態。全 144 の平均を引いて中心化し、余弦で近さを測る。

量（概念 c ごと）:
  region_c: 同じ意味の 2 文の組（new の 3 組、old の 3 組、計 6 組）ごとに、中点 (a+b)/2 に最も近い状態を、
    同じ語の残り 4 文（同じ意味 1・別の意味 3）から選ぶ。同じ意味の文なら 1。region_c = 6 組の平均。偶然は 0.25。
  usage_c: E58（results/e58_<model>.json）の near で、margin > 0 の使い方の数（0〜4）。
  joint_c: usage_c = 4 なら 1。

判定（事前登録。1.5B だけ）:
  前提: 24 概念の region_c の平均 − 0.25 ≥ 0.15。満たさなければ、この検査が意味の領域を捉えていないので、判定しない。
  diff = joint の概念の region の平均 − 非 joint の概念の region の平均。
  perm_p: joint の印を 24 概念に並べ替え（10000 回、seed 0）、diff が観察以上になる割合（片側）。
  h_ambiguity_is_region_choice:
    支持: diff ≥ 0.15 かつ perm_p ≤ 0.05。
    反証: diff ≤ 0.05。
    その他: 判定しない。
  記録（判定に使わない）: usage_c と region_c の Spearman の順位相関、層 14・20 の同じ量、4B の同じ量。

開示（結果を見る前に分かっていること）:
  - E58 の概念ごとの結果（1.5B の joint の 11 概念と、各概念の usage_c）を、この手順を書く前に読んだ。
    region_c はまだ測っていない。
  - 文は E17 のために作った 3 文ずつ。少ないので region_c は 1/6 刻み。24 概念では検出力が低い。
    反証は「この文の数と概念の数では差が見えない」の意味で読む。
  - 用例は定義なしで通す（モデルがもとから持つ領域の選び方を測る）。一貫性は定義を置いた near で測られている。
  - 判定の前の探りとして、別の仮説（h_rejection_by_few_laws）のために E37 の誤りの分布を見た。この実験とは関係しない。

使い方:
  python e68_ambiguity_region_choice.py --model Qwen/Qwen2.5-1.5B-Instruct
  python e68_ambiguity_region_choice.py --model Qwen/Qwen3-4B --dtype bfloat16
  出力: results/e68_<model>.json
"""
import argparse
import itertools
import json
import random

import torch

from e1_context_injection import ROOT, Runner
from e15_vector_geometry import word_state

F = torch.nn.functional
LAYERS = (8, 14, 20)


def region(states, c):
    hit = []
    for sense, other in (("new", "old"), ("old", "new")):
        for i, j in itertools.combinations(range(3), 2):
            m = (states[c][sense][i] + states[c][sense][j]) / 2
            k = 3 - i - j
            cands = [(sense, k)] + [(other, x) for x in range(3)]
            sims = [F.cosine_similarity(m, states[c][s][x], dim=0).item() for s, x in cands]
            hit.append(int(max(range(4), key=lambda n: sims[n]) == 0))
    return sum(hit) / len(hit)


def rank(v):
    o = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
            j += 1
        for k in range(i, j + 1):
            r[o[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = rank(a), rank(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return num / den if den else 0.0


def diff_of(reg, joint):
    a = [r for r, j in zip(reg, joint) if j]
    b = [r for r, j in zip(reg, joint) if not j]
    return sum(a) / len(a) - sum(b) / len(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dtype", default="float32")
    args = ap.parse_args()
    short = args.model.split("/")[-1]
    pairs = json.loads((ROOT / "data" / "sense_pairs_ja.json").read_text(encoding="utf-8"))["pairs"]
    e58 = json.loads((ROOT / "results" / f"e58_{short}.json").read_text(encoding="utf-8"))["rows"]["near"]
    concepts = sorted(e58)
    assert len(concepts) == 24 and set(concepts) <= set(pairs)
    r = Runner(args.model, args.dtype)
    raw = {L: {} for L in LAYERS}
    with torch.no_grad():
        for c in concepts:
            for sense in ("new", "old"):
                for L in LAYERS:
                    raw[L].setdefault(c, {})[sense] = []
                for t in pairs[c][sense]:
                    for L in LAYERS:
                        raw[L][c][sense].append(word_state(r, L, t, c).float())
            print(c, flush=True)
    usage = [sum(v > 0 for v in e58[c].values()) for c in concepts]
    joint = [int(u == 4) for u in usage]
    out = {"model": args.model, "dtype": args.dtype, "concepts": concepts, "usage": usage, "joint": joint, "layers": {}}
    for L in LAYERS:
        allv = torch.stack([v for c in concepts for s in ("new", "old") for v in raw[L][c][s]])
        mu = allv.mean(0)
        st = {c: {s: [v - mu for v in raw[L][c][s]] for s in ("new", "old")} for c in concepts}
        reg = [region(st, c) for c in concepts]
        d = diff_of(reg, joint)
        rng = random.Random(0)
        ge = 0
        for _ in range(10000):
            p = joint[:]
            rng.shuffle(p)
            ge += diff_of(reg, p) >= d - 1e-12
        out["layers"][str(L)] = {"region": dict(zip(concepts, reg)), "mean_region": sum(reg) / len(reg),
                                 "diff": d, "perm_p": ge / 10000, "spearman_usage": spearman(usage, reg)}
    s = out["layers"]["8"]
    pre = s["mean_region"] - 0.25 >= 0.15
    v = "not_judged" if not pre else "supported" if s["diff"] >= 0.15 and s["perm_p"] <= 0.05 else \
        "refuted" if s["diff"] <= 0.05 else "not_judged"
    out["judgment"] = {"precondition": pre, "ambiguity_is_region_choice": v}
    print(json.dumps({L: {k: x for k, x in out["layers"][L].items() if k != "region"} for L in out["layers"]}, indent=1))
    print(json.dumps(out["judgment"]))
    (ROOT / "results" / f"e68_{short}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
