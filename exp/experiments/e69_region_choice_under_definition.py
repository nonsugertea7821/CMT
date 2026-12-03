"""E69: 定義を置いた状態で、新しい意味の用例が自分のかたまりを持つ概念ほど、使い方がそろうか（h_region_choice_under_definition）。

仮説（exp.yaml）: v_depend(cross_usage_consistency, [midpoint_membership, definition_text])。
  読み: 一貫性（E58）は定義文を直前に置いた状態（near）で測った。かたまりも同じ状態で測れば、一貫性を見分ける。

系列:
  E68（h_ambiguity_is_region_choice）は、定義を置かずに E17 の用例の文を通し、同じ意味の 2 文の中点が同じ意味の
  残りの文に落ちる割合（region）を概念ごとに測った。1.5B・層 8 で、全体 0.403（前提 0.40 を僅かに越えた）、
  四つの使い方がそろった 11 概念とそろわない 13 概念の差は −0.072（p 0.72）で反証。4B は全体 0.396 で前提に届かず、
  差は +0.122（判定せず）。
  ここでは、手順を E68 と同じにして、各文の前に、E58 の near と同じ書き方で定義文を置くことだけを変える。

モデル: Qwen/Qwen2.5-1.5B-Instruct（float32）で判定。Qwen/Qwen3-4B（bfloat16）は記録だけ。学習はしない。

状態: 語 c の文 t ごとに、利用者の発話を「次の定義に従うこと。\n{定義文}\n\n{t}」として、E68 と同じ word_state
  （層の出力で、最後に現れる c のトークン位置の平均。定義文の中の c ではなく、t の中の c を取る）。
  24 語 × 6 文 = 144 状態を中心化し、余弦で近さを測る。

量: E68 と同じ（e68_ambiguity_region_choice の region・diff_of・spearman をそのまま使う）。
  region_c: 同じ意味の 2 文の組 6 つごとに、中点に最も近い状態を同じ語の残り 4 文から選び、同じ意味なら 1。偶然 0.25。
  usage_c・joint_c: E58 の near の、margin > 0 の使い方の数と、それが 4 かどうか。

判定（事前登録。1.5B・層 8 だけ。E68 と同じ線）:
  前提: region_c の平均 ≥ 0.40。満たさなければ判定しない。
  diff = joint の概念の region の平均 − 非 joint の概念の region の平均。perm_p は joint の印の並べ替え（10000 回、seed 0）。
  h_region_choice_under_definition:
    支持: diff ≥ 0.15 かつ perm_p ≤ 0.05。
    反証: diff ≤ 0.05。
    その他: 判定しない。
  記録（判定に使わない）: 層 14・20、Spearman、4B の同じ量、E68（定義なし）との region_c の差。

開示（結果を見る前に分かっていること）:
  - E68 の結果（定義なしの region_c と判定）を見てから、この手順を書いた。E58 の概念ごとの結果も読んでいる。
  - 定義文は概念ごとに同じ文なので、同じ語の 6 文に等しく入る。新旧の文の差は定義の後ろの部分にだけある。
  - 文は 3 つずつ、概念は 24。検出力は低い。反証は「この粒では差が見えない」の意味で読む。

使い方:
  python e69_region_choice_under_definition.py --model Qwen/Qwen2.5-1.5B-Instruct
  python e69_region_choice_under_definition.py --model Qwen/Qwen3-4B --dtype bfloat16
  出力: results/e69_<model>.json
"""
import argparse
import json
import random

import torch

from e1_context_injection import ROOT, Runner
from e15_vector_geometry import word_state
from e68_ambiguity_region_choice import LAYERS, region, spearman, diff_of


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dtype", default="float32")
    args = ap.parse_args()
    short = args.model.split("/")[-1]
    pairs = json.loads((ROOT / "data" / "sense_pairs_ja.json").read_text(encoding="utf-8"))["pairs"]
    defs = json.loads((ROOT / "data" / "concepts_ja.json").read_text(encoding="utf-8"))["defs"]
    e58 = json.loads((ROOT / "results" / f"e58_{short}.json").read_text(encoding="utf-8"))["rows"]["near"]
    e68 = json.loads((ROOT / "results" / f"e68_{short}.json").read_text(encoding="utf-8"))
    concepts = sorted(e58)
    assert len(concepts) == 24 and set(concepts) <= set(pairs) and set(concepts) <= set(defs)
    r = Runner(args.model, args.dtype)
    raw = {L: {} for L in LAYERS}
    with torch.no_grad():
        for c in concepts:
            for sense in ("new", "old"):
                for L in LAYERS:
                    raw[L].setdefault(c, {})[sense] = []
                for t in pairs[c][sense]:
                    body = f"次の定義に従うこと。\n{defs[c]}\n\n{t}"
                    for L in LAYERS:
                        raw[L][c][sense].append(word_state(r, L, body, c).float())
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
        prev = e68["layers"][str(L)]["region"]
        out["layers"][str(L)] = {"region": dict(zip(concepts, reg)), "mean_region": sum(reg) / len(reg),
                                 "diff": d, "perm_p": ge / 10000, "spearman_usage": spearman(usage, reg),
                                 "shift_from_e68": sum(reg) / len(reg) - sum(prev[c] for c in concepts) / len(concepts)}
    s = out["layers"]["8"]
    pre = s["mean_region"] >= 0.40
    v = "not_judged" if not pre else "supported" if s["diff"] >= 0.15 and s["perm_p"] <= 0.05 else \
        "refuted" if s["diff"] <= 0.05 else "not_judged"
    out["judgment"] = {"precondition": pre, "region_choice_under_definition": v}
    print(json.dumps({L: {k: x for k, x in out["layers"][L].items() if k != "region"} for L in out["layers"]}, indent=1))
    print(json.dumps(out["judgment"]))
    (ROOT / "results" / f"e69_{short}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
