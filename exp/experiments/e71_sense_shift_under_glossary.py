"""E71: 前に他の定義を並べて従わない組を増やし、E70 と同じ物差しで測り直す
（h_usage_following_by_sense_shift、残り項目 b_usage_following_by_sense_shift_preceding）。

仮説（exp.yaml）: v_depend(redefinition_following, [hidden_state, sense_difference_vector])。

系列:
  E70 は、E58 の near（定義文を直前に置く）で、定義による用語の状態のずれが意味の差の向きに出る使い方ほど従うかを測った。
  1.5B・層 8 で AUC 0.620・p 0.095（判定なし）。従わない組が 16 しかなく、偶然と分けきれなかった。4B は従わない組が 7。
  E7（h_preceding_definitions_lower 支持、4B）は、用語集の 55 定義の末尾に関係する定義を置くと、先頭に置くより
  正答率が下がることを示した。ここでは、その並べ方で従わない組を増やす。

モデル: Qwen/Qwen2.5-1.5B-Instruct（float32）で判定。Qwen/Qwen3-4B（bfloat16）は記録だけ。学習はしない。

条件 gl（この実験の唯一の定義あり条件）:
  利用者の発話の前置きを、E7 の gl55-last と同じ並べ方にする:
  「以下は当プロジェクトの用語集である。回答はこの用語集の定義に従うこと。\n」＋ 他の定義（E7 と同じく
  random.Random(設問の id) で並べ替え）を改行でつないだもの ＋ 改行 ＋ その概念の定義文 ＋「\n\n」。
  E7 はこれをシステムプロンプトに置いたが、ここでは E58・E70 と同じく利用者の発話の前に置く。

量:
  従ったか follow_cu: E58 の measure（apply・para・explain・recite、同じ文面と同じ margin）を、前置きだけ gl に
    差し替えて測り直す（e58_cross_usage_consistency.prefix_of をこのスクリプトの中で gl の前置きに置き換える）。margin > 0。
  意味の差 d~_c、ずれ D~_cu、向き score_cu、AUC、perm_p: E70 と同じ（e70 の関数をそのまま使う）。
    ずれは s(gl) − s(none)。none の状態は E70 と同じ作り方で測り直す（E70 は状態を保存していない）。

判定（事前登録。1.5B・層 8 だけ。E70 と同じ線）:
  前提: follow の組と従わない組が、どちらも 10 以上。満たさなければ判定しない。
  h_usage_following_by_sense_shift:
    支持: AUC ≥ 0.65 かつ perm_p ≤ 0.05。
    反証: AUC ≤ 0.55。
    その他: 判定しない。
  E70 の 1.5B（判定なし）とこの E71 の 1.5B の判定を合わせた仮説の状態は、E71 の判定に従う
  （E70 は線の間にあり、どちらの向きにも数えない）。
  記録（判定に使わない）: 層 14・20、使い方ごとの AUC、固有の向きの AUC、概念ごとの Spearman、
    gl の acc・joint（E58 の near と比べる）、4B の同じ量。

開示（結果を見る前に分かっていること）:
  - E70 の結果（1.5B・4B）と E7 の結果（4B の gl55-last の正答率）を読んでから書いた。
  - 1.5B で gl55-last がどれだけ従わない組を増やすかは、まだ測っていない（E7 は 4B だけ）。増えなければ前提で止まる。
  - 前置きが長い（55 定義）ので、ずれ D には「長い前置きを置いたこと」の共通の成分が入る。使い方ごとに 24 概念の
    平均を引く中心化で、その共通の成分を除く。
  - 他の定義の文の中に、その用語が出ることがある。状態は本文（設問）の中で最初に現れる用語の位置から取り、前置きの中は取らない。

使い方:
  python e71_sense_shift_under_glossary.py --model Qwen/Qwen2.5-1.5B-Instruct
  python e71_sense_shift_under_glossary.py --model Qwen/Qwen3-4B --dtype bfloat16
  出力: results/e71_<model>.json
"""
import argparse
import json
import random

import torch

import e58_cross_usage_consistency as e58
from e1_context_injection import ROOT, Runner
from e15_vector_geometry import word_state
from e68_ambiguity_region_choice import LAYERS, spearman
from e70_usage_following_by_sense_shift import bodies, first_state, auc

F = torch.nn.functional
HEADER = "以下は当プロジェクトの用語集である。回答はこの用語集の定義に従うこと。\n"
USAGES = e58.USAGES


def glossary_last(it, defs):
    rel = list(it["defs"])
    others = [d for d in defs if d not in rel]
    random.Random(it["id"]).shuffle(others)
    return HEADER + "\n".join(defs[d] for d in others + rel) + "\n\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dtype", default="float32")
    args = ap.parse_args()
    short = args.model.split("/")[-1]
    data = json.loads((ROOT / "data" / "concepts_ja.json").read_text(encoding="utf-8"))
    defs = data["defs"]
    items = {it["defs"][0]: it for it in data["items"] if it["group"] == "G2c"}
    choice = json.loads((ROOT / "data" / "definition_choice_ja.json").read_text(encoding="utf-8"))["items"]
    pairs = json.loads((ROOT / "data" / "sense_pairs_ja.json").read_text(encoding="utf-8"))["pairs"]
    concepts = sorted(json.loads((ROOT / "results" / f"e58_{short}.json").read_text(encoding="utf-8"))["rows"]["near"])
    assert len(concepts) == 24 and set(concepts) <= set(items) and set(concepts) <= set(pairs)
    pre = {c: glossary_last(items[c], defs) for c in concepts}
    e58.prefix_of = lambda cond, defs_, label: pre[label]
    r = Runner(args.model, args.dtype)

    d = {L: {} for L in LAYERS}
    D = {L: {u: {} for u in USAGES} for L in LAYERS}
    rows = {}
    for c in concepts:
        rows[c] = e58.measure(r, "gl", items[c], defs, choice[c])
        mean = {}
        for sense in ("new", "old"):
            st = {L: [word_state(r, L, t, c).float() for t in pairs[c][sense]] for L in LAYERS}
            mean[sense] = {L: torch.stack(st[L]).mean(0) for L in LAYERS}
        for L in LAYERS:
            d[L][c] = mean["new"][L] - mean["old"][L]
        for u, body in bodies(items[c], choice[c]).items():
            s0 = first_state(r, body, "", c)
            s1 = first_state(r, body, pre[c], c)
            for L in LAYERS:
                D[L][u][c] = s1[L] - s0[L]
        print(c, {u: round(v, 3) for u, v in rows[c].items()}, flush=True)

    follow = [rows[c][u] > 0 for u in USAGES for c in concepts]
    out = {"model": args.model, "dtype": args.dtype, "concepts": concepts, "usages": list(USAGES),
           "rows": rows, "summary": e58.summarize(rows), "layers": {}}
    for L in LAYERS:
        dm = torch.stack([d[L][c] for c in concepts]).mean(0)
        dt = {c: d[L][c] - dm for c in concepts}
        sc, sc_own = {}, {}
        for u in USAGES:
            Dm = torch.stack([D[L][u][c] for c in concepts]).mean(0)
            sc[u], sc_own[u] = {}, {}
            for c in concepts:
                x = D[L][u][c] - Dm
                own = F.cosine_similarity(x, dt[c], dim=0).item()
                oth = [F.cosine_similarity(x, dt[o], dim=0).item() for o in concepts if o != c]
                sc[u][c] = own
                sc_own[u][c] = own - sum(oth) / len(oth)
        score = [sc[u][c] for u in USAGES for c in concepts]
        a = auc(score, follow)
        p = None
        if a is not None:
            rng = random.Random(0)
            ge = 0
            for _ in range(10000):
                perm = []
                for u in USAGES:
                    v = [sc[u][c] for c in concepts]
                    rng.shuffle(v)
                    perm += v
                ge += auc(perm, follow) >= a - 1e-12
            p = ge / 10000
        n_follow = [sum(rows[c][u] > 0 for u in USAGES) for c in concepts]
        mean_sc = [sum(sc[u][c] for u in USAGES) / len(USAGES) for c in concepts]
        out["layers"][str(L)] = {
            "score": sc, "score_specific": sc_own, "auc": a, "perm_p": p,
            "auc_by_usage": {u: auc([sc[u][c] for c in concepts], [rows[c][u] > 0 for c in concepts]) for u in USAGES},
            "auc_specific": auc([sc_own[u][c] for u in USAGES for c in concepts], follow),
            "spearman_concept": spearman(n_follow, mean_sc),
            "mean_score": sum(score) / len(score),
        }
    s = out["layers"]["8"]
    npos, nneg = sum(follow), len(follow) - sum(follow)
    pre_ok = npos >= 10 and nneg >= 10
    v = "not_judged" if not pre_ok else "supported" if s["auc"] >= 0.65 and s["perm_p"] <= 0.05 else \
        "refuted" if s["auc"] <= 0.55 else "not_judged"
    out["judgment"] = {"n_follow": npos, "n_not": nneg, "precondition": pre_ok, "usage_following_by_sense_shift": v}
    print(json.dumps(out["summary"], ensure_ascii=False))
    print(json.dumps({L: {k: x for k, x in out["layers"][L].items() if k not in ("score", "score_specific")}
                      for L in out["layers"]}, indent=1, ensure_ascii=False))
    print(json.dumps(out["judgment"]))
    (ROOT / "results" / f"e71_{short}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
