"""E70: 定義を置いたときの用語の位置の状態のずれが、意味の差の向きに出る使い方ほど、新しい定義に従うか
（h_usage_following_by_sense_shift）。

仮説（exp.yaml）: v_depend(redefinition_following, [hidden_state, sense_difference_vector])。

系列:
  E68（定義なし）・E69（定義あり、#1200）は、概念ごとに、同じ意味の用例の中点が同じ意味の文に落ちる割合（かたまり）を
  測り、E58 の near で四つの使い方がそろう概念と比べた。24 概念の粒では差が見えなかった（E68 1.5B 反証、E69 判定なし）。
  ここでは粒を使い方ごと（24 概念 × 4 = 96 の組）に下げ、状態を E58 の設問そのものの中で読む。

モデル: Qwen/Qwen2.5-1.5B-Instruct（float32）で判定。Qwen/Qwen3-4B（bfloat16）は記録だけ。学習はしない。

題材: concepts_ja.json の G2c の 24 概念、E58 と同じ設問（e58_cross_usage_consistency の measure と同じ文面）、
  sense_pairs_ja.json の新しい意味の文 3・ふつうの意味の文 3。

量（層 8・14・20 ごと）:
  意味の差 d_c: E17 と同じ。word_state（チャットの型、最後に現れる語のトークン位置の平均）で、
    平均 h(新しい意味の文) − 平均 h(ふつうの意味の文)。定義文は置かない。24 概念の平均を引いて中心化（d~_c）。
  ずれ D_cu: 使い方 u の設問の本文（選択肢の順は入れ替えない 1 通り）を、定義なし（none）と、E58 の near と同じ前置き
    「次の定義に従うこと。\n{定義文}\n\n」を付けたもの（near）で通し、本文の中で最初に現れる用語のトークン位置の
    状態の平均を取る（前置きの中の用語は取らない）。D_cu = s_near − s_none。使い方ごとに 24 概念の平均を引いて中心化（D~_cu）。
  向き score_cu = cos(D~_cu, d~_c)。
  従ったか follow_cu: E58 の記録（results/e58_<model>.json の rows.near）の margin > 0。
  AUC: follow の組と従わない組の score の順位の比べ（同点は 1/2）。
  perm_p: 使い方ごとに score を概念の間で並べ替え（10000 回、seed 0）、AUC_perm ≥ AUC の割合。

判定（事前登録。1.5B・層 8 だけ）:
  前提: follow の組と従わない組が、どちらも 10 以上。満たさなければ判定しない。
  h_usage_following_by_sense_shift:
    支持: AUC ≥ 0.65 かつ perm_p ≤ 0.05。
    反証: AUC ≤ 0.55。
    その他: 判定しない。
  記録（判定に使わない）: 層 14・20、使い方ごとの AUC、他の概念の d~ との cos の平均を引いた score（固有の向き）の AUC、
    概念ごとの score の平均と、従った使い方の数の Spearman、4B の同じ量。

開示（結果を見る前に分かっていること）:
  - E58 の概念ごと・使い方ごとの margin、E68・E69 の結果を読んでから書いた。
  - E58 の二択の margin は選択肢の順を入れ替えた 2 回の平均だが、状態は入れ替えない 1 回からだけ取る。
    最初に現れる用語は、apply・explain では問いの文、para・recite では指示の文の中にあり、選択肢より前なので、
    選択肢の順は状態に効かない。
  - 意味の差の文は 3 つずつ。d~_c の雑音は大きい。反証は「この粒では向きから追従が読めない」の意味で読む。
  - 1.5B の E58 near の follow は使い方ごとに偏りがある（使い方の差は perm を使い方の中で並べることで除く）。
  - 前提の数は事前に数えた: 1.5B は従った 80・従わない 16（前提を満たす）。4B は 89・7（記録だけなので判定に使わない）。
    従わない組が 16 なので、AUC の雑音は大きい。

使い方:
  python e70_usage_following_by_sense_shift.py --model Qwen/Qwen2.5-1.5B-Instruct
  python e70_usage_following_by_sense_shift.py --model Qwen/Qwen3-4B --dtype bfloat16
  出力: results/e70_<model>.json
"""
import argparse
import json
import random

import torch

from e1_context_injection import ROOT, Runner, question_text
from e15_vector_geometry import word_state
from e58_cross_usage_consistency import INSTR_PARA, EXPLAIN, RECITE_Q, USAGES
from e68_ambiguity_region_choice import LAYERS, spearman

F = torch.nn.functional


def bodies(it, pair):
    L = it["defs"][0]
    apply_body, _ = question_text(it, False)
    para = f"{INSTR_PARA.format(L=L)}\n1. {pair['project']}\n2. {pair['ordinary']}"
    opts = [f"「{L}」は{pair['project']}を指すから", f"「{L}」は{pair['ordinary']}を指すから"]
    explain = f"{EXPLAIN.format(A=it['correct'])}\n{it['q']}\n1. {opts[0]}\n2. {opts[1]}"
    return {"apply": apply_body, "para": para, "explain": explain, "recite": RECITE_Q.format(L=L)}


@torch.no_grad()
def first_state(r, body, pre, label):
    text = r.render(None, pre + body)
    start = text.index(body)
    i = text.index(label, start)
    enc = r.tok(text, add_special_tokens=False, return_offsets_mapping=True)
    pos = [k for k, (a, b) in enumerate(enc.offset_mapping) if a < i + len(label) and i < b]
    assert pos
    hs = r.model(torch.tensor([enc.input_ids]), output_hidden_states=True).hidden_states
    return {L: hs[L + 1][0][pos].mean(0).float() for L in LAYERS}


def auc(score, follow):
    pos = [s for s, f in zip(score, follow) if f]
    neg = [s for s, f in zip(score, follow) if not f]
    if not pos or not neg:
        return None
    t = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return t / (len(pos) * len(neg))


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
    e58 = json.loads((ROOT / "results" / f"e58_{short}.json").read_text(encoding="utf-8"))["rows"]["near"]
    concepts = sorted(e58)
    assert len(concepts) == 24 and set(concepts) <= set(items) and set(concepts) <= set(pairs)
    r = Runner(args.model, args.dtype)

    d = {L: {} for L in LAYERS}
    D = {L: {u: {} for u in USAGES} for L in LAYERS}
    for c in concepts:
        mean = {}
        for sense in ("new", "old"):
            st = {L: [word_state(r, L, t, c).float() for t in pairs[c][sense]] for L in LAYERS}
            mean[sense] = {L: torch.stack(st[L]).mean(0) for L in LAYERS}
        for L in LAYERS:
            d[L][c] = mean["new"][L] - mean["old"][L]
        pre = "次の定義に従うこと。\n" + defs[c] + "\n\n"
        for u, body in bodies(items[c], choice[c]).items():
            s0 = first_state(r, body, "", c)
            s1 = first_state(r, body, pre, c)
            for L in LAYERS:
                D[L][u][c] = s1[L] - s0[L]
        print(c, flush=True)

    follow = [e58[c][u] > 0 for u in USAGES for c in concepts]
    out = {"model": args.model, "dtype": args.dtype, "concepts": concepts, "usages": list(USAGES),
           "follow": {u: {c: e58[c][u] > 0 for c in concepts} for u in USAGES}, "layers": {}}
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
        rng = random.Random(0)
        ge = 0
        for _ in range(10000):
            perm = []
            for u in USAGES:
                v = [sc[u][c] for c in concepts]
                rng.shuffle(v)
                perm += v
            ge += auc(perm, follow) >= a - 1e-12
        n_follow = [sum(e58[c][u] > 0 for u in USAGES) for c in concepts]
        mean_sc = [sum(sc[u][c] for u in USAGES) / len(USAGES) for c in concepts]
        out["layers"][str(L)] = {
            "score": sc, "score_specific": sc_own, "auc": a, "perm_p": ge / 10000,
            "auc_by_usage": {u: auc([sc[u][c] for c in concepts], [e58[c][u] > 0 for c in concepts]) for u in USAGES},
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
    print(json.dumps({L: {k: x for k, x in out["layers"][L].items() if k not in ("score", "score_specific")}
                      for L in out["layers"]}, indent=1, ensure_ascii=False))
    print(json.dumps(out["judgment"]))
    (ROOT / "results" / f"e70_{short}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
