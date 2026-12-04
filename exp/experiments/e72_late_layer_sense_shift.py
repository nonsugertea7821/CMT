"""E72: 定義に従う使い方ほど、用語の状態のずれが意味の差の向きに出るか。層を事前に後ろ（層 20）に決めて、別の前置きで確かめる
（h_usage_following_by_late_layer_shift、issue #1206）。

仮説（exp.yaml）: v_depend(redefinition_following, [hidden_state, sense_difference_vector, layer_choice])。

系列:
  E70（#1203、前置きは E58 の near）と E71（#1203、前置きは E7 の gl55-last）は、h_usage_following_by_sense_shift を
  層 8 で判定した。E71 で反証（AUC 0.489）。記録だけの層 20 は E70 1.5B で 0.658（p 0.17）、E71 1.5B で 0.717（p 0.0056）。
  層 20 は結果を見てから目に留まった層なので、ここで層 20 を事前に決め、三つ目の前置きで測り直す。
  4B の E70 の層 20 は 0.475（4B は 36 層で、層 20 は中ほど）。

モデル: Qwen/Qwen2.5-1.5B-Instruct（float32）で判定。学習はしない。4B はこの実験では走らせない。

前置き pre23（この実験の唯一の定義あり条件）:
  E7 の続き（--set b）の pre-redef23 と同じ並べ方: 「以下は当プロジェクトの用語集である。回答はこの用語集の定義に従うこと。\n」
  ＋ G2c の他の再定義（concepts_ja.json の items の順に、G2c の設問が持つ定義を集め、その概念の定義を除いたもの）を改行でつないだもの
  ＋ 改行 ＋ その概念の定義文 ＋「\n\n」。利用者の発話の前に置く（E70・E71 と同じ）。
  E70・E71 の前置きと違い、前に並ぶのは他の再定義だけ（ふつうの意味の定義は入らない）。

量（E70・E71 と同じ。関数をこのファイルに写した。E70・E71 のスクリプトは main にまだないため）:
  従ったか follow_cu: E58 の measure（apply・para・explain・recite、同じ文面と同じ margin）を、前置きだけ pre23 に差し替えて測る。margin > 0。
  意味の差 d~_c: sense_pairs_ja.json の新しい意味の文 3 の word_state の平均 − ふつうの意味の文 3 の平均。24 概念の平均を引く。
  ずれ D~_cu: 設問の本文（選択肢を入れ替えない 1 通り）を、前置きなしと pre23 で通し、本文で最初に現れる用語のトークン位置の
    状態の平均の差。使い方ごとに 24 概念の平均を引く。
  向き score_cu = cos(D~_cu, d~_c)。AUC（同点は 1/2）。perm_p: 使い方ごとに score を概念の間で並べ替え（10000 回、seed 0）。

判定（事前登録。1.5B）:
  前提: follow の組と従わない組が、どちらも 10 以上。満たさなければ判定しない。
  h_usage_following_by_late_layer_shift:
    支持: 層 20 の AUC ≥ 0.65 かつ 層 20 の perm_p ≤ 0.05 かつ 層 20 の AUC − 層 8 の AUC ≥ 0.10
      （層の選び方で読めるかが変わる、を言うために層 8 との差も要る）。
    反証: 層 20 の AUC ≤ 0.55。
    その他: 判定しない。
  記録（判定に使わない）: 層 14、使い方ごとの AUC、固有の向きの AUC、概念ごとの Spearman、pre23 の acc・joint。

開示（結果を見る前に分かっていること）:
  - E70・E71 の結果（層 8・14・20 の AUC、使い方ごとの AUC）を読んでから書いた。層 20 を選んだのはその結果による。
  - 概念は E70・E71 と同じ 24（意味の差の文 sense_pairs_ja.json がこの 24 にしかない）。意味の差 d~_c は E70・E71 と同じ作り方なので、
    独立なのは前置きと、それで決まる follow とずれだけ。
  - 1.5B の para と recite は、E70・E71 では従わない組が 1 つずつしかなかった。pre23 でも少なければ、その二つの使い方の AUC は 1 組で決まる。
  - pre23 で 1.5B の従わない組がいくつになるかは測っていない（E7 の pre-redef23 は 4B の G2c の正答だけ）。
  - 途中保存: 概念ごとに、margin と状態の差（層 8・14・20、D と d）を results/e72_<model>.partial.pt に書き、再開時に読み込む。
    各概念の測定は独立で、集計は 24 概念がそろってから行う。

使い方:
  python e72_late_layer_sense_shift.py --model Qwen/Qwen2.5-1.5B-Instruct
  出力: results/e72_<model>.json
"""
import argparse
import json
import random

import torch

import e58_cross_usage_consistency as e58
from e1_context_injection import ROOT, Runner, question_text
from e15_vector_geometry import word_state
from e68_ambiguity_region_choice import LAYERS, spearman

F = torch.nn.functional
HEADER = "以下は当プロジェクトの用語集である。回答はこの用語集の定義に従うこと。\n"
USAGES = e58.USAGES


def bodies(it, pair):
    L = it["defs"][0]
    apply_body, _ = question_text(it, False)
    para = f"{e58.INSTR_PARA.format(L=L)}\n1. {pair['project']}\n2. {pair['ordinary']}"
    opts = [f"「{L}」は{pair['project']}を指すから", f"「{L}」は{pair['ordinary']}を指すから"]
    explain = f"{e58.EXPLAIN.format(A=it['correct'])}\n{it['q']}\n1. {opts[0]}\n2. {opts[1]}"
    return {"apply": apply_body, "para": para, "explain": explain, "recite": e58.RECITE_Q.format(L=L)}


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


def pre_redef(it, defs, pool):
    rel = list(it["defs"])
    return HEADER + "\n".join(defs[d] for d in [d for d in pool if d not in rel] + rel) + "\n\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dtype", default="float32")
    args = ap.parse_args()
    short = args.model.split("/")[-1]
    data = json.loads((ROOT / "data" / "concepts_ja.json").read_text(encoding="utf-8"))
    defs = data["defs"]
    items = {it["defs"][0]: it for it in data["items"] if it["group"] == "G2c"}
    g2 = [d for d in defs if any(d in it["defs"] for it in data["items"] if it["group"] == "G2c")]
    choice = json.loads((ROOT / "data" / "definition_choice_ja.json").read_text(encoding="utf-8"))["items"]
    pairs = json.loads((ROOT / "data" / "sense_pairs_ja.json").read_text(encoding="utf-8"))["pairs"]
    concepts = sorted(json.loads((ROOT / "results" / f"e58_{short}.json").read_text(encoding="utf-8"))["rows"]["near"])
    assert len(concepts) == 24 and set(concepts) <= set(items) and set(concepts) <= set(pairs)
    pre = {c: pre_redef(items[c], defs, g2) for c in concepts}
    e58.prefix_of = lambda cond, defs_, label: pre[label]

    part_path = ROOT / "results" / f"e72_{short}.partial.pt"
    part = torch.load(part_path, weights_only=True) if part_path.exists() else {}
    r = Runner(args.model, args.dtype)
    for c in concepts:
        if c in part:
            continue
        row = e58.measure(r, "pre23", items[c], defs, choice[c])
        mean = {}
        for sense in ("new", "old"):
            st = {L: [word_state(r, L, t, c).float() for t in pairs[c][sense]] for L in LAYERS}
            mean[sense] = {L: torch.stack(st[L]).mean(0) for L in LAYERS}
        dc = {str(L): mean["new"][L] - mean["old"][L] for L in LAYERS}
        Dc = {}
        for u, body in bodies(items[c], choice[c]).items():
            s0 = first_state(r, body, "", c)
            s1 = first_state(r, body, pre[c], c)
            Dc[u] = {str(L): s1[L] - s0[L] for L in LAYERS}
        part[c] = {"row": {u: float(v) for u, v in row.items()}, "d": dc, "D": Dc}
        torch.save(part, part_path)
        print(c, {u: round(v, 3) for u, v in part[c]["row"].items()}, flush=True)

    rows = {c: part[c]["row"] for c in concepts}
    follow = [rows[c][u] > 0 for u in USAGES for c in concepts]
    out = {"model": args.model, "dtype": args.dtype, "concepts": concepts, "usages": list(USAGES),
           "rows": rows, "summary": e58.summarize(rows), "layers": {}}
    for L in LAYERS:
        k = str(L)
        dm = torch.stack([part[c]["d"][k] for c in concepts]).mean(0)
        dt = {c: part[c]["d"][k] - dm for c in concepts}
        sc, sc_own = {}, {}
        for u in USAGES:
            Dm = torch.stack([part[c]["D"][u][k] for c in concepts]).mean(0)
            sc[u], sc_own[u] = {}, {}
            for c in concepts:
                x = part[c]["D"][u][k] - Dm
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
        out["layers"][k] = {
            "score": sc, "score_specific": sc_own, "auc": a, "perm_p": p,
            "auc_by_usage": {u: auc([sc[u][c] for c in concepts], [rows[c][u] > 0 for c in concepts]) for u in USAGES},
            "auc_specific": auc([sc_own[u][c] for u in USAGES for c in concepts], follow),
            "spearman_concept": spearman(n_follow, mean_sc),
            "mean_score": sum(score) / len(score),
        }
    s8, s20 = out["layers"]["8"], out["layers"]["20"]
    npos, nneg = sum(follow), len(follow) - sum(follow)
    pre_ok = npos >= 10 and nneg >= 10
    gap = None if s20["auc"] is None or s8["auc"] is None else s20["auc"] - s8["auc"]
    if not pre_ok:
        v = "not_judged"
    elif s20["auc"] >= 0.65 and s20["perm_p"] <= 0.05 and gap >= 0.10:
        v = "supported"
    elif s20["auc"] <= 0.55:
        v = "refuted"
    else:
        v = "not_judged"
    out["judgment"] = {"n_follow": npos, "n_not": nneg, "precondition": pre_ok, "auc_gap_20_minus_8": gap,
                       "usage_following_by_late_layer_shift": v}
    print(json.dumps(out["summary"], ensure_ascii=False))
    print(json.dumps({L: {k: x for k, x in out["layers"][L].items() if k not in ("score", "score_specific")}
                      for L in out["layers"]}, indent=1, ensure_ascii=False))
    print(json.dumps(out["judgment"]))
    (ROOT / "results" / f"e72_{short}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
