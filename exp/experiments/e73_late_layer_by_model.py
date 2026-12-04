"""E73: 追従が状態のずれの向きに出る層は、モデルごとに選び直す必要があるか（h_late_layer_shift_by_model）。

仮説（exp.yaml）: v_depend(redefinition_following, [hidden_state, sense_difference_vector, layer_choice, model])。

系列:
  E72（#1207）は 1.5B（28 層）で、前置き pre23 のもと、層 20 の AUC 0.709（p 0.0145）、層 8 は 0.496 で、
  h_usage_following_by_late_layer_shift を支持した。
  E70（#1203、前置き near）では 4B（36 層）の層 20 が 0.475 で、1.5B の層 20（0.658）とそろわなかった。
  4B の層 20 は深さの割合で 20/36 = 0.56。1.5B の層 20 は 20/28 = 0.71 で、4B で同じ割合は 0.71 × 36 = 25.7、層 26。

モデル: Qwen/Qwen3-4B（bfloat16。E58・E70 の 4B と同じ）。学習はしない。

前置き・量: E72 と同じ（pre23、E58 の measure、意味の差 d~_c、ずれ D~_cu、向き score、AUC、使い方の中での並べ替えの p）。
  関数は e72 から読み込む（bodies・auc・pre_redef）。層だけを (8, 14, 20, 26) に広げる。
  状態の取り方は e15 の word_state と e72 の first_state と同じ位置・同じ層の番号の付け方（hidden_states[L + 1]）で、
  一度の順伝播から四つの層をまとめて取る（word_state は層ごとに順伝播し直すが、値は同じ）。

判定（事前登録。4B）:
  前提: follow の組と従わない組が、どちらも 10 以上。満たさなければ判定しない。
  h_late_layer_shift_by_model:
    支持: 層 26 の AUC ≥ 0.65 かつ 層 26 の perm_p ≤ 0.05 かつ 層 20 の AUC ≤ 0.55
      （1.5B と同じ番号の層では読めず、深さの割合をそろえた層で読める。層はモデルごとに選ぶ）。
    反証: 層 20 の AUC ≥ 0.65 かつ 層 20 の perm_p ≤ 0.05
      （1.5B と同じ番号の層のままで読める。モデルごとに選び直す必要はない）。
    その他: 判定しない（どちらの層でも読めない場合を含む）。
  記録（判定に使わない）: 層 8・14、使い方ごとの AUC、固有の向きの AUC、概念ごとの Spearman、pre23 の acc・joint。

開示（結果を見る前に分かっていること）:
  - E70・E71・E72 の結果を読んでから書いた。層 26 は 1.5B の層 20 の深さの割合から決めた。4B の層 26 は、どの実験でも測っていない。
  - E70 の 4B では従わない組が 7 だった。pre23 で 4B の従わない組がいくつになるかは測っていない（E7 の pre-redef23 は G2c の正答だけ）。
    10 に届かなければ前提を満たさず、判定しない。
  - 概念は E70〜E72 と同じ 24。意味の差 d~_c の作り方も同じ。
  - 途中保存: 概念ごとに、margin と状態の差（四つの層、D と d）を results/e73_<model>.partial.pt に書き、再開時に読み込む。
    各概念の測定は独立で、集計は 24 概念がそろってから行う。

使い方:
  python e73_late_layer_by_model.py --model Qwen/Qwen3-4B --dtype bfloat16
  出力: results/e73_<model>.json
"""
import argparse
import json
import random

import torch

import e58_cross_usage_consistency as e58
from e1_context_injection import ROOT, Runner
from e3_concept_vectors import label_mask
from e68_ambiguity_region_choice import spearman
from e72_late_layer_sense_shift import auc, bodies, pre_redef

F = torch.nn.functional
LAYERS = (8, 14, 20, 26)
USAGES = e58.USAGES


@torch.no_grad()
def word_states(r, body, label):
    ids, mask = label_mask(r.tok, r.render(None, body), label)
    hs = r.model(torch.tensor([ids]), output_hidden_states=True).hidden_states
    pos = [i for i, m in enumerate(mask) if m]
    last = []
    for i in reversed(pos):
        if last and i != last[-1] - 1:
            break
        last.append(i)
    return {L: hs[L + 1][0][last].mean(0).float() for L in LAYERS}


@torch.no_grad()
def first_states(r, body, pre, label):
    text = r.render(None, pre + body)
    start = text.index(body)
    i = text.index(label, start)
    enc = r.tok(text, add_special_tokens=False, return_offsets_mapping=True)
    pos = [k for k, (a, b) in enumerate(enc.offset_mapping) if a < i + len(label) and i < b]
    assert pos
    hs = r.model(torch.tensor([enc.input_ids]), output_hidden_states=True).hidden_states
    return {L: hs[L + 1][0][pos].mean(0).float() for L in LAYERS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dtype", default="bfloat16")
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

    part_path = ROOT / "results" / f"e73_{short}.partial.pt"
    part = torch.load(part_path, weights_only=True) if part_path.exists() else {}
    r = Runner(args.model, args.dtype)
    assert r.model.config.num_hidden_layers > max(LAYERS)
    for c in concepts:
        if c in part:
            continue
        row = e58.measure(r, "pre23", items[c], defs, choice[c])
        mean = {}
        for sense in ("new", "old"):
            st = [word_states(r, t, c) for t in pairs[c][sense]]
            mean[sense] = {L: torch.stack([s[L] for s in st]).mean(0) for L in LAYERS}
        dc = {str(L): mean["new"][L] - mean["old"][L] for L in LAYERS}
        Dc = {}
        for u, body in bodies(items[c], choice[c]).items():
            s0 = first_states(r, body, "", c)
            s1 = first_states(r, body, pre[c], c)
            Dc[u] = {str(L): s1[L] - s0[L] for L in LAYERS}
        part[c] = {"row": {u: float(v) for u, v in row.items()}, "d": dc, "D": Dc}
        torch.save(part, part_path)
        print(c, {u: round(v, 3) for u, v in part[c]["row"].items()}, flush=True)

    rows = {c: part[c]["row"] for c in concepts}
    follow = [rows[c][u] > 0 for u in USAGES for c in concepts]
    out = {"model": args.model, "dtype": args.dtype, "concepts": concepts, "usages": list(USAGES),
           "num_hidden_layers": r.model.config.num_hidden_layers,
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
    s20, s26 = out["layers"]["20"], out["layers"]["26"]
    npos, nneg = sum(follow), len(follow) - sum(follow)
    pre_ok = npos >= 10 and nneg >= 10
    if not pre_ok:
        v = "not_judged"
    elif s26["auc"] >= 0.65 and s26["perm_p"] <= 0.05 and s20["auc"] <= 0.55:
        v = "supported"
    elif s20["auc"] >= 0.65 and s20["perm_p"] <= 0.05:
        v = "refuted"
    else:
        v = "not_judged"
    out["judgment"] = {"n_follow": npos, "n_not": nneg, "precondition": pre_ok,
                       "late_layer_shift_by_model": v}
    print(json.dumps(out["summary"], ensure_ascii=False))
    print(json.dumps({L: {k: x for k, x in out["layers"][L].items() if k not in ("score", "score_specific")}
                      for L in out["layers"]}, indent=1, ensure_ascii=False))
    print(json.dumps(out["judgment"]))
    (ROOT / "results" / f"e73_{short}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
