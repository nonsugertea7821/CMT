"""E44b: 依存の判定は、型検査器の出力に頼れるか（h_verdict_by_checker #727）を、項目を増やして確かめ直す。

系列:
  E43（#721。Qwen3-4B、seed 1、24 項目）: decoy の acc 0.125（字面で読む）。
  E44（#729。同じ 24 項目）: decoy に検査器の出力（たどった先までの依存、closure）を添えて acc 0.542。
    判定の文（0.75 以上で支持、0.5 以下で反証）の間だったので、判定しなかった。
  24 項目では、0.542 が 0.5 と分けられない。ここでは項目を 96 に増やし、同じ判定の文を当てはめる。

モデル: Qwen/Qwen3-4B（bf16）。学習はしない。前向き計算だけ。

項目: E44 の make_items を seed 2・3・4・5 で呼び、24 × 4 = 96 項目（E43・E44 の seed 1 は使わない）。
  名前が seed をまたいで重なっても、項目の中で閉じているので、そのまま使う。
設問・定義の集まり・検査器の一行は、E44 と同じ関数（snippet・checker_line）で作る。
条件:
  decoy          E43 と同じ decoy（検査器の行なし）。同じ新しい項目での基準。
  decoy_closure  E44 と同じ。decoy に closure の行を添える。
  d = logit(P の番号) − logit(Q の番号)。選択肢の順を入れ替えた 2 回の平均を margin とする。acc = margin > 0 の割合（96 項目）。

判定（事前に決める。E44 と同じ文。decoy_closure の acc で）:
  支持: acc ≥ 0.75。
  反証: acc ≤ 0.5。
  その間: 判定しない。
記録だけ: decoy の acc、decoy_closure − decoy の acc の差、
  符号検定（decoy_closure の margin > decoy の margin となる項目の数の、二項分布での片側 p）、seed ごとの acc。

開示（結果を見る前に分かっていること）:
  - E43・E44 の結果を見てから、この手順を書いた。判定の文は E44 から変えていない。
  - closure の行は、問いの答えをほぼそのまま含む。支持は「答えを含む出力を渡せば頼れる」ことだけを言う。
  - 項目の作り方は E44 と同じで、項目の分布は変わらない。変わるのは数だけ。
  - E44 の 24 項目の値（0.542）は、ここの判定には入れない。

使い方:
  python e44b_verdict_by_checker_more.py --model Qwen/Qwen3-4B
  出力: results/e44b_<model>.json（途中保存: results/e44b_<model>.partial.json）
"""
import argparse
import json
from math import comb

import torch

from e1_context_injection import ROOT, Runner
from e44_verdict_by_checker import HEAD, checker_line, make_items, snippet

SEEDS = (2, 3, 4, 5)
CONDS = ("decoy", "decoy_closure")


def items_all():
    out = []
    for s in SEEDS:
        for it in make_items(seed=s):
            it = dict(it)
            it["key"] = f"{s}-{it['id']}"
            it["seed"] = s
            out.append(it)
    return out


def body(it, cond):
    base = cond.split("_")[0]
    lines = [HEAD.format(A=it["A"]), snippet(it, base)]
    if "_" in cond:
        lines.append(checker_line(it, base, cond.split("_")[1]))
    return "\n".join(lines)


@torch.no_grad()
def diff(r, it, cond, p_opt_first):
    o = [it["P"], it["Q"]] if p_opt_first else [it["Q"], it["P"]]
    l1, l2 = r.logits_12(r.render(None, f"{body(it, cond)}\n1. {o[0]}\n2. {o[1]}"))
    return (l1 - l2) if p_opt_first else (l2 - l1)


def sign_p(k, n):
    return sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n if n else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()
    short = args.model.split("/")[-1]
    res = ROOT / "results"
    final = res / f"e44b_{short}.json"
    assert not final.exists(), f"{final.name} はもう記録してある（走らせ直さない）"
    part = res / f"e44b_{short}.partial.json"
    items = items_all()
    out = json.loads(part.read_text(encoding="utf-8")) if part.exists() else {"args": vars(args), "items": {}}
    r = Runner(args.model, dtype=args.dtype)
    for cond in CONDS:
        rows = out["items"].setdefault(cond, {})
        for it in items:
            if it["key"] in rows:
                continue
            ds = [diff(r, it, cond, f) for f in (True, False)]
            rows[it["key"]] = {"margin": sum(ds) / 2, "both": all(d > 0 for d in ds)}
            if len(rows) % 8 == 0:
                part.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
                print(cond, len(rows), flush=True)
        part.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    keys = [it["key"] for it in items]
    acc = {c: sum(out["items"][c][k]["margin"] > 0 for k in keys) / len(keys) for c in CONDS}
    both = {c: sum(out["items"][c][k]["both"] for k in keys) / len(keys) for c in CONDS}
    diffs = [out["items"]["decoy_closure"][k]["margin"] - out["items"]["decoy"][k]["margin"] for k in keys]
    nz = [d for d in diffs if d != 0]
    k_up = sum(d > 0 for d in nz)
    by_seed = {str(s): {c: sum(out["items"][c][it["key"]]["margin"] > 0 for it in items if it["seed"] == s) / 24
                        for c in CONDS} for s in SEEDS}
    a = acc["decoy_closure"]
    verdict = "support" if a >= 0.75 else ("refute" if a <= 0.5 else "not_judged")
    out["rows"] = {"summary 要約": {
        "n_items": len(keys), "acc_decoy": acc["decoy"], "acc_decoy_closure": a,
        "both_decoy": both["decoy"], "both_decoy_closure": both["decoy_closure"],
        "acc_gain": a - acc["decoy"], "n_up": k_up, "n_nonzero": len(nz), "sign_p": sign_p(k_up, len(nz)),
        "verdict_support": {"support": 1, "refute": 0}.get(verdict)},
        "by_seed seed ごと": by_seed}
    out["judgment"] = {"h_verdict_by_checker": verdict}
    print(json.dumps(out["rows"]["summary 要約"], ensure_ascii=False), flush=True)
    print(json.dumps(out["judgment"]), flush=True)
    final.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    part.unlink()


if __name__ == "__main__":
    main()
