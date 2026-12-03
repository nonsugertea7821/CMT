"""E54b: 順を入れ替えた 2 回の判定の揃いは、検査器の出力の中身に頼るか（h_pair_by_checker_output #751）。

仮説（exp.yaml、35751d4）: {v_rely, from: verdict_pair, to: type_check_result}。
系列:
  E54（#729、32 項目、seed 9）: 名前で答える形で、検査器の閉包の行を添えると、
    Qwen2.5-1.5B-Instruct: acc 0.750 → 0.719（上がらない）、order_robust 0.094 → 0.281。
    Qwen3-4B:              acc 0.531 → 0.531、         order_robust 0.0625 → 0.156。
  行は正しさではなく、定義の並びに対する揃いに効いているように見えた。
  ただ、揃いが行の中身を読んで生まれたのか、行があるだけで生まれたのかは分けていない。
ここでは、中身を逆にした偽の行（形は同じ）を置き、本物と比べる。

モデル: Qwen/Qwen2.5-1.5B-Instruct と Qwen/Qwen3-4B（どちらも bf16）。学習はしない。前向き計算だけ。
項目: e52_named_hop.make_items を N_ITEMS=32 で seed 10・11 から呼び、64 項目（E52〜E54 の seed 7・8・9 は使わない）。
条件（定義の集まりは E54 の named と同じ。設問・得点も E54 と同じ: 名前の割り当て 2 通り × 定義の並び 2 通り）:
  named          検査器の行なし（基準）
  named_closure  E54 と同じ閉包の行（正しい中身: X → {A, M}、Y → {B, N}）
  named_fake     同じ形の閉包の行を、X と Y、M と N の名を入れ替えた項目から作る（逆の中身: X → {B, M}、Y → {A, N}）
  d = s(X) − s(Y)。pair = [X の定義が先のときの平均, Y の定義が先のときの平均]。
  order_robust = 両方 > 0 の割合（正しい側にそろう）。anti_robust = 両方 < 0 の割合（誤った側にそろう）。
  agree = order_robust + anti_robust（向きを問わず、並びに対してそろう割合）。acc = pair の平均 > 0 の割合。

判定（事前登録。モデルごと。64 項目）:
  d_true = order_robust(named_closure) − order_robust(named)、d_fake = order_robust(named_fake) − order_robust(named)。
  支持（揃いは行の中身に頼る）: d_true ≥ 0.125（8 項目以上）かつ d_fake ≤ 0。
  反証: d_true ≤ 0.0625（E54 の上がりが出ない）、または d_fake ≥ 0.125（中身が逆でも正しい側にそろう＝中身に頼らない）。
  それ以外: 判定しない。
  2 つのモデルで支持と反証に分かれたら、両方を結ぶ（mixed）。
記録だけ: 条件ごとの acc・order_robust・anti_robust・agree・mean_margin。

開示（結果を見る前に分かっていること）:
  - E44・E44b・E54 の結果を見てから、この手順を書いた。E44b（Qwen3-4B、番号の選択肢の形）では、
    検査器の行を添えても、両方の順で正しい項目は 0 のままだった。ここは名前で答える形（E54）で、形が違う。
  - 偽の行は、問いの答えを逆に含む。偽で acc が下がるのは、行を読んでいれば当然起きる。
    判定は acc ではなく、正しい側への揃い（order_robust）で決める。
  - 検査器の出力は手で計算した（E54 と同じ関数）。cscl の型検査器そのものは呼ばない。

使い方:
  python e54b_pair_by_checker_output.py --model Qwen/Qwen2.5-1.5B-Instruct
  python e54b_pair_by_checker_output.py --model Qwen/Qwen3-4B
  出力: results/e54b_<model>.json（途中保存: results/e54b_<model>.partial.json。8 項目ごと）
"""
import argparse
import json

from e1_context_injection import ROOT, Runner
from e47_extends_unnamed import HEAD, score
import e52_named_hop
from e52_named_hop import snippet
from e54_checker_by_name import checker_line

SEEDS = (10, 11)
N_PER_SEED = 32
CONDS = ("named", "named_closure", "named_fake")
CHUNK = 8


def make_items():
    e52_named_hop.N_ITEMS = N_PER_SEED
    out = []
    for s in SEEDS:
        for it in e52_named_hop.make_items(seed=s):
            out.append(dict(it, id=f"{s}-{it['id']}", seed=s))
    return out


def swapped(it):
    return dict(it, X=it["Y"], Y=it["X"], M=it["N"], N=it["M"])


def d_one(r, it, cond, swap_names, x_first):
    it = swapped(it) if swap_names else dict(it)
    body = snippet(it, "named", x_first)
    if cond == "named_closure":
        body += "\n" + checker_line(it, "closure")
    elif cond == "named_fake":
        body += "\n" + checker_line(swapped(it), "closure")
    prompt = r.render(None, f"{HEAD.format(A=it['A'])}\n{body}")
    return score(r, prompt, it["X"]) - score(r, prompt, it["Y"])


def summ(rows):
    vs = [v["pair"] for v in rows.values()]
    n = len(vs)
    rob = sum(all(x > 0 for x in e) for e in vs) / n
    anti = sum(all(x < 0 for x in e) for e in vs) / n
    return {"n_items": n, "acc": sum(sum(e) > 0 for e in vs) / n, "order_robust": rob, "anti_robust": anti,
            "agree": rob + anti, "mean_margin": sum(sum(e) / 2 for e in vs) / n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()
    short = args.model.split("/")[-1]
    res = ROOT / "results"
    final = res / f"e54b_{short}.json"
    assert not final.exists(), f"{final.name} はもう記録してある（走らせ直さない）"
    part = res / f"e54b_{short}.partial.json"
    items = make_items()
    assert len(items) == len(SEEDS) * N_PER_SEED
    out = json.loads(part.read_text(encoding="utf-8")) if part.exists() else {
        "args": vars(args), "raw": {}, "resumed": 0}
    if part.exists():
        out["resumed"] = out.get("resumed", 0) + 1
    r = Runner(args.model, dtype=args.dtype)
    for cond in CONDS:
        raw = out["raw"].setdefault(cond, {})
        todo = [it for it in items if it["id"] not in raw]
        for i, it in enumerate(todo):
            raw[it["id"]] = [d_one(r, it, cond, s, f) for f in (True, False) for s in (False, True)]
            if (i + 1) % CHUNK == 0 or i + 1 == len(todo):
                part.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
                print(cond, len(raw), flush=True)
    items_out, summary = {}, {}
    for cond in CONDS:
        items_out[cond] = {k: {"pair": [(d[0] + d[1]) / 2, (d[2] + d[3]) / 2], "d4": d} for k, d in out["raw"][cond].items()}
        summary[cond] = summ(items_out[cond])
    d_true = summary["named_closure"]["order_robust"] - summary["named"]["order_robust"]
    d_fake = summary["named_fake"]["order_robust"] - summary["named"]["order_robust"]
    if d_true <= 0.0626 or d_fake >= 0.1249:
        verdict = "refute"
    elif d_true >= 0.1249 and d_fake <= 0.0001:
        verdict = "support"
    else:
        verdict = "not_judged"
    out["items"] = items_out
    out["rows"] = {"summary 要約": {"d_true": d_true, "d_fake": d_fake,
                                   "verdict_support": {"support": 1, "refute": 0}.get(verdict)},
                   "by_cond 条件ごと": summary}
    out["judgment"] = {"h_pair_by_checker_output": verdict}
    print(json.dumps(out["rows"], ensure_ascii=False, indent=1), flush=True)
    print(json.dumps(out["judgment"]), flush=True)
    final.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    part.unlink()


if __name__ == "__main__":
    main()
