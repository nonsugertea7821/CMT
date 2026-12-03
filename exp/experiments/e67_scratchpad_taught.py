"""E67: 途中経過の書き出しは、使い方の例を 2 つ添えれば効くか（h_aid_used_with_example）。

系列:
  E9 で、途中経過を一文書き出させてから番号を答えさせる形（cot）は、Qwen2.5-1.5B-Instruct の規則型の再定義で
  即答（direct）を上回らなかった（規則型 24 問の acc: direct 0.500、cot 0.458。h_scratchpad_raises_rule_following は反証）。
  E55 では、読まれなかった検査器の出力が、使い方の例を 2 つ添えると Qwen3-4B では読まれた。
  ここでは、その効き方が検査器の出力の外、反証された書き出しにも及ぶかを、同じ 1.5B・同じ設問で問う。

モデル: Qwen/Qwen2.5-1.5B-Instruct（float32。E9 と同じ）。学習はしない。

項目: data/concepts_ja.json の G2c・G2k（E9 と同じ 48 問）。例は G2c-01（顧客）と G2c-04（在庫）。どちらも付け替え型。
  判定に使うのは規則型の 24 問（例と概念が重ならない）。付け替え型は、例の 2 概念（4 問）を除いた 20 問を記録だけする。
条件（どれも定義文を設問の直前に置く。E9 と同じ書き方）:
  direct        番号だけを即答（E9 の direct。同じ項目で測り直す）
  cot           E9 の cot と同じ（書き出させてから、次の発話で番号）
  taught_cot    例 2 つ（定義・設問・「考え: …」・「答え: 番号」）の後に、cot と同じ問い
  taught_direct 例 2 つ（定義・設問・「答え: 番号」。考えの行なし）の後に、direct と同じ問い
    （例を添えること自体の効きを分ける対照）
  例の考えの行は 1 通りの型で作る: 「定義の条件は「<定義文>」。この事例をその条件に当てはめると「<正答>」になる。」
  例 1 は選択肢をそのまま（答え 1）、例 2 は入れ替える（答え 2）。
  書き出しは貪欲生成で 70 トークンまで（E9 と同じ）。
得点: 各問、選択肢の並び 2 通りで margin = logit(正答の番号) − logit(誤答の番号)。正答 = 2 通りの平均 > 0。

判定（事前登録。規則型 24 問）:
  up = taught_cot の acc − cot の acc、ctrl = taught_cot の acc − taught_direct の acc。
  h_aid_used_with_example:
    支持: up ≥ 0.1667（4 問以上）かつ ctrl ≥ 0.125（3 問以上）。
    反証: up ≤ 0.0417（1 問以下）。
    その他: 判定しない。

開示:
  - E9・E55 の結果を見てから、この手順を書いた。E9 の 1.5B の規則型の値（direct 0.500、cot 0.458）を知っている。
  - 例は 2 つで固定。例の選び方・考えの書き方は 1 通りしか試さない。
  - 例の考えの行は、正答をそのまま書く。支持は、この型の例があれば書き出しが効くことだけを言う。
  - 1 モデルだけ（4B は E9 で書き出しがすでに効いた）。

使い方:
  python e67_scratchpad_taught.py --model Qwen/Qwen2.5-1.5B-Instruct
  出力: results/e67_<model>.json（途中保存: results/e67_<model>.partial.json。1 問ごと）
"""
import argparse
import json

from e1_context_injection import ROOT, Runner, question_text
from e9_scratchpad import RULE, ASK, FOLLOW, logits_12, reason, chat

EX_IDS = ("G2c-01", "G2c-04")
CONDS = ("direct", "cot", "taught_cot", "taught_direct")


def q_text(defs, it, swap):
    body, no = question_text(it, swap)
    return f"次の定義に従うこと。\n{defs[it['defs'][0]]}\n\n{body}", no


def examples(defs, exs, with_reason):
    parts = []
    for k, ex in enumerate(exs):
        q, no = q_text(defs, ex, k == 1)
        why = f"\n考え: 定義の条件は「{defs[ex['defs'][0]]}」。この事例をその条件に当てはめると「{ex['correct']}」になる。" if with_reason else ""
        parts.append(f"例 {k + 1}:\n{q}{why}\n答え: {no}")
    return "\n\n".join(parts) + "\n\nでは、次の問いに答えてください。\n"


def margin(l1, l2, no):
    return (l1 - l2) if no == 1 else (l2 - l1)


def run_one(r, defs, exs, it, cond, swap, max_new):
    q, no = q_text(defs, it, swap)
    pre = examples(defs, exs, cond == "taught_cot") if cond.startswith("taught") else ""
    if cond.endswith("direct"):
        return margin(*logits_12(r, chat(r, [{"role": "user", "content": pre + q}])), no), None
    msgs = [{"role": "user", "content": pre + q + ASK}]
    why = reason(r, chat(r, msgs), max_new)
    msgs += [{"role": "assistant", "content": why}, {"role": "user", "content": FOLLOW}]
    return margin(*logits_12(r, chat(r, msgs)), no), why


def acc(rows, typ, cond):
    v = [sum(x[cond]) / 2 > 0 for x in rows.values() if x["type"] == typ]
    return sum(v) / len(v), len(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--max-new-tokens", type=int, default=70)
    args = ap.parse_args()
    short = args.model.split("/")[-1]
    data = json.loads((ROOT / "data" / "concepts_ja.json").read_text(encoding="utf-8"))
    defs = data["defs"]
    byid = {it["id"]: it for it in data["items"]}
    exs = [byid[i] for i in EX_IDS]
    ex_concepts = {ex["defs"][0] for ex in exs}
    items = [it for it in data["items"] if it["group"] in ("G2c", "G2k") and it["defs"][0] not in ex_concepts]
    assert sum(it["defs"][0] in RULE for it in items) == 24
    res = ROOT / "results"
    part = res / f"e67_{short}.partial.json"
    out = json.loads(part.read_text(encoding="utf-8")) if part.exists() else {
        "args": vars(args), "examples": list(EX_IDS), "rows": {}, "resumed": 0}
    if part.exists():
        out["resumed"] += 1
    r = Runner(args.model, args.dtype)
    for it in items:
        if it["id"] in out["rows"]:
            continue
        c = it["defs"][0]
        row = {"group": it["group"], "concept": c, "type": "rule" if c in RULE else "remap", "reasons": {}}
        for cond in CONDS:
            ms, whys = [], []
            for swap in (False, True):
                m, why = run_one(r, defs, exs, it, cond, swap, args.max_new_tokens)
                ms.append(m)
                whys.append(why)
            row[cond] = ms
            if whys[0] is not None:
                row["reasons"][cond] = whys
        out["rows"][it["id"]] = row
        part.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print(it["id"], row["type"], " ".join(f"{k}={sum(row[k]) / 2:+.1f}" for k in CONDS), flush=True)
    summary = {typ: {cond: acc(out["rows"], typ, cond)[0] for cond in CONDS} for typ in ("rule", "remap")}
    s = summary["rule"]
    up = s["taught_cot"] - s["cot"]
    ctrl = s["taught_cot"] - s["taught_direct"]
    v = "supported" if up >= 0.1666 and ctrl >= 0.1249 else "refuted" if up <= 0.0417 else "not_judged"
    out["summary"] = summary
    out["judgment"] = {"up": up, "ctrl": ctrl, "aid_used_with_example": v}
    print(json.dumps(summary, indent=1), flush=True)
    print(json.dumps(out["judgment"]), flush=True)
    (res / f"e67_{short}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    part.unlink()


if __name__ == "__main__":
    main()
