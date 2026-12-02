"""h_answer_relies_on_direction（#1015）を確かめる: 問いに答える成績は、式の部品の向きに頼るか。

仮説（exp.yaml）:
  h_answer_relies_on_direction: v_rely(task_performance, formula_part_direction)
    読み: 式の from と to を入れ替えると、どちらが from かを問う答えも入れ替わる。
前段: #1020 で、向き（from と to の入れ替え）は隠れ状態から線形に読み出せた（層 28 最後で 0.719）。
  読み出せることと、答えの段で使われていることは別なので、答えのふるまいで見る。

手順:
  モデル・描き方は #1020 と同じ（geo_region_by_depth.render の描き方を depth 3 で、Qwen2.5-1.5B-Instruct）。
  概念: 最上段の from と to がともに体系の名前で、両方に表示語があり、表示語が違うもの（走らせる前に数えて 61）。
  元の文字列: render(depth 3)。入れ替えた文字列: 最上段の from と to の値だけを入れ替える（内側の辞書はそのまま）。
  問い: 「{式}」のあとに
    問い: この式で from に入るものはどちらか。
    (a) {表示語1}
    (b) {表示語2}
    答え: (
  と続け、次のトークン a と b の対数確率を比べて、大きい方を答えとする。
  (a)(b) の並びは概念ごとに default_rng(0) で決め、元と入れ替えで同じ並びを使う。
  正解: 元では from の型の表示語、入れ替えでは to の型の表示語。
  概念ごとに t = 正解(元) + 正解(入れ替え) − 1（−1, 0, 1）。向きを見ずに同じ表示語を選び続けると t = 0。
  帰無: t の符号を無作為に反転して平均をとる、2000 回（default_rng(0)）。p = 帰無の平均が観測以上になる割合（片側）。
判定（事前に決める）:
  支持: 平均 t ≥ 0.2、かつ p ≤ 0.05。
  反証: p > 0.05。
  どちらでもなければ判定なし。
記録だけ: 元の正解率、入れ替えの正解率、両方正解の割合、答えが入れ替えで変わった割合、a と b の対数確率の差の平均。
開示:
  - 問いは from という鍵の名前を使う。答えは、鍵の後ろの式と表示語を対応させる必要がある。
    鍵の位置だけを見て答えることはできないが、表示語と式の表面の語の重なりで当てることはありうる。
  - 61 概念と少ない。
  - 仮説は #1020 を見てから立てた。
使い方:
  python exp/experiments/geo_answer_relies_on_direction.py
"""
import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "exp/experiments/results/geo_answer_relies_on_direction.json"
PART = ROOT / "exp/experiments/results/geo_answer_relies_on_direction.partial.pt"


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def render(dp, N, q, depth, swap):
    code = {}

    def r(x, d):
        if isinstance(x, dict):
            return "{" + ", ".join(f"{k}: {r(v, d)}" for k, v in x.items()) + "}"
        if isinstance(x, list):
            return "[" + ", ".join(r(v, d) for v in x) + "]"
        if isinstance(x, str) and x in N and not x.startswith(dp.KEEP):
            if d > 1:
                return r({k: v for k, v in N[x].items() if k not in ("display", "gloss")}, d - 1)
            code.setdefault(x, f"X{len(code) + 1:02d}")
            return code[x]
        return str(x)

    top = {k: v for k, v in N[q].items() if k not in ("display", "gloss")}
    if swap:
        top["from"], top["to"] = top["to"], top["from"]
    return r(top, depth)


def prompt(text, a, b):
    return f"「{text}」\n問い: この式で from に入るものはどちらか。\n(a) {a}\n(b) {b}\n答え: ("


def score(g1, prompts):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(g1.MODEL)
    model = AutoModelForCausalLM.from_pretrained(g1.MODEL, dtype=torch.float32)
    model.eval()
    ia = tok("a", add_special_tokens=False)["input_ids"]
    ib = tok("b", add_special_tokens=False)["input_ids"]
    assert len(ia) == 1 and len(ib) == 1
    got = torch.load(PART) if PART.exists() else {}
    with torch.no_grad():
        for i, p in enumerate(prompts):
            if p in got:
                continue
            ids = tok(p, add_special_tokens=False, return_tensors="pt")["input_ids"]
            lp = torch.log_softmax(model(ids).logits[0, -1].double(), -1)
            got[p] = float(lp[ia[0]] - lp[ib[0]])
            if (i + 1) % 10 == 0:
                PART.parent.mkdir(parents=True, exist_ok=True)
                torch.save(got, PART)
                print(f"{i + 1}/{len(prompts)}", flush=True)
    PART.parent.mkdir(parents=True, exist_ok=True)
    torch.save(got, PART)
    return got


def main():
    assert not OUT.exists(), f"{OUT.name} はもう記録してある（走らせ直さない）"
    dp = load("depth", "exp/experiments/geo_region_by_depth.py")
    g1 = dp.first()
    N = dp.system()
    concepts = sorted(q for q, n in N.items() if isinstance(n, dict)
                      and isinstance(n.get("extends"), str) and isinstance(n.get("display"), str))
    assert all(render(dp, N, q, 3, False) == dp.render(N, q, 3) for q in concepts)

    def disp(x):
        return N[x].get("display") if isinstance(x, str) and x in N and isinstance(N[x], dict) else None

    use = [q for q in concepts if disp(N[q].get("from")) and disp(N[q].get("to"))
           and disp(N[q]["from"]) != disp(N[q]["to"])]
    print(len(use), flush=True)
    rng = np.random.default_rng(0)
    order = rng.integers(0, 2, size=len(use))
    rows = []
    for q, o in zip(use, order):
        f, t = disp(N[q]["from"]), disp(N[q]["to"])
        a, b = (f, t) if o == 0 else (t, f)
        rows.append({"q": q, "a": a, "b": b, "from": f, "to": t,
                     "p_orig": prompt(render(dp, N, q, 3, False), a, b),
                     "p_swap": prompt(render(dp, N, q, 3, True), a, b)})
    s = score(g1, [r["p_orig"] for r in rows] + [r["p_swap"] for r in rows])
    T = []
    for r in rows:
        ans_o = r["a"] if s[r["p_orig"]] > 0 else r["b"]
        ans_s = r["a"] if s[r["p_swap"]] > 0 else r["b"]
        r["ok_orig"] = int(ans_o == r["from"])
        r["ok_swap"] = int(ans_s == r["to"])
        r["changed"] = int(ans_o != ans_s)
        r["margin_orig"] = s[r["p_orig"]]
        r["margin_swap"] = s[r["p_swap"]]
        T.append(r["ok_orig"] + r["ok_swap"] - 1)
    T = np.array(T, dtype=float)
    mt = float(T.mean())
    prng = np.random.default_rng(0)
    hits = 0
    for _ in range(2000):
        hits += (T * prng.choice([-1.0, 1.0], size=len(T))).mean() >= mt
    p = hits / 2000
    summary = {"n_concepts": len(rows), "mean_t": mt, "p_t": p,
               "acc_orig": float(np.mean([r["ok_orig"] for r in rows])),
               "acc_swap": float(np.mean([r["ok_swap"] for r in rows])),
               "both_ok": float(np.mean([r["ok_orig"] * r["ok_swap"] for r in rows])),
               "changed": float(np.mean([r["changed"] for r in rows])),
               "margin_orig": float(np.mean([r["margin_orig"] for r in rows])),
               "margin_swap": float(np.mean([r["margin_swap"] for r in rows])),
               "share_a_orig": float(np.mean([r["margin_orig"] > 0 for r in rows]))}
    if mt >= 0.2 and p <= 0.05:
        verdict = "support"
    elif p > 0.05:
        verdict = "refute"
    else:
        verdict = "none"
    rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    OUT.write_text(json.dumps({"_source": "exp/experiments/geo_answer_relies_on_direction.py", "_commit": rev,
                               "model": g1.MODEL, "rows": {"summary 要約": summary},
                               "items": [{k: v for k, v in r.items() if not k.startswith("p_")} for r in rows],
                               "judgment": {"h_answer_relies_on_direction": verdict}},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    print(verdict)


if __name__ == "__main__":
    main()
