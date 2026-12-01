"""h_answer_direction_by_display（#1032）を確かめる: 式を表示語で書けば、問いの答えが式の部品の向きに付いてくるか。

仮説（exp.yaml）:
  h_answer_direction_by_display: v_rely(task_performance, [formula_part_direction, syntax.display])
    読み: 式の中の名前を表示語で書けば、from と to を入れ替えたとき、どちらが from かを問う答えも入れ替わる。
前段: #1030（h_answer_relies_on_direction、反証）で、depth 3 に展開した式では、入れ替えても答えがほとんど変わらなかった（61 のうち 3）。

手順（#1030 と同じ。違うのは式の書き方だけ）:
  モデル: Qwen2.5-1.5B-Instruct。
  概念: #1030 と同じ選び方（最上段の from と to がともに体系の名前で、両方に表示語があり、表示語が違うもの。61）。
  式の書き方: 最上段の辞書だけを書き（display と gloss は除く）、中に出る名前は、表示語があれば表示語に、なければ X01… の符号に置き換える。
    入れ替えた文字列: 最上段の from と to の値だけを入れ替える。
  問い・(a)(b) の並び（default_rng(0)）・答えの取り方・t・帰無（2000 回）は #1030 と同じ。
判定（事前に決める）:
  支持: 平均 t ≥ 0.2、かつ p ≤ 0.05。
  反証: p > 0.05。
  どちらでもなければ判定なし。
記録だけ: #1030 と同じ項目。
開示:
  - 表示語で書くと、選択肢の語が式の中にそのまま出る。答えは「from: の後ろに出る語を写す」ことでも当てられる。
    この実験が見るのは、その写しが起きるか（表示語が向きを答えまで運ぶか）であって、展開した式の理解ではない。
  - 61 概念と少ない。
  - 仮説は #1030 を見てから立てた。
使い方:
  python exp/experiments/geo_answer_direction_by_display.py
"""
import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "exp/experiments/results/geo_answer_direction_by_display.json"
PART = ROOT / "exp/experiments/results/geo_answer_direction_by_display.partial.pt"


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def render(dp, N, q, swap):
    code = {}

    def r(x):
        if isinstance(x, dict):
            return "{" + ", ".join(f"{k}: {r(v)}" for k, v in x.items()) + "}"
        if isinstance(x, list):
            return "[" + ", ".join(r(v) for v in x) + "]"
        if isinstance(x, str) and x in N and isinstance(N[x], dict):
            d = N[x].get("display")
            if isinstance(d, str):
                return d
            code.setdefault(x, f"X{len(code) + 1:02d}")
            return code[x]
        return str(x)

    top = {k: v for k, v in N[q].items() if k not in ("display", "gloss")}
    if swap:
        top["from"], top["to"] = top["to"], top["from"]
    return r(top)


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
                     "p_orig": prompt(render(dp, N, q, False), a, b),
                     "p_swap": prompt(render(dp, N, q, True), a, b)})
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
    OUT.write_text(json.dumps({"_source": "exp/experiments/geo_answer_direction_by_display.py", "_commit": rev,
                               "model": g1.MODEL, "rows": {"summary 要約": summary},
                               "items": [{k: v for k, v in r.items() if not k.startswith("p_")} for r in rows],
                               "judgment": {"h_answer_direction_by_display": verdict}},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    print(verdict)


if __name__ == "__main__":
    main()
