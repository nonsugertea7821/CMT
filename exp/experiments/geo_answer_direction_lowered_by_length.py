"""h_answer_direction_lowered_by_length（#1038、issue #1039）を確かめる: 答えが向きに付いてくる度合いを下げるのは、文字列の長さそのものか。

仮説（exp.yaml）:
  h_answer_direction_lowered_by_length: v_lower(context_length, task_performance)
    読み: 問いの前の文字列を長くすると、from と to を入れ替えたときに答えが入れ替わる度合い（t）が下がる。
前段:
  #1034（表示語で浅く書いた式）: t = 0.689。
  #1037（選択肢の語を出したまま depth 3 まで展開）: t = 0.475。差 0.213（p = 0.009）で支持。ただし深い式は長さも約 3 倍で、深さと長さを分けていない。

手順:
  モデル・概念（61）・問い・(a)(b) の並び（default_rng(0)）・答えの取り方・t は #1034 と同じ。
  式は #1034 と同じ浅い書き方（geo_answer_direction_by_display.render）。入れ替えも同じ（最上段の from と to だけ）。
  長くした条件: 式の前に、問いに関係しない詰め物の行を置く。
    詰め物: 「この行は問いに関係しない。」を繰り返し、#1037 の深い条件の文字列（元の向き）の長さとの差の文字数まで切る。
    つまり概念ごとに、長くした条件の文字列の長さを、#1037 の深い条件の長さにそろえる。深さは浅いまま。
    入れ替えた側にも同じ詰め物を置く。
  浅い条件（詰め物なし）は走らせない。#1034 の記録（items）を概念ごとに対にする。並びが一致することは assert で確かめる。
  差: 概念ごとに D = t_浅 − t_長。符号反転の帰無（2000 回、default_rng(0)）で、平均 D 以上が出る割合を p とする。
判定（事前に決める）:
  支持: 平均 D ≥ 0.2、かつ p ≤ 0.05（長さだけで t が下がる）。
  反証: p > 0.05（長さだけでは下がらない。#1037 で下げたのは深さ（入れ子）と読む）。
  どちらでもなければ判定なし。
記録だけ: 長くした条件の平均 t（とその p）、正答率（元・入れ替え後）、答えが変わった割合、a を選ぶ割合、
  文字列の長さの平均（長くした条件・#1037 の深い条件）、#1037 の深い条件との差 t_長 − t_深 の平均とその符号反転の p。
開示:
  - 詰め物は意味のない日本語の文の繰り返しで、式の記号の長さとは中身が違う。長さを文字数でそろえ、トークン数ではそろえていない。
  - 詰め物は式の前に置き、式と問いのあいだには置かない。
  - 61 概念と少ない。
  - 仮説は #1037 を見てから立てた。
使い方:
  python exp/experiments/geo_answer_direction_lowered_by_length.py
"""
import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "exp/experiments/results/geo_answer_direction_lowered_by_length.json"
PART = ROOT / "exp/experiments/results/geo_answer_direction_lowered_by_length.partial.pt"
PREV = ROOT / "exp/experiments/results/geo_answer_direction_by_display.json"
DEEP = ROOT / "exp/experiments/results/geo_answer_direction_by_depth_limitation.json"
FILL = "この行は問いに関係しない。"


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def prompt(text, a, b, pad):
    return f"{pad}「{text}」\n問い: この式で from に入るものはどちらか。\n(a) {a}\n(b) {b}\n答え: ("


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


def flip(x):
    m = float(x.mean())
    g = np.random.default_rng(0)
    hits = 0
    for _ in range(2000):
        hits += (x * g.choice([-1.0, 1.0], size=len(x))).mean() >= m
    return m, hits / 2000


def main():
    assert not OUT.exists(), f"{OUT.name} はもう記録してある（走らせ直さない）"
    dp = load("depth", "exp/experiments/geo_region_by_depth.py")
    shallow = load("shallow", "exp/experiments/geo_answer_direction_by_display.py")
    deep = load("deep", "exp/experiments/geo_answer_direction_by_depth_limitation.py")
    g1 = dp.first()
    N = dp.system()
    prev = json.loads(PREV.read_text(encoding="utf-8"))["items"]
    dprev = {it["q"]: it for it in json.loads(DEEP.read_text(encoding="utf-8"))["items"]}
    rows = []
    for it in prev:
        q, a, b = it["q"], it["a"], it["b"]
        assert dprev[q]["a"] == a and dprev[q]["b"] == b
        target = len(deep.prompt(deep.render(dp, N, q, False), a, b))
        assert target == dprev[q]["len_deep"]
        base_o = prompt(shallow.render(dp, N, q, False), a, b, "")
        need = max(0, target - len(base_o) - 1)
        pad = (FILL * (need // len(FILL) + 1))[:need] + "\n" if need > 0 else ""
        rows.append({"q": q, "a": a, "b": b, "from": it["from"], "to": it["to"],
                     "t_shallow": it["ok_orig"] + it["ok_swap"] - 1,
                     "t_deep": dprev[q]["t_deep"],
                     "p_orig": prompt(shallow.render(dp, N, q, False), a, b, pad),
                     "p_swap": prompt(shallow.render(dp, N, q, True), a, b, pad)})
    print(len(rows), flush=True)
    s = score(g1, [r["p_orig"] for r in rows] + [r["p_swap"] for r in rows])
    T, D, D2 = [], [], []
    for r in rows:
        ans_o = r["a"] if s[r["p_orig"]] > 0 else r["b"]
        ans_s = r["a"] if s[r["p_swap"]] > 0 else r["b"]
        r["ok_orig"] = int(ans_o == r["from"])
        r["ok_swap"] = int(ans_s == r["to"])
        r["changed"] = int(ans_o != ans_s)
        r["margin_orig"] = s[r["p_orig"]]
        r["margin_swap"] = s[r["p_swap"]]
        r["len_long"] = len(r["p_orig"])
        r["len_deep"] = dprev[r["q"]]["len_deep"]
        t = r["ok_orig"] + r["ok_swap"] - 1
        r["t_long"] = t
        T.append(t)
        D.append(r["t_shallow"] - t)
        D2.append(t - r["t_deep"])
    md, p = flip(np.array(D, dtype=float))
    mt, pt = flip(np.array(T, dtype=float))
    md2, p2 = flip(np.array(D2, dtype=float))
    summary = {"n_concepts": len(rows), "mean_d": md, "p_d": p,
               "mean_t_long": mt, "p_t_long": pt,
               "mean_t_shallow": float(np.mean([r["t_shallow"] for r in rows])),
               "mean_t_deep": float(np.mean([r["t_deep"] for r in rows])),
               "mean_long_minus_deep": md2, "p_long_minus_deep": p2,
               "acc_orig": float(np.mean([r["ok_orig"] for r in rows])),
               "acc_swap": float(np.mean([r["ok_swap"] for r in rows])),
               "changed": float(np.mean([r["changed"] for r in rows])),
               "share_a_orig": float(np.mean([r["margin_orig"] > 0 for r in rows])),
               "len_long": float(np.mean([r["len_long"] for r in rows])),
               "len_deep": float(np.mean([r["len_deep"] for r in rows]))}
    if md >= 0.2 and p <= 0.05:
        verdict = "support"
    elif p > 0.05:
        verdict = "refute"
    else:
        verdict = "none"
    rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    OUT.write_text(json.dumps({"_source": "exp/experiments/geo_answer_direction_lowered_by_length.py", "_commit": rev,
                               "model": g1.MODEL, "rows": {"summary 要約": summary},
                               "items": [{k: v for k, v in r.items() if not k.startswith("p_")} for r in rows],
                               "judgment": {"h_answer_direction_lowered_by_length": verdict}},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    print(verdict)


if __name__ == "__main__":
    main()
