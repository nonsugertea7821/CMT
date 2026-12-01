"""h_answer_direction_raised_by_distractor（#1041、issue #1042）を確かめる: 問いと関係しない前置きを置くと、答えが向きに付いてくる度合いが上がるか。

仮説（exp.yaml）:
  h_answer_direction_raised_by_distractor: v_raise(preceding_distractors, task_performance)
    読み: 式の前に問いと関係しない文を多く並べるほど、from と to を入れ替えたときに答えが入れ替わる度合い（t）が上がる。
前段:
  #1040: 浅い式の前に「この行は問いに関係しない。」を繰り返して約 240 文字置くと、t が 0.689 から 0.885 に上がった（事前登録外）。
    a を選ぶ割合も 0.672 から 0.525 に下がった。

手順:
  モデル・概念（61）・問い・(a)(b) の並び（default_rng(0)）・答えの取り方・t・浅い式の書き方は #1034・#1040 と同じ。
  前置きの文は #1040 と変える: 「空は青い。」を 1 行とし、k 行を改行でつないで式の前に置く。k = 1, 4, 16。
    入れ替えた側にも同じ前置きを置く。
  前置きなし（k = 0）は #1034 の記録（items）を対にして使う（走らせ直さない）。並びが一致することは assert で確かめる。
  差: 概念ごとに D = t_16 − t_0。符号反転の帰無（2000 回、default_rng(0)）で、平均 D 以上が出る割合を p とする。
判定（事前に決める）:
  支持: 平均 D ≥ 0.1、かつ p ≤ 0.05。
  反証: p > 0.05。
  どちらでもなければ判定なし。
記録だけ: k ごとの平均 t、正答率（元・入れ替え後）、a を選ぶ割合、文字列の長さの平均。k = 1 と k = 4 の D とその p。
開示:
  - 前置きの文は一つに決めた。文の中身による違いは見ない。
  - 61 概念と少ない。
  - 仮説は #1040 を見てから立てた。#1040 と前置きの文を変えたのは、同じ条件の繰り返しにしないため。
使い方:
  python exp/experiments/geo_answer_direction_raised_by_distractor.py
"""
import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "exp/experiments/results/geo_answer_direction_raised_by_distractor.json"
PART = ROOT / "exp/experiments/results/geo_answer_direction_raised_by_distractor.partial.pt"
PREV = ROOT / "exp/experiments/results/geo_answer_direction_by_display.json"
LINE = "空は青い。"
KS = (1, 4, 16)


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
    g1 = dp.first()
    N = dp.system()
    prev = json.loads(PREV.read_text(encoding="utf-8"))["items"]
    rows = []
    for it in prev:
        q, a, b = it["q"], it["a"], it["b"]
        assert shallow.prompt(shallow.render(dp, N, q, False), a, b) == prompt(shallow.render(dp, N, q, False), a, b, "")
        r = {"q": q, "a": a, "b": b, "from": it["from"], "to": it["to"],
             "t_0": it["ok_orig"] + it["ok_swap"] - 1, "margin_orig_0": it["margin_orig"]}
        for k in KS:
            pad = "\n".join([LINE] * k) + "\n"
            r[f"p_orig_{k}"] = prompt(shallow.render(dp, N, q, False), a, b, pad)
            r[f"p_swap_{k}"] = prompt(shallow.render(dp, N, q, True), a, b, pad)
        rows.append(r)
    print(len(rows), flush=True)
    s = score(g1, [r[f"p_{w}_{k}"] for k in KS for w in ("orig", "swap") for r in rows])
    summary = {"n_concepts": len(rows), "mean_t_0": float(np.mean([r["t_0"] for r in rows])),
               "share_a_0": float(np.mean([r["margin_orig_0"] > 0 for r in rows]))}
    D = {}
    for k in KS:
        T = []
        for r in rows:
            mo, ms = s[r[f"p_orig_{k}"]], s[r[f"p_swap_{k}"]]
            ans_o = r["a"] if mo > 0 else r["b"]
            ans_s = r["a"] if ms > 0 else r["b"]
            r[f"ok_orig_{k}"] = int(ans_o == r["from"])
            r[f"ok_swap_{k}"] = int(ans_s == r["to"])
            r[f"margin_orig_{k}"] = mo
            r[f"margin_swap_{k}"] = ms
            r[f"t_{k}"] = r[f"ok_orig_{k}"] + r[f"ok_swap_{k}"] - 1
            T.append(r[f"t_{k}"])
        D[k] = np.array([r[f"t_{k}"] - r["t_0"] for r in rows], dtype=float)
        md, p = flip(D[k])
        summary.update({f"mean_t_{k}": float(np.mean(T)), f"mean_d_{k}": md, f"p_d_{k}": p,
                        f"acc_orig_{k}": float(np.mean([r[f"ok_orig_{k}"] for r in rows])),
                        f"acc_swap_{k}": float(np.mean([r[f"ok_swap_{k}"] for r in rows])),
                        f"share_a_{k}": float(np.mean([r[f"margin_orig_{k}"] > 0 for r in rows])),
                        f"len_{k}": float(np.mean([len(r[f"p_orig_{k}"]) for r in rows]))})
    md, p = summary["mean_d_16"], summary["p_d_16"]
    if md >= 0.1 and p <= 0.05:
        verdict = "support"
    elif p > 0.05:
        verdict = "refute"
    else:
        verdict = "none"
    rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    OUT.write_text(json.dumps({"_source": "exp/experiments/geo_answer_direction_raised_by_distractor.py", "_commit": rev,
                               "model": g1.MODEL, "rows": {"summary 要約": summary},
                               "items": [{k: v for k, v in r.items() if not k.startswith("p_")} for r in rows],
                               "judgment": {"h_answer_direction_raised_by_distractor": verdict}},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    print(verdict)


if __name__ == "__main__":
    main()
