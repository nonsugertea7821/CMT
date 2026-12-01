"""h_answer_direction_by_depth_limitation（#1035）を確かめる: 答えが向きに付いてくるのは、式の展開の深さを限ったときか。

仮説（exp.yaml）:
  h_answer_direction_by_depth_limitation: v_rely(task_performance, [formula_part_direction, lang.depth_limitation])
    読み: 式を深く展開すると、from と to を入れ替えたときに答えが入れ替わる度合い（t）が下がる。
前段:
  #1030（depth 3 に展開した式）: 平均 t = 0.049、61 のうち 3 で答えが変わった。反証。
  #1034（中の名前を表示語で書いた、深さ 1 の式）: 平均 t = 0.689。支持。
  二つの差には、(1) 展開の深さ と (2) 選択肢の語が式の中に出るか の二つが混ざっている。ここでは (2) をそろえて (1) だけを変える。

手順:
  モデル・概念（61）・問い・(a)(b) の並び（default_rng(0)）・答えの取り方・t は #1034 と同じ。
  式の書き方（深い条件）: 最上段の辞書を書く（display と gloss は除く）。
    最上段の from と to の値は、表示語を書き、その後に #1030 と同じ depth 3 の展開を続ける（例: from: 測定の族の軸 {extends: ..., ...}）。
      選択肢の語は #1034 と同じく from: と to: の直後に出る。その後ろに入れ子が続く。
    ほかの値に出る名前も、#1030 と同じく depth 3 まで展開する。その先は X01… の符号にする（ontology. と syntax. の名前は展開しない）。
    入れ替えた文字列: 最上段の from と to の値だけを入れ替える。
  浅い条件は走らせない。#1034 の記録（results/geo_answer_direction_by_display.json の items）を読み、概念ごとに対にする。
    同じモデル・同じ問いの形・同じ並びなので、走らせ直さない。並びが一致することは assert で確かめる。
  差: 概念ごとに D = t_浅 − t_深。符号反転の帰無（2000 回、default_rng(0)）で、平均 D 以上が出る割合を p とする。
判定（事前に決める）:
  支持: 平均 D ≥ 0.2、かつ p ≤ 0.05（深く展開すると t が下がる）。
  反証: p > 0.05（深さを変えても t が下がらない。#1030 で届かなかったのは、選択肢の語が式に出なかったためと読む）。
  どちらでもなければ判定なし。
記録だけ: 深い条件の平均 t（とその符号反転の p）、正答率（元・入れ替え後）、答えが変わった割合、a を選ぶ割合、文字列の長さの平均（浅・深）。
開示:
  - 深くすると文字列も長くなる。深さと長さは分けていない。
  - 深い条件でも from と to の表示語は最上段にそのまま出るので、「from: の後ろの語を写す」手がかりは浅い条件と同じだけある。
  - 61 概念と少ない。
  - 仮説は #1034 を見てから立てた。
使い方:
  python exp/experiments/geo_answer_direction_by_depth_limitation.py
"""
import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "exp/experiments/results/geo_answer_direction_by_depth_limitation.json"
PART = ROOT / "exp/experiments/results/geo_answer_direction_by_depth_limitation.partial.pt"
PREV = ROOT / "exp/experiments/results/geo_answer_direction_by_display.json"


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def render(dp, N, q, swap):
    code = {}

    def disp(x):
        return N[x]["display"]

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
    parts = []
    for k, v in top.items():
        parts.append(f"{k}: {disp(v)} {r(v, 3)}" if k in ("from", "to") else f"{k}: {r(v, 3)}")
    return "{" + ", ".join(parts) + "}"


def render_shallow(N, q):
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

    return r({k: v for k, v in N[q].items() if k not in ("display", "gloss")})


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
    prev = {it["q"]: it for it in json.loads(PREV.read_text(encoding="utf-8"))["items"]}
    assert [r["q"] for r in rows] == list(prev)
    T, D = [], []
    for r in rows:
        ans_o = r["a"] if s[r["p_orig"]] > 0 else r["b"]
        ans_s = r["a"] if s[r["p_swap"]] > 0 else r["b"]
        r["ok_orig"] = int(ans_o == r["from"])
        r["ok_swap"] = int(ans_s == r["to"])
        r["changed"] = int(ans_o != ans_s)
        r["margin_orig"] = s[r["p_orig"]]
        r["margin_swap"] = s[r["p_swap"]]
        r["len_deep"] = len(r["p_orig"])
        pv = prev[r["q"]]
        assert (pv["a"], pv["b"], pv["from"], pv["to"]) == (r["a"], r["b"], r["from"], r["to"])
        t_deep = r["ok_orig"] + r["ok_swap"] - 1
        t_shallow = pv["ok_orig"] + pv["ok_swap"] - 1
        r["t_deep"] = t_deep
        r["t_shallow"] = t_shallow
        T.append(t_deep)
        D.append(t_shallow - t_deep)
    T = np.array(T, dtype=float)
    D = np.array(D, dtype=float)

    def flip(x):
        m = float(x.mean())
        g = np.random.default_rng(0)
        hits = 0
        for _ in range(2000):
            hits += (x * g.choice([-1.0, 1.0], size=len(x))).mean() >= m
        return m, hits / 2000

    md, p = flip(D)
    mt, pt = flip(T)
    shallow_len = [len(prompt(render_shallow(N, r["q"]), r["a"], r["b"])) for r in rows]
    summary = {"n_concepts": len(rows), "mean_d": md, "p_d": p,
               "mean_t_deep": mt, "p_t_deep": pt,
               "mean_t_shallow": float(np.mean([r["t_shallow"] for r in rows])),
               "acc_orig": float(np.mean([r["ok_orig"] for r in rows])),
               "acc_swap": float(np.mean([r["ok_swap"] for r in rows])),
               "changed": float(np.mean([r["changed"] for r in rows])),
               "share_a_orig": float(np.mean([r["margin_orig"] > 0 for r in rows])),
               "len_deep": float(np.mean([r["len_deep"] for r in rows])),
               "len_shallow": float(np.mean(shallow_len))}
    if md >= 0.2 and p <= 0.05:
        verdict = "support"
    elif p > 0.05:
        verdict = "refute"
    else:
        verdict = "none"
    rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    OUT.write_text(json.dumps({"_source": "exp/experiments/geo_answer_direction_by_depth_limitation.py", "_commit": rev,
                               "model": g1.MODEL, "rows": {"summary 要約": summary},
                               "items": [{k: v for k, v in r.items() if not k.startswith("p_")} for r in rows],
                               "judgment": {"h_answer_direction_by_depth_limitation": verdict}},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    print(verdict)


if __name__ == "__main__":
    main()
