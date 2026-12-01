"""h_answer_direction_stability_by_distractor（#1044 で登録、issue #1045）を確かめる: 問いと関係しない前置きを置くと、選択肢の順序に対する判定の安定が上がるか。

仮説（exp.yaml）:
  h_answer_direction_stability_by_distractor: v_raise(preceding_distractors, verdict_stability)
    読み: 式の前に問いと関係しない文を置くと、(a)(b) の並びを入れ替えても同じ中身を選ぶ割合が上がる。
前段:
  #1043: 「空は青い。」を 1・4・16 行置くと t が上がり、(a) を選ぶ割合が 0.672 から 0.525 に下がった。
    t の上がりが位置の偏りの減りから来ているのではないか、という読み（確かめていない）からこの仮説を立てた。

手順:
  モデル・概念（61）・問い・浅い式の書き方・答えの取り方は #1034・#1043 と同じ。
  (a)(b) の並びは default_rng(0) の並び（順）と、その逆（逆）の両方を測る。
  前置き: なし（k = 0）と「空は青い。」4 行（k = 4、#1043 で t が最も高かった行数）。
  測るもの: 概念ごと・元と入れ替え後（2 つの問い）ごとに、順と逆で選んだ中身が同じなら 1、違えば 0。
    概念ごとに 2 つの問いを平均したものを安定 s とする。
  全部の問いを走らせ直す（#1034・#1043 の記録は使わない。k = 0・順の問いが #1034 と同じ文字列であることは assert で確かめる）。
  差: 概念ごとに D = s_4 − s_0。符号反転の帰無（2000 回、default_rng(0)）で、平均 D 以上が出る割合を p とする。
判定（事前に決める）:
  支持: 平均 D ≥ 0.1、かつ p ≤ 0.05。
  反証: p > 0.05。
  どちらでもなければ判定なし。
記録だけ: k ごとの安定の平均、順での t、逆での t、両方の並びの差（margin の差）で答えを決めたときの t（並びの偏りを除いた t）、
  (a) を選ぶ割合（順・逆）、順の t と並びの偏りを除いた t の k = 4 と k = 0 の差とその p。
開示:
  - 仮説は #1043 を見てから立てた。前置きの文と行数は #1043 と同じものを使う。
  - 61 概念と少ない。
使い方:
  python exp/experiments/geo_answer_direction_stability_by_distractor.py
"""

import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "exp/experiments/results/geo_answer_direction_stability_by_distractor.json"
PART = ROOT / "exp/experiments/results/geo_answer_direction_stability_by_distractor.partial.pt"
PREV = ROOT / "exp/experiments/results/geo_answer_direction_by_display.json"
LINE = "空は青い。"
KS = (0, 4)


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
        r = {"q": q, "a": a, "b": b, "from": it["from"], "to": it["to"]}
        for k in KS:
            pad = "\n".join([LINE] * k) + "\n" if k else ""
            for w, sw in (("orig", False), ("swap", True)):
                r[f"p_{w}_fwd_{k}"] = prompt(shallow.render(dp, N, q, sw), a, b, pad)
                r[f"p_{w}_rev_{k}"] = prompt(shallow.render(dp, N, q, sw), b, a, pad)
        rows.append(r)
    print(len(rows), flush=True)
    s = score(g1, [r[f"p_{w}_{o}_{k}"] for k in KS for w in ("orig", "swap") for o in ("fwd", "rev") for r in rows])
    summary = {"n_concepts": len(rows)}
    S = {}
    for k in KS:
        for r in rows:
            st = []
            for w, want in (("orig", "from"), ("swap", "to")):
                mf, mr = s[r[f"p_{w}_fwd_{k}"]], s[r[f"p_{w}_rev_{k}"]]
                pf = r["a"] if mf > 0 else r["b"]
                pr = r["b"] if mr > 0 else r["a"]
                pj = r["a"] if mf - mr > 0 else r["b"]
                r[f"margin_{w}_fwd_{k}"] = mf
                r[f"margin_{w}_rev_{k}"] = mr
                r[f"ok_{w}_fwd_{k}"] = int(pf == r[want])
                r[f"ok_{w}_rev_{k}"] = int(pr == r[want])
                r[f"ok_{w}_joint_{k}"] = int(pj == r[want])
                st.append(int(pf == pr))
            r[f"s_{k}"] = float(np.mean(st))
            for o in ("fwd", "rev", "joint"):
                r[f"t_{o}_{k}"] = r[f"ok_orig_{o}_{k}"] + r[f"ok_swap_{o}_{k}"] - 1
        S[k] = np.array([r[f"s_{k}"] for r in rows])
        summary[f"mean_s_{k}"] = float(S[k].mean())
        for o in ("fwd", "rev", "joint"):
            summary[f"mean_t_{o}_{k}"] = float(np.mean([r[f"t_{o}_{k}"] for r in rows]))
        summary[f"share_a_fwd_{k}"] = float(np.mean([r[f"margin_{w}_fwd_{k}"] > 0 for r in rows for w in ("orig", "swap")]))
        summary[f"share_a_rev_{k}"] = float(np.mean([r[f"margin_{w}_rev_{k}"] > 0 for r in rows for w in ("orig", "swap")]))
    md, p = flip(S[4] - S[0])
    summary["mean_d"] = md
    summary["p_d"] = p
    for o in ("fwd", "joint"):
        d = np.array([r[f"t_{o}_4"] - r[f"t_{o}_0"] for r in rows], dtype=float)
        summary[f"mean_dt_{o}"], summary[f"p_dt_{o}"] = flip(d)
    if md >= 0.1 and p <= 0.05:
        verdict = "support"
    elif p > 0.05:
        verdict = "refute"
    else:
        verdict = "none"
    rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    OUT.write_text(json.dumps({"_source": "exp/experiments/geo_answer_direction_stability_by_distractor.py", "_commit": rev,
                               "model": g1.MODEL, "rows": {"summary 要約": summary},
                               "items": [{k: v for k, v in r.items() if not k.startswith("p_")} for r in rows],
                               "judgment": {"h_answer_direction_stability_by_distractor": verdict}},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    print(verdict)


if __name__ == "__main__":
    main()
