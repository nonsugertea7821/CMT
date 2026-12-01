"""h_answer_direction_by_depth_order_balanced（#1047 で登録、issue #1048）を確かめる: (a)(b) の並びを両方で測っても、深い式では向きの読みが下がるか。

仮説（exp.yaml）:
  h_answer_direction_by_depth_order_balanced: v_rely(task_performance, [formula_part_direction, lang.depth_limitation, verdict_pair])
    読み: 選択肢の順序を入れ替えた 2 回の判定で答えを決めても、問いに答える成績は入れ子の深さの制限に頼る（深いと下がる）。
前段:
  #1030: 深い式（depth 3 に展開、from/to は符号）で t = 0.049。
  #1037: from/to に表示語を置き、ほかを depth 3 に展開した式で t = 0.475（浅い式の 0.689 より低い）。
  #1040: 長さを合わせても浅い式の t は下がらなかった。
  #1046: 浅い式で、並びの偏りを除いた t（両方の並びの margin の差で答えを決める）は 0.967。
    ここまでの深さの結論は、どれも元の並び一つで測った t による。

手順:
  モデル・概念（61）・問いは #1034 と同じ。前置きは置かない。
  式の書き方は 3 通り。どれも記録済みのスクリプトの render をそのまま使う（走らせ直さない。関数を読み込むだけ）。
    shallow: geo_answer_direction_by_display.render（#1034）。
    deep_disp: geo_answer_direction_by_depth_limitation.render（#1037）。
    deep_code: geo_answer_relies_on_direction.render(depth 3)（#1030）。
  (a)(b) の並びは #1034 の並び（順）と、その逆（逆）の両方を測る。
  答え: 両方の並びの margin の差（順の margin − 逆の margin）が正なら #1034 の (a) の中身、負なら (b) の中身。
  t_joint = 元の問いの正答 + 入れ替えた問いの正答 − 1（概念ごと）。
  差: 概念ごとに D = t_joint(deep_disp) − t_joint(shallow)。符号反転の帰無（2000 回、default_rng(0)）で、平均 −D 以上が出る割合を p とする（下がる側の片側）。
判定（事前に決める）:
  支持: 平均 D ≤ −0.1、かつ p ≤ 0.05。
  反証: p > 0.05。
  どちらでもなければ判定なし。
記録だけ: 書き方ごとの t（順・逆・両方）、並びに対する安定、(a) を選ぶ割合。deep_code と shallow の差とその p。
開示:
  - 仮説は #1046 を見てから立てた。
  - 判定に使う深い式を deep_disp にしたのは、#1037 が表示語の有無と深さを分けた条件だから。deep_code は記録だけ。
  - 61 概念と少ない。
使い方:
  python exp/experiments/geo_answer_direction_by_depth_order_balanced.py
"""

import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "exp/experiments/results/geo_answer_direction_by_depth_order_balanced.json"
PART = ROOT / "exp/experiments/results/geo_answer_direction_by_depth_order_balanced.partial.pt"
PREV = ROOT / "exp/experiments/results/geo_answer_direction_by_display.json"
CONDS = ("shallow", "deep_disp", "deep_code")


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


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
    code = load("code", "exp/experiments/geo_answer_relies_on_direction.py")
    g1 = dp.first()
    N = dp.system()
    R = {"shallow": lambda q, sw: shallow.render(dp, N, q, sw),
         "deep_disp": lambda q, sw: deep.render(dp, N, q, sw),
         "deep_code": lambda q, sw: code.render(dp, N, q, 3, sw)}
    prev = json.loads(PREV.read_text(encoding="utf-8"))["items"]
    rows = []
    for it in prev:
        q, a, b = it["q"], it["a"], it["b"]
        assert shallow.prompt(shallow.render(dp, N, q, False), a, b) == prompt(R["shallow"](q, False), a, b)
        r = {"q": q, "a": a, "b": b, "from": it["from"], "to": it["to"]}
        for c in CONDS:
            for w, sw in (("orig", False), ("swap", True)):
                r[f"p_{w}_fwd_{c}"] = prompt(R[c](q, sw), a, b)
                r[f"p_{w}_rev_{c}"] = prompt(R[c](q, sw), b, a)
        rows.append(r)
    print(len(rows), flush=True)
    s = score(g1, [r[f"p_{w}_{o}_{c}"] for c in CONDS for w in ("orig", "swap") for o in ("fwd", "rev") for r in rows])
    summary = {"n_concepts": len(rows)}
    for c in CONDS:
        for r in rows:
            st = []
            for w, want in (("orig", "from"), ("swap", "to")):
                mf, mr = s[r[f"p_{w}_fwd_{c}"]], s[r[f"p_{w}_rev_{c}"]]
                pf = r["a"] if mf > 0 else r["b"]
                pr = r["b"] if mr > 0 else r["a"]
                pj = r["a"] if mf - mr > 0 else r["b"]
                r[f"margin_{w}_fwd_{c}"] = mf
                r[f"margin_{w}_rev_{c}"] = mr
                r[f"ok_{w}_fwd_{c}"] = int(pf == r[want])
                r[f"ok_{w}_rev_{c}"] = int(pr == r[want])
                r[f"ok_{w}_joint_{c}"] = int(pj == r[want])
                st.append(int(pf == pr))
            r[f"s_{c}"] = float(np.mean(st))
            for o in ("fwd", "rev", "joint"):
                r[f"t_{o}_{c}"] = r[f"ok_orig_{o}_{c}"] + r[f"ok_swap_{o}_{c}"] - 1
        summary[f"mean_s_{c}"] = float(np.mean([r[f"s_{c}"] for r in rows]))
        for o in ("fwd", "rev", "joint"):
            summary[f"mean_t_{o}_{c}"] = float(np.mean([r[f"t_{o}_{c}"] for r in rows]))
        summary[f"share_a_fwd_{c}"] = float(np.mean([r[f"margin_{w}_fwd_{c}"] > 0 for r in rows for w in ("orig", "swap")]))
    for c in ("deep_disp", "deep_code"):
        d = np.array([r[f"t_joint_{c}"] - r["t_joint_shallow"] for r in rows], dtype=float)
        m, p = flip(-d)
        summary[f"mean_d_{c}"] = -m
        summary[f"p_d_{c}"] = p
    md, p = summary["mean_d_deep_disp"], summary["p_d_deep_disp"]
    if md <= -0.1 and p <= 0.05:
        verdict = "support"
    elif p > 0.05:
        verdict = "refute"
    else:
        verdict = "none"
    rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    OUT.write_text(json.dumps({"_source": "exp/experiments/geo_answer_direction_by_depth_order_balanced.py", "_commit": rev,
                               "model": g1.MODEL, "rows": {"summary 要約": summary},
                               "items": [{k: v for k, v in r.items() if not k.startswith("p_")} for r in rows],
                               "judgment": {"h_answer_direction_by_depth_order_balanced": verdict}},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    print(verdict)


if __name__ == "__main__":
    main()
