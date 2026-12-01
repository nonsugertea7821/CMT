"""h_direction_reaches_point_by_display（#1011）を確かめる: 向きを表示語で書くと、向きの違いはモデルの点まで届くか。

仮説（exp.yaml）:
  h_direction_reaches_point_by_display: v_rely(formula_part_direction, syntax.display)
    読み: 式の部品の向きがモデルの点を分けるかは、その向きを表示語で書くかに頼る。
前段: #1009。文字列の from / to の入れ替えだけが違う組（13 組）は、名前が一つ違う組（356 組）より点が近かった
  （層 28 の最後のトークンで、余弦の平均 0.978 と 0.915）。

手順:
  文字列・モデル・組は #1009 と同じ（geo_region_by_depth.render を depth 3 で、760 概念。組は #1009 の pairs で、元の文字列から選ぶ）。
  二つの書き方:
    元: render のまま（from / to）。
    表示: 文字列の語 from と to を、体系の表示語に置き換える。表示語は syntax.yaml の from と to の display
      （始点の位置・終点の位置）を、走るときに体系から読む。語の切り方は #1009 と同じ（[\\w.]+ の一語として from / to のもの）。
  読み: 文の最後のトークン、層 28（判定）と層 20（記録だけ）。平均で読む値も記録だけ。
    書き方ごとに、全 760 概念で平均を引いてから、余弦をとる。
  統計: 組ごとに、表示の余弦 − 元の余弦 を Δ とする。stat = mean Δ_S − mean Δ_C。
    （表示に置き換えると全文字列が変わるので、対照の組の動きを差し引く。）
    帰無は S と C の札を 2000 回並べ替える（default_rng(0)）。p = 帰無の stat が観測以下になる割合（片側）。
  途中保存: 文ごとのベクトルを results の .partial.pt に貯め、止まったらそこから続ける。
判定（事前に決める。層 28 の最後のトークンで）:
  確かめ: 元の書き方で、mean_S − mean_C が #1009 の 0.063 と 0.001 以内で一致する（再現）。
  支持: stat < 0、かつ p ≤ 0.05（表示語で書くと、向きの組は対照より離れる方へ動く）。
  反証: stat ≥ 0。
  どちらでもなければ判定なし。
記録だけ: 表示の書き方での mean_S − mean_C（0 以下なら、向きの組が対照と同じくらいまで分かれた）、組ごとの余弦。
開示:
  - 表示語は「始点の位置」「終点の位置」で、二つは最後の二語が共通する。違いは一語（始点 / 終点）だけ。
    from / to も一語の違いなので、違う語の数は同じ。
  - 置き換えは鍵の from / to だけでなく、mod の中の [v_refer, from] のような値の from / to にも掛かる。#1009 の組の選び方も両方を数えた。
  - 仮説は #1009 を見てから立てた。
使い方:
  python exp/experiments/geo_point_by_direction_display.py
"""
import importlib.util
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "exp/experiments/results/geo_point_by_direction_display.json"
PART = ROOT / "exp/experiments/results/geo_point_by_direction_display.partial.pt"
LAYERS = (20, 28)
JUDGE = 28
SEEN_DIFF = 0.06294967213764235


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def displays():
    syn = yaml.safe_load((ROOT / "cscl/library/syntax/syntax.yaml").read_text(encoding="utf-8"))
    found = {}

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k in ("from", "to") and isinstance(v, dict) and isinstance(v.get("display"), str) and v.get("extends") == "position":
                    found[k] = v["display"]
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(syn)
    assert set(found) == {"from", "to"}, found
    return found


def to_display(s, disp):
    return re.sub(r"[\w.]+", lambda m: disp.get(m.group(0), m.group(0)), s)


def vectors(g1, words):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(g1.MODEL)
    model = AutoModelForCausalLM.from_pretrained(g1.MODEL, dtype=torch.float32)
    model.eval()
    p = len(tok("「", add_special_tokens=False)["input_ids"])
    got = torch.load(PART) if PART.exists() else {}
    with torch.no_grad():
        for i, w in enumerate(words):
            if w in got:
                continue
            ids = tok("「" + w, add_special_tokens=False, return_tensors="pt")["input_ids"]
            q = ids.shape[1]
            assert q > p, w
            hs = model(ids, output_hidden_states=True).hidden_states
            got[w] = {L: {"mean": hs[L][0, p:q].mean(0).double(), "last": hs[L][0, q - 1].double()} for L in LAYERS}
            if (i + 1) % 20 == 0:
                PART.parent.mkdir(parents=True, exist_ok=True)
                torch.save(got, PART)
                print(f"{i + 1}/{len(words)}", flush=True)
    PART.parent.mkdir(parents=True, exist_ok=True)
    torch.save(got, PART)
    return got


def main():
    assert not OUT.exists(), f"{OUT.name} はもう記録してある（走らせ直さない）"
    dp = load("depth", "exp/experiments/geo_region_by_depth.py")
    vs = load("verb_side", "exp/experiments/geo_point_by_verb_side.py")
    g1 = dp.first()
    N = dp.system()
    disp = displays()
    concepts = sorted(q for q, n in N.items() if isinstance(n, dict)
                      and isinstance(n.get("extends"), str) and isinstance(n.get("display"), str))
    text = {"orig": {q: dp.render(N, q, 3) for q in concepts}}
    text["disp"] = {q: to_display(text["orig"][q], disp) for q in concepts}
    S, C = vs.pairs(concepts, text["orig"])
    print(len(S), len(C), disp, flush=True)
    allw = sorted(set(text["orig"].values()) | set(text["disp"].values()))
    vec = vectors(g1, allw)
    idx = {q: i for i, q in enumerate(concepts)}
    summary = {"n_concepts": len(concepts), "n_side_pairs": len(S), "n_control_pairs": len(C),
               "display_from": disp["from"], "display_to": disp["to"]}
    per_pair = {}
    for r in ("mean", "last"):
        for L in LAYERS:
            cs, cc = {}, {}
            for v in ("orig", "disp"):
                X = torch.stack([vec[text[v][q]][L][r] for q in concepts])
                X = X - X.mean(0, keepdim=True)
                Xn = torch.nn.functional.normalize(X, dim=1)
                cos = lambda a, b: float(Xn[idx[a]] @ Xn[idx[b]])
                cs[v] = np.array([cos(a, b) for a, b in S])
                cc[v] = np.array([cos(a, b) for a, b in C])
            ds, dc = cs["disp"] - cs["orig"], cc["disp"] - cc["orig"]
            obs = ds.mean() - dc.mean()
            allv = np.concatenate([ds, dc])
            rng = np.random.default_rng(0)
            hits = 0
            for _ in range(2000):
                pv = rng.permutation(allv)
                hits += (pv[:len(ds)].mean() - pv[len(ds):].mean()) <= obs
            k = f"{r}_L{L}"
            for v in ("orig", "disp"):
                summary[f"{v}_side_mean_{k}"] = float(cs[v].mean())
                summary[f"{v}_control_mean_{k}"] = float(cc[v].mean())
                summary[f"{v}_diff_{k}"] = float(cs[v].mean() - cc[v].mean())
            summary[f"stat_{k}"] = float(obs)
            summary[f"p_{k}"] = hits / 2000
            if r == "last" and L == JUDGE:
                per_pair = {f"{a} / {b}": {"orig": float(o), "disp": float(d)} for (a, b), o, d in zip(S, cs["orig"], cs["disp"])}
    k = f"last_L{JUDGE}"
    summary["reproduced"] = abs(summary[f"orig_diff_{k}"] - SEEN_DIFF) <= 0.001
    if summary[f"stat_{k}"] < 0 and summary[f"p_{k}"] <= 0.05:
        verdict = "support"
    elif summary[f"stat_{k}"] >= 0:
        verdict = "refute"
    else:
        verdict = "none"
    rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    OUT.write_text(json.dumps({"_source": "exp/experiments/geo_point_by_direction_display.py", "_commit": rev, "model": g1.MODEL,
                               "rows": {"summary 要約": summary},
                               "judgment": {"h_direction_reaches_point_by_display": verdict},
                               "side_pairs_cos_last_L28": per_pair},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    print(json.dumps(per_pair, ensure_ascii=False))
    print(verdict)


if __name__ == "__main__":
    main()
