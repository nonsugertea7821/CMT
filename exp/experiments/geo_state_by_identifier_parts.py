"""h_state_by_identifier_parts（#956）を確かめる: 隠れ状態は、識別子の部品 pre・post・neg（と form）に、それぞれの向きで依るか。

仮説（exp.yaml）:
  h_state_by_identifier_parts: {v_depend, from: hidden_state, to: [syntax.form, syntax.pre, syntax.post, syntax.neg]}
前段: #954 で、体系の中では form・pre・post・neg が概念の区別に効いていた。#1020 で、from と to の入れ替えは
  隠れ状態の一本の軸で読めた（acc 0.72）。ここでは、部品を落としたときの動きが、ほかの鍵を落としたときの動きと
  向きで分かれるかを見る（文字列が短くなる、という共通の動きだけでは分かれない）。

手順:
  文字列・モデルは #1020 と同じ（geo_region_by_depth の描き方、depth 3、760 概念、Qwen2.5-1.5B-Instruct、「 を前に置く）。
  落とした文字列 drop(q, k): 描くとき、すべての辞書から鍵 k を除く（ほかはそのまま）。
  部品 k ∈ {pre, post, neg, form}。対照の鍵は mod（概念の多くが持つ）。
  部品 k ごとに、drop(q, k) と drop(q, mod) の両方が元の文字列と違う概念を使う。
  読み: 文の最後のトークン、層 28（判定）と層 20（記録だけ）。平均で読む値も記録だけ。
    部品 k ごとに、使う概念の drop(q, k) と drop(q, mod) の全部で平均を引く。
  D_q = x(drop(q, mod)) − x(drop(q, k))。
  読み出し（#1020 と同じ）: 10 の束（default_rng(0) の並べ替えで順に配る）。束ごとに、ほかの束の D の平均を軸 w にし、
    取り出した束で w · D_q > 0 なら当たり。acc = 当たりの割合（偶然なら 0.5）。
  帰無: 概念ごとに D_q の符号を無作為に反転、2000 回（default_rng(0)）。p = 帰無の acc が観測以上になる割合。
  途中保存: 文ごとのベクトルを results の .partial.pt に貯め、止まったらそこから続ける。
判定（事前に決める。層 28 の最後のトークンで。判定に使う部品は、使う概念が 30 以上のもの）:
  部品ごとに: acc ≥ 0.6 かつ p ≤ 0.05 なら「分かれる」。p > 0.05 なら「分かれない」。どちらでもなければ「判定なし」。
  仮説: 判定に使う部品がすべて「分かれる」なら支持。すべて「分かれない」なら反証。それ以外は mixed。
  走らせる前に数えた概念の数（mod と両方が変わるもの）: pre 147、post 150、neg 259、form 8。文字列は 660。
    実行で数え直して記録する。form は 30 に届かないので記録だけ（10 未満ではないので読み出しは出す）。
記録だけ: ほかの層と読み方の acc と p、drop(q, k) と drop(q, mod) の余弦の平均、部品ごとの概念の数。
開示:
  - 対照を mod にしたので、測るのは「部品 k を落とす動きが、mod を落とす動きと向きで分かれるか」。
    部品そのものの意味か、部品の値に出る語（状態の名など）の違いかは、この実験では分けない。
  - 落とす鍵によって、短くなるトークンの数が違う。長さの違いが軸に乗る見込みはある。
  - 仮説は #1020 を見てから、この形にした。
使い方:
  python exp/experiments/geo_state_by_identifier_parts.py
"""
import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "exp/experiments/results/geo_state_by_identifier_parts.json"
PART = ROOT / "exp/experiments/results/geo_state_by_identifier_parts.partial.pt"
LAYERS = (20, 28)
JUDGE = 28
FOLDS = 10
PARTS = ("pre", "post", "neg", "form")
CONTROL = "mod"
MIN_N = 30


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def render(dp, N, q, depth, drop):
    code = {}

    def r(x, d):
        if isinstance(x, dict):
            return "{" + ", ".join(f"{k}: {r(v, d)}" for k, v in x.items() if k != drop) + "}"
        if isinstance(x, list):
            return "[" + ", ".join(r(v, d) for v in x) + "]"
        if isinstance(x, str) and x in N and not x.startswith(dp.KEEP):
            if d > 1:
                return r({k: v for k, v in N[x].items() if k not in ("display", "gloss")}, d - 1)
            code.setdefault(x, f"X{len(code) + 1:02d}")
            return code[x]
        return str(x)

    return r({k: v for k, v in N[q].items() if k not in ("display", "gloss")}, depth)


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


def cv_acc(D, fold):
    hits = 0
    for f in range(FOLDS):
        te = fold == f
        w = D[~te].mean(0)
        hits += int((D[te] @ w > 0).sum())
    return hits / len(D)


def main():
    assert not OUT.exists(), f"{OUT.name} はもう記録してある（走らせ直さない）"
    dp = load("depth", "exp/experiments/geo_region_by_depth.py")
    g1 = dp.first()
    N = dp.system()
    concepts = sorted(q for q, n in N.items() if isinstance(n, dict)
                      and isinstance(n.get("extends"), str) and isinstance(n.get("display"), str))
    orig = {q: render(dp, N, q, 3, None) for q in concepts}
    assert all(orig[q] == dp.render(N, q, 3) for q in concepts)
    drop = {k: {q: render(dp, N, q, 3, k) for q in concepts} for k in PARTS + (CONTROL,)}
    use = {k: [q for q in concepts if drop[k][q] != orig[q] and drop[CONTROL][q] != orig[q]] for k in PARTS}
    print({k: len(v) for k, v in use.items()}, flush=True)
    words = sorted({drop[k][q] for k in PARTS for q in use[k]} | {drop[CONTROL][q] for k in PARTS for q in use[k]})
    vec = vectors(g1, words)
    summary = {}
    for k in PARTS:
        summary[f"n_{k}"] = len(use[k])
        if len(use[k]) < FOLDS:
            continue
        rng = np.random.default_rng(0)
        fold = np.empty(len(use[k]), dtype=int)
        fold[rng.permutation(len(use[k]))] = np.arange(len(use[k])) % FOLDS
        for r in ("mean", "last"):
            for L in LAYERS:
                A = torch.stack([vec[drop[CONTROL][q]][L][r] for q in use[k]])
                B = torch.stack([vec[drop[k][q]][L][r] for q in use[k]])
                mu = torch.cat([A, B]).mean(0, keepdim=True)
                A, B = A - mu, B - mu
                cos = torch.nn.functional.cosine_similarity(A, B, dim=1)
                D = (A - B).numpy()
                acc = cv_acc(D, fold)
                prng = np.random.default_rng(0)
                hits = 0
                for _ in range(2000):
                    s = prng.choice([-1.0, 1.0], size=len(D))[:, None]
                    hits += cv_acc(D * s, fold) >= acc
                t = f"{k}_{r}_L{L}"
                summary[f"acc_{t}"] = acc
                summary[f"p_{t}"] = hits / 2000
                summary[f"cos_{t}"] = float(cos.mean())
    parts = {}
    for k in PARTS:
        if len(use[k]) < MIN_N:
            continue
        a, p = summary[f"acc_{k}_last_L{JUDGE}"], summary[f"p_{k}_last_L{JUDGE}"]
        parts[k] = "split" if a >= 0.6 and p <= 0.05 else ("no_split" if p > 0.05 else "none")
    vals = set(parts.values())
    verdict = "support" if vals == {"split"} else ("refute" if vals == {"no_split"} else "mixed")
    rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    OUT.write_text(json.dumps({"_source": "exp/experiments/geo_state_by_identifier_parts.py", "_commit": rev, "model": g1.MODEL,
                               "rows": {"summary 要約": summary}, "parts": parts,
                               "judgment": {"h_state_by_identifier_parts": verdict}},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    print(parts, verdict)


if __name__ == "__main__":
    main()
