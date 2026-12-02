"""h_part_axis_specific_to_part（#1026）を確かめる: 部品を落とす動きの軸は、その部品の語に固有か。

仮説（exp.yaml）:
  h_part_axis_specific_to_part: {v_rely, from: axis_readout, to: [label_token_positions, syntax.pre, syntax.post, syntax.neg]}
前段: #1024 で、部品 k の値だけを「〓」に置き換える動きが、k を落とす動きの軸に乗った（当たり 0.91〜0.98）。
  「〓」を入れること自体が「崩れ」の共通の向きを持ち込んでいる見込みがあるので、別の鍵 mod の値を「〓」にしても乗るかを見る。

手順:
  文字列・モデル・描き方は #1024 と同じ（geo_region_by_depth の描き方、depth 3、760 概念、Qwen2.5-1.5B-Instruct、「 を前に置く）。
  部品 k ∈ {pre, post, neg}。k を落とすと変わり、かつ mod を「〓」にすると変わる概念を使う。
  四つの文字列: orig、drop_k（k を落とす）、blank_mod（mod の値を同じトークン数の「〓」に）、blank_k（k の値を「〓」に、#1024 と同じ）。
  読み: 文の最後のトークン、層 28（判定）と層 20（記録だけ）。平均で読む値も記録だけ。
    部品 k ごとに、使う概念の四つの文字列の全部で平均を引く。
  軸: D_drop = x(orig) − x(drop_k)。10 の束（default_rng(0)）で、ほかの束の D_drop の平均を w にする。
  移し替え: 取り出した束で w · (x(orig) − x(blank_mod)) > 0 なら当たり。acc_mod = 当たりの割合。
    記録だけ: 同じ形で blank_k を移した acc_k（#1024 の再現）。
  帰無: 概念ごとに移す差の符号を無作為に反転、2000 回（default_rng(0)）。p = 帰無の acc が観測以上になる割合。
  途中保存: 文ごとのベクトルを results の .partial.pt に貯め、止まったらそこから続ける。
判定（事前に決める。層 28 の最後のトークンで、三つの部品について。acc_mod を使う）:
  部品ごとに: acc_mod < 0.6 か p > 0.05 なら「固有」。acc_mod ≥ 0.8 かつ p ≤ 0.05 なら「共通」。どちらでもなければ「判定なし」。
  仮説: 三つとも「固有」なら支持。三つとも「共通」なら反証。それ以外は mixed。
記録だけ: ほかの層と読み方の acc_mod・acc_k と p、部品ごとの概念の数、blank_mod と orig のトークン数の差の平均。
開示:
  - mod の値は部品より長いことが多く、「〓」の並びも長い。崩れの量が違うので、「共通」でも量に比例しているだけの見込みがある。
  - 仮説は #1024 を見てから立てた。
  - 走らせる前に数えた: 概念 pre 147、post 150、neg 259。文字列 1614。blank_mod と orig のトークン数の差の平均は pre +4.35、post +4.39、neg +5.04。
使い方:
  python exp/experiments/geo_part_axis_specific_to_part.py
"""
import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "exp/experiments/results/geo_part_axis_specific_to_part.json"
PART = ROOT / "exp/experiments/results/geo_part_axis_specific_to_part.partial.pt"
LAYERS = (20, 28)
JUDGE = 28
FOLDS = 10
PARTS = ("pre", "post", "neg")
FILL = "〓"


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def render(dp, N, q, depth, key, mode, ntok):
    code = {}

    def r(x, d):
        if isinstance(x, dict):
            out = []
            for k, v in x.items():
                s = r(v, d)
                if k == key and mode == "drop":
                    continue
                if k == key and mode == "blank":
                    s = FILL * ntok(s)
                out.append(f"{k}: {s}")
            return "{" + ", ".join(out) + "}"
        if isinstance(x, list):
            return "[" + ", ".join(r(v, d) for v in x) + "]"
        if isinstance(x, str) and x in N and not x.startswith(dp.KEEP):
            if d > 1:
                return r({k: v for k, v in N[x].items() if k not in ("display", "gloss")}, d - 1)
            code.setdefault(x, f"X{len(code) + 1:02d}")
            return code[x]
        return str(x)

    return r({k: v for k, v in N[q].items() if k not in ("display", "gloss")}, depth)


def vectors(tok, model, words):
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


def acc_of(W, T, fold):
    hits = 0
    for f in range(FOLDS):
        te = fold == f
        w = W[~te].mean(0)
        hits += int((T[te] @ w > 0).sum())
    return hits / len(T)


def main():
    assert not OUT.exists(), f"{OUT.name} はもう記録してある（走らせ直さない）"
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dp = load("depth", "exp/experiments/geo_region_by_depth.py")
    g1 = dp.first()
    N = dp.system()
    tok = AutoTokenizer.from_pretrained(g1.MODEL)
    ntok = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])
    concepts = sorted(q for q, n in N.items() if isinstance(n, dict)
                      and isinstance(n.get("extends"), str) and isinstance(n.get("display"), str))
    orig = {q: render(dp, N, q, 3, None, None, ntok) for q in concepts}
    assert all(orig[q] == dp.render(N, q, 3) for q in concepts)
    bmod = {q: render(dp, N, q, 3, "mod", "blank", ntok) for q in concepts}
    drop = {k: {q: render(dp, N, q, 3, k, "drop", ntok) for q in concepts} for k in PARTS}
    blank = {k: {q: render(dp, N, q, 3, k, "blank", ntok) for q in concepts} for k in PARTS}
    use = {k: [q for q in concepts if drop[k][q] != orig[q] and bmod[q] != orig[q]] for k in PARTS}
    print({k: len(v) for k, v in use.items()}, flush=True)
    words = sorted({s for k in PARTS for q in use[k] for s in (orig[q], drop[k][q], bmod[q], blank[k][q])})
    model = AutoModelForCausalLM.from_pretrained(g1.MODEL, dtype=torch.float32)
    model.eval()
    vec = vectors(tok, model, words)
    summary = {}
    for k in PARTS:
        summary[f"n_{k}"] = len(use[k])
        summary[f"tokdiff_mod_{k}"] = float(np.mean([ntok(bmod[q]) - ntok(orig[q]) for q in use[k]]))
        rng = np.random.default_rng(0)
        fold = np.empty(len(use[k]), dtype=int)
        fold[rng.permutation(len(use[k]))] = np.arange(len(use[k])) % FOLDS
        for r in ("mean", "last"):
            for L in LAYERS:
                O = torch.stack([vec[orig[q]][L][r] for q in use[k]])
                Dr = torch.stack([vec[drop[k][q]][L][r] for q in use[k]])
                M = torch.stack([vec[bmod[q]][L][r] for q in use[k]])
                B = torch.stack([vec[blank[k][q]][L][r] for q in use[k]])
                mu = torch.cat([O, Dr, M, B]).mean(0, keepdim=True)
                O, Dr, M, B = O - mu, Dr - mu, M - mu, B - mu
                Wd = (O - Dr).numpy()
                t = f"{k}_{r}_L{L}"
                for name, T in (("mod", (O - M).numpy()), ("k", (O - B).numpy())):
                    acc = acc_of(Wd, T, fold)
                    prng = np.random.default_rng(0)
                    hits = 0
                    for _ in range(2000):
                        s = prng.choice([-1.0, 1.0], size=len(T))[:, None]
                        hits += acc_of(Wd, T * s, fold) >= acc
                    summary[f"acc_{name}_{t}"] = acc
                    summary[f"p_{name}_{t}"] = hits / 2000
    parts = {}
    for k in PARTS:
        a, p = summary[f"acc_mod_{k}_last_L{JUDGE}"], summary[f"p_mod_{k}_last_L{JUDGE}"]
        parts[k] = "specific" if a < 0.6 or p > 0.05 else ("shared" if a >= 0.8 else "none")
    vals = set(parts.values())
    verdict = "support" if vals == {"specific"} else ("refute" if vals == {"shared"} else "mixed")
    rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    OUT.write_text(json.dumps({"_source": "exp/experiments/geo_part_axis_specific_to_part.py", "_commit": rev, "model": g1.MODEL,
                               "rows": {"summary 要約": summary}, "parts": parts,
                               "judgment": {"h_part_axis_specific_to_part": verdict}},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    print(parts, verdict)


if __name__ == "__main__":
    main()
