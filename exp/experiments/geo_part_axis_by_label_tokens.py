"""h_part_axis_by_label_tokens（#1023）を確かめる: 部品を落とす動きの軸は、部品の値の語のトークンに頼っているか。

仮説（exp.yaml）:
  h_part_axis_by_label_tokens: {v_rely, from: axis_readout, to: label_token_positions}
前段: #1021 で、pre・post・neg を落とした文字列と mod を落とした文字列の差は、一本の軸で読めた（acc 1.0）。
  天井に張り付いたので、軸が部品の値の語（状態の名・否定の語）を拾っている見込みがある。

手順:
  文字列・モデルは #1021 と同じ（geo_region_by_depth の描き方、depth 3、760 概念、Qwen2.5-1.5B-Instruct、「 を前に置く）。
  部品 k ∈ {pre, post, neg}。k を持ち、落とすと文字列が変わる概念を使う。
  三つの文字列:
    orig: 元の文字列。
    drop: すべての辞書から鍵 k を除いた文字列（#1021 と同じ）。
    blank: すべての辞書で、鍵 k は残し、値を「〓」の並びに置き換えた文字列。
      並びの長さは、元の値を描いた文字列のトークン数と同じ（「〓」は単独で 1 トークン）。
      元の値を描くとき X01 などの符号は元と同じ順に配る（ほかの値の符号がずれないように）。
  読み: 文の最後のトークン、層 28（判定）と層 20（記録だけ）。平均で読む値も記録だけ。
    部品 k ごとに、使う概念の orig・drop・blank の全部で平均を引く。
  D_drop = x(orig) − x(drop)（鍵と値の両方を落とす動き）。D_blank = x(orig) − x(blank)（値の語だけを消す動き）。
  移し替え: 10 の束（default_rng(0)）。束ごとに、ほかの束の D_drop の平均を軸 w にし、取り出した束で w · D_blank > 0 なら当たり。
    acc = 当たりの割合。値の語だけを消す動きが、落とす動きと同じ向きに出るなら高くなる。
  帰無: 概念ごとに D_blank の符号を無作為に反転、2000 回（default_rng(0)）。p = 帰無の acc が観測以上になる割合。
  途中保存: 文ごとのベクトルを results の .partial.pt に貯め、止まったらそこから続ける。
判定（事前に決める。層 28 の最後のトークンで、三つの部品について）:
  部品ごとに: acc ≥ 0.8 かつ p ≤ 0.05 なら「語に頼る」。acc < 0.6 か p > 0.05 なら「語に頼らない」。どちらでもなければ「判定なし」。
  仮説: 三つとも「語に頼る」なら支持。三つとも「語に頼らない」なら反証。それ以外は mixed。
記録だけ: ほかの層と読み方の acc と p、D_drop の平均と D_blank の平均の余弦、D_drop だけの読み出し（#1020 と同じ形）の acc、
  blank と orig のトークン数の差の平均（0 に近いはず）、部品ごとの概念の数。
開示:
  - 「〓」の並び自体が一つの向きを持ち込む。D_blank には、値の語が消える動きと「〓」が入る動きが混ざる。
  - 測るのは、落とす動きのうち値の語が担う分。鍵の名（pre などの語）が担う分は、落とす動きと値を消す動きの差に残る。
  - 仮説は #1021 を見てから立てた。
  - 走らせる前に数えた: 概念 pre 183、post 186、neg 304。文字列 1637。blank と orig のトークン数の差の平均は pre +2.09、post +1.05、neg +1.23
    （「〓」が前後の文字とつながらないぶん少し長くなる。0 ではない）。
使い方:
  python exp/experiments/geo_part_axis_by_label_tokens.py
"""
import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "exp/experiments/results/geo_part_axis_by_label_tokens.json"
PART = ROOT / "exp/experiments/results/geo_part_axis_by_label_tokens.partial.pt"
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
    drop = {k: {q: render(dp, N, q, 3, k, "drop", ntok) for q in concepts} for k in PARTS}
    blank = {k: {q: render(dp, N, q, 3, k, "blank", ntok) for q in concepts} for k in PARTS}
    use = {k: [q for q in concepts if drop[k][q] != orig[q]] for k in PARTS}
    print({k: len(v) for k, v in use.items()}, flush=True)
    words = sorted({s for k in PARTS for q in use[k] for s in (orig[q], drop[k][q], blank[k][q])})
    model = AutoModelForCausalLM.from_pretrained(g1.MODEL, dtype=torch.float32)
    model.eval()
    vec = vectors(tok, model, words)
    summary = {}
    for k in PARTS:
        summary[f"n_{k}"] = len(use[k])
        summary[f"tokdiff_{k}"] = float(np.mean([ntok(blank[k][q]) - ntok(orig[q]) for q in use[k]]))
        rng = np.random.default_rng(0)
        fold = np.empty(len(use[k]), dtype=int)
        fold[rng.permutation(len(use[k]))] = np.arange(len(use[k])) % FOLDS
        for r in ("mean", "last"):
            for L in LAYERS:
                O = torch.stack([vec[orig[q]][L][r] for q in use[k]])
                Dr = torch.stack([vec[drop[k][q]][L][r] for q in use[k]])
                B = torch.stack([vec[blank[k][q]][L][r] for q in use[k]])
                mu = torch.cat([O, Dr, B]).mean(0, keepdim=True)
                O, Dr, B = O - mu, Dr - mu, B - mu
                Wd = (O - Dr).numpy()
                Tb = (O - B).numpy()
                acc = acc_of(Wd, Tb, fold)
                prng = np.random.default_rng(0)
                hits = 0
                for _ in range(2000):
                    s = prng.choice([-1.0, 1.0], size=len(Tb))[:, None]
                    hits += acc_of(Wd, Tb * s, fold) >= acc
                t = f"{k}_{r}_L{L}"
                summary[f"acc_{t}"] = acc
                summary[f"p_{t}"] = hits / 2000
                summary[f"acc_drop_{t}"] = acc_of(Wd, Wd, fold)
                a, b = Wd.mean(0), Tb.mean(0)
                summary[f"cos_{t}"] = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    parts = {}
    for k in PARTS:
        a, p = summary[f"acc_{k}_last_L{JUDGE}"], summary[f"p_{k}_last_L{JUDGE}"]
        parts[k] = "tokens" if a >= 0.8 and p <= 0.05 else ("not_tokens" if a < 0.6 or p > 0.05 else "none")
    vals = set(parts.values())
    verdict = "support" if vals == {"tokens"} else ("refute" if vals == {"not_tokens"} else "mixed")
    rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    OUT.write_text(json.dumps({"_source": "exp/experiments/geo_part_axis_by_label_tokens.py", "_commit": rev, "model": g1.MODEL,
                               "rows": {"summary 要約": summary}, "parts": parts,
                               "judgment": {"h_part_axis_by_label_tokens": verdict}},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    print(parts, verdict)


if __name__ == "__main__":
    main()
