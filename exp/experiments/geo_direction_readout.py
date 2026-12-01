"""h_direction_read_by_axis（#1014）を確かめる: 式の部品の向きは、隠れ状態からの線形の読み出しで測れるか。

仮説（exp.yaml）:
  h_direction_read_by_axis: v_measure(axis_readout, formula_part_direction)
    読み: 式の部品の向き（どちらが from でどちらが to か）は、隠れ状態から線形に読み出せる。
前段: #1009 で、向きだけが違う式は点が近かった（余弦 0.978）。#1013 で、表示語にすると名詞の組は離れたが、動詞の組は近づいた。
  点が近いことと、向きの情報がないことは別。ここでは書き方を変えずに、向きが読み出せるかを見る。

手順:
  文字列・モデルは #1009 と同じ（geo_region_by_depth.render と同じ描き方を depth 3 で、760 概念）。
  入れ替えた文字列: 描くとき、from と to の両方を持つすべての辞書で、from と to の値を入れ替える（鍵の順はそのまま）。
    語の集まりは同じで、どちらがどの役に入るかだけが違う。入れ替えて文字列が変わる概念だけを使う（体系だけから決まる。走らせる前に数えて 317）。
  読み: 文の最後のトークン、層 28（判定）と層 20（記録だけ）。平均で読む値も記録だけ。
    元と入れ替えの全文字列で平均を引く。
  線形の読み出し: 概念ごとに d_q = x(元) − x(入れ替え)。
    概念を 10 の束に分け（default_rng(0) で並べ替えて順に配る）、束ごとに、ほかの束の d_q の平均を軸 w にする。
    取り出した束の概念で、w · d_q > 0 なら当たり（元と入れ替えのどちらが元かを、軸への射影の大小で当てる）。
    acc = 当たりの割合（偶然なら 0.5）。
  帰無: 概念ごとに d_q の符号を無作為に反転し（元と入れ替えの札をでたらめにする）、同じ手順で acc を出す。2000 回（default_rng(0)）。
    p = 帰無の acc が観測以上になる割合（片側）。
  途中保存: 文ごとのベクトルを results の .partial.pt に貯め、止まったらそこから続ける。
判定（事前に決める。層 28 の最後のトークンで）:
  支持: acc ≥ 0.6、かつ p ≤ 0.05。
  反証: p > 0.05（偶然と分けられない）。
  どちらでもなければ（p ≤ 0.05 で acc < 0.6）判定なし。
記録だけ: 元と入れ替えの余弦の平均（点としての近さ）、ほかの層と読み方の acc と p。
開示:
  - 「元」は体系に書いた向き、「入れ替え」は逆の向き。読み出せるとき、軸が向きそのものを表すのか、
    元の方がもっともらしいという傾き（ありそうな文かどうか）を表すのかは、この実験では分けない。
  - 仮説は #1009 と #1013 を見てから立てた。
使い方:
  python exp/experiments/geo_direction_readout.py
"""
import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "exp/experiments/results/geo_direction_readout.json"
PART = ROOT / "exp/experiments/results/geo_direction_readout.partial.pt"
LAYERS = (20, 28)
JUDGE = 28
FOLDS = 10


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def render(dp, N, q, depth, swap):
    code = {}

    def r(x, d):
        if isinstance(x, dict):
            y = dict(x)
            if swap and "from" in y and "to" in y:
                y["from"], y["to"] = y["to"], y["from"]
            return "{" + ", ".join(f"{k}: {r(v, d)}" for k, v in y.items()) + "}"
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
    orig = {q: render(dp, N, q, 3, False) for q in concepts}
    assert all(orig[q] == dp.render(N, q, 3) for q in concepts)
    swap = {q: render(dp, N, q, 3, True) for q in concepts}
    use = [q for q in concepts if swap[q] != orig[q]]
    print(len(use), flush=True)
    vec = vectors(g1, sorted(set(orig[q] for q in use) | set(swap[q] for q in use)))
    rng = np.random.default_rng(0)
    fold = np.empty(len(use), dtype=int)
    fold[rng.permutation(len(use))] = np.arange(len(use)) % FOLDS
    summary = {"n_concepts": len(use)}
    for r in ("mean", "last"):
        for L in LAYERS:
            A = torch.stack([vec[orig[q]][L][r] for q in use])
            B = torch.stack([vec[swap[q]][L][r] for q in use])
            mu = torch.cat([A, B]).mean(0, keepdim=True)
            A, B = A - mu, B - mu
            cos = torch.nn.functional.cosine_similarity(A, B, dim=1)
            D = (A - B).numpy()
            acc = cv_acc(D, fold)
            prng = np.random.default_rng(0)
            hits = 0
            for _ in range(2000):
                s = prng.choice([-1.0, 1.0], size=len(use))[:, None]
                hits += cv_acc(D * s, fold) >= acc
            k = f"{r}_L{L}"
            summary[f"acc_{k}"] = acc
            summary[f"p_{k}"] = hits / 2000
            summary[f"cos_{k}"] = float(cos.mean())
    k = f"last_L{JUDGE}"
    if summary[f"acc_{k}"] >= 0.6 and summary[f"p_{k}"] <= 0.05:
        verdict = "support"
    elif summary[f"p_{k}"] > 0.05:
        verdict = "refute"
    else:
        verdict = "none"
    rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    OUT.write_text(json.dumps({"_source": "exp/experiments/geo_direction_readout.py", "_commit": rev, "model": g1.MODEL,
                               "rows": {"summary 要約": summary},
                               "judgment": {"h_direction_read_by_axis": verdict}},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    print(verdict)


if __name__ == "__main__":
    main()
