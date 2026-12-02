"""h_region_place_by_derived_noun を確かめる: 区画の中点の読みは、組の動詞から作った名詞に引かれているか。

仮説（exp.yaml、#1140）: v_depend(midpoint_membership, [syntax.of, syntax.form])。
  読み: #1139（h_differentia_place_by_region、支持）の二つのモデルの一致は、二語の中点が、
  組の動詞のどちらかを of・form で指す名詞に落ちることの一致による。その名詞を除けば一致は崩れる。

手順（#1139 の geo_differentia_place_by_region.py をそのまま写し、語彙の除き方だけを変えた）:
  main の体系の写し（git archive）で型検査を組み、T.N の節点（799、どれも display を持つ）を語彙とする。
  組: #1138 の結果（sys_differentia_pairs_written.json）の「同時の衝突」411 組のうち、二つの上位が同じもの（#1139 と同じ 411）。
  語の表し・中心化・余弦・モデルと層は #1139 と同じ（M1 = Qwen2.5-1.5B-Instruct 層 8 float32、M2 = Qwen3-4B 層 12 bf16）。
  除く節点: 組 (a, b) ごとに、a と b に加えて、自分の of か form か mod.of の最初の要素が a か b である節点（「組の名詞」）。
    除いた残りから、中点に最も近い節点 c を選ぶ。読みは #1139 と同じ（c の extends が二語の上位と同じなら「状態」、そうでなければ「鎖」）。
  集計: #1139 と同じ（モデルごとの「鎖」の割合、一致率、kappa、並べ替えの p（10000 回、seed 0））。
    ほかに、組ごとの除いた名詞の数の平均、c がほかの動詞の名詞（of・form・mod.of を持つ節点）である割合を記録する。
判定（事前に決める）:
  どちらかのモデルで読みが一方に偏り切るか、kappa < 0.4 なら支持（組の名詞を除くと、一致が崩れる。#1139 の一致はその名詞に依っていた）。
  kappa ≥ 0.4 かつ p ≤ 0.05 なら反証（組の名詞を除いても、一致が残る）。
  kappa ≥ 0.4 で p > 0.05 なら mixed。

開示（結果を見る前に分かっていること）:
  - #1139 の数え（記録済みの結果を読んだだけ）で、「鎖」の読みの約 8 割が組の名詞に落ちていた。
    除けば、その組の最も近い節点は替わる。替わった先がほかの動詞の名詞なら、除き方が足りないとも読める。その割合を記録する。
  - 組は独立でない（#1139 と同じ）。p は小さく出やすい。
  - 表しは #1139 と同じ設定で計算し直す（#1139 の途中保存は commit していないので使わない）。
  - 途中保存: モデルごとの表しを results の partial に .npy で保存し、再開のときはそれを読む。
使い方:
  python exp/experiments/geo_region_place_by_derived_noun.py
"""
import contextlib
import importlib
import io
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "exp/experiments/results"
OUT = RES / "geo_region_place_by_derived_noun.json"
PAIRS = RES / "sys_differentia_pairs_written.json"
MODELS = [("M1", "Qwen/Qwen2.5-1.5B-Instruct", torch.float32, 8),
          ("M2", "Qwen/Qwen3-4B", torch.bfloat16, 12)]
KAPPA = 0.4
ALPHA = 0.05
PERMS = 10000


def embed(name, dtype, layer, words, partial):
    if partial.exists():
        X = np.load(partial, allow_pickle=False)
        assert X.shape[0] == len(words)
        return X
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype)
    model.eval()
    p = len(tok("「", add_special_tokens=False)["input_ids"])
    rows = []
    with torch.no_grad():
        for w in words:
            ids = tok("「" + w, add_special_tokens=False, return_tensors="pt")["input_ids"]
            q = ids.shape[1]
            assert q > p, w
            hs = model(ids, output_hidden_states=True).hidden_states
            rows.append(hs[layer][0, p:q].float().mean(0).numpy())
    X = np.stack(rows)
    np.save(partial, X, allow_pickle=False)
    return X


def kappa(x, y):
    n = len(x)
    po = sum(1 for a, b in zip(x, y) if a == b) / n
    px, py = sum(x) / n, sum(y) / n
    pe = px * py + (1 - px) * (1 - py)
    return (po - pe) / (1 - pe) if pe < 1 else None


def verb_of(n):
    for k in ("of", "form"):
        if isinstance(n.get(k), list) and n[k]:
            return n[k][0]
    m = n.get("mod")
    if isinstance(m, dict) and isinstance(m.get("of"), list) and m["of"]:
        return m["of"][0]
    return None


def main():
    assert not OUT.exists(), f"{OUT.name} はもう記録してある（走らせ直さない）"
    rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    tree = Path(tempfile.mkdtemp(prefix="rpd_"))
    arc = subprocess.run(["git", "archive", rev], cwd=ROOT, capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(tree)], input=arc, check=True)
    sys.path[:0] = [str(tree / "cscl/bootstrap/type_checker")]
    with contextlib.redirect_stdout(io.StringIO()):
        tc = importlib.import_module("type_checker")
        assert Path(tc.__file__).resolve().is_relative_to(tree.resolve()), "写しの型検査を読んでいない"
        T, O, _ = tc.build()
    base_errors = len(tc.errors)
    N = {q: n for q, n in T.N.items() if isinstance(n, dict) and isinstance(n.get("display"), str)}
    nodes = sorted(N)
    pairs = [k.split(" + ") for k in json.loads(PAIRS.read_text(encoding="utf-8"))["rows"]["joint 同時の衝突"]]
    pairs = [(a, b) for a, b in pairs if a in N and b in N and N[a].get("extends") == N[b].get("extends")]
    words = sorted({N[q]["display"] for q in nodes})
    wi = {w: i for i, w in enumerate(words)}
    ni = {q: i for i, q in enumerate(nodes)}
    vof = {q: verb_of(N[q]) for q in nodes}
    excl = {(a, b): [q for q in nodes if vof[q] in (a, b)] for a, b in pairs}

    reads, chain_rate, derived_rate, detail = {}, {}, {}, {}
    for tag, name, dtype, layer in MODELS:
        W = embed(name, dtype, layer, words, RES / f"geo_region_place_by_derived_noun_{tag}.partial.npy")
        X = np.stack([W[wi[N[q]["display"]]] for q in nodes])
        X = X - X.mean(0, keepdims=True)
        X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
        r, dv = [], 0
        for a, b in pairs:
            m = (X[ni[a]] + X[ni[b]]) / 2
            s = X @ m
            for q in [a, b] + excl[(a, b)]:
                s[ni[q]] = -2
            c = nodes[int(s.argmax())]
            chain = 0 if N[c].get("extends") == N[a].get("extends") else 1
            dv += vof[c] is not None
            r.append(chain)
            detail.setdefault(f"{a} + {b}", {})[tag] = {"nearest": c, "chain": chain}
        reads[tag] = r
        chain_rate[tag] = sum(r) / len(r)
        derived_rate[tag] = dv / len(pairs)

    x, y = reads["M1"], reads["M2"]
    agree = sum(1 for a, b in zip(x, y) if a == b) / len(x)
    k = kappa(x, y)
    rng = random.Random(0)
    ge = 0
    yy = list(y)
    for _ in range(PERMS):
        rng.shuffle(yy)
        kk = kappa(x, yy)
        if k is not None and kk is not None and kk >= k - 1e-12:
            ge += 1
    p = ge / PERMS if k is not None else None
    one_sided = any(len(set(reads[t])) < 2 for t in reads)
    if one_sided or k is None or k < KAPPA:
        verdict = "support"
    elif p is not None and p <= ALPHA:
        verdict = "refute"
    else:
        verdict = "mixed"
    s = {"base_errors": base_errors, "n_vocab": len(nodes), "n_pairs": len(pairs),
         "mean_excluded": sum(len(v) for v in excl.values()) / len(pairs),
         "chain_rate_M1": chain_rate["M1"], "chain_rate_M2": chain_rate["M2"],
         "derived_rate_M1": derived_rate["M1"], "derived_rate_M2": derived_rate["M2"],
         "agree": agree, "kappa": k, "perm_p": p, "one_sided": int(one_sided),
         "verdict_support": {"support": 1, "refute": 0}.get(verdict)}
    rows = {"summary 要約": s, "verdict 判定": verdict, "pairs 組": detail,
            "errors 誤り": {"list": [str(e) for e in tc.errors][:50]}}
    OUT.write_text(json.dumps({"rev": rev, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(s, ensure_ascii=False))


if __name__ == "__main__":
    main()
