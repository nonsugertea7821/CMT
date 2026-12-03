"""h_region_place_by_vocabulary を確かめる: 区画の中点の読み（状態／鎖）は、比べる語彙の決め方で入れ替わるか。

仮説（exp.yaml、#1143、issue #1144）: v_depend(syntax.identifier, [midpoint_membership, syntax.concept_expression, syntax.extends])。
  読み: 組ごとの置き場の読みは、中点に最も近い節点をどの語彙から選ぶかに依る。語彙の決め方を決めないと、置き場は定まらない。

手順（#1139・#1141 の手順をそのまま写し、語彙の選び方だけを変える）:
  main の体系の写し（git archive）で型検査を組み、T.N の節点（display を持つもの）を全語彙とする。
  組・語の表し・中心化・余弦・モデルと層は #1141 と同じ（411 組。M1 = Qwen2.5-1.5B-Instruct 層 8 float32、M2 = Qwen3-4B 層 12 bf16）。
  中心化は全語彙で一度だけ行う（語彙を替えても表しは変えない。替えるのは最も近い節点を選ぶ候補だけ）。
  語彙の決め方:
    V_sub_k（k = 0..19）: 全語彙から、でたらめに半分（seed k）を選ぶ。どの組でも a と b は候補から除く。判定はこれだけで決める。
    V_all: 全語彙（a と b を除く。#1139 と同じ読みになるはず。照合のために記録する）。
    V_noderived: 全語彙から、of・form・mod.of の最初の要素が動詞を指す節点（ほかの組のものも含めてすべて）を除く（記録のみ）。
  組ごと・モデルごとに、20 の V_sub_k で読みを出し、多い方の読みの割合 s（0.5〜1）を求める。s < 0.8 の組を「揺れる組」と呼ぶ。
  記録: モデルごとの揺れる組の割合、V_sub_k ごとの「鎖」の割合の幅（最小と最大）、V_all・V_noderived の「鎖」の割合、
        多い方の読みでの二つのモデルの一致率と kappa。
判定（事前に決める。V_sub_k だけで）:
  どちらのモデルでも揺れる組の割合が 0.2 以上なら支持（読みは語彙の決め方で入れ替わる）。
  どちらのモデルでも 0.1 未満なら反証（半分を除いても、読みはほぼ決まっている）。
  そのほかは mixed。

開示（結果を見る前に分かっていること）:
  - #1139 と #1141 で、組の名詞を除くと「鎖」の割合が 0.73 から 0.36〜0.38 に下がった。語彙の選び方で割合が動くことは、
    その一つの除き方では分かっている。判定をでたらめな半分に限ったのは、その既知の動きで判定が決まらないようにするため。
  - 半分を除けば、最も近い節点はおよそ半分の確率で除かれる。読みが入れ替わるかは、替わった先の節点の上位が同じかに依る。
  - 0.8・0.2・0.1 の閾は、比べる先例がないので手で置いた。
  - 事前の空回し（モデルの代わりに正規乱数 16 次元 seed 1 の表し。結果のファイルには書いていない）で、手順が通ることを確かめた。
    そのとき揺れる組の割合は 0.105、「鎖」の割合は 0.95 だった（でたらめな幾何では、上位の違う節点が多いので読みはほぼ「鎖」に偏る）。
    つまり反証の閾 0.1 は、でたらめな幾何とほぼ同じ値にある。反証が出ても、それは「でたらめな幾何並みに安定」を超えない。
  - 表しは計算し直す（#1141 の途中保存は commit していない）。途中保存はモデルごとに results の partial に .npy で置く。
使い方:
  python exp/experiments/geo_region_place_by_vocabulary.py
"""
import contextlib
import importlib
import io
import json
import os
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
OUT = RES / "geo_region_place_by_vocabulary.json"
PAIRS = RES / "sys_differentia_pairs_written.json"
MODELS = [("M1", "Qwen/Qwen2.5-1.5B-Instruct", torch.float32, 8),
          ("M2", "Qwen/Qwen3-4B", torch.bfloat16, 12)]
SUBS = 20
STABLE = 0.8
SUPPORT = 0.2
REFUTE = 0.1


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


def nearest(X, a, b, cand):
    m = (X[a] + X[b]) / 2
    s = X[cand] @ m
    return cand[int(s.argmax())]


def main():
    assert not OUT.exists(), f"{OUT.name} はもう記録してある（走らせ直さない）"
    rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    tree = Path(tempfile.mkdtemp(prefix="rpv_"))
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
    n = len(nodes)
    subs = []
    for k in range(SUBS):
        rng = np.random.default_rng(k)
        subs.append(np.sort(rng.choice(n, size=n // 2, replace=False)))
    noder = np.array([ni[q] for q in nodes if verb_of(N[q]) is None])

    def read(X, a, b, cand):
        cand = cand[(cand != ni[a]) & (cand != ni[b])]
        c = nodes[nearest(X, ni[a], ni[b], cand)]
        return 0 if N[c].get("extends") == N[a].get("extends") else 1

    out, major, detail = {}, {}, {}
    for tag, name, dtype, layer in MODELS:
        W = embed(name, dtype, layer, words, RES / f"geo_region_place_by_vocabulary_{tag}.partial.npy")
        X = np.stack([W[wi[N[q]["display"]]] for q in nodes])
        X = X - X.mean(0, keepdims=True)
        X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
        allc = np.arange(n)
        r_all = [read(X, a, b, allc) for a, b in pairs]
        r_nod = [read(X, a, b, noder) for a, b in pairs]
        r_sub = [[read(X, a, b, sc) for a, b in pairs] for sc in subs]
        shares, maj = [], []
        for j, (a, b) in enumerate(pairs):
            ch = sum(r[j] for r in r_sub)
            m = 1 if ch * 2 > SUBS else 0
            sh = max(ch, SUBS - ch) / SUBS
            shares.append(sh)
            maj.append(m)
            detail.setdefault(f"{a} + {b}", {})[tag] = {"all": r_all[j], "noderived": r_nod[j], "sub_chain": ch}
        sub_rates = [sum(r) / len(r) for r in r_sub]
        out[tag] = {"unstable": sum(1 for x in shares if x < STABLE) / len(pairs),
                    "mean_share": sum(shares) / len(shares),
                    "chain_all": sum(r_all) / len(r_all), "chain_noderived": sum(r_nod) / len(r_nod),
                    "chain_sub_min": min(sub_rates), "chain_sub_max": max(sub_rates),
                    "chain_major": sum(maj) / len(maj)}
        major[tag] = maj

    x, y = major["M1"], major["M2"]
    agree = sum(1 for a, b in zip(x, y) if a == b) / len(x)
    k = kappa(x, y)
    u1, u2 = out["M1"]["unstable"], out["M2"]["unstable"]
    if u1 >= SUPPORT and u2 >= SUPPORT:
        verdict = "support"
    elif u1 < REFUTE and u2 < REFUTE:
        verdict = "refute"
    else:
        verdict = "mixed"
    s = {"base_errors": base_errors, "n_vocab": n, "n_pairs": len(pairs), "n_noderived": int(len(noder)),
         **{f"{key}_{t}": v for t in out for key, v in out[t].items()},
         "agree_major": agree, "kappa_major": k,
         "verdict_support": {"support": 1, "refute": 0}.get(verdict)}
    rows = {"summary 要約": s, "verdict 判定": verdict, "pairs 組": detail,
            "errors 誤り": {"list": [str(e) for e in tc.errors][:50]}}
    OUT.write_text(json.dumps({"rev": rev, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(s, ensure_ascii=False))


if __name__ == "__main__":
    main()
