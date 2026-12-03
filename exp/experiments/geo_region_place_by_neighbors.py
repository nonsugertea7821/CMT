"""h_region_place_by_neighbors を確かめる: 中点に近い節点を一つでなく k 個とり、その上位の多数決で読めば、置き場は語彙に依らず定まるか。

仮説（exp.yaml、#1149、issue #1151）: v_depend(syntax.identifier, [midpoint_membership, syntax.concept_expression])。
  読み: 組 (a, b) の置き場は、中点 (a+b)/2 に近い k 個の節点の上位（extends）のうち、最も多いものが a と b の上位かで定まる。
  #1145（最も近い一語）と #1148（上位の重心）に続く三つめの読み方。#1148 の後に書いた「読み方を替えるだけでは定まらない」
  は二つの読み方からの一般化なので、これで確かめる。

手順（#1148 の geo_region_place_by_genus.py を写し、読み方だけを替える）:
  組・語の表し・中心化（全語彙で一度）・正規化・モデルと層・語彙の決め方（V_all と V_sub_k、seed k = 0..19）は #1148 と同じ。
  読み: 候補の語彙から a と b を除き、中点との余弦が大きい順に K = 15 個の節点をとる。
    その上位を数え、最も多い上位が a と b の上位（G）なら「状態」、ほかなら「鎖」。
    最も多い上位が同数で並ぶときは、並んだ上位ごとに余弦の和をとり、大きい方を選ぶ。
    候補に G の成員が a と b のほかに一つもないとき、その組はその語彙で「読めない」とし、分母から外す（#1148 と同じ）。
  揺れ・一致・p の出し方は #1148 と同じ（s < 0.8 を揺れる組、読めた V_sub_k が 10 未満の組は外して数を記録、並べ替え 10000 回 seed 0）。
  記録だけ（判定に使わない）: K = 5 と K = 45 での揺れる組の割合と V_all の「鎖」の割合。
判定（事前に決める。#1148 と同じ閾）:
  どちらかのモデルで V_all の「鎖」の割合が 0.95 以上か 0.05 以下（偏り切る）なら、反証の条件に当たらない限り mixed。
  両方のモデルで揺れる組の割合が 0.1 未満、かつ kappa ≥ 0.4、かつ p ≤ 0.05 なら支持。
  どちらかのモデルで揺れる組の割合が 0.2 以上、または kappa < 0.4 なら反証。
  そのほかは mixed。

開示（結果を見る前に分かっていること）:
  - #1145（一語）で揺れる組は 0.506・0.445、#1148（重心）で 0.341・0.350。kappa は 0.526 と 0.503。
  - #1152 で、両方のモデルで揺れない組は一語の読みで 152、重心の読みで 201（411 のうち）。
  - K = 15 は手で置いた。小さい K は一語の読みに、大きい K は重心の読みに近づくと見込む。K = 5・45 は記録だけ。
  - 語の表しは #1145・#1148 と同じ作り方で作り直す（前の途中保存は残っていない）。同じモデル・層・入力なので同じ値になると見込むが、確かめはしない。
  - 事前の空回し（モデルの代わりに正規乱数 16 次元 seed 1 の表し、二つのモデルに同じ表し、並べ替え 200 回、書き出し先はスクラッチ）の結果は、
    この下に実行の前に書き足す。
    空回しの結果: 揺れる組 0.212、「鎖」の割合 0.893、K = 5 で揺れ 0.127・鎖 0.942、K = 45 で揺れ 0.139・鎖 0.903。
    でたらめな幾何でも、近傍の多数決は 2 割ほど揺れ、9 割ほどが「鎖」になる。揺れの 0.2 は反証の閾にほぼ重なる。
    閾は #1148 と同じまま変えない（変えれば比べられなくなる）。結果を読むときは、この空回しの値と並べて書く。
使い方:
  python exp/experiments/geo_region_place_by_neighbors.py
"""
import contextlib
import importlib
import io
import json
import random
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
OUT = RES / "geo_region_place_by_neighbors.json"
PAIRS = RES / "sys_differentia_pairs_written.json"
MODELS = [("M1", "Qwen/Qwen2.5-1.5B-Instruct", torch.float32, 8),
          ("M2", "Qwen/Qwen3-4B", torch.bfloat16, 12)]
SUBS = 20
STABLE = 0.8
STEADY = 0.1
SHAKY = 0.2
KAPPA = 0.4
ALPHA = 0.05
PERMS = 10000
K = 15
K_REC = (5, 45)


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


def kappa_p(x, y):
    k = kappa(x, y)
    if k is None:
        return None, None
    rng = random.Random(0)
    yy = list(y)
    ge = 0
    for _ in range(PERMS):
        rng.shuffle(yy)
        kk = kappa(x, yy)
        if kk is not None and kk >= k - 1e-12:
            ge += 1
    return k, ge / PERMS


def main():
    assert not OUT.exists(), f"{OUT.name} はもう記録してある（走らせ直さない）"
    rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    tree = Path(tempfile.mkdtemp(prefix="rpn_"))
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
    gen = [str(N[q].get("extends")) for q in nodes]
    sizes = {}
    for g in gen:
        sizes[g] = sizes.get(g, 0) + 1
    subs = []
    for k in range(SUBS):
        rng = np.random.default_rng(k)
        subs.append(np.sort(rng.choice(n, size=n // 2, replace=False)))

    def read(X, a, b, cand, K=K):
        cand = np.array([i for i in cand if i != ni[a] and i != ni[b]])
        G = gen[ni[a]]
        if not any(gen[i] == G for i in cand):
            return None
        m = (X[ni[a]] + X[ni[b]]) / 2
        s = X[cand] @ m
        top = cand[np.argsort(-s, kind="stable")[:K]]
        ts = s[np.argsort(-s, kind="stable")[:K]]
        cnt, sm = {}, {}
        for i, v in zip(top, ts):
            cnt[gen[i]] = cnt.get(gen[i], 0) + 1
            sm[gen[i]] = sm.get(gen[i], 0.0) + float(v)
        best = max(sorted(cnt), key=lambda g: (cnt[g], sm[g]))
        return 0 if best == G else 1

    out, allr, detail, rec_out = {}, {}, {}, {}
    for tag, name, dtype, layer in MODELS:
        W = embed(name, dtype, layer, words, RES / f"geo_region_place_by_neighbors_{tag}.partial.npy")
        X = np.stack([W[wi[N[q]["display"]]] for q in nodes])
        X = X - X.mean(0, keepdims=True)
        X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
        r_all = [read(X, a, b, range(n)) for a, b in pairs]
        r_sub = [[read(X, a, b, sc) for a, b in pairs] for sc in subs]
        shares, few = [], 0
        for j, (a, b) in enumerate(pairs):
            got = [r[j] for r in r_sub if r[j] is not None]
            ch = sum(got)
            detail.setdefault(f"{a} + {b}", {})[tag] = {"all": r_all[j], "sub_read": len(got), "sub_chain": ch}
            if len(got) < SUBS // 2:
                few += 1
                continue
            shares.append(max(ch, len(got) - ch) / len(got))
        sub_rates = []
        for r in r_sub:
            g = [v for v in r if v is not None]
            sub_rates.append(sum(g) / len(g))
        ok = [v for v in r_all if v is not None]
        for kr in K_REC:
            ra = [read(X, a, b, range(n), kr) for a, b in pairs]
            rs = [[read(X, a, b, sc, kr) for a, b in pairs] for sc in subs]
            sh = []
            for j in range(len(pairs)):
                got = [r[j] for r in rs if r[j] is not None]
                if len(got) >= SUBS // 2:
                    sh.append(max(sum(got), len(got) - sum(got)) / len(got))
            okr = [v for v in ra if v is not None]
            rec_out[f"unstable_k{kr}_{tag}"] = sum(1 for x in sh if x < STABLE) / len(sh)
            rec_out[f"chain_all_k{kr}_{tag}"] = sum(okr) / len(okr)
        out[tag] = {"unstable": sum(1 for x in shares if x < STABLE) / len(shares),
                    "mean_share": sum(shares) / len(shares), "few_subs": few,
                    "unread_all": sum(1 for v in r_all if v is None),
                    "chain_all": sum(ok) / len(ok),
                    "chain_sub_min": min(sub_rates), "chain_sub_max": max(sub_rates)}
        allr[tag] = r_all

    both = [(x, y) for x, y in zip(allr["M1"], allr["M2"]) if x is not None and y is not None]
    x = [p[0] for p in both]
    y = [p[1] for p in both]
    agree = sum(1 for a, b in both if a == b) / len(both)
    k, p = kappa_p(x, y)
    u1, u2 = out["M1"]["unstable"], out["M2"]["unstable"]
    lop = any(out[t]["chain_all"] >= 0.95 or out[t]["chain_all"] <= 0.05 for t in out)
    if lop and not (u1 >= SHAKY or u2 >= SHAKY or k is None or k < KAPPA):
        verdict = "mixed"
    elif u1 < STEADY and u2 < STEADY and k is not None and k >= KAPPA and p <= ALPHA:
        verdict = "support"
    elif u1 >= SHAKY or u2 >= SHAKY or k is None or k < KAPPA:
        verdict = "refute"
    else:
        verdict = "mixed"
    s = {"base_errors": base_errors, "n_vocab": n, "n_pairs": len(pairs), "n_genus": len(sizes),
         "n_both_read": len(both),
         **{f"{key}_{t}": v for t in out for key, v in out[t].items()},
         "agree": agree, "kappa": k, "k_neighbors": K, **rec_out, "perm_p": p, "lopsided": int(lop),
         "verdict_support": {"support": 1, "refute": 0}.get(verdict)}
    rows = {"summary 要約": s, "verdict 判定": verdict, "genus sizes 上位の大きさ": sizes, "pairs 組": detail,
            "errors 誤り": {"list": [str(e) for e in tc.errors][:50]}}
    OUT.write_text(json.dumps({"rev": rev, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(s, ensure_ascii=False))


if __name__ == "__main__":
    main()
