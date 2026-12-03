"""h_region_place_by_genus を確かめる: 置き場を、最も近い一語でなく、上位のまとまりとの近さで読めば、語彙に依らず定まるか。

仮説（exp.yaml、#1146、issue #1147）: v_depend(syntax.identifier, [midpoint_membership, syntax.extends])。
  読み: 組 (a, b) の置き場は、中点 (a+b)/2 が、どの上位のまとまり（同じ extends を持つ節点の集まり）に最も近いかで定まる。
  #1145 の読み（最も近い一語）から、語彙の一語一語（concept_expression）への依りを外した形。

手順（#1145 の geo_region_place_by_vocabulary.py を写し、読み方だけを替える）:
  組・語の表し・中心化（全語彙で一度）・正規化・モデルと層は #1145 と同じ。
  まとまり: 候補の語彙の節点を extends で分け、a と b を除く。まとまりごとに成員の表しの平均をとり、長さ 1 に正規化する（重心）。
  読み: 中点と重心の余弦が最も大きいまとまりが、a と b の上位（G）なら「状態」、ほかなら「鎖」。
    候補の語彙に G の成員が a と b のほかに一つもないとき、その組はその語彙で「読めない」とし、割合の分母から外す。
  語彙の決め方は #1145 と同じ: V_all（全語彙）と V_sub_k（全語彙のでたらめな半分、seed k = 0..19、#1145 と同じ選び方）。
  揺れ: 組ごと・モデルごとに、読めた V_sub_k のうち多い方の読みの割合 s を出す。s < 0.8 を揺れる組とする
    （読めた V_sub_k が 10 未満の組は、揺れの分母から外し、数を記録する）。
  一致: V_all の読みで、二つのモデルの一致率と kappa、並べ替えの p（10000 回、seed 0。#1139 と同じ）。
  記録: 揺れる組の割合、V_all の「鎖」の割合、V_sub_k の「鎖」の割合の幅、読めない組の数、一致率・kappa・p。
判定（事前に決める）:
  両方のモデルで揺れる組の割合が 0.1 未満、かつ kappa ≥ 0.4、かつ p ≤ 0.05 なら支持（まとまりで読めば、語彙に依らず定まり、二つのモデルが合う）。
  どちらかのモデルで揺れる組の割合が 0.2 以上、または kappa < 0.4 なら反証。
  ただし、どちらかのモデルで V_all の「鎖」の割合が 0.95 以上か 0.05 以下（読みが偏り切る）なら、支持にせず mixed とする。
  そのほかは mixed。

開示（結果を見る前に分かっていること）:
  - #1145 で、最も近い一語の読みは揺れる組が 0.506・0.445、多い方の読みの kappa が 0.526 だった。
  - 小さいまとまりの重心は成員が少なく揺れやすい。上位の数とまとまりの大きさの分布は、結果のファイルに記録する。
  - 重心の読みは、成員の多いまとまりや、中心化の後で長いまとまりに引かれうる（正規化はそれを一部だけ抑える）。
  - 閾 0.1・0.2・0.4 は手で置いた。0.1 は #1145 の空回しの揺れ（0.105）とほぼ同じ値にある。
  - 事前の空回し（モデルの代わりに正規乱数 16 次元 seed 1 の表し、二つのモデルに同じ表し、並べ替え 200 回。結果のファイルには書いていない）:
    上位は 200、揺れる組 0.002、「鎖」の割合 0.998。でたらめな幾何では、重心の読みはほぼ全部「鎖」に偏り、揺れはほぼ出ない。
    揺れの小ささだけでは何も言えないので、偏り切った読みを支持にしない条件を、空回しを見てから、実行の前に足した。
使い方:
  python exp/experiments/geo_region_place_by_genus.py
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
OUT = RES / "geo_region_place_by_genus.json"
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
    tree = Path(tempfile.mkdtemp(prefix="rpg_"))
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

    def read(X, a, b, cand):
        cand = [i for i in cand if i != ni[a] and i != ni[b]]
        G = gen[ni[a]]
        groups = {}
        for i in cand:
            groups.setdefault(gen[i], []).append(i)
        if G not in groups:
            return None
        m = (X[ni[a]] + X[ni[b]]) / 2
        best, bs = None, -9.0
        for g in sorted(groups):
            c = X[groups[g]].mean(0)
            c = c / max(float(np.linalg.norm(c)), 1e-12)
            s = float(c @ m)
            if s > bs:
                best, bs = g, s
        return 0 if best == G else 1

    out, allr, detail = {}, {}, {}
    for tag, name, dtype, layer in MODELS:
        W = embed(name, dtype, layer, words, RES / f"geo_region_place_by_genus_{tag}.partial.npy")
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
         "agree": agree, "kappa": k, "perm_p": p, "lopsided": int(lop),
         "verdict_support": {"support": 1, "refute": 0}.get(verdict)}
    rows = {"summary 要約": s, "verdict 判定": verdict, "genus sizes 上位の大きさ": sizes, "pairs 組": detail,
            "errors 誤り": {"list": [str(e) for e in tc.errors][:50]}}
    OUT.write_text(json.dumps({"rev": rev, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(s, ensure_ascii=False))


if __name__ == "__main__":
    main()
