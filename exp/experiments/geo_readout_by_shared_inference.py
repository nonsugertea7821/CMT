"""h_readout_by_shared_inference を確かめる: 二つの語にともに当てはまるものを問うふるまいで、区画の読み方を選べるか。

仮説（exp.yaml、#1180）: ontology.v_rely(task_performance, [midpoint_membership, shared_inference, question_format])。
  #1176（二択）と #1179（続きの語、相手と兄弟の近さ）では、読み方を選べなかった（どちらも mixed）。
  #1179 で、モデルは上位の中で相手と兄弟をほとんど分けなかった。「相手は兄弟より近い」は中点の落ち場所の代わりとして遠い見込みがある。
  そこで、二つの語をいっしょに示したときのふるまい（二つにともに当てはまるもの）を読み、中点の落ち場所に直に寄せる。

読みの意味（#1145・#1148・#1153）: 組 (a, b) の中点が、共通の上位 G の兄弟たちの区画に落ちれば「状態」、外に落ちれば「鎖」。
  予言（向きは事前に決める）: 鎖なら、a と b をいっしょに示すと、一つずつ示すときより、兄弟を呼びにくくなる（中点が兄弟の区画の外にある）。
  状態なら、いっしょに示しても兄弟は一つずつのときと同じくらい呼ばれる。

手順（#1179 と同じところは同じにする）:
  体系・語彙・組・読みの列・問いの束（錨 2 つ、兄弟 4 つずつ、対照 1 つずつ、seed 0 の random.Random、同じ引き方の順）は #1176・#1179 と同じ。
    組ごとの兄弟 S = 二つの錨で引いた兄弟の和集合（最大 8）、対照 Z = 二つの錨で引いた対照（2 つ）。
  前置き（チャットの雛形は使わない。モデルは M1 = Qwen2.5-1.5B-Instruct float32、M2 = Qwen3-4B bfloat16、ローカルのキャッシュ）:
    二つ: 「「{u}」や「{v}」のような言葉は「」を (u, v) = (a, b) と (b, a) の二通り。
    一つ: 「「{x}」のような言葉は「」を x = a と x = b。
    中立: 「言葉は「」。
  語 w の重み（前置き P に対して）= log P(w」 | P) - log P(w」 | 中立)（#1179 と同じ読み方。前置きと「w」」は別々にトークン化してつなぐ）。
    e2(w) = 二通りの二つの前置きでの重みの平均。e1(w) = 一つの前置き（a と b）での重みの平均。
  組のまとまり m = - 平均_{s∈S} (e2(s) - e1(s))（大きいほど、いっしょに示したとき兄弟を呼びにくくなる = 鎖の予言の向き）。
  前提の検査（モデルごと）: 組ごと・対照 z ごとに、平均_{s∈S} e2(s) > e2(z) の割合（411 組 × 2）が 0.6 以上なら、そのモデルの答えは使える
    （二つを示したとき、上位の中の語を上位の外の語より呼ぶ）。
  統計: 使えるモデル t と読み方 r ∈ {word, genus, neighbors} ごとに、m で列 r_t の y（鎖 = 1）を分ける AUC（同点 0.5）と、
    片側の並べ替えの p（10000 回、seed 0）。モデルの答えはそのモデルの読みとだけ比べる。
  記録: モデルごとの前提の割合、m の平均、e2 と e1 の兄弟での平均、読み方ごとの AUC と p、割合 0.8 以上の組だけの AUC（参考）、組ごとの m と 6 列の y。
判定（事前に決める。三つの読み方を試すので、有意の閾を 0.05 / 3 にする。#1176 と同じ形）:
  使えるモデルが一つもなければ mixed。
  ある読み方 r が、使えるモデルのすべてで AUC ≥ 0.6 かつ p ≤ 0.0167、かつ同じモデルのほかの読み方の AUC を 0.05 以上上回るなら支持。
  使えるモデルのすべてで、どの読み方も AUC < 0.55 か p > 0.2 なら反証。
  そのほかは mixed。

開示（結果を見る前に分かっていること）:
  - #1179 の結果: 一つの錨の前置き「「a」と意味が近い言葉は「」で、相手を対照より重くする割合は M1 0.835・M2 0.813、相手を兄弟より重くする割合は 0.517・0.510。
    この実験の前置きは文面が違う（「のような言葉」）。この前置きでは、まだ一つも測っていない。
  - 一つの前置きの e1 は、#1179 の重みと文面が違うので、#1179 の partial は使わない。
  - 予言は「いっしょに示すと兄弟を呼びにくくなる」で、区画（中点の落ち場所）を直に問うてはいない。二つを並べた文の読みが、中点に近いという前提を置く。
  - 組は独立でない（同じ動詞が多くの組に出る）。並べ替えの p は小さく出やすい。
  - 閾は #1176 と同じに置いた。
  - 途中保存: モデルごとに、重みを 100 束ごとに results の partial（.npy、読めた本数まで）に保存し、再開のときはそこから続ける。
使い方:
  python exp/experiments/geo_readout_by_shared_inference.py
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
OUT = RES / "geo_readout_by_shared_inference.json"
ACROSS = RES / "geo_region_place_across_readouts.json"
GENUS = RES / "geo_region_place_by_genus.json"
MODELS = [("M1", "Qwen/Qwen2.5-1.5B-Instruct", torch.float32),
          ("M2", "Qwen/Qwen3-4B", torch.bfloat16)]
READS = ("word", "genus", "neighbors")
N_SIB = 4
PRE = 0.6
HIGH = 0.6
MARGIN = 0.05
ALPHA = 0.05 / 3
FLAT = 0.55
LOOSE = 0.2
STABLE = 0.8
PERMS = 10000
BATCH = 16
PAIR = "「{u}」や「{v}」のような言葉は「"
ONE = "「{x}」のような言葉は「"
NEUTRAL = "言葉は「"
CLOSE = "」"


def auc(x, y):
    pos = [v for v, t in zip(x, y) if t == 1]
    neg = [v for v, t in zip(x, y) if t == 0]
    if not pos or not neg:
        return None
    r = sorted(range(len(x)), key=lambda i: x[i])
    rank = [0.0] * len(x)
    i = 0
    while i < len(r):
        j = i
        while j + 1 < len(r) and x[r[j + 1]] == x[r[i]]:
            j += 1
        for k in range(i, j + 1):
            rank[r[k]] = (i + j) / 2 + 1
        i = j + 1
    rp = sum(rank[i] for i in range(len(x)) if y[i] == 1)
    return (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def perm_p(x, y, a):
    rng = random.Random(0)
    yy = list(y)
    ge = 0
    for _ in range(PERMS):
        rng.shuffle(yy)
        if auc(x, yy) >= a - 1e-12:
            ge += 1
    return ge / PERMS


def score(name, dtype, pairs, partial):
    done = np.load(partial, allow_pickle=False) if partial.exists() else np.zeros(0)
    if len(done) == len(pairs):
        return done
    out = done.tolist()
    tok = AutoTokenizer.from_pretrained(name)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    model.eval()
    seqs = []
    for pre, w in pairs:
        p = tok(pre, add_special_tokens=False)["input_ids"]
        c = tok(w + CLOSE, add_special_tokens=False)["input_ids"]
        seqs.append((p, c))
    with torch.no_grad():
        for s in range(len(out), len(seqs), BATCH):
            chunk = seqs[s:s + BATCH]
            L = max(len(p) + len(c) for p, c in chunk)
            ids = torch.full((len(chunk), L), pad, dtype=torch.long)
            att = torch.zeros((len(chunk), L), dtype=torch.long)
            for i, (p, c) in enumerate(chunk):
                t = p + c
                ids[i, :len(t)] = torch.tensor(t)
                att[i, :len(t)] = 1
            lp = torch.log_softmax(model(input_ids=ids, attention_mask=att).logits.float(), dim=-1)
            for i, (p, c) in enumerate(chunk):
                pos = torch.arange(len(p) - 1, len(p) + len(c) - 1)
                out.append(float(lp[i, pos, torch.tensor(c)].sum()))
            if (s // BATCH) % 100 == 99:
                np.save(partial, np.array(out), allow_pickle=False)
                print(name, len(out), len(seqs), flush=True)
    X = np.array(out)
    np.save(partial, X, allow_pickle=False)
    return X


def main():
    assert not OUT.exists(), f"{OUT.name} はもう記録してある（走らせ直さない）"
    rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    across = json.loads(ACROSS.read_text(encoding="utf-8"))["rows"]["pairs 組"]
    grev = json.loads(GENUS.read_text(encoding="utf-8"))["rev"]
    tree = Path(tempfile.mkdtemp(prefix="rsh_"))
    arc = subprocess.run(["git", "archive", grev], cwd=ROOT, capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(tree)], input=arc, check=True)
    sys.path[:0] = [str(tree / "cscl/bootstrap/type_checker")]
    with contextlib.redirect_stdout(io.StringIO()):
        tc = importlib.import_module("type_checker")
        assert Path(tc.__file__).resolve().is_relative_to(tree.resolve()), "写しの型検査を読んでいない"
        T, _, _ = tc.build()
    N = {q: n for q, n in T.N.items() if isinstance(n, dict) and isinstance(n.get("display"), str)}
    nodes = sorted(N)
    keys = list(across)
    rng = random.Random(0)
    items = []
    for k in keys:
        a, b = k.split(" + ")
        g = N[a].get("extends")
        assert g == N[b].get("extends"), k
        sib = [q for q in nodes if N[q].get("extends") == g and q not in (a, b)]
        far = [q for q in nodes if N[q].get("extends") != g and q not in (a, b, g)]
        for x, mate in ((a, b), (b, a)):
            ss = rng.sample(sib, min(N_SIB, len(sib)))
            z = rng.choice(far)
            items.append((k, x, mate, ss, z))
    group = {}
    for k, x, mate, ss, z in items:
        g = group.setdefault(k, {"S": [], "Z": []})
        g["S"] += [q for q in ss if q not in g["S"]]
        g["Z"].append(z)
    pre_keys = []
    for k in keys:
        a, b = k.split(" + ")
        ws = group[k]["S"] + group[k]["Z"]
        for u, v in ((a, b), (b, a)):
            pre_keys += [(("pair", u, v), w) for w in ws]
        for x in (a, b):
            pre_keys += [(("one", x), w) for w in ws]
    pre_keys = sorted(set(pre_keys))
    neut = sorted({w for _, w in pre_keys})

    def text(p):
        return PAIR.format(u=N[p[1]]["display"], v=N[p[2]]["display"]) if p[0] == "pair" else ONE.format(x=N[p[1]]["display"])
    pairs = [(text(p), N[w]["display"]) for p, w in pre_keys] + [(NEUTRAL, N[w]["display"]) for w in neut]
    s = {"n_pairs": len(keys), "n_items": len(items), "n_cond": len(pre_keys), "n_neutral": len(neut)}
    per = {k: {"y": {c: across[k][c][0] for c in across[k]}} for k in keys}
    res = {}
    usable = []
    for tag, name, dtype in MODELS:
        X = score(name, dtype, pairs, RES / f"geo_readout_by_shared_inference_{tag}.partial.npy")
        lc = dict(zip(pre_keys, X[:len(pre_keys)].tolist()))
        ln = dict(zip(neut, X[len(pre_keys):].tolist()))
        m, far_pos, e2s, e1s = [], [], [], []
        for k in keys:
            a, b = k.split(" + ")

            def e2(w):
                return float(np.mean([lc[(("pair", u, v), w)] - ln[w] for u, v in ((a, b), (b, a))]))

            def e1(w):
                return float(np.mean([lc[(("one", x), w)] - ln[w] for x in (a, b)]))
            S = group[k]["S"]
            d2 = [e2(q) for q in S]
            d1 = [e1(q) for q in S]
            e2s.append(float(np.mean(d2)))
            e1s.append(float(np.mean(d1)))
            m.append(-float(np.mean([u - v for u, v in zip(d2, d1)])))
            for z in group[k]["Z"]:
                far_pos.append(1 if float(np.mean(d2)) > e2(z) else 0)
        pre = sum(far_pos) / len(far_pos)
        s[f"pre_{tag}"] = pre
        s[f"m_mean_{tag}"] = float(np.mean(m))
        s[f"e2_sib_mean_{tag}"] = float(np.mean(e2s))
        s[f"e1_sib_mean_{tag}"] = float(np.mean(e1s))
        s[f"usable_{tag}"] = int(pre >= PRE)
        if pre >= PRE:
            usable.append(tag)
        for k, v in zip(keys, m):
            per[k][f"m_{tag}"] = v
        for r in READS:
            c = f"{r}_{tag}"
            y = [across[k][c][0] for k in keys]
            a = auc(m, y)
            p = perm_p(m, y, a) if a is not None else None
            res[(r, tag)] = (a, p)
            s[f"auc_{c}"] = a
            s[f"p_{c}"] = p
            s[f"n_chain_{c}"] = sum(y)
            st = [i for i, k in enumerate(keys) if across[k][c][1] >= STABLE]
            s[f"auc_stable_{c}"] = auc([m[i] for i in st], [y[i] for i in st])
            s[f"n_stable_{c}"] = len(st)
    s["n_usable"] = len(usable)
    chosen = []
    for r in READS:
        ok = bool(usable)
        for t in usable:
            a, p = res[(r, t)]
            others = [res[(o, t)][0] for o in READS if o != r]
            if a is None or a < HIGH or p > ALPHA or any(o is not None and a - o < MARGIN for o in others):
                ok = False
        if ok:
            chosen.append(r)
    flat = bool(usable) and all(res[(r, t)][0] is None or res[(r, t)][0] < FLAT or res[(r, t)][1] > LOOSE
                                for t in usable for r in READS)
    if not usable:
        verdict = "mixed"
    elif chosen:
        verdict = "support"
    elif flat:
        verdict = "refute"
    else:
        verdict = "mixed"
    s["chosen"] = chosen
    s["verdict_support"] = {"support": 1, "refute": 0}.get(verdict)
    rows = {"summary 要約": s, "verdict 判定": verdict, "pairs 組": per,
            "items 問い": [{"pair": k, "anchor": x, "mate": mate, "siblings": ss, "far": z} for k, x, mate, ss, z in items]}
    OUT.write_text(json.dumps({"rev": rev, "genus_rev": grev, "rows": rows}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(json.dumps(s, ensure_ascii=False))


if __name__ == "__main__":
    main()
