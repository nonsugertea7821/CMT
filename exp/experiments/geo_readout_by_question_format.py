"""h_readout_by_question_format を確かめる: 区画の読み方をモデルの答えで選べるかは、問い方（設問形式）による。

仮説（exp.yaml、#1177）: ontology.v_rely(task_performance, [midpoint_membership, syntax.concept_expression, syntax.extends, question_format])。
  #1176（h_readout_by_answer_effect, mixed）の二択の問いでは、答えが選択肢の位置に引かれ、
  相手を上位の外の語より選ぶ割合が M1 0.359・M2 0.512 で、前提の 0.6 に届かなかった。
  選択肢の位置がない問い方（続きの語の起こりやすさ）に替えると、答えが使えるようになり、読み方を選べるかを見る。

手順（#1176 と同じところは同じにする。違うのは問い方と重みの読み方だけ）:
  体系・語彙・組・読みの列・組ごとの問いの束（錨 2 つ、兄弟 4 つ、対照 1 つ、seed 0 の random.Random、同じ引き方の順）は #1176 と同じ。
    よって引かれる兄弟と対照は #1176 と同じになる。
  問い方（チャットの雛形は使わない。モデルは #1176 と同じ M1・M2）:
    条件つきの前置き P_x = 「「{x}」と意味が近い言葉は「」。中立の前置き P_0 = 「言葉は「」。
    語 w の重み = log P(w」 | P_x) - log P(w」 | P_0)（w の表示語の後に「」」を続けた列の、トークンごとの対数確率の和）。
    中立の前置きで引くのは、語の長さや頻度による起こりやすさを消すため。前置きと「w」」は別々にトークン化してつなぐ。
  兄弟の差 = 相手の重み - s の重み。組のまとまり m = 錨 2 つ × 兄弟の差の平均。対照の差 = 相手の重み - z の重み。
  前提の検査（モデルごと）: 対照の差 > 0 の割合が 0.6 以上なら、そのモデルの答えは使える（#1176 と同じ閾）。
  統計・記録: #1176 と同じ（使えるモデルと読み方ごとに、m で y を分ける AUC と片側の並べ替えの p、割合 0.8 以上の組だけの AUC は参考）。
判定（事前に決める）:
  二つのモデルとも前提を通らなければ反証（問い方を替えても答えは使えるようにならない。二つの問い方の違いに成績が寄らない）。
  二つのモデルとも前提を通り、ある読み方 r が、両モデルで AUC ≥ 0.6 かつ p ≤ 0.0167、かつ同じモデルのほかの読み方の AUC を 0.05 以上上回るなら支持
    （問い方を替えると答えが使えるようになり、読み方が選べる）。
  そのほか（一つのモデルだけ前提を通る、両方通るが読み方が選べない）は mixed。

開示（結果を見る前に分かっていること）:
  - #1176 の結果: 前提 M1 0.359・M2 0.512、m の AUC は重心と近傍で 0.65 前後、一語で 0.55〜0.58。位置の偏りは M1 -0.83・M2 +2.43 nat。
  - この問い方で、まだ一つも測っていない。速さも見ていない。
  - 前置きの文面と、中立の前置きで引くやり方は手で決めた。表示語が複数のトークンになる語は、和で読む（長さは中立の前置きで打ち消す見込み）。
  - 組は独立でない（同じ動詞が多くの組に出る）。並べ替えの p は小さく出やすい。
  - 閾は #1176 と同じに置いた。
  - 途中保存: モデルごとの重み（条件つき・中立）を results の partial に .npy で保存し、再開のときはそれを読む。
使い方:
  python exp/experiments/geo_readout_by_question_format.py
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
OUT = RES / "geo_readout_by_question_format.json"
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
STABLE = 0.8
PERMS = 10000
BATCH = 16
COND = "「{x}」と意味が近い言葉は「"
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
    if partial.exists():
        X = np.load(partial, allow_pickle=False)
        assert X.shape == (len(pairs),)
        return X
    tok = AutoTokenizer.from_pretrained(name)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    model.eval()
    seqs = []
    for pre, w in pairs:
        p = tok(pre, add_special_tokens=False)["input_ids"]
        c = tok(w + CLOSE, add_special_tokens=False)["input_ids"]
        seqs.append((p, c))
    out = []
    with torch.no_grad():
        for s in range(0, len(seqs), BATCH):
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
            if (s // BATCH) % 50 == 0:
                print(name, s, len(seqs), flush=True)
    X = np.array(out)
    np.save(partial, X, allow_pickle=False)
    return X


def main():
    assert not OUT.exists(), f"{OUT.name} はもう記録してある（走らせ直さない）"
    rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    across = json.loads(ACROSS.read_text(encoding="utf-8"))["rows"]["pairs 組"]
    grev = json.loads(GENUS.read_text(encoding="utf-8"))["rev"]
    tree = Path(tempfile.mkdtemp(prefix="rqf_"))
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
    cond = sorted({(x, w) for k, x, mate, ss, z in items for w in [mate] + ss + [z]})
    neut = sorted({w for _, w in cond})
    pairs = [(COND.format(x=N[x]["display"]), N[w]["display"]) for x, w in cond] + [(NEUTRAL, N[w]["display"]) for w in neut]
    s = {"n_pairs": len(keys), "n_items": len(items), "n_cond": len(cond), "n_neutral": len(neut)}
    per = {k: {"y": {c: across[k][c][0] for c in across[k]}} for k in keys}
    res = {}
    usable = []
    for tag, name, dtype in MODELS:
        X = score(name, dtype, pairs, RES / f"geo_readout_by_question_format_{tag}.partial.npy")
        lc = dict(zip(cond, X[:len(cond)].tolist()))
        ln = dict(zip(neut, X[len(cond):].tolist()))

        def wt(x, w):
            return lc[(x, w)] - ln[w]
        sib_d = {}
        far_pos = []
        for k, x, mate, ss, z in items:
            for o in ss:
                sib_d.setdefault(k, []).append(wt(x, mate) - wt(x, o))
            far_pos.append(1 if wt(x, mate) - wt(x, z) > 0 else 0)
        m = [float(np.mean(sib_d[k])) for k in keys]
        pre = sum(far_pos) / len(far_pos)
        s[f"pre_{tag}"] = pre
        s[f"m_mean_{tag}"] = float(np.mean(m))
        s[f"sib_win_{tag}"] = float(np.mean([1 if d > 0 else 0 for k in keys for d in sib_d[k]]))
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
    if len(usable) == len(MODELS):
        for r in READS:
            ok = True
            for t in usable:
                a, p = res[(r, t)]
                others = [res[(o, t)][0] for o in READS if o != r]
                if a is None or a < HIGH or p > ALPHA or any(o is not None and a - o < MARGIN for o in others):
                    ok = False
            if ok:
                chosen.append(r)
    if not usable:
        verdict = "refute"
    elif chosen:
        verdict = "support"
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
