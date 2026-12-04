"""h_readout_by_answer_effect を確かめる: 区画の読み方は、モデルが二択の問いに答えるふるまいで選べるか。

仮説（exp.yaml、#1173、issue #1174）: ontology.v_rely(task_performance, [midpoint_membership, syntax.concept_expression, syntax.extends])。
  #1159・#1172 で、同じ組に対して、一語の読みは鎖、重心と近傍の読みは状態と、逆の置き場を出した。
  置き場の規則と合う読み方を選ぶのは循環になるので、モデル自身の答え（ふるまい）で読み方を選べるかを見る。

読みの意味（#1145・#1148・#1153）: 組 (a, b) の中点が、共通の上位 G の兄弟たちの区画に落ちれば「状態」、外に落ちれば「鎖」
  （a と b は兄弟たちから離れた小さなまとまりを作り、中間の上位を一段足す置き場が合う）。
  そこで、鎖の読みは「a と b は、G のほかの兄弟よりも互いに近い」というふるまいを予言する。向きは事前に決める（鎖 ↔ まとまりが強い）。

手順:
  体系: #1148 の結果ファイルの rev を git archive で写し、型検査の build で節点を読む（#1162 以降と同じ）。display を持つ節点を語彙とする。
  組: #1159 の geo_region_place_across_readouts.json の 411 組。読みの列 6 つ（word・genus・neighbors × M1・M2）の多い方の読みを y とする。
  問い（チャットの雛形は使わない。日本語。モデルは #1145 と同じ M1 = Qwen2.5-1.5B-Instruct float32、M2 = Qwen3-4B bfloat16、ローカルのキャッシュ）:
    「「{x}」に意味が近いのはどちらですか。\n1: {u}\n2: {v}\n答え（1か2）:」
    次のトークンの対数確率で、「1」と「2」の重みを読む（「1」と「 1」がそれぞれ一つのトークンなら logsumexp でまとめる。「2」も同じ）。
    選択肢の順の偏りを消すため、(u, v) と (v, u) の二通りを問い、選択肢 w の重み = 二通りでの w の側の重みの平均とする。
  組ごとの問いの束（seed 0 の random.Random で事前に引く）:
    錨 x ∈ {a, b}、相手 = もう一方（b か a）。
    兄弟 s: G（a と b の共通の extends）を extends に持つ節点から a・b を除き、4 つを引く（4 つに満たなければ全部）。錨ごとに引き直す。
    対照 z: G を extends に持たず、G でも a・b でもない節点から 1 つを引く（錨ごと）。
    兄弟の差 = 相手の重み - s の重み。組のまとまり m = 錨 2 つ × 兄弟の差の平均。
    対照の差 = 相手の重み - z の重み。
  前提の検査（モデルごと。結果を見る前に決める）: 対照の差 > 0 の割合（411 組 × 錨 2 つ）が 0.6 以上なら、そのモデルの答えは使える。
    使えないモデルは判定から外す（問いがモデルにとって雑音であるため）。
  統計: 使えるモデル t と読み方 r ∈ {word, genus, neighbors} ごとに、m で列 r_t の y（鎖 = 1）を分ける AUC（同点 0.5）と、
    並べ替えの p（y を 10000 回並べ替え、seed 0、片側: AUC が観察以上になる割合）。モデルの答えはそのモデルの読みとだけ比べる。
  記録: モデルごとの前提の割合、m の平均、読み方ごとの AUC と p、列ごとの鎖の数、組ごとの m と 6 列の y。
    参考（判定の外）: 列ごとに割合 0.8 以上の組だけで同じ AUC。
判定（事前に決める。三つの読み方を試すので、有意の閾を 0.05 / 3 にする）:
  使えるモデルが一つもなければ mixed。
  ある読み方 r が、使えるモデルのすべてで AUC ≥ 0.6 かつ p ≤ 0.0167、かつ同じモデルのほかの読み方の AUC を 0.05 以上上回るなら支持（r を選べる）。
  使えるモデルのすべてで、どの読み方も AUC < 0.55 か p > 0.2 なら反証（どの読み方も答えに沿わない）。
  そのほかは mixed。

開示（結果を見る前に分かっていること）:
  - 読みの列は #1159 で見てある（T での鎖の割合: 一語 0.660、重心 0.434、近傍 0.340）。m は、まだ一つも測っていない。
  - 速さを見るため、組と関係のない一つの問い（「走る」「歩く」「食べる」）を 16 本並べて、二つのモデルを一度ずつ通した（M1 で 16 本 4.2 秒、M2 で 2.3 秒）。答えの中身は見ていない。
  - 組は独立でない（同じ動詞が多くの組に出る）。並べ替えの p は小さく出やすい。
  - 問いは「意味が近いのはどちらか」で、区画（中点の落ち場所）を直に問うてはいない。まとまりの強さが、中点が兄弟の外に落ちることの代わりになるという前提を置く。
  - 兄弟 4 つと対照 1 つは引いたもので、組ごとの m は引き方に揺れる。
  - 閾 0.6（前提）・0.6・0.05・0.0167・0.55・0.2 は手で置いた。
  - 途中保存: モデルごとの問いの重みを results の partial に .npy で保存し、再開のときはそれを読む。
使い方:
  python exp/experiments/geo_readout_by_answer_effect.py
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
OUT = RES / "geo_readout_by_answer_effect.json"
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
TEMPLATE = "「{x}」に意味が近いのはどちらですか。\n1: {u}\n2: {v}\n答え（1か2）:"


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


def label_ids(tok, d):
    out = []
    for s in (d, " " + d):
        ids = tok(s, add_special_tokens=False)["input_ids"]
        if len(ids) == 1 and ids[0] not in out:
            out.append(ids[0])
    assert out, d
    return out


def score(name, dtype, prompts, partial):
    if partial.exists():
        X = np.load(partial, allow_pickle=False)
        assert X.shape == (len(prompts), 2)
        return X
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    model.eval()
    i1, i2 = label_ids(tok, "1"), label_ids(tok, "2")
    rows = []
    with torch.no_grad():
        for s in range(0, len(prompts), BATCH):
            b = tok(prompts[s:s + BATCH], return_tensors="pt", padding=True, add_special_tokens=False)
            lp = torch.log_softmax(model(**b).logits[:, -1].float(), dim=-1)
            rows.append(torch.stack([torch.logsumexp(lp[:, i1], -1), torch.logsumexp(lp[:, i2], -1)], 1).numpy())
            if (s // BATCH) % 50 == 0:
                print(name, s, len(prompts), flush=True)
    X = np.concatenate(rows)
    np.save(partial, X, allow_pickle=False)
    return X


def main():
    assert not OUT.exists(), f"{OUT.name} はもう記録してある（走らせ直さない）"
    rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    across = json.loads(ACROSS.read_text(encoding="utf-8"))["rows"]["pairs 組"]
    grev = json.loads(GENUS.read_text(encoding="utf-8"))["rev"]
    tree = Path(tempfile.mkdtemp(prefix="rae_"))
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
    prompts = []
    index = []
    for it, (k, x, mate, ss, z) in enumerate(items):
        for kind, o in [("sib", s) for s in ss] + [("far", z)]:
            for u, v, side in ((mate, o, 0), (o, mate, 1)):
                prompts.append(TEMPLATE.format(x=N[x]["display"], u=N[u]["display"], v=N[v]["display"]))
                index.append((it, kind, side))
    s = {"n_pairs": len(keys), "n_items": len(items), "n_prompts": len(prompts)}
    per = {k: {"y": {c: across[k][c][0] for c in across[k]}} for k in keys}
    res = {}
    usable = []
    for tag, name, dtype in MODELS:
        X = score(name, dtype, prompts, RES / f"geo_readout_by_answer_effect_{tag}.partial.npy")
        acc = {}
        for (it, kind, side), (l1, l2) in zip(index, X.tolist()):
            mate_w, other_w = (l1, l2) if side == 0 else (l2, l1)
            acc.setdefault((it, kind), []).append(mate_w - other_w)
        sib_d = {}
        far_pos = []
        for (it, kind), ds in acc.items():
            k = items[it][0]
            if kind == "sib":
                sib_d.setdefault(k, []).append(float(np.mean(ds)))
            else:
                far_pos.append(1 if float(np.mean(ds)) > 0 else 0)
        m = [float(np.mean(sib_d[k])) for k in keys]
        pre = sum(far_pos) / len(far_pos)
        s[f"pre_{tag}"] = pre
        s[f"m_mean_{tag}"] = float(np.mean(m))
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
