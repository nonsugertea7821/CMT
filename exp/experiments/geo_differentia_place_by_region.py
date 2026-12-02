"""h_differentia_place_by_region を確かめる: 種差の置き場（動詞の状態か、上位の鎖か）は、モデルの区画との合い方で決まるか。

仮説（exp.yaml、b15293b）: v_depend(syntax.identifier, [midpoint_membership, syntax.holds, syntax.extends])。
  読み: 式だけでは置き場が二通りに書ける組（#1122）について、モデルの中で二語の中点がどの区画に落ちるかで、
  置き場を選べる。選べるとは、測りが組ごとに置き場を分け、その分け方がモデルを替えても再現すること。

組（事前に決める）:
  #1138 の結果（exp/experiments/results/sys_differentia_pairs_written.json、main にある）の「同時の衝突」の 411 組。
  二つの持ち手の状態の欄を同時に外すと、その二つだけが衝突する組（状態を外すと名前でしか分かれない兄弟）。
  登録の前に数えて、411 組のうち 408 組は二つとも ontology.occurrent を上位に持ち、3 組は syntax.v_refer を上位に持つ。
手順:
  main の体系の写し（git archive）で型検査を組み、T.N の節点（799、どれも display を持つ）を語彙とする。
  語の表し: 文字列「<display>」を通し、層 L の隠れ状態を display のトークン位置で平均する（#cross_genus_midpoint と同じ）。
    同じ display の節点は同じ表しを使う。語彙の全節点の平均を引き（中心化）、余弦で近さを測る。
  モデルと層（事前に決める）:
    M1 = Qwen/Qwen2.5-1.5B-Instruct、float32、層 8（28 層のおよそ 3 割。これまでの中点の実験と同じ）。
    M2 = Qwen/Qwen3-4B、bfloat16 で読み float32 に直して測る、層 12（36 層のおよそ 3 割）。
    どちらもローカルのキャッシュから読む（HF_HUB_OFFLINE=1）。チャットの雛形は使わない。
  組 (a, b) ごとの置き場の読み:
    中点 (a+b)/2 に最も近い節点 c を、a と b を除いた語彙から選ぶ。
    c の extends が a と b の共通の上位と同じなら「状態」（二語は上位の兄弟たちの区画にいる。種差は状態に置けばよい）、
    そうでなければ「鎖」（二語の区画は兄弟たちの外にある。中間の上位を一段足す置き場が合う）。
  集計: モデルごとに、「鎖」の割合。二つのモデルの読みの一致率と Cohen の kappa。
    並べ替えの p: M2 の読みを組の間で 10000 回並べ替え（seed 0）、kappa が観察以上になる割合。
判定（事前に決める）:
  どちらかのモデルで、読みがすべて同じ（すべて状態、またはすべて鎖）なら反証（区画の測りが組の間で置き場を選び分けない）。
  そうでなく、kappa ≥ 0.4 かつ p ≤ 0.05 なら支持（区画による置き場の選び分けが、モデルを替えても再現する）。
  それ以外は反証（選び分けはあるが、モデルに依って変わる）。

開示（結果を見る前に分かっていること）:
  - 組は独立でない。411 組は、ontology.occurrent の子のうち状態を持つ約 30 の動詞から作った組がほとんどで、同じ動詞が多くの組に出る。
    並べ替えの p は組を独立とみなしているので、小さく出やすい。動詞ごとの並べ替えはしない。
  - 「状態」の読みは、上位の子の数（occurrent の子は 57）に左右される。語彙 797 のうち兄弟は 1 割に満たないので、
    「鎖」に偏る見込みが高い。偏り自体は判定に使わず、一致（kappa）で見る。
  - display は日本語の動詞の句（例: 採用する、答える）で、文脈なしで通す。多義はそのまま。
  - この実験は「選び分けが再現するか」までを見る。選んだ置き場で体系を書き直したときに識別子がよくなるかは見ない。
  - 途中保存: モデルごとの表し（中心化の前）を results の partial に .npy で保存し、再開のときはそれを読む。
使い方:
  python exp/experiments/geo_differentia_place_by_region.py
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
OUT = RES / "geo_differentia_place_by_region.json"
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


def main():
    assert not OUT.exists(), f"{OUT.name} はもう記録してある（走らせ直さない）"
    rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    tree = Path(tempfile.mkdtemp(prefix="dpr_"))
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

    reads, chain_rate, detail = {}, {}, {}
    for tag, name, dtype, layer in MODELS:
        W = embed(name, dtype, layer, words, RES / f"geo_differentia_place_by_region_{tag}.partial.npy")
        X = np.stack([W[wi[N[q]["display"]]] for q in nodes])
        X = X - X.mean(0, keepdims=True)
        X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
        r = []
        for a, b in pairs:
            m = (X[ni[a]] + X[ni[b]]) / 2
            s = X @ m
            s[ni[a]] = s[ni[b]] = -2
            c = nodes[int(s.argmax())]
            chain = 0 if N[c].get("extends") == N[a].get("extends") else 1
            r.append(chain)
            detail.setdefault(f"{a} + {b}", {})[tag] = {"nearest": c, "chain": chain}
        reads[tag] = r
        chain_rate[tag] = sum(r) / len(r)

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
    if one_sided:
        verdict = "refute"
    elif k is not None and k >= KAPPA and p is not None and p <= ALPHA:
        verdict = "support"
    else:
        verdict = "refute"
    s = {"base_errors": base_errors, "n_vocab": len(nodes), "n_pairs": len(pairs),
         "chain_rate_M1": chain_rate["M1"], "chain_rate_M2": chain_rate["M2"],
         "agree": agree, "kappa": k, "perm_p": p, "one_sided": int(one_sided),
         "verdict_support": 1 if verdict == "support" else 0}
    rows = {"summary 要約": s, "verdict 判定": verdict, "pairs 組": detail,
            "errors 誤り": {"list": [str(e) for e in tc.errors][:50]}}
    OUT.write_text(json.dumps({"rev": rev, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(s, ensure_ascii=False))


if __name__ == "__main__":
    main()
