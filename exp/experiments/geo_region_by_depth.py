"""h_opaque_region_immune_collision（#972）と h_identifier_unique_by_region（#959）を確かめる: 伏せた式を深く展開しても、区画は式に沿うか。

仮説（exp.yaml）:
  h_opaque_region_immune_collision: v_immune(midpoint_membership, opaque_collision)
    読み: 伏せた式の文が一致する概念（#963 では 759 から 511 通り）を除いても、中点に落ちる成員は式の近い成員に偏る。
  h_identifier_unique_by_region: v_rely(syntax.identifier, midpoint_membership)
    読み: 式を、どの識別子も別の文になるまで展開すると、どの概念もモデルの中で別の点を持ち、そのうえで区画は式に沿う。
前段: #963（h_region_by_opaque_expression 支持、層 8 で T 0.681）。#981 で体系の識別子は式だけで分かれた。#986・#987 で「同じ」を式の類で決めた。

手順（#963 の geo_region_by_opaque_expression と同じ。違うのは、モデルに通す文字列の展開の深さと、重なりを除く集計）:
  モデル・層・語の通し方・群・特徴・統計量 T・帰無（2000 回、default_rng(0)）は #963 と同じ。
  段は三つ（深さ）。段ごとに別に走らせ、結果のファイルを分ける。
    d1: #963 と同じ文字列（節点の名前を、式ごとに X01, X02, ... に伏せる。ontology. と syntax. はそのまま）。
    d2: 伏せる前に、参照先の節点を一段だけ、その式（display と gloss を除く）で置き換える。置き換えた式の中の参照は伏せる。
    d3: 二段まで置き換える。
    登録の時点で体系から数えた文字列の数（760 概念）: d1 513 通り、d2 750 通り、d3 760 通り（重なりなし）。
  集計（段ごと、層 8・14・20、判定は層 8）:
    T, null_mean, p（群のすべての成員で。#963 と同じ）。
    T_dedup, null_mean_dedup, p_dedup: 群の中で、文字列が同じ成員は名前の順で最初の一つだけ残し、残りを除いてから同じ集計をする
      （成員が 4 未満になった群は除く）。
    n_texts, n_concepts, n_groups_dedup。
    n_shared_point: 層 8 で、ほかの概念との余弦が 0.999 以上の概念の数。
    探り: 承認と入金、承認する・入金する の余弦。
判定（事前に決める。層 8 だけで）:
  h_opaque_region_immune_collision: d1 で T_dedup − null_mean_dedup ≥ 0.05 かつ p_dedup ≤ 0.05 なら支持。そうでなければ反証。
  h_identifier_unique_by_region: d3 で n_texts = n_concepts、n_shared_point = 0、T − null_mean ≥ 0.05、p ≤ 0.05 のすべてを満たせば支持。そうでなければ反証。
  d2 は記録だけ（深さとともに T がどう動くか）。
開示（結果を見る前に分かっていること）:
  - 文字列が違えば、モデルの中の点もほぼ必ず違う。だから n_shared_point = 0 は、文字列が違うことからほぼ従う。
    h_identifier_unique_by_region の中身は、点が分かれることより、分かれたうえで区画が式に沿うこと（T）にある。
  - 深く展開すると文字列が長くなり（d3 の中央値 260 字、最長 1014 字）、平均に入る形の記号が増える。T が下がるなら、それも記録する。
  - 判定の特徴（参照先の名前と、その extends）は #963 と同じで、深さで変えない。
  - #963 の結果ファイルは上書きしない。この実験は別の名前で書く。
使い方:
  python exp/experiments/geo_region_by_depth.py d1
  python exp/experiments/geo_region_by_depth.py d2
  python exp/experiments/geo_region_by_depth.py d3
"""
import contextlib
import importlib.util
import io
import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
STAGES = {"d1": 1, "d2": 2, "d3": 3}
DROP = ("extends", "display", "gloss")
MIN_GROUP = 4
N_NULL = 2000
KEEP = ("ontology.", "syntax.")
PROBE = [("subj.approval", "subj.payment"), ("subj.v_approve", "subj.v_pay")]


def first():
    spec = importlib.util.spec_from_file_location("geo1", ROOT / "exp/experiments/geo_axis_readout_midpoint.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def system():
    sys.path[:0] = [str(ROOT / "cscl/bootstrap/type_checker")]
    with contextlib.redirect_stdout(io.StringIO()):
        import type_checker as tc
        T, _, _ = tc.build()
    return T.N


def features(N, q):
    out = set()

    def walk(path, x):
        if isinstance(x, dict):
            for k, v in x.items():
                walk(f"{path}.{k}" if path else k, v)
        elif isinstance(x, list):
            for v in x:
                walk(path, v)
        elif isinstance(x, str) and x in N:
            out.add((path, x))
            e = N[x].get("extends") if isinstance(N[x], dict) else None
            out.add((path, f"<{json.dumps(e, ensure_ascii=False, sort_keys=True)}>"))
        else:
            out.add((path, json.dumps(x, ensure_ascii=False)))

    walk("", {k: v for k, v in N[q].items() if k not in DROP})
    return frozenset(out)


def render(N, q, depth):
    code = {}

    def r(x, d):
        if isinstance(x, dict):
            return "{" + ", ".join(f"{k}: {r(v, d)}" for k, v in x.items()) + "}"
        if isinstance(x, list):
            return "[" + ", ".join(r(v, d) for v in x) + "]"
        if isinstance(x, str) and x in N and not x.startswith(KEEP):
            if d > 1:
                return r({k: v for k, v in N[x].items() if k not in ("display", "gloss")}, d - 1)
            code.setdefault(x, f"X{len(code) + 1:02d}")
            return code[x]
        return str(x)

    return r({k: v for k, v in N[q].items() if k not in ("display", "gloss")}, depth)


def dedup(groups, text):
    out = {}
    for g, ms in groups.items():
        seen, keep = set(), []
        for q in sorted(ms):
            if text[q] not in seen:
                seen.add(text[q])
                keep.append(q)
        if len(keep) >= MIN_GROUP:
            out[g] = keep
    return out


def jac(a, b):
    u = a | b
    return len(a & b) / len(u) if u else 0.0


def bigrams(s):
    return frozenset(s[i:i + 2] for i in range(len(s) - 1)) or frozenset([s])


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def nearest_table(groups, X, idx):
    tab = {}
    for g, ms in groups.items():
        V = X[[idx[q] for q in ms]]
        V = torch.nn.functional.normalize(V, dim=1)
        rows = []
        for i, j in itertools.combinations(range(len(ms)), 2):
            m = (V[i] + V[j]) / 2
            sims = V @ m
            sims[i] = sims[j] = -2
            rows.append((i, j, int(sims.argmax())))
        tab[g] = rows
    return tab


def simmats(groups, feat):
    return {g: np.array([[jac(feat[a], feat[b]) for b in ms] for a in ms]) for g, ms in groups.items()}


def stat(groups, tab, S, perm=None):
    per, tot, cnt = {}, 0.0, 0
    for g, ms in groups.items():
        M = S[g] if perm is None else S[g][np.ix_(perm[g], perm[g])]
        n = len(ms)
        I, J, C = (np.array(x) for x in zip(*tab[g]))
        s = np.minimum(M[:, I], M[:, J]).T
        sc = s[np.arange(len(C)), C][:, None]
        mask = np.ones_like(s, dtype=bool)
        mask[np.arange(len(I)), I] = False
        mask[np.arange(len(J)), J] = False
        less = ((s < sc) & mask).sum(1)
        eq = ((s == sc) & mask).sum(1) - 1
        pct = (less + eq / 2) / (n - 3)
        per[g] = float(pct.mean())
        tot += float(pct.sum())
        cnt += len(pct)
    return tot / cnt, per


def null(groups, tab, S, seed):
    rng = np.random.default_rng(seed)
    return [stat(groups, tab, S, {g: rng.permutation(len(ms)) for g, ms in groups.items()})[0] for _ in range(N_NULL)]


def spearman(xs, ys):
    rx, ry = ranks(xs), ranks(ys)
    n = len(xs)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else 0.0


def measure(groups, X, idx, feat):
    tab = nearest_table(groups, X, idx)
    SF = simmats(groups, feat)
    T, per = stat(groups, tab, SF)
    nl = null(groups, tab, SF, 0)
    return T, sum(nl) / len(nl), sum(1 for v in nl if v >= T) / len(nl), per


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    assert stage in STAGES, f"段は {list(STAGES)} のどれか"
    out = ROOT / f"exp/experiments/results/geo_region_by_depth_{stage}.json"
    assert not out.exists(), f"{out.name} はもう記録してある（走らせ直さない）"
    N = system()
    g1 = first()
    concepts = sorted(q for q, n in N.items() if isinstance(n, dict)
                      and isinstance(n.get("extends"), str) and isinstance(n.get("display"), str))
    text = {q: render(N, q, STAGES[stage]) for q in concepts}
    feat = {q: features(N, q) for q in concepts}
    groups = {}
    for q in concepts:
        groups.setdefault(N[q]["extends"], []).append(q)
    groups = {g: ms for g, ms in sorted(groups.items()) if len(ms) >= MIN_GROUP}
    gd = dedup(groups, text)
    words = sorted(set(text.values()))
    vec = g1.vectors(words)
    idx = {q: i for i, q in enumerate(concepts)}
    summary = {"n_concepts": len(concepts), "n_texts": len(words), "n_groups": len(groups), "n_groups_dedup": len(gd),
               "len_median": sorted(len(w) for w in words)[len(words) // 2], "len_max": max(len(w) for w in words)}
    per_layer, probe = {}, {}
    for L in g1.LAYERS:
        X = torch.stack([vec[L][text[q]] for q in concepts])
        X = X - X.mean(0, keepdim=True)
        T, nm, p, per = measure(groups, X, idx, feat)
        Td, nmd, pd, perd = measure(gd, X, idx, feat)
        Xn = torch.nn.functional.normalize(X, dim=1)
        S = Xn @ Xn.T
        S.fill_diagonal_(-2)
        summary[f"T_L{L}"], summary[f"null_mean_L{L}"], summary[f"p_L{L}"] = T, nm, p
        summary[f"T_dedup_L{L}"], summary[f"null_mean_dedup_L{L}"], summary[f"p_dedup_L{L}"] = Td, nmd, pd
        summary[f"n_shared_point_L{L}"] = int((S.max(1).values >= 0.999).sum())
        per_layer[L] = {g: {"n": len(groups[g]), "T": per[g], "T_dedup": perd.get(g)} for g in groups}
        probe[L] = {f"{a} / {b}": {"cos": float(Xn[idx[a]] @ Xn[idx[b]]), "same_text": text[a] == text[b]}
                    for a, b in PROBE if a in idx and b in idx}
    J = g1.JUDGE
    summary["gap_L8"] = summary[f"T_L{J}"] - summary[f"null_mean_L{J}"]
    summary["gap_dedup_L8"] = summary[f"T_dedup_L{J}"] - summary[f"null_mean_dedup_L{J}"]
    judgment = {}
    if stage == "d1":
        judgment["h_opaque_region_immune_collision"] = "support" if summary["gap_dedup_L8"] >= 0.05 and summary[f"p_dedup_L{J}"] <= 0.05 else "refute"
    if stage == "d3":
        ok = (summary["n_texts"] == summary["n_concepts"] and summary[f"n_shared_point_L{J}"] == 0
              and summary["gap_L8"] >= 0.05 and summary[f"p_L{J}"] <= 0.05)
        judgment["h_identifier_unique_by_region"] = "support" if ok else "refute"
    rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    rows = {"summary 要約": summary}
    out.write_text(json.dumps({"_source": "exp/experiments/geo_region_by_depth.py", "_commit": rev, "model": g1.MODEL, "stage": stage,
                               "rows": rows, "judgment": judgment,
                               "groups": {f"L{L}": v for L, v in per_layer.items()},
                               "probe": {f"L{L}": v for L, v in probe.items()}},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    print(json.dumps(probe[J], ensure_ascii=False))
    print(json.dumps(judgment))


if __name__ == "__main__":
    main()
