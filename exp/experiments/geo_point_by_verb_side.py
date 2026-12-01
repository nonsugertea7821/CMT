"""h_identifier_point_by_verb_side（#1008）を確かめる: 動詞の向きだけが違う式は、モデルの点で分かれにくいか。

仮説（exp.yaml）:
  h_identifier_point_by_verb_side: v_rely(syntax.identifier, formula_part_direction)
    読み: 識別子が点で分かれるかは、式の部品が状態に作る向き（ここでは、動詞のどちらの側か）に頼る。
前段: #1006。深い層（16〜28）の最後のトークンで読むと、重なり（余弦 0.999 以上）は一組だけ残った。
  exp.context_depth と exp.distance_to_question。違いは、同じ動詞のどちらの側（from / to）に定義が入るかだけ。

手順:
  文字列・モデルは #1006 と同じ（geo_region_by_depth.render を depth 3 で、760 概念）。
  組の選び方（体系だけから決まる。モデルを見る前に数えた: 向きの組 13、対照の組 356）:
    文字列を語（[\\w.]+）と記号に切り、長さの同じ二つの概念を比べる。
    向きの組 S: 違う位置がすべて from と to の入れ替え。
    対照の組 C: 違う位置がちょうど一つで、それが from / to の入れ替えでない（ほかの名前が一つ違う）。
  読み: 文の最後のトークン、層 28（判定）と層 20（記録だけ）。平均で読む値も記録だけ。
    全 760 概念で平均を引いてから、余弦をとる。
  統計: mean_S − mean_C（組の余弦の平均の差）。帰無は S と C の札を 2000 回並べ替える（default_rng(0)）。
    p = 帰無の差が観測以上になる割合（片側）。
  途中保存: 文ごとのベクトルを results の .partial.pt に貯め、止まったらそこから続ける。
判定（事前に決める。層 28 の最後のトークンで）:
  確かめ: 層 28 の最後のトークンで、context_depth と distance_to_question の余弦が 0.999 以上（#1006 の再現）。
  支持: mean_S > mean_C、かつ p ≤ 0.05（向きだけの違いは、ほかの一か所の違いより点を分けにくい）。
  反証: mean_S ≤ mean_C。
  どちらでもなければ判定なし。
開示:
  - S には動詞そのものの定義の組（v_come_after と v_come_before など、from と to の入れ替え二か所）も入る。
    名詞の組と動詞の組で振る舞いが違うかもしれないので、組ごとの余弦も記録する。
  - C の 356 組には、名前が一つ違うだけで意味の遠い組も近い組も混ざる。対照の平均は、その混ざり方に頼る。
  - 仮説は、#1006 の残りの一組を見てから立てた。その組は S に入る。
使い方:
  python exp/experiments/geo_point_by_verb_side.py
"""
import importlib.util
import json
import re
import subprocess
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "exp/experiments/results/geo_point_by_verb_side.json"
PART = ROOT / "exp/experiments/results/geo_point_by_verb_side.partial.pt"
LAYERS = (20, 28)
JUDGE = 28
SIDE = {"from", "to"}
SEEN = ("exp.context_depth", "exp.distance_to_question")


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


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


def pairs(concepts, text):
    tokens = {q: re.findall(r"[\w.]+|[^\w\s]", text[q]) for q in concepts}
    by_len = {}
    for q in concepts:
        by_len.setdefault(len(tokens[q]), []).append(q)
    S, C = [], []
    for qs in by_len.values():
        for a, b in combinations(qs, 2):
            d = [i for i, (x, y) in enumerate(zip(tokens[a], tokens[b])) if x != y]
            if not d:
                continue
            if all(tokens[a][i] in SIDE and tokens[b][i] in SIDE for i in d):
                S.append((a, b))
            elif len(d) == 1:
                C.append((a, b))
    return S, C


def main():
    assert not OUT.exists(), f"{OUT.name} はもう記録してある（走らせ直さない）"
    dp = load("depth", "exp/experiments/geo_region_by_depth.py")
    g1 = dp.first()
    N = dp.system()
    concepts = sorted(q for q, n in N.items() if isinstance(n, dict)
                      and isinstance(n.get("extends"), str) and isinstance(n.get("display"), str))
    text = {q: dp.render(N, q, 3) for q in concepts}
    S, C = pairs(concepts, text)
    print(len(S), len(C), flush=True)
    vec = vectors(g1, sorted(set(text.values())))
    idx = {q: i for i, q in enumerate(concepts)}
    summary = {"n_concepts": len(concepts), "n_side_pairs": len(S), "n_control_pairs": len(C)}
    per_pair = {}
    for r in ("mean", "last"):
        for L in LAYERS:
            X = torch.stack([vec[text[q]][L][r] for q in concepts])
            X = X - X.mean(0, keepdim=True)
            Xn = torch.nn.functional.normalize(X, dim=1)
            cos = lambda a, b: float(Xn[idx[a]] @ Xn[idx[b]])
            cs = np.array([cos(a, b) for a, b in S])
            cc = np.array([cos(a, b) for a, b in C])
            obs = cs.mean() - cc.mean()
            allv = np.concatenate([cs, cc])
            rng = np.random.default_rng(0)
            hits = 0
            for _ in range(2000):
                pv = rng.permutation(allv)
                hits += (pv[:len(cs)].mean() - pv[len(cs):].mean()) >= obs
            k = f"{r}_L{L}"
            summary[f"mean_side_{k}"] = float(cs.mean())
            summary[f"mean_control_{k}"] = float(cc.mean())
            summary[f"diff_{k}"] = float(obs)
            summary[f"p_{k}"] = hits / 2000
            summary[f"side_rank_{k}"] = float((cc[:, None] < cs[None, :]).mean())
            if r == "last" and L == JUDGE:
                per_pair = {f"{a} / {b}": cos(a, b) for a, b in S}
                summary["seen_cos_last_L28"] = cos(*SEEN)
    summary["reproduced"] = summary["seen_cos_last_L28"] >= 0.999
    k = f"last_L{JUDGE}"
    if summary[f"diff_{k}"] > 0 and summary[f"p_{k}"] <= 0.05:
        verdict = "support"
    elif summary[f"diff_{k}"] <= 0:
        verdict = "refute"
    else:
        verdict = "none"
    rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    OUT.write_text(json.dumps({"_source": "exp/experiments/geo_point_by_verb_side.py", "_commit": rev, "model": g1.MODEL,
                               "rows": {"summary 要約": summary},
                               "judgment": {"h_identifier_point_by_verb_side": verdict},
                               "side_pairs_cos_last_L28": per_pair},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    print(json.dumps(per_pair, ensure_ascii=False))
    print(verdict)


if __name__ == "__main__":
    main()
