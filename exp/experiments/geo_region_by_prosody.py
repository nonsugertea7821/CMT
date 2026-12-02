"""h_prosody_anchors_region を確かめる: 表示語を句の切れ目で区切って入れると、中点が成員に落ちる度合いは上がるか。

仮説（exp.yaml）: v_raise(prosodic_phrase, midpoint_membership)。
  読み（利用者の示唆、Saffran の統計的な語の切り出しから）: 人は音の流れの区切り（句の切れ目）を足場に語のまとまりを掴む。
  モデルに句の切れ目を示すと、それが足場になり、まわりの式が示す区画への落ち方が上がる。
  #960（h_region_by_expression、支持）と同じ物差しで、入れ方だけを変える。

手順（#960 の geo_region_by_expression と同じ。違うのは、入れる文字列だけ）:
  モデル Qwen/Qwen2.5-1.5B-Instruct（ローカルのキャッシュ、float32、CPU、学習しない。重みはダウンロードしない）。
  層 8・14・20、判定は層 8。概念・上位概念の群（4 つ以上）・式の特徴・中点の位置の得点・統計量 T・帰無は #960 の関数をそのまま読み込む。
  句の切れ目（書き言葉での代わり）: 表示語の中で、助詞 の・で・を・に・が・と・は・へ・も の直後に、
    漢字かカタカナが続くところに「、」を一つ入れる（正規表現 BOUND）。助詞の前の字が空白か「、」なら入れない。
  条件（どれも「を前に置く。読みは「の後ろのすべてのトークン位置の平均）:
    word  表示語 w をそのまま（#960 と同じ。再現の確かめ）。
    pros  w に句の切れ目の「、」を入れたもの。
    rand  w に、pros と同じ数の「、」を、句の切れ目でない字の間にでたらめに入れたもの（対照: 「、」の数を合わせ、置く場所だけを変える）。
          場所は、表示語を並べた順に numpy の default_rng(0) で選ぶ。切れ目でない間が足りなければ、ある分だけ入れる。
  比べ: D = T(pros) − T(word)、D_rand = T(pros) − T(rand)。
  D の帰無: 群ごとに、二つの条件のラベルを入れ替える（群の組の pct の差の符号を反転する）。2000 回、numpy の default_rng(0)。p = D_null ≥ D の割合。
  各条件の T の帰無（概念と特徴の対応を群の中で入れ替える、2000 回、default_rng(0)）も記録する。
  記録だけ: 切れ目が入った概念の数、例（先頭 20）。
判定（事前に決める。層 8 だけで）:
  支持: D ≥ 0.03 かつ p ≤ 0.05、かつ D_rand ≥ 0.03 かつ p_rand ≤ 0.05。
  反証: どちらも満たさない。
  mixed: 片方だけ満たす（たとえば「、」を足すだけで上がり、置く場所は効かない）。

開示（結果を見る前に分かっていること）:
  - 書き言葉の「、」は、韻律（音の区切り）の粗い代わりでしかない。音声は使わない。h_ja_text_needs_prosody（数え方を先に決めることを求める）にも関わる。
  - 区切りの規則は粗い。登録の前に、体系の表示語で数えた: 概念 763 のうち 437 で表示語が変わる。
    誤った区切りもある（例: 「自然言語へで書かれる情報」→「自然言語へで、書かれる情報」は正しいが、複合語の中の「の」も区切る）。
  - 表示語が変わらない概念は、word と pros で同じベクトルになる。D はその分だけ薄まる。
  - 群の大きさは偏る（ontology.quality が組の大半）。D の帰無は群を単位に符号を入れ替えるので、実効の数は群の数（40 余り）で、大きい群に重い。
  - 表示語が同じ概念は同じベクトルになる（#960 と同じ）。
使い方:
  python exp/experiments/geo_region_by_prosody.py
"""
import importlib.util
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "exp/experiments/results/geo_region_by_prosody.json"
CONDS = ("word", "pros", "rand")
N_NULL = 2000
BOUND = re.compile(r'(?<=[^\s、])([のでをにがとはへも])(?=[一-鿿゠-ヿ])')


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def variants(words):
    rng = np.random.default_rng(0)
    out = {}
    for w in words:
        p = BOUND.sub(r"\1、", w)
        cuts = {m.end() for m in BOUND.finditer(w)}
        slots = [i for i in range(1, len(w)) if i not in cuts]
        k = min(len(cuts), len(slots))
        pick = sorted(rng.choice(slots, size=k, replace=False).tolist()) if k else []
        r = w
        for i in reversed(pick):
            r = r[:i] + "、" + r[i:]
        out[w] = {"word": w, "pros": p, "rand": r}
    return out


def vectors(g1, var):
    tok = g1.AutoTokenizer.from_pretrained(g1.MODEL)
    model = g1.AutoModelForCausalLM.from_pretrained(g1.MODEL, dtype=torch.float32)
    model.eval()
    E = model.get_input_embeddings()
    pre = tok("「", add_special_tokens=False, return_tensors="pt")["input_ids"]
    p = pre.shape[1]
    out = {c: {L: {} for L in g1.LAYERS} for c in CONDS}
    with torch.no_grad():
        for w, vs in var.items():
            for c in CONDS:
                ids = tok("「" + vs[c], add_special_tokens=False, return_tensors="pt")["input_ids"]
                assert ids.shape[1] > p and ids[0, :p].tolist() == pre[0].tolist(), vs[c]
                hs = model(inputs_embeds=E(ids), output_hidden_states=True).hidden_states
                for L in g1.LAYERS:
                    out[c][L][w] = hs[L][0, p:].mean(0).double()
    return out


def pct_sums(g2, groups, tab, S):
    res = {}
    for g in groups:
        T, _ = g2.stat({g: groups[g]}, {g: tab[g]}, {g: S[g]})
        res[g] = (T * len(tab[g]), len(tab[g]))
    return res


def dstat(sums, a, b, gs):
    diff = np.array([sums[a][g][0] - sums[b][g][0] for g in gs])
    tot = sum(sums[a][g][1] for g in gs)
    D = float(diff.sum() / tot)
    rng = np.random.default_rng(0)
    nl = [float((diff * rng.choice([-1.0, 1.0], size=len(gs))).sum() / tot) for _ in range(N_NULL)]
    return D, sum(1 for v in nl if v >= D) / len(nl)


def main():
    assert not OUT.exists(), f"{OUT.name} はもう記録してある（走らせ直さない）"
    g1 = load("geo1", "exp/experiments/geo_axis_readout_midpoint.py")
    g2 = load("geo2", "exp/experiments/geo_region_by_expression.py")
    N = g2.system()
    concepts = sorted(q for q, n in N.items() if isinstance(n, dict)
                      and isinstance(n.get("extends"), str) and isinstance(n.get("display"), str))
    disp = {q: N[q]["display"] for q in concepts}
    feat = {q: g2.features(N, q) for q in concepts}
    groups = {}
    for q in concepts:
        groups.setdefault(N[q]["extends"], []).append(q)
    groups = {g: ms for g, ms in sorted(groups.items()) if len(ms) >= g2.MIN_GROUP}
    SF = g2.simmats(groups, feat)
    var = variants(sorted(set(disp.values())))
    changed = [q for q in concepts if var[disp[q]]["pros"] != disp[q]]
    vec = vectors(g1, var)
    idx = {q: i for i, q in enumerate(concepts)}
    summary = {"n_concepts": len(concepts), "n_groups": len(groups),
               "n_pairs": sum(len(ms) * (len(ms) - 1) // 2 for ms in groups.values()),
               "n_changed": len(changed),
               "n_changed_in_groups": sum(1 for q in changed if N[q]["extends"] in groups)}
    per_group = {}
    for L in g1.LAYERS:
        sums = {}
        for c in CONDS:
            X = torch.stack([vec[c][L][disp[q]] for q in concepts])
            X = X - X.mean(0, keepdim=True)
            tab = g2.nearest_table(groups, X, idx)
            T, per = g2.stat(groups, tab, SF)
            nl = g2.null(groups, tab, SF, 0)
            summary[f"T_{c}_L{L}"] = T
            summary[f"null_mean_{c}_L{L}"] = sum(nl) / len(nl)
            summary[f"p_{c}_L{L}"] = sum(1 for v in nl if v >= T) / len(nl)
            sums[c] = pct_sums(g2, groups, tab, SF)
            per_group.setdefault(f"L{L}", {})[c] = per
        gs = list(groups)
        summary[f"D_L{L}"], summary[f"p_D_L{L}"] = dstat(sums, "pros", "word", gs)
        summary[f"D_rand_L{L}"], summary[f"p_D_rand_L{L}"] = dstat(sums, "pros", "rand", gs)
    J = g1.JUDGE
    a = summary[f"D_L{J}"] >= 0.03 and summary[f"p_D_L{J}"] <= 0.05
    b = summary[f"D_rand_L{J}"] >= 0.03 and summary[f"p_D_rand_L{J}"] <= 0.05
    j = "support" if a and b else ("refute" if not a and not b else "mixed")
    rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    examples = [var[disp[q]] for q in changed[:20]]
    OUT.write_text(json.dumps({"_source": "exp/experiments/geo_region_by_prosody.py", "_commit": rev, "model": g1.MODEL,
                               "summary": summary, "judgment": {"h_prosody_anchors_region": j},
                               "examples": examples, "groups": per_group}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    print(json.dumps({"h_prosody_anchors_region": j}))


if __name__ == "__main__":
    main()
