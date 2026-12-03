"""h_region_place_across_readouts を確かめる: 語彙にも、二つのモデルにも、三つの読み方にも揺れない組が十分あり、そこで読みが合うか。

仮説（exp.yaml、#1157、issue #1158）: v_depend(syntax.identifier, [midpoint_membership, model, syntax.concept_expression, syntax.extends])。

手順（モデルは走らせない。記録済みの結果を読むだけ）:
  読み方は三つ。どれも 411 組・二つのモデル（M1 = Qwen2.5-1.5B-Instruct、M2 = Qwen3-4B）・語彙の半分 20 通り。
    word: #1145 geo_region_place_by_vocabulary.json（一語の最寄り。sub_chain、分母 20）。
    genus: #1148 geo_region_place_by_genus.json（上位の重心。sub_chain、分母 sub_read）。
    neighbors: #1153 geo_region_place_by_neighbors.json（近傍 15 の多数決。sub_chain、分母 sub_read）。
  組ごとに 6 列（3 読み方 × 2 モデル）それぞれで、多い方の読み（sub_chain*2 > 分母 なら鎖 = 1）と、その割合 s を出す。
  T = 6 列すべてで s ≥ 0.8 の組（語彙に揺れない組。#1152 と同じ閾）。
  C = T のうち、6 列の多い方の読みがすべて同じ組（読み方にもモデルにも揺れない組）。
  一致率 = |C| / |T|。偶然の基準: 列ごとに T の中で組を並べ替えて（10000 回、seed 0）同じ一致率を出し、p = 実際以上の割合。
  記録: |T|、|C|、一致率、p、C の鎖の割合、列ごとの T での鎖の割合、読み方の対ごとの T での一致率。
判定（事前に決める）:
  |C| ≥ 41（411 の 1 割）かつ 一致率 ≥ 0.8 かつ p ≤ 0.05 なら支持。
  |C| < 41、または 一致率 < 0.5 なら反証。
  そのほかは mixed。
  C の読みが偏り切る（鎖の割合が 0.95 以上か 0.05 以下）なら、反証でない限り mixed とする（記録した読みの寄り方から、偏った組だけが残りうるため）。

開示（結果を見る前に分かっていること）:
  - #1156 で、一語の読みで両モデルに揺れない 152 組は、近傍の読みと 0.454 しか合わなかった。読み方をまたぐ一致は低いと見込まれる。
  - 一語の読みは鎖に寄り（V_all で 0.73）、近傍の読みは状態に寄る（0.39・0.30）。両方で揺れない組は、二つの寄り方の重なりに限られる。
  - |T| も |C| もまだ数えていない。閾 41・0.8・0.5 は手で置いた。
使い方:
  python exp/experiments/geo_region_place_across_readouts.py
"""
import json
import random
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "exp/experiments/results"
OUT = RES / "geo_region_place_across_readouts.json"
SRC = {"word": "geo_region_place_by_vocabulary.json", "genus": "geo_region_place_by_genus.json",
       "neighbors": "geo_region_place_by_neighbors.json"}
SUBS = 20
STABLE = 0.8
BIG = 41
HIGH = 0.8
LOW = 0.5
ALPHA = 0.05
PERMS = 10000


def main():
    assert not OUT.exists(), f"{OUT.name} はもう記録してある（走らせ直さない）"
    rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    data = {r: json.loads((RES / f).read_text(encoding="utf-8"))["rows"]["pairs 組"] for r, f in SRC.items()}
    pairs = sorted(set.intersection(*(set(d) for d in data.values())))
    cols = [(r, t) for r in SRC for t in ("M1", "M2")]
    maj, share = {}, {}
    for k in pairs:
        for r, t in cols:
            e = data[r][k][t]
            n = e.get("sub_read", SUBS)
            ch = e["sub_chain"]
            maj[k, r, t] = 1 if ch * 2 > n else 0
            share[k, r, t] = max(ch, n - ch) / n if n else 0.0
    T = [k for k in pairs if all(share[k, r, t] >= STABLE for r, t in cols)]

    def agree(table):
        return sum(1 for row in table if len(set(row)) == 1) / len(table) if table else None

    table = [[maj[k, r, t] for r, t in cols] for k in T]
    a = agree(table)
    C = [k for k, row in zip(T, table) if len(set(row)) == 1]
    p = None
    if T:
        rng = random.Random(0)
        colv = [[row[j] for row in table] for j in range(len(cols))]
        ge = 0
        for _ in range(PERMS):
            sh = []
            for v in colv:
                v = list(v)
                rng.shuffle(v)
                sh.append(v)
            if agree([list(x) for x in zip(*sh)]) >= a - 1e-12:
                ge += 1
        p = ge / PERMS
    s = {"n_pairs": len(pairs), "n_T": len(T), "n_C": len(C), "agree_T": a, "perm_p": p,
         "chain_C": (sum(maj[k, "word", "M1"] for k in C) / len(C)) if C else None}
    for r, t in cols:
        s[f"chain_T_{r}_{t}"] = (sum(maj[k, r, t] for k in T) / len(T)) if T else None
    rs = list(SRC)
    for i in range(len(rs)):
        for j in range(i + 1, len(rs)):
            x, y = rs[i], rs[j]
            s[f"agree_T_{x}_{y}"] = (sum(1 for k in T for t in ("M1", "M2") if maj[k, x, t] == maj[k, y, t]) / (2 * len(T))) if T else None
    lop = s["chain_C"] is not None and (s["chain_C"] >= 0.95 or s["chain_C"] <= 0.05)
    s["lopsided"] = int(lop)
    refute = len(C) < BIG or a is None or a < LOW
    if refute:
        verdict = "refute"
    elif lop:
        verdict = "mixed"
    elif a >= HIGH and p is not None and p <= ALPHA:
        verdict = "support"
    else:
        verdict = "mixed"
    s["verdict_support"] = {"support": 1, "refute": 0}.get(verdict)
    rows = {"summary 要約": s, "verdict 判定": verdict,
            "pairs 組": {k: {f"{r}_{t}": [maj[k, r, t], share[k, r, t]] for r, t in cols} for k in pairs}}
    OUT.write_text(json.dumps({"rev": rev, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(s, ensure_ascii=False))


if __name__ == "__main__":
    main()
