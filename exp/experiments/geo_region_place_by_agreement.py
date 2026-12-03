"""h_region_place_by_agreement を確かめる: 区画で置き場を決められるのは、二つのモデルでともに揺れない組に限られるか。

仮説（exp.yaml、#1149、issue #1150）: v_depend(syntax.identifier, [midpoint_membership, syntax.extends, model])。
  読み: 語彙を替えても読みが揺れない組では、二つのモデルの読みがよく合う。そうした組が十分あれば、その組の置き場は区画で決められる。

手順（モデルは走らせない。記録済みの結果を読むだけ）:
  読み方は二つ。どちらも 411 組・二つのモデル（M1 = Qwen2.5-1.5B-Instruct、M2 = Qwen3-4B）・語彙の半分 20 通り。
    word: #1145 の geo_region_place_by_vocabulary.json（最も近い一語の読み。組ごと・モデルごとの sub_chain、分母 20）。
    genus: #1148 の geo_region_place_by_genus.json（上位の重心の読み。sub_chain、分母 sub_read）。
  組ごと・モデルごとに、多い方の読み（「鎖」が半分を超えれば 1）と、その割合 s を出す。s ≥ 0.8 を揺れないとする（#1145・#1148 と同じ閾）。
  S = 両方のモデルで揺れない組、U = それ以外。読み方ごとに:
    |S|、S での二つのモデルの多い方の読みの一致率と kappa、並べ替えの p（10000 回、seed 0）、U での一致率と kappa（記録のみ）、
    S の「鎖」の割合（モデルごと）。
判定（事前に決める）:
  両方の読み方で |S| ≥ 123（411 の 3 割）かつ kappa_S ≥ 0.8 かつ p ≤ 0.05 なら支持
    （揺れない組は十分あり、そこでは二つのモデルがよく合う。その組の置き場は区画で決められる）。
  両方の読み方で kappa_S < 0.6、またはどちらの読み方でも |S| < 41（1 割）なら反証。
  そのほかは mixed。
  ただし、どちらかの読み方で S の読みが偏り切る（どちらかのモデルで「鎖」の割合が 0.95 以上か 0.05 以下）なら、支持にせず mixed とする。

開示（結果を見る前に分かっていること）:
  - 揺れる組の多い方の読みは、それぞれのモデルの中で偶然に近い。U の kappa が低く出るのは仕組みから当たり前で、
    S と U の差そのものは何も示さない。だから判定は S の大きさと S の kappa の高さだけで決め、U は記録だけにする。
  - #1145 で揺れる組は 0.506・0.445、#1148 で 0.341・0.350 だった。両方のモデルで揺れない組の数はまだ数えていない。
  - 0.8・0.6・3 割・1 割の閾は手で置いた。
使い方:
  python exp/experiments/geo_region_place_by_agreement.py
"""
import json
import random
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "exp/experiments/results"
OUT = RES / "geo_region_place_by_agreement.json"
SRC = {"word": "geo_region_place_by_vocabulary.json", "genus": "geo_region_place_by_genus.json"}
STABLE = 0.8
BIG = 123
SMALL = 41
HIGH = 0.8
LOW = 0.6
ALPHA = 0.05
PERMS = 10000


def kappa(x, y):
    n = len(x)
    if n == 0:
        return None
    po = sum(1 for a, b in zip(x, y) if a == b) / n
    px, py = sum(x) / n, sum(y) / n
    pe = px * py + (1 - px) * (1 - py)
    return (po - pe) / (1 - pe) if pe < 1 else None


def perm_p(x, y, k):
    if k is None:
        return None
    rng = random.Random(0)
    yy = list(y)
    ge = 0
    for _ in range(PERMS):
        rng.shuffle(yy)
        kk = kappa(x, yy)
        if kk is not None and kk >= k - 1e-12:
            ge += 1
    return ge / PERMS


def main():
    assert not OUT.exists(), f"{OUT.name} はもう記録してある（走らせ直さない）"
    rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    s, per = {}, {}
    for tag, f in SRC.items():
        pairs = json.loads((RES / f).read_text(encoding="utf-8"))["rows"]["pairs 組"]
        S, U = [], []
        for key, d in pairs.items():
            rec = {}
            for m in ("M1", "M2"):
                n = d[m].get("sub_read", 20)
                ch = d[m]["sub_chain"]
                rec[m] = (1 if ch * 2 > n else 0, max(ch, n - ch) / n if n else 0.0)
            (S if rec["M1"][1] >= STABLE and rec["M2"][1] >= STABLE else U).append(rec)
            per.setdefault(key, {})[tag] = {m: {"major": rec[m][0], "share": rec[m][1]} for m in rec}
        xs, ys = [r["M1"][0] for r in S], [r["M2"][0] for r in S]
        xu, yu = [r["M1"][0] for r in U], [r["M2"][0] for r in U]
        kS = kappa(xs, ys)
        s[f"n_S_{tag}"] = len(S)
        s[f"agree_S_{tag}"] = sum(1 for a, b in zip(xs, ys) if a == b) / len(S) if S else None
        s[f"kappa_S_{tag}"] = kS
        s[f"p_S_{tag}"] = perm_p(xs, ys, kS)
        s[f"chain_S_M1_{tag}"] = sum(xs) / len(xs) if xs else None
        s[f"chain_S_M2_{tag}"] = sum(ys) / len(ys) if ys else None
        s[f"agree_U_{tag}"] = sum(1 for a, b in zip(xu, yu) if a == b) / len(U) if U else None
        s[f"kappa_U_{tag}"] = kappa(xu, yu)
    tags = list(SRC)
    lop = any(c is not None and (c >= 0.95 or c <= 0.05) for t in tags for c in (s[f"chain_S_M1_{t}"], s[f"chain_S_M2_{t}"]))
    sup = all(s[f"n_S_{t}"] >= BIG and s[f"kappa_S_{t}"] is not None and s[f"kappa_S_{t}"] >= HIGH
              and s[f"p_S_{t}"] is not None and s[f"p_S_{t}"] <= ALPHA for t in tags)
    ref = all(s[f"kappa_S_{t}"] is None or s[f"kappa_S_{t}"] < LOW for t in tags) or all(s[f"n_S_{t}"] < SMALL for t in tags)
    if ref:
        verdict = "refute"
    elif sup and not lop:
        verdict = "support"
    else:
        verdict = "mixed"
    s["lopsided"] = int(lop)
    s["verdict_support"] = {"support": 1, "refute": 0}.get(verdict)
    rows = {"summary 要約": s, "verdict 判定": verdict, "pairs 組": per}
    OUT.write_text(json.dumps({"rev": rev, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(s, ensure_ascii=False))


if __name__ == "__main__":
    main()
