"""h_region_place_split を確かめる: 両モデルで揺れない組は区画の読みで、残りは上位で決まる置き場（鎖）で置くと、
区画だけで置くより、別に測った区画の読みとの合い方が下がらないか。

仮説（exp.yaml、#1154、issue #1155）: v_depend(syntax.identifier, [midpoint_membership, model, lang.placement_by_above])。
  上位で決まる置き場（lang.placement_by_above）は、種差を上位の鎖に置くこと（#1122 の二通りの置き場のうち「鎖」）と読む。

手順（モデルは走らせない。記録済みの結果を読むだけ）:
  置き場を作る読み（fit）: #1145 の geo_region_place_by_vocabulary.json（一語の読み、sub_chain／20）。
  確かめる読み（held-out）: #1153 の geo_region_place_by_neighbors.json（近傍 15 の多数決、置き場を作るのに使っていない読み）。
    モデルごとに、20 通りの半語彙の多い方の読み（sub_chain*2 > sub_read なら鎖 = 1）を正とする。
  S = #1152 と同じ定め（fit の読みで、両方のモデルで多い方の割合が 0.8 以上の組）。U = それ以外。
  置き場（411 組それぞれに 1 つ、鎖 = 1、状態 = 0）:
    R（区画だけ）: fit の 40 個の読み（2 モデル × 20）の多い方。20 対 20 は鎖。
    P（分担）: S では R、U では鎖。
    A（上位だけ）: すべて鎖（記録のみ）。
  合い方: モデルごとに、置き場と held-out の多い方の読みの一致率。U だけの一致率も記録する。
判定（事前に決める）:
  両方のモデルで acc(P) ≥ acc(R) なら支持（分担は区画だけより下がらない）。
  両方のモデルで acc(P) < acc(R) − 0.05 なら反証。
  そのほかは mixed。

開示（結果を見る前に分かっていること）:
  - P と R は S で同じなので、差は U だけから出る。判定は「U で鎖と置くことが、U で区画の多い方の読みに置くことより、別の読みと合うか」と同じ。
  - #1153 の V_all の鎖の割合は 0.394（M1）・0.297（M2）で、近傍の読みは状態に寄る。U を鎖に置く P は、この点で不利になりうる。
  - #1145 の V_all の鎖の割合は 0.732・0.737。fit と held-out で読みの寄り方が違う。
  - 閾 0.05 は手で置いた。held-out は区画の別の読みで、真の置き場ではない。
使い方:
  python exp/experiments/geo_region_place_split.py
"""
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "exp/experiments/results"
OUT = RES / "geo_region_place_split.json"
FIT = RES / "geo_region_place_by_vocabulary.json"
HELD = RES / "geo_region_place_by_neighbors.json"
SUBS = 20
STABLE = 0.8
GAP = 0.05


def main():
    assert not OUT.exists(), f"{OUT.name} はもう記録してある（走らせ直さない）"
    rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    fit = json.loads(FIT.read_text(encoding="utf-8"))["rows"]["pairs 組"]
    held = json.loads(HELD.read_text(encoding="utf-8"))["rows"]["pairs 組"]
    pairs = sorted(set(fit) & set(held))
    S, R, P, A, H = set(), {}, {}, {}, {"M1": {}, "M2": {}}
    for k in pairs:
        st = True
        tot = 0
        for t in ("M1", "M2"):
            ch = fit[k][t]["sub_chain"]
            n = fit[k][t].get("sub_read", SUBS)
            tot += ch
            st = st and max(ch, n - ch) / n >= STABLE
            h = held[k][t]
            H[t][k] = 1 if h["sub_chain"] * 2 > h["sub_read"] else 0
        if st:
            S.add(k)
        R[k] = 1 if tot * 2 >= 2 * SUBS else 0
        P[k] = R[k] if k in S else 1
        A[k] = 1

    def acc(place, t, keys):
        return sum(1 for k in keys if place[k] == H[t][k]) / len(keys)

    U = [k for k in pairs if k not in S]
    s = {"n_pairs": len(pairs), "n_S": len(S), "n_U": len(U)}
    for t in ("M1", "M2"):
        for name, pl in (("R", R), ("P", P), ("A", A)):
            s[f"acc_{name}_{t}"] = acc(pl, t, pairs)
            s[f"acc_U_{name}_{t}"] = acc(pl, t, U)
        s[f"held_chain_{t}"] = sum(H[t].values()) / len(pairs)
    s["chain_R"] = sum(R.values()) / len(pairs)
    s["chain_P"] = sum(P.values()) / len(pairs)
    up = all(s[f"acc_P_{t}"] >= s[f"acc_R_{t}"] for t in ("M1", "M2"))
    down = all(s[f"acc_P_{t}"] < s[f"acc_R_{t}"] - GAP for t in ("M1", "M2"))
    verdict = "support" if up else ("refute" if down else "mixed")
    s["verdict_support"] = {"support": 1, "refute": 0}.get(verdict)
    rows = {"summary 要約": s, "verdict 判定": verdict,
            "pairs 組": {k: {"S": int(k in S), "R": R[k], "P": P[k], "held_M1": H["M1"][k], "held_M2": H["M2"][k]} for k in pairs}}
    OUT.write_text(json.dumps({"rev": rev, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(s, ensure_ascii=False))


if __name__ == "__main__":
    main()
