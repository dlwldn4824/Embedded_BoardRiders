#!/usr/bin/env python
"""log_metrics.py OUT_JSON file1.csv [file2.csv ...]
Per-run and per-turn metrics from real-run CSV logs (columns: fid,t,state,error,steering,throttle,left,right,
edges_found,raw_state,action,pending,note). Conventions: error>0 = road center to the RIGHT, steering>0 = steer RIGHT."""
import csv, json, sys, os, re
from collections import Counter

def fl(x):
    try:
        return float(x)
    except Exception:
        return None

def load(path):
    rows = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for r in csv.DictReader(fh):
            if not r.get("t") or r.get("note") is None:
                continue
            t = fl(r["t"])
            if t is None:
                continue
            rows.append(dict(t=t, state=r["state"], raw=r["raw_state"], err=fl(r["error"]), steer=fl(r["steering"]) or 0.0,
                             thr=fl(r["throttle"]) or 0.0, L=fl(r["left"]) or 0.0, R=fl(r["right"]) or 0.0,
                             edges=r["edges_found"], action=r["action"], pending=r["pending"] or "", note=r["note"] or ""))
    return rows

REASONS = [("막힌 T자 끝", "tend"), ("막힌 T자", "blocked_t"), ("가까운 띠만 잘림", "near_cut"), ("넓은 길 좌회전", "wide_left_early"),
           ("표지판 늦게", "late_sign"), ("먼 띠가 옆길 끝", "far_close"), ("반대쪽 화면 밖", "sign_gone_opp"), ("화면 밖", "sign_gone"),
           ("먼 띠에 옆길 건너편", "far_block"), ("앞이 막혀", "blocked_ahead"), ("직진이 안 끝나", "cross_timeout_deferred"),
           ("옆길", "side"), ("교차로", "intersection")]

def reason_key(note):
    for k, v in REASONS:
        if k in note:
            return v
    return "garbled_or_other"

def is_kick(note):
    return ("세게" in note) or ("-> " in note and " 8 " in note and not note.startswith("turn"))

def med(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2] if xs else None

def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else None

def top(counter, n=3):
    tot = sum(counter.values()) or 1
    return [[k, round(v / tot, 2)] for k, v in counter.most_common(n)]

def episodes(rows, pred):
    out, i, n = [], 0, len(rows)
    while i < n:
        if pred(rows[i]):
            j = i
            while j + 1 < n and pred(rows[j + 1]):
                j += 1
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out

def pid_stats(sel):
    p = [r for r in sel if r["action"] == "PID" and r["err"] is not None]
    if not p:
        return dict(n=0)
    opp = [r for r in p if abs(r["err"]) >= 0.1 and r["err"] * r["steer"] < 0]
    spikes = sum(1 for a, b in zip(p, p[1:]) if abs(a["steer"] - b["steer"]) > 0.5 and b["t"] - a["t"] < 0.12)
    stalled = [r for r in p if min(r["L"], r["R"]) < 0.15]
    resid = [r["steer"] - 1.5 * r["err"] for r in p]
    return dict(n=len(p), opposition_frac=round(len(opp) / len(p), 3), spike_count=spikes,
                inner_stalled_frac=round(len(stalled) / len(p), 3), max_abs_err=round(max(abs(r["err"]) for r in p), 3),
                mean_err=round(sum(r["err"] for r in p) / len(p), 3), steer_absmax=round(max(abs(r["steer"]) for r in p), 3),
                resid_p10=round(pct(resid, 0.1), 3), resid_med=round(med(resid), 3), resid_p90=round(pct(resid, 0.9), 3),
                edges_top3=top(Counter(r["edges"] for r in p)))

def analyze(path):
    rows = load(path)
    name = os.path.basename(path).replace("run_", "").replace("_real.csv", "")
    if len(rows) < 3:
        return name, dict(rows=len(rows))
    dts = [b["t"] - a["t"] for a, b in zip(rows, rows[1:]) if 0 < b["t"] - a["t"] < 1]
    out = dict(rows=len(rows), duration_s=round(rows[-1]["t"], 1), dt_median=round(med(dts), 4), loop_hz=round(1 / med(dts), 1),
               action_seconds={k: round(v * med(dts), 1) for k, v in Counter(r["action"] for r in rows).items()},
               offroad_rows=sum(r["state"] == "OFF_ROAD" for r in rows), lost_rows=sum(r["state"] == "LOST" for r in rows))
    # sign events
    signs = []
    for r in rows:
        for cls, conf in re.findall(r"sign (\w+) ([\d.]+)", r["note"]):
            signs.append([r["t"], cls, float(conf)])
    out["signs"] = signs
    out["notices"] = [[r["t"], r["note"][:140]] for r in rows
                      if r["note"] and not is_kick(r["note"]) and re.sub(r"sign \w+ [\d.]+(; )?", "", r["note"]).strip()]
    # stops / pauses / red / finish / cross
    def eps(action):
        res = []
        for i, j in episodes(rows, lambda r: r["action"] == action):
            res.append(dict(t0=rows[i]["t"], dur=round(rows[j]["t"] - rows[i]["t"], 2), prev_action=rows[i - 1]["action"] if i else None,
                            next_action=rows[j + 1]["action"] if j + 1 < len(rows) else None, state=rows[i]["state"],
                            edges=rows[i]["edges"], pending=rows[i]["pending"]))
        return res
    out["stops"], out["pauses"], out["reds"], out["finish"], out["cross"] = eps("STOP"), eps("PAUSE"), eps("RED"), eps("FINISH"), eps("CROSS")
    # turns
    turns, last_end_t = [], -99
    for i, j in episodes(rows, lambda r: r["action"] == "TURN"):
        note = rows[i]["note"]
        m = re.search(r"turn (LEFT|RIGHT)", note)
        if not m and turns and rows[i]["t"] - last_end_t < 1.0:
            turns[-1]["resumed_extra_s"] = round(turns[-1].get("resumed_extra_s", 0) + rows[j]["t"] - rows[i]["t"], 2)
            last_end_t = rows[j]["t"]
            continue
        ep = rows[i:j + 1]
        spin_i = next((k for k, r in enumerate(ep) if abs(r["steer"]) >= 0.99), None)
        j0 = i
        while j0 - 1 >= 0 and (rows[j0 - 1]["raw"] == "INTERSECTION" or rows[j0 - 1]["state"] == "INTERSECTION") \
                and rows[j0 - 1]["action"] in ("CROSS", "PID"):
            j0 -= 1
        w = re.search(r"(\d+)px\]", note)
        a = re.findall(r"([01]\.\d\d)\]", note)
        t = dict(t_start=rows[i]["t"], direction=m.group(1) if m else None, reason=reason_key(note), reason_raw=note[:90],
                 mid_width_px=int(w.group(1)) if w else None, ahead=float(a[-1]) if a else None,
                 t_int0=rows[j0]["t"], wait_before_turn_s=round(rows[i]["t"] - rows[j0]["t"], 2), edges_at_int0=rows[j0]["edges"],
                 edges_at_start=rows[i]["edges"], pending_before=rows[i - 1]["pending"] if i else "",
                 entry_s=round((ep[spin_i]["t"] if spin_i is not None else ep[-1]["t"]) - ep[0]["t"], 2),
                 spin_s=round(ep[-1]["t"] - ep[spin_i]["t"], 2) if spin_i is not None else 0.0,
                 kicks=sum(is_kick(r["note"]) for r in ep), total_s=round(ep[-1]["t"] - ep[0]["t"], 2),
                 last_turn_row=dict(edges=ep[-1]["edges"], err=ep[-1]["err"], state=ep[-1]["state"]),
                 err_during_entry=[ep[0]["err"], ep[max(0, (spin_i or 1) - 1)]["err"]])
        nxt = rows[j + 1] if j + 1 < len(rows) else None
        if nxt:
            mid_far_lr = ep[-1]["edges"].split("/")[1:] == ["LR", "LR"]
            cls = nxt["action"]
            if nxt["action"] == "PID" and nxt["err"] is not None:
                cls = ("aligned" if abs(nxt["err"]) < 0.2 else "residual") + ("" if mid_far_lr else "_relaxed_exit")
            t["exit"] = dict(next_action=nxt["action"], err=nxt["err"], edges=nxt["edges"], state=nxt["state"], cls=cls)
        # post window: up to 8 s after the turn, stop at the next TURN / PAUSE / STOP / FINISH / RED
        post = []
        for r in rows[j + 1:]:
            if r["t"] > rows[j]["t"] + 8 or r["action"] in ("TURN", "PAUSE", "STOP", "FINISH", "RED"):
                break
            post.append(r)
        t["post"] = pid_stats(post)
        both = next((r["t"] for r in post if r["edges"].split("/")[:2] == ["LR", "LR"]), None)
        t["post"]["t_to_near_mid_LR"] = round(both - rows[j]["t"], 2) if both is not None else None
        pre = [r for r in rows[:j0] if rows[j0]["t"] - 8 <= r["t"]]
        ps = pid_stats(pre)
        pp = [r for r in pre if r["action"] == "PID" and r["err"] is not None]
        if pp:
            ps.update(err_first=pp[0]["err"], err_last=pp[-1]["err"], err_min=min(r["err"] for r in pp), err_max=max(r["err"] for r in pp))
        t["pre"] = ps
        t["signs_before"] = [s for s in signs if rows[j0]["t"] - 20 <= s[0] <= rows[i]["t"] + 1 and s[1] in ("left", "right", "straight")]
        turns.append(t)
        last_end_t = rows[j]["t"]
    out["turns"] = turns
    out["pid_overall"] = pid_stats(rows)
    return name, out

if __name__ == "__main__":
    res = {}
    for p in sys.argv[2:]:
        k, v = analyze(p)
        res[k] = v
    json.dump(res, open(sys.argv[1], "w"), ensure_ascii=False, indent=1)
    for k, v in res.items():
        print(f"== {k}: {v.get('duration_s')}s {v.get('loop_hz')}Hz finish={bool(v.get('finish'))} stops={[(s['t0'], s['dur']) for s in v.get('stops', [])][:4]}")
        for t in v.get("turns", []):
            ex, po = t.get("exit", {}), t.get("post", {})
            print(f"   {t['t_start']:7.1f} {str(t['direction']):5s} {t['reason']:15s} w={t['mid_width_px']} ah={t['ahead']} wait={t['wait_before_turn_s']} "
                  f"int0={t['edges_at_int0']} entry={t['entry_s']} spin={t['spin_s']} kicks={t['kicks']} exit={ex.get('cls')} e={ex.get('err')} "
                  f"post: n={po.get('n')} opp={po.get('opposition_frac')} spk={po.get('spike_count')} stall={po.get('inner_stalled_frac')} "
                  f"maxe={po.get('max_abs_err')} LR@{po.get('t_to_near_mid_LR')}")
