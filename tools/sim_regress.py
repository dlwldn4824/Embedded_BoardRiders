"""regress.py [KEY=VAL,...] [--hz 20] : wide-road side turns (after curves, several lateral offsets) + standard trials.
Prints per scenario: ok count, wheel-off-road frames, pivot start position relative to the side-road centerline (cm, + = past it)."""
import sys, math, io, contextlib
from concurrent.futures import ProcessPoolExecutor
import os
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

def setup(spec, hz):
    from drive import config, sim
    for kv in filter(None, spec.split(",")):
        k, v = kv.split("=")
        try:
            v = float(v) if "." in v or "e" in v else int(v)
        except ValueError:
            v = {"None": None, "True": True, "False": False}.get(v, v)
        setattr(config, k, v)
    if hz:
        sim.REAL_LOOP_HZ = float(hz)
    return config, sim

# name: (start, signs, lateral axis, success test, centerline coordinate along travel axis, travel axis, sign override)
def scenarios(sim, ss):
    return {
        "side_left":    ("outer", "side_left", "y", lambda v: v.y < 150 and 89.5 < v.x < 110.5, 100.0, "x", None),
        "side_right":   ("left_outer", "side_right", "x", lambda v: v.x > 50 and 91 < v.y < 109, 100.0, "y", None),
        "purple_right": ("top_east", "purple_right", "x", lambda v: v.y > 75 and 89.5 < v.x < 110.5, 100.0, "x", None),
        "purple_left":  ("top_west", "purple_left", "y", lambda v: v.y > 75 and 89.5 < v.x < 110.5, 100.0, "x", None),
        # 11/29 layout: right-turn sign on the OUTER border (north side) across from the side road
        "cross_left":   ("cross", None, "x", lambda v: v.x < 75 and 91 < v.y < 109, 100.0, "y", "LEFT"),
        "cross_right":  ("cross", None, "x", lambda v: v.x > 125 and 91 < v.y < 109, 100.0, "y", "RIGHT"),
        "red_after":    ("top_east", "purple_right", "y", lambda v: v.y > 75 and 89.5 < v.x < 110.5, 100.0, "x",
                         [ss.VirtualSign("right", 104, 6, for_heading=0), (40.0, 24.0, 0.0)]),
        "red_outer":    ("top_east", "purple_right", "x", lambda v: v.y > 75 and 89.5 < v.x < 110.5, 100.0, "x",
                         [ss.VirtualSign("right", 104, 6, for_heading=0)]),
    }

def one(args):
    spec, hz, name, off = args
    config, sim = setup(spec, hz)
    from drive import sim_signs as ss
    start, signs, lat, ok_fn, cl, ax, override = scenarios(sim, ss)[name]
    if isinstance(override, list):
        import drive.sim_signs
        drive.sim_signs.SCENARIOS[signs] = [o for o in override if not isinstance(o, tuple)]
    a = sim.parse_args(["--no-gui", "--start", start] + (["--signs", signs] if signs else []))
    with contextlib.redirect_stdout(io.StringIO()):
        s = sim.Sim(a, config)
    x, y, psi = sim.STARTS[start]
    if isinstance(override, list) and isinstance(override[-1], tuple):
        x, y, psi = override[-1]
    s.place(x + (off if lat == "x" else 0), y + (off if lat == "y" else 0), psi)
    if isinstance(override, str):
        s.ctrl.pending_turn = override
    s.ctrl.set_running(True)
    touch = 0; spin_at = None; why = None; res = "timeout"; spikes = 0; prev = None; opp = 0; pidn = 0
    while s.t < 70:
        s.step()
        touch += not s.wheels_on_road()
        t = s.ctrl._turn
        if s.ctrl.turn_started and why is None:
            why = s.ctrl.turn_started[1][:22]
        if t is not None and t[1] == "SPIN" and spin_at is None:
            pos = s.veh.x if ax == "x" else s.veh.y
            d = pos - cl
            # sign so that + means "past the centerline" in the travel direction
            hd = math.degrees(s.veh.psi) % 360
            fwd = {"x": math.cos(math.radians(hd)), "y": math.sin(math.radians(hd))}[ax]
            spin_at = round(d * (1 if fwd >= 0 else -1), 1)
        if spin_at is not None and s.cmd.action == "PID":
            pidn += 1
            if prev is not None and abs(s.cmd.steering - prev) > 0.5:
                spikes += 1
            if s.res.error is not None and abs(s.res.error) >= 0.1 and s.res.error * s.cmd.steering < 0:
                opp += 1
            prev = s.cmd.steering
        else:
            prev = None
        if not s.is_on_road():
            res = "OFF"; break
        if spin_at is not None and ok_fn(s.veh):
            res = "ok"; break
    return name, off, res, touch, spin_at, why, spikes, opp, pidn

def trials(args):
    spec, hz, kind = args
    config, sim = setup(spec, hz)
    from drive import sim_trials
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        sim_trials.main({"turns": ["turns", "-n", "20", "--seed", "1"], "stress": ["turns", "--stress", "-n", "15", "--seed", "1"],
                         "mission": ["mission", "-n", "10", "--seed", "1"]}[kind])
    lines = [l for l in buf.getvalue().splitlines() if l.strip()]
    return kind, " | ".join(lines[-4:] if kind != "mission" else lines[-1:])

if __name__ == "__main__":
    spec = next((a for a in sys.argv[1:] if "=" in a), "")
    hz = sys.argv[sys.argv.index("--hz") + 1] if "--hz" in sys.argv else None
    names = ["cross_left", "cross_right", "side_left", "side_right", "purple_right", "purple_left", "red_after", "red_outer"]
    if "--only" in sys.argv:
        names = sys.argv[sys.argv.index("--only") + 1].split(",")
    jobs = [(spec, hz, n, o) for n in names for o in (-4, -2, 0, 2, 4)]
    with ProcessPoolExecutor(8) as ex:
        tr = list(ex.map(trials, [(spec, hz, k) for k in ("turns", "stress", "mission")])) if "--no-trials" not in sys.argv else []
        rs = list(ex.map(one, jobs))
    print(f"== spec[{spec}] hz[{hz or 17}]")
    for k, line in tr:
        print(f"  {k:8s} {line}")
    for n in names:
        rr = [r for r in rs if r[0] == n]
        print(f"  {n:13s} ok {sum(r[2] == 'ok' for r in rr)}/5 touch {sum(r[3] for r in rr):4d} spikes {sum(r[6] for r in rr):3d} opp {sum(r[7] for r in rr):4d} | "
              + " ".join(f"{r[1]:+d}:{r[2]}@{r[4]}({r[3]})" for r in rr) + f" | {rr[2][5]}")
