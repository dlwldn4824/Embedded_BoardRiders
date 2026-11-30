"""turnphys.py [KEY=VAL,...] [--hz 20] : sim_trials-style randomized crossroad turns judged physically.
Reports: reached target heading and stayed on road (center), wheel-off frames, and how often vision said LOST/OFF_ROAD."""
import sys, math, random, io, contextlib
from concurrent.futures import ProcessPoolExecutor
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim_regress as regress

def one(args):
    spec, hz, turn, seed, stress = args
    config, sim = regress.setup(spec, hz)
    from drive import sim_trials as st
    rng = random.Random(seed)
    spread = st.STRESS if stress else st.BASE
    a = sim.parse_args(["--no-gui", "--start", "cross", "--turn", turn,
                        "--right-gain", f"{1 + rng.uniform(-spread['gain'], spread['gain']):.3f}",
                        "--light", f"{1 + rng.uniform(-spread['light'], spread['light']):.2f}"])
    with contextlib.redirect_stdout(io.StringIO()):
        s = sim.Sim(a, config)
    s.cam = sim.Camera(s.track, a.light, seed=rng.randrange(10 ** 6))
    x, y, psi = sim.STARTS["cross"]
    s.place(x + rng.uniform(-spread["pos"], spread["pos"]), y + rng.uniform(-spread["dist"], spread["dist"]),
            psi + rng.uniform(-spread["deg"], spread["deg"]))
    s.ctrl.pending_turn = turn
    s.ctrl.set_running(True)
    off = touch = 0; lost = None; passed = False; good = 0; spin_at = None
    while s.t < 40:
        s.step()
        off += not s.is_on_road(); touch += not s.wheels_on_road()
        if s.res.state in ("LOST", "OFF_ROAD") and lost is None:
            lost = (round(s.t, 1), s.res.state, s.cmd.action)
        t = s.ctrl._turn
        if t is not None and t[1] == "SPIN" and spin_at is None:
            spin_at = round(100.0 - s.veh.y, 1) * -1   # travelling north: negative = before the centerline (y=100)
        a_ = s.cmd.action
        if a_ in ("TURN", "CROSS"):
            passed, good = True, 0
        elif passed and a_ == "PID" and st._angdiff(math.degrees(s.veh.psi), st.TARGET_DEG[turn]) < 30:
            good += 1
        else:
            good = 0
        if good >= config.LOOP_HZ:
            break
    return turn, good >= config.LOOP_HZ, off, touch, lost, spin_at, round(s.t, 1)

if __name__ == "__main__":
    spec = next((a for a in sys.argv[1:] if "=" in a), "")
    hz = sys.argv[sys.argv.index("--hz") + 1] if "--hz" in sys.argv else None
    stress = "--stress" in sys.argv
    jobs = [(spec, hz, t, 1000 * i + k, stress) for k, t in enumerate(("LEFT", "RIGHT")) for i in range(15)]
    with ProcessPoolExecutor(8) as ex:
        rs = list(ex.map(one, jobs))
    print(f"== spec[{spec}] hz[{hz or 17}] stress={stress}")
    for t in ("LEFT", "RIGHT"):
        rr = [r for r in rs if r[0] == t]
        print(f"  {t:5s} reached {sum(r[1] for r in rr)}/15  reached&center-on-road {sum(r[1] and r[2] == 0 for r in rr)}/15  "
              f"vision LOST/OFF {sum(r[4] is not None for r in rr)}/15  wheel-off frames total {sum(r[3] for r in rr)} "
              f"median spin_at {sorted(r[5] for r in rr if r[5] is not None)[len(rr)//2] if any(r[5] is not None for r in rr) else None}")
        print("     lost examples:", [r[4] for r in rr if r[4]][:4], "spin_at:", [r[5] for r in rr][:8])
