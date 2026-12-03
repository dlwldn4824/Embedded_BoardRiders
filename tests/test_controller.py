"""표지판 이벤트에 따른 Controller 동작과 SignInterpreter 필터 확인.

    python -m pytest tests
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from drive import config  # noqa: E402
from drive.controller import Controller  # noqa: E402
from drive.signs import SignEvent, SignInterpreter  # noqa: E402
from drive.vision import INTERSECTION, LANE, LOST, ONE_SIDE  # noqa: E402


@pytest.fixture(autouse=True)
def _pivot_turn(monkeypatch):
    """아래 회전 시험들은 언제 돌기 시작하고 끝내는지(프레임 수)를 예전 회전(안쪽 바퀴 정지) 기준으로 본다.
    제자리 회전(TURN_SPIN_INNER)은 그 시점에 더 가는 프레임과 정지 프레임만 더하므로, 여기서는 끄고 따로 시험한다
    (test_turn_spins_in_place_after_going_further_and_stopping)."""
    monkeypatch.setattr(config, "TURN_SPIN_INNER", None)


def make():
    c = Controller(config)
    c.set_running(True)
    return c


def ev(kind, value=None):
    return SignEvent(kind, value, "x", 0.9, 0)


def run(c, n, state=LANE, error=0.0):
    return [c.update(state, error).action for _ in range(n)]


def test_lane_follow_is_pid():
    assert run(make(), 3) == ["PID"] * 3


def test_stop_sign_waits_then_resumes():
    c = make()
    c.on_sign(ev("STOP"))
    acts = run(c, config.STOP_WAIT_FRAMES + 2)
    assert acts[: config.STOP_WAIT_FRAMES - 1] == ["STOP"] * (config.STOP_WAIT_FRAMES - 1)
    assert acts[-1] == "PID"


def test_stop_sign_seen_again_does_not_stop_forever():
    """표지판이 차 앞에 계속 보여 쿨다운마다 STOP 이 다시 와도, 한 번 서고 나면 출발한다."""
    c = make()
    acts = []
    for i in range(config.STOP_WAIT_FRAMES + config.STOP_IGNORE_FRAMES // 2):
        if i % config.SIGN_COOLDOWN_FRAMES == 0:
            c.on_sign(ev("STOP"))
        acts.append(c.update(LANE, 0.0).action)
    assert acts[:config.STOP_WAIT_FRAMES - 1] == ["STOP"] * (config.STOP_WAIT_FRAMES - 1)
    assert acts[-1] == "PID"


def test_stop_sign_works_again_after_ignore_window():
    c = make()
    c.on_sign(ev("STOP"))
    run(c, config.STOP_WAIT_FRAMES + config.STOP_IGNORE_FRAMES + 1)
    c.on_sign(ev("STOP"))   # 다음 정지 표지판
    assert run(c, 1) == ["STOP"]


def test_red_light_far_away_does_not_stop():
    # 실차: 신호등이 커서 멀리서도 빨간불이 확정돼 횡단보도 한참 앞에서 섰다. 빨간불만으로는 서지 않고 기억만 한다
    c = make()
    c.on_sign(ev("LIGHT", "RED"))
    assert set(run(c, 50)) == {"PID"}
    assert c._red_on


def test_red_light_stops_one_second_then_turns_right_at_crosswalk():
    """빨간불 미션 규칙 (RED_RIGHT_TURN): 횡단보도 앞에서 빨간불이면 RED_RIGHT_STOP_FRAMES(1초) 선 뒤, 초록불과 상관없이
    그 교차로에서 우회전한다. 직진 예약은 우회전으로 바뀌고, 서 있는 동안 본 초록불·빨간불·직진 표지판으로 정지 시간이나
    방향이 바뀌지 않는다. 우회전을 마치면 표지판을 다시 받는다."""
    n = config.RED_RIGHT_STOP_FRAMES
    c = make()
    c.on_sign(ev("TURN", "STRAIGHT"))
    c.on_sign(ev("LIGHT", "RED"))
    run(c, 10)
    c.on_sign(ev("CROSSWALK"))
    acts = run(c, 5)
    c.on_sign(ev("LIGHT", "GREEN"))       # 초록불이 와도 1초는 선다
    c.on_sign(ev("TURN", "STRAIGHT"))     # 정지 자리 옆 직진 표지판을 다시 봄
    c.on_sign(ev("LIGHT", "RED"))         # 빨간불을 다시 봐도 정지가 늘지 않는다
    acts += run(c, n + 5)
    assert acts[:n - 1] == ["RED"] * (n - 1) and acts[n - 1] == "STOP"     # 1초(n 프레임) 정지
    assert set(acts[n:]) == {"PID"}
    assert c.pending_turn == "RIGHT" and c._deferred_turn is None
    run(c, 1, INTERSECTION, None)
    assert c._turn[0] == "RIGHT" and c._turn[3] == config.TURN_ENTRY_FRAMES and "빨간불" in c.turn_started[1]
    for _ in range(config.TURN_ENTRY_FRAMES + config.TURN_FRAMES + 2):
        c.update(INTERSECTION, 0.0, ["--", "LR", "LR"])
    assert c._turn is None
    c.update(LANE, 0.0)
    assert not c._red_right                # 우회전을 마쳤다: 표지판을 다시 받는다
    c.on_sign(ev("TURN", "LEFT"))
    assert c.pending_turn == "LEFT"


def test_red_light_at_intersection_entry_stops_then_turns_right():
    """횡단보도를 못 보고 교차로 입구에서 빨간불로 서도 1초 뒤 바로 우회전을 시작한다 (진입 직진은 보통 교차로 회전과 같다)."""
    n = config.RED_RIGHT_STOP_FRAMES
    c = make()
    c.on_sign(ev("TURN", "STRAIGHT"))
    c.on_sign(ev("LIGHT", "RED"))
    run(c, 10)
    acts = run(c, n + 2, INTERSECTION, None)
    assert acts[:n - 1] == ["RED"] * (n - 1) and acts[n:] == ["TURN"] * 2
    assert c._turn[0] == "RIGHT" and c._turn[3] == config.TURN_ENTRY_FRAMES


def test_red_light_just_inside_intersection_stops_then_turns_right():
    """교차로에 막 들어선 뒤(RED_CROSS_GRACE_FRAMES 안) 빨간불이 확정되면 그 자리에서 1초 선 뒤 우회전한다.
    이미 들어온 만큼 진입 직진을 줄인다."""
    n = config.RED_RIGHT_STOP_FRAMES
    c = make()
    c.on_sign(ev("TURN", "STRAIGHT"))
    assert set(run(c, 29, INTERSECTION, None)) == {"CROSS"}
    c.on_sign(ev("LIGHT", "RED"))
    acts = run(c, n + 2, INTERSECTION, None)
    assert acts[:n - 1] == ["RED"] * (n - 1) and acts[n:] == ["TURN"] * 2
    assert c._turn[0] == "RIGHT"
    assert c._turn[3] == max(config.SIDE_MIN_ENTRY_FRAMES, config.TURN_ENTRY_FRAMES - 29)


def test_red_light_far_inside_intersection_still_passes_through():
    """교차로를 한참 지나는 중(RED_CROSS_GRACE_FRAMES 넘음)에 본 빨간불에는 서지도 돌지도 않는다 (예전과 같음)."""
    c = make()
    c.on_sign(ev("TURN", "STRAIGHT"))
    run(c, config.RED_CROSS_GRACE_FRAMES + 5, INTERSECTION, None)
    c.on_sign(ev("LIGHT", "RED"))
    acts = run(c, 10, INTERSECTION, None)
    assert set(acts) == {"CROSS"} and c.pending_turn == "STRAIGHT" and not c._red_right


def test_red_light_stops_at_crosswalk_until_green(monkeypatch):
    monkeypatch.setattr(config, "RED_RIGHT_TURN", False)   # 예전 규칙: 초록불·꺼짐까지 선다
    c = make()
    c.on_sign(ev("LIGHT", "RED"))
    run(c, 30)
    c.on_sign(ev("CROSSWALK"))          # 횡단보도가 차 바로 앞
    assert set(run(c, 50)) == {"RED"}
    c.on_sign(ev("LIGHT", "GREEN"))
    assert run(c, 1) == ["PID"]


def test_red_light_off_resumes_without_green(monkeypatch):
    # 초록불을 못 잡아도 빨간불이 꺼지면(OFF) 출발한다
    monkeypatch.setattr(config, "RED_RIGHT_TURN", False)   # 예전 규칙: 초록불·꺼짐까지 선다
    c = make()
    c.on_sign(ev("LIGHT", "RED"))
    c.on_sign(ev("CROSSWALK"))
    assert run(c, 5) == ["RED"] * 5
    c.on_sign(ev("LIGHT", "OFF"))
    assert run(c, 1) == ["PID"]


def test_red_light_waits_while_still_red_then_times_out(monkeypatch):
    # 빨간불이 계속 보이면(쿨다운마다 RED) 최대 대기를 넘겨도 기다린다. 더 못 보면 최대 대기 뒤 출발하고,
    # 그 빨간불은 놓는다 (교차로 입구에서 또 서지 않는다)
    monkeypatch.setattr(config, "RED_RIGHT_TURN", False)   # 예전 규칙: 초록불·꺼짐까지 선다
    c = make()
    c.on_sign(ev("LIGHT", "RED"))
    c.on_sign(ev("CROSSWALK"))
    acts = []
    for i in range(config.LIGHT_MAX_WAIT_FRAMES * 2):
        if i % config.SIGN_COOLDOWN_FRAMES == 0:
            c.on_sign(ev("LIGHT", "RED"))
        acts.append(c.update(LANE, 0.0).action)
    assert set(acts) == {"RED"}
    acts = run(c, config.LIGHT_MAX_WAIT_FRAMES + 2)
    assert acts[-1] == "PID" and not c._red_on
    assert c.update(INTERSECTION, None).action == "CROSS"


def test_crosswalk_without_red_does_not_stop():
    c = make()
    c.on_sign(ev("CROSSWALK"))
    assert run(c, 5) == ["PID"] * 5
    c2 = make()
    c2.on_sign(ev("LIGHT", "RED"))
    c2.on_sign(ev("LIGHT", "GREEN"))    # 다가가는 동안 초록불로 바뀜
    c2.on_sign(ev("CROSSWALK"))
    assert run(c2, 5) == ["PID"] * 5


def test_red_confirmed_just_after_crosswalk_stops():
    # 횡단보도 앞에 온 뒤에야 빨간불이 확정돼도 선다. 횡단보도를 본 지 오래면 서지 않는다 (이미 지나감)
    c = make()
    c.on_sign(ev("CROSSWALK"))
    run(c, config.RED_CROSSWALK_HOLD_FRAMES - 5)
    c.on_sign(ev("LIGHT", "RED"))
    assert run(c, 1) == ["RED"]
    c2 = make()
    c2.on_sign(ev("CROSSWALK"))
    run(c2, config.RED_CROSSWALK_HOLD_FRAMES + 5)
    c2.on_sign(ev("LIGHT", "RED"))
    assert run(c2, 1) == ["PID"]


def test_red_without_crosswalk_stops_at_intersection_entry(monkeypatch):
    # 횡단보도를 못 잡았으면 교차로 입구(INTERSECTION)에서 선다. 빨간불이 꺼지면 교차로를 지난다
    monkeypatch.setattr(config, "RED_RIGHT_TURN", False)   # 예전 규칙: 초록불·꺼짐까지 선다
    c = make()
    c.on_sign(ev("LIGHT", "RED"))
    assert run(c, 10) == ["PID"] * 10
    assert run(c, 5, INTERSECTION, None) == ["RED"] * 5
    c.on_sign(ev("LIGHT", "OFF"))
    assert run(c, 1, INTERSECTION, None) == ["CROSS"]


def test_red_confirmed_just_after_entering_intersection_stops_there(monkeypatch):
    """신호등이 교차로 건너편에 있어 교차로에 들어선 뒤에야 빨간불이 확정되면(직진 RED_CROSS_GRACE_FRAMES 안) 그 자리에서 선다
    (실차 run_20261130_230835: 직진 1.4초째 확정, 빨간불에 지나감). 그보다 늦거나, 직전에 초록불을 봤으면 그대로 지나간다."""
    monkeypatch.setattr(config, "RED_RIGHT_TURN", False)   # 예전 규칙: 초록불·꺼짐까지 선다
    c = make()
    run(c, 29, INTERSECTION, None)                  # 직진 1.4초째
    c.on_sign(ev("LIGHT", "RED"))
    assert run(c, 5, INTERSECTION, None) == ["RED"] * 5
    c.on_sign(ev("LIGHT", "GREEN"))
    assert run(c, 1, INTERSECTION, None) == ["CROSS"]
    late = make()
    run(late, config.RED_CROSS_GRACE_FRAMES + 5, INTERSECTION, None)
    late.on_sign(ev("LIGHT", "RED"))
    assert "RED" not in run(late, 5, INTERSECTION, None)
    green = make()
    green.on_sign(ev("LIGHT", "GREEN"))             # 초록불에 들어섰다가 신호가 바뀜
    run(green, 10, INTERSECTION, None)
    green.on_sign(ev("LIGHT", "RED"))
    assert "RED" not in run(green, 5, INTERSECTION, None)


def test_wide_road_left_turn_pivots_earlier_after_far_corner():
    """넓은 바깥 도로에서 시작한 좌회전은 건너편 모서리에 맞춘 회전 시점을 ENTRY_SYNC_WIDE_LEFT_ADJ 만큼 당긴다
    (실차 run_20261130_230835: 섬이 가까운 띠에 닿은 채 돌아 2초 동안 초록만 보며 밀었다). 우회전·좁은 길은 그대로."""
    def entry_after_mid_corner(direction, mid_w):
        c = make()
        c._widths = [264, mid_w, 240]
        c._start_turn(direction, 100, "교차로", ["--", "--", "LR"])
        side = "L" if direction == "LEFT" else "R"
        c._edge_back[(1, side)] = 0                 # 건너편 모서리가 중간 띠에 방금 다시 보임
        c._turning(INTERSECTION, 0.0, ["--", "L-" if side == "L" else "-R", "LR"])
        return c._turn[3]
    k = config.ENTRY_SYNC_MID
    assert entry_after_mid_corner("LEFT", 250) == 1 + max(0, k + config.ENTRY_SYNC_WIDE_LEFT_ADJ)
    assert entry_after_mid_corner("RIGHT", 250) == 1 + k
    assert entry_after_mid_corner("LEFT", 189) == 1 + k


def test_turn_pivots_soon_after_far_corner_on_far_band(monkeypatch):
    """옆길·교차로 회전은 건너편 모서리가 먼 띠에 다시 보인 뒤 ENTRY_SYNC_FAR 프레임에도 돈다 (가까운·중간·먼 띠 중 가장 이른 때)
    (실차 run_20261201_024439: 중간 띠 기준으로 3초 늦게 돌아 건너편 블록에 막힘). 끄면 예전처럼 중간 띠 기준."""
    def entry(far_age=None, mid_age=None):
        c = make()
        c._widths = [200, 189, 180]                 # 좁은 길
        c._start_turn("RIGHT", 100, "교차로", ["--", "--", "LR"])
        if far_age is not None:
            c._edge_back[(2, "R")] = far_age
        if mid_age is not None:
            c._edge_back[(1, "R")] = mid_age
        c._turning(INTERSECTION, 0.0, ["--", "-R", "LR"])
        return c._turn[3]
    assert entry(far_age=0) == 1 + config.ENTRY_SYNC_FAR
    assert entry(far_age=30, mid_age=0) == 1                      # 먼 띠 기준 시점이 이미 지났다: 바로 돈다
    assert entry(mid_age=0) == 1 + config.ENTRY_SYNC_MID
    monkeypatch.setattr(config, "ENTRY_SYNC_FAR", None)
    assert entry(far_age=0) == 100                                # 끄면 먼 띠는 안 본다 (정한 진입 그대로)


def test_turn_sign_counts_from_35px():
    """교차로 건너편 좌·우회전 표지판은 35px 부터 센다 (실차 run_20261201_024757: 38~43px 을 오가 40px 기준으로는 늦게 확정)."""
    from drive.signs import SignInterpreter
    for h, fires in ((37, True), (33, False)):
        it = SignInterpreter(config)
        d = lambda f: {"cls": "right", "conf": 0.9, "box_w": h, "box_h": h, "box_cx": 300, "box_y2": 120, "frame_id": f}  # noqa: E731
        evs = it([d(10)]) + it([d(20)])
        assert any(e.kind == "TURN" and e.value == "RIGHT" for e in evs) == fires, h


def test_red_stop_during_turn_entry_keeps_detector_running(monkeypatch):
    # 옆길 회전을 정하고 직진(ENTRY)하다 교차로 입구에서 빨간불로 서면, 회전 중이라도 YOLO 를 쉬지 않는다 (신호 바뀜을 봐야 한다).
    # 빨간불이 꺼지면 남은 직진부터 이어 간다
    monkeypatch.setattr(config, "RED_RIGHT_TURN", False)   # 예전 규칙: 초록불·꺼짐까지 선다
    c = make()
    c.on_sign(ev("LIGHT", "RED"))
    c._start_turn("LEFT", 30, "옆길")
    run(c, 5, INTERSECTION, None)
    assert c._wait and c._wait[0] == "RED" and c._turn[1] == "ENTRY"
    assert not c.sign_paused()
    c.on_sign(ev("LIGHT", "OFF"))
    m = c.update(INTERSECTION, None)
    assert m.action == "TURN" and m.steering == 0.0 and c.sign_paused()


def test_open_bands_before_intersection_state_keep_going_straight():
    # 교차로 입구: 상태 확정(3프레임) 전에 띠가 모두 열린 프레임(오차 없음)이 섞여 와도 서지 않고 곧게 간다.
    # (sim: 섰다 출발한 차가 이런 프레임마다 서서 모터 세기가 0부터 다시 올라가, 정지 바퀴를 끝내 못 돌렸다)
    from drive.vision import ONE_SIDE
    c = make()
    acts = []
    for i in range(12):
        if i % 3 == 2:
            acts.append(c.update(ONE_SIDE, None, ["--", "--", "--"]))
        else:
            acts.append(c.update(ONE_SIDE, -0.13, ["L-", "--", "--"]))
    assert all(m.action in ("PID", "CROSS") and m.throttle > 0 for m in acts)
    assert all(m.steering == 0.0 for m in acts if m.action == "CROSS")
    # 앞이 막힌 화면(먼 띠가 초록 위)이나 도로를 잃은 상태는 예전처럼 선다
    assert make().update(ONE_SIDE, None, ["--", "--", "GG"]).action == "STOP"
    assert make().update(LOST, None, ["--", "--", "--"]).action == "STOP"


def test_red_ignored_once_inside_intersection():
    # 교차로를 지나는 중에 빨간불로 바뀌거나 건너편 횡단보도가 보여도 서지 않고 빠져나간다
    # (막 들어선 RED_CROSS_GRACE_FRAMES 안은 빨간불을 늦게 알아본 것으로 보고 선다: 위 test_red_confirmed_just_after_entering...)
    c = make()
    run(c, config.RED_CROSS_GRACE_FRAMES + 5, INTERSECTION, None)
    c.on_sign(ev("LIGHT", "RED"))
    c.on_sign(ev("CROSSWALK"))
    assert "RED" not in run(c, 10, INTERSECTION, None)
    assert not c._red_on


def test_green_without_red_does_nothing():
    c = make()
    c.on_sign(ev("LIGHT", "GREEN"))
    assert run(c, 1) == ["PID"]


def test_speed_sign_is_temporary():
    c = make()
    base = c.update(LANE, 0.0).throttle
    c.on_sign(ev("SPEED", 0.6))
    assert c.update(LANE, 0.0).throttle < base
    run(c, config.SPEED_FRAMES)
    assert c.update(LANE, 0.0).throttle == base


def test_speed_sign_seen_again_does_not_extend():
    """같은 서행 표지판을 여러 프레임 보더라도 감속은 처음 1초뿐이다 (연장도, 다시 켜지지도 않는다)."""
    c = make()
    base = c.update(LANE, 0.0).throttle
    c.on_sign(ev("SPEED", 0.2))
    run(c, config.SPEED_FRAMES // 2)
    c.on_sign(ev("SPEED", 0.2))            # 감속 중에 다시 봄 -> 늘어나지 않는다
    run(c, config.SPEED_FRAMES - config.SPEED_FRAMES // 2)
    assert c.update(LANE, 0.0).throttle == base
    c.on_sign(ev("SPEED", 0.2))            # 감속이 끝난 직후 다시 봄 -> 다시 켜지지 않는다
    assert c.update(LANE, 0.0).throttle == base
    run(c, config.SPEED_IGNORE_FRAMES)
    c.on_sign(ev("SPEED", 0.2))            # 한참 뒤 다른 서행 표지판 -> 다시 감속
    assert c.update(LANE, 0.0).throttle < base


def test_speed_sign_in_view_for_long_slows_only_once():
    """표지판이 20초 동안 보여 쿨다운(40프레임)마다 이벤트가 와도 감속은 한 번이다 (실차: 한 표지판에 2~3번 감속)."""
    c = make()
    base = c.update(LANE, 0.0).throttle
    slow = 0
    for i in range(400):                   # 20초
        if i % config.SIGN_COOLDOWN_FRAMES == 0:
            c.on_sign(ev("SPEED", 0.2))
        slow += c.update(LANE, 0.0).throttle < base
    assert slow == config.SPEED_FRAMES - 1   # 감속은 처음 1초뿐 (마지막 프레임에 원래 속도로 돌아온다)
    run(c, config.SPEED_IGNORE_FRAMES)       # 표지판이 안 보인 지 8초
    c.on_sign(ev("SPEED", 0.2))              # 다음 표지판 -> 다시 감속
    assert c.update(LANE, 0.0).throttle < base


def test_horn_sign_in_view_for_long_sounds_only_once():
    c = make()
    on = 0
    for i in range(600):                   # 30초 (HORN_IGNORE_FRAMES 10초보다 길게)
        if i % config.SIGN_COOLDOWN_FRAMES == 0:
            c.on_sign(ev("HORN"))
        on += bool(c.update(LANE, 0.0).horn)
    assert on == config.HORN_FRAMES
    run(c, config.HORN_IGNORE_FRAMES)
    c.on_sign(ev("HORN"))
    assert c.update(LANE, 0.0).horn


def test_finish_ignored_right_after_start():
    c = make()
    c.on_sign(ev("FINISH"))
    assert "FINISH" not in run(c, 50)


def test_finish_stops_after_delay_and_restart_clears():
    c = make()
    run(c, config.FINISH_ARM_FRAMES)
    c.on_sign(ev("FINISH"))
    acts = run(c, config.FINISH_DELAY_FRAMES + 3)
    assert acts[: config.FINISH_DELAY_FRAMES] == ["PID"] * config.FINISH_DELAY_FRAMES
    assert acts[-1] == "FINISH"
    c.set_running(True)
    assert run(c, 1) == ["PID"]


def test_turn_sequence_at_intersection():
    c = make()
    c.on_sign(ev("TURN", "LEFT"))
    first = c.update(INTERSECTION, None)
    assert first.action == "TURN" and first.steering == 0.0   # ENTRY: 직진
    run(c, config.TURN_ENTRY_FRAMES - 1, INTERSECTION, None)
    spin = c.update(INTERSECTION, None)
    assert spin.action == "TURN" and spin.steering < 0       # SPIN: 왼쪽
    run(c, config.TURN_FRAMES - 1, INTERSECTION, None)
    # 최소 회전 뒤, 새 길이 정면(중간·먼 띠 양쪽 경계)에 TURN_DONE_CONFIRM 프레임 연속 보이면 PID 로 넘어간다
    acts = [c.update(LANE, 0.0, ["LR", "LR", "LR"]).action for _ in range(config.TURN_DONE_CONFIRM)]
    assert acts[:-1] == ["TURN"] * (config.TURN_DONE_CONFIRM - 1) and acts[-1] == "PID"
    assert c.pending_turn is None


def _spin(direction):
    """direction 표지판을 받고 교차로에서 ENTRY 를 지나 최소 회전(TURN_FRAMES)까지 돈 컨트롤러."""
    c = make()
    c.on_sign(ev("TURN", direction))
    c.update(INTERSECTION, None)
    run(c, config.TURN_ENTRY_FRAMES - 1, INTERSECTION, None)
    run(c, config.TURN_FRAMES, INTERSECTION, None)
    return c


def test_spin_ends_when_near_and_mid_see_new_road():
    """새 길이 좁아 먼 띠가 그 너머 교차로("--")를 봐도, 가까운·중간 띠가 새 길 양쪽 경계를 보고 오차가 작으면 회전을 끝낸다
    (실차 run_20261129_234517: 1.6초 더 돌아 넘어간 뒤 블록 모서리를 밟음)."""
    c = _spin("RIGHT")
    acts = [c.update(LANE, -0.3, ["LR", "LR", "--"]).action for _ in range(config.TURN_DONE_CONFIRM)]
    assert acts[:-1] == ["TURN"] * (config.TURN_DONE_CONFIRM - 1) and acts[-1] == "PID"


def test_spin_keeps_going_when_near_road_is_off_center_or_one_sided():
    for edges, err in ((["LR", "LR", "--"], -0.5), (["L-", "LR", "--"], -0.1)):
        c = _spin("RIGHT")
        acts = [c.update(LANE, err, edges).action for _ in range(config.TURN_DONE_CONFIRM + 2)]
        assert set(acts) == {"TURN"}, (edges, err)


def test_outer_push_raises_only_outer_wheel(monkeypatch):
    """조향이 OUTER_PUSH_FULL 이상이면 바깥 바퀴만 OUTER_PUSH_MIN 으로 올리고 안쪽 바퀴는 원래 섞기 값 그대로 둔다
    (실차 run_20261129_234517: 안쪽 바퀴가 거의 멈춘 채 바깥 0.33 은 차를 거의 못 돌렸고 0.37 은 돌렸다)."""
    from drive.motors import mix
    monkeypatch.setattr(config, "STEER_I", 0.0)
    c = make()
    cmd = c.update(LANE, 0.3)                       # 도로가 오른쪽 -> 오른쪽 조향
    assert cmd.steering >= config.OUTER_PUSH_FULL
    assert abs(cmd.throttle - config.OUTER_PUSH_MIN) < 1e-9
    t0 = c.throttle_for(cmd.steering)
    _, right = mix(t0, cmd.steering, config.TURN_MODE, config.INNER_MIN_THROTTLE, config.PIVOT_STEER)
    assert abs(cmd.inner - right) < 1e-9 and cmd.inner < t0


def test_outer_push_ramps_in_and_skips_small_steering(monkeypatch):
    monkeypatch.setattr(config, "STEER_I", 0.0)
    off = config.LANE_OFFSET
    small = make().update(LANE, 0.04 / config.PID_P - off)          # 조향 0.04: 그대로
    assert small.inner is None and abs(small.throttle - make().throttle_for(small.steering)) < 1e-9
    mid_s = (config.OUTER_PUSH_FROM + config.OUTER_PUSH_FULL) / 2
    c = make()
    mid = c.update(LANE, mid_s / config.PID_P - off)                # 조향이 FROM 과 FULL 사이: 반만 올림
    t0 = c.throttle_for(mid.steering)
    assert abs(mid.throttle - (t0 + 0.5 * (config.OUTER_PUSH_MIN - t0))) < 1e-6 and mid.inner is not None


def test_no_outer_push_in_speed_sign_zone(monkeypatch):
    monkeypatch.setattr(config, "STEER_I", 0.0)
    c = make()
    c.on_sign(ev("SPEED", 0.6))
    cmd = c.update(LANE, 0.3)
    assert cmd.inner is None and cmd.throttle < config.OUTER_PUSH_MIN


def test_steer_integral_grows_then_restarts_when_error_flips(monkeypatch):
    """오차가 한쪽으로 남으면 조향이 커지고(최대 STEER_I_MAX 더함), 반대로 넘어가면 쌓인 값은 0부터 다시 쌓는다."""
    monkeypatch.setattr(config, "OUTER_PUSH_MIN", 0.0)
    c = make()
    steer = [c.update(LANE, 0.1).steering for _ in range(60)]
    p_only = config.PID_P * (0.1 + config.LANE_OFFSET)
    assert steer[0] < p_only + 0.01 and steer[-1] > steer[0] + 0.05
    assert steer[-1] <= p_only + config.STEER_I_MAX + 1e-9
    flip = c.update(LANE, -0.2).steering
    assert -0.01 < c._steer_i < 0 and flip < -0.2


def test_steer_integral_ignores_small_error_and_can_be_turned_off(monkeypatch):
    monkeypatch.setattr(config, "OUTER_PUSH_MIN", 0.0)
    c = make()
    small = [c.update(LANE, 0.0).steering for _ in range(40)]       # 설 자리와의 차이 0.025 < STEER_I_DEADBAND
    assert max(small) - min(small) < 1e-9
    monkeypatch.setattr(config, "STEER_I", 0.0)
    c = make()
    off = [c.update(LANE, 0.1).steering for _ in range(40)]
    assert max(off) - min(off) < 1e-9


def test_pair_error_uses_both_edges_even_when_width_rejected():
    from types import SimpleNamespace as B
    from drive.controller import pair_error
    res = B(bands=[B(left=None, right=None), B(left=None, right=300), B(left=22, right=299)])  # 먼 띠: 폭 277 (버려진 띠)
    assert abs(pair_error(res, config) - ((22 + 299) / 2 - 160) / 160) < 1e-9
    assert pair_error(B(bands=[B(left=None, right=300), B(left=100, right=110)]), config) is None   # 너무 좁은 틈


def test_cross_follows_two_edge_center_otherwise_goes_straight():
    """회전 규칙 없는 교차로 직진의 기본은 라인트레이싱: 양쪽 경계가 보이는 띠 가운데로 살짝 맞추고(최대 CROSS_FOLLOW_MAX_STEER),
    그런 띠가 없으면(한쪽만 보임) 곧게 간다 (실차 run_20261130_221802: 한쪽 경계로 정한 가운데가 +0.43 으로 틀렸다)."""
    for pair, want in ((None, 0.0), (0.1, 0.1 * config.CROSS_FOLLOW_GAIN), (0.9, config.CROSS_FOLLOW_MAX_STEER)):
        c = make()
        cmd = c.update(INTERSECTION, 0.43, ["--", "--", "-R"], pair=pair)
        assert cmd.action == "CROSS" and abs(cmd.steering - min(want, config.CROSS_FOLLOW_MAX_STEER)) < 1e-9, pair


def test_lost_while_crossing_keeps_going_when_a_band_sees_both_edges():
    """실차 run_20261130_221802 8.5초: 교차로 직진 중 먼 띠만 양쪽 경계를 봤는데 폭이 익힌 폭의 1.9배라 버려져(lr)
    비전이 LOST -> 정지. 양쪽 경계를 보는 띠가 있으면 교차로 직진을 이어 간다. 아무것도 안 보이면 예전처럼 선다."""
    c = make()
    run(c, 20, INTERSECTION, None)
    acts = [c.update(LOST, None, ["--", "--", "lr"], pair=0.0).action for _ in range(10)]
    assert acts == ["CROSS"] * 10
    c = make()
    run(c, 20, INTERSECTION, None)
    assert c.update(LOST, None, ["--", "--", "--"], pair=None).action == "STOP"


def test_crossing_time_limit_does_not_stop_while_following_the_road():
    """넓은 바깥 도로는 차가 가운데면 가까운 띠에 경계가 안 들어와 직선 내내 교차로로 잡힌다. 양쪽 경계를 보는 띠를 따라가는
    동안은 교차로 직진 시간(INTERSECTION_MAX_FRAMES_WIDE)이 지나도 서지 않는다 (실차 run_20261130_222621: 12초 뒤 정지).
    따라갈 띠가 없어지면 예전처럼 선다."""
    c = make()
    c.on_sign(ev("TURN", "STRAIGHT"))
    w = [264, 287, 143]
    n = config.INTERSECTION_MAX_FRAMES_WIDE + 20
    acts = [c.update(INTERSECTION, -0.05, ["--", "LR", "LR"], widths=w, pair=-0.05).action for _ in range(n)]
    assert set(acts) == {"CROSS"}
    assert c.update(INTERSECTION, None, ["--", "--", "--"], widths=w, pair=None).action == "STOP"


def test_turn_exit_gives_up_without_lane():
    c = make()
    c.on_sign(ev("TURN", "RIGHT"))
    acts = run(c, config.TURN_ENTRY_FRAMES + config.TURN_FRAMES + config.TURN_EXIT_MAX_FRAMES + 2, LOST, None)
    assert acts[-1] == "STOP"


def test_straight_or_no_sign_crosses_then_stops():
    c = make()
    acts = run(c, config.INTERSECTION_MAX_FRAMES + 2, INTERSECTION, None)
    assert acts[0] == "CROSS" and acts[-1] == "STOP"


def test_finish_seen_far_drives_further():
    # 정지선을 멀리서(작은 y2) 확정하면 FINISH_REF_Y2 에서 확정한 것과 같은 자리에 서도록 더 간다
    c = make()
    run(c, config.FINISH_ARM_FRAMES)
    c.on_sign(SignEvent("FINISH", None, "red_line", 0.9, 0, (200, 320, 440, 330)))
    extra = round(config.FINISH_FRAMES_PER_PX * (config.FINISH_REF_Y2 - 330))
    acts = run(c, config.FINISH_DELAY_FRAMES + extra + 3)
    assert extra > 0
    assert acts[: config.FINISH_DELAY_FRAMES + extra] == ["PID"] * (config.FINISH_DELAY_FRAMES + extra)
    assert acts[-1] == "FINISH"


# ---------------------------------------------------------------- SignInterpreter
def det(cls, fid, conf=0.9, h=80, y2=300):
    return {"cls": cls, "conf": conf, "box_w": 60, "box_h": h, "box_cx": 320, "box_y2": y2, "frame_id": fid}


def test_interpreter_needs_consecutive_hits():
    it = SignInterpreter(config)
    assert it([det("stop", 1)]) == []
    out = it([det("stop", 4)])
    assert [e.kind for e in out] == ["STOP"]


def test_interpreter_filters_far_low_conf_and_unknown():
    it = SignInterpreter(config)
    for f in (1, 2, 3):
        assert it([det("stop", f, h=10), det("left", f, conf=0.2), det("crosswalk", f)]) == []


def test_interpreter_red_line_uses_position():
    it = SignInterpreter(config)
    assert it([det("red_line", 1, h=8, y2=200)]) == [] and it([det("red_line", 2, h=8, y2=200)]) == []
    it([det("red_line", 3, h=8, y2=450)])
    assert [e.kind for e in it([det("red_line", 4, h=8, y2=450)])] == ["FINISH"]


def test_interpreter_red_line_confirms_with_one_miss():
    # 정지선은 화면에 짧게 보인다. 검출 한 번(약 10 프레임)을 놓쳐도 30 프레임 안 두 번이면 확정
    it = SignInterpreter(config)
    assert it([det("red_line", 1, h=8, y2=340, conf=0.45)]) == []
    assert [e.kind for e in it([det("red_line", 22, h=8, y2=370, conf=0.45)])] == ["FINISH"]


def test_interpreter_red_line_too_far_is_ignored():
    it = SignInterpreter(config)
    assert it([det("red_line", 1, h=8, y2=300)]) == [] and it([det("red_line", 5, h=8, y2=300)]) == []


def test_interpreter_crosswalk_only_when_close_and_ahead():
    # 횡단보도는 차 바로 앞(상자 아래 끝 y2 >= min_y2, 화면 가운데를 덮음)일 때만 이벤트가 된다
    it = SignInterpreter(config)
    y2 = config.SIGN_CLASS_RULES["crosswalk"]["min_y2"]
    cw = lambda f, **k: {"cls": "crosswalk", "conf": 0.9, "frame_id": f, **k}   # noqa: E731
    evs = []
    for f in range(0, 8, 2):
        evs += it([cw(f, box_h=30, box_w=200, box_cx=320, box_y2=250),             # 멀다
                   cw(f, box_h=100, box_w=150, box_cx=100, box_y2=y2 + 20)])       # 가깝지만 옆길 (가운데를 안 덮음)
    assert evs == []
    for f in range(8, 12, 2):
        evs += it([cw(f, box_h=115, box_w=400, box_cx=405, box_y2=398)])           # 실차 사진: 횡단보도 바로 앞
    assert [e.kind for e in evs] == ["CROSSWALK"]


def test_interpreter_red_off_after_missing_runs():
    # 빨간불 이벤트를 낸 뒤 LIGHT_OFF_RUNS 번 연속 검출에서 빨간불이 안 보이면 OFF 를 한 번 낸다
    it = SignInterpreter(config)
    red = lambda f, conf=0.9: {"cls": "red_light", "conf": conf, "box_h": 100, "box_w": 40,   # noqa: E731
                               "box_cx": 200, "box_y2": 200, "frame_id": f}
    assert all(it([]) == [] for _ in range(config.LIGHT_OFF_RUNS + 1))     # 빨간불을 본 적 없으면 OFF 도 없다
    evs = it([red(1)]) + it([red(3)])
    assert [(e.kind, e.value) for e in evs] == [("LIGHT", "RED")]
    evs = []
    for _ in range(config.LIGHT_OFF_RUNS - 1):
        evs += it([])
    evs += it([red(9, conf=0.3)])             # 신뢰도가 낮아도 빨간불이 보이면 아직 켜진 것
    for _ in range(config.LIGHT_OFF_RUNS - 1):
        evs += it([])
    assert evs == []
    evs += it([])
    assert [(e.kind, e.value) for e in evs] == [("LIGHT", "OFF")]
    assert all(it([]) == [] for _ in range(5))                              # 한 번만
    evs = it([red(20)]) + it([red(22)])       # 다시 켜지면 쿨다운 없이 바로 알린다
    assert [(e.kind, e.value) for e in evs] == [("LIGHT", "RED")]


def test_interpreter_red_leaving_frame_edge_is_not_off():
    # 정지 위치에서 신호등이 화면 오른쪽 끝으로 빠지면 꺼진 건지 모른다 -> OFF 를 내지 않는다 (초록불이나 최대 대기로 출발)
    it = SignInterpreter(config)
    red = lambda f, cx: {"cls": "red_light", "conf": 0.9, "box_h": 120, "box_w": 60,   # noqa: E731
                         "box_cx": cx, "box_y2": 200, "frame_id": f}
    it([red(1, 400)])
    assert [(e.kind, e.value) for e in it([red(3, 400)])] == [("LIGHT", "RED")]
    it([red(5, 600)])                          # 오른쪽 끝 가까이(x2 = 630) 보이다가
    assert all(it([]) == [] for _ in range(config.LIGHT_OFF_RUNS * 3))      # 사라짐
    it([red(30, 400)])                         # 다시 화면 안에서 보였다가 사라지면 꺼진 것
    evs = []
    for _ in range(config.LIGHT_OFF_RUNS):
        evs += it([])
    assert [(e.kind, e.value) for e in evs] == [("LIGHT", "OFF")]


def test_interpreter_cooldown():
    it = SignInterpreter(config)
    it([det("horn", 1)])
    assert it([det("horn", 2)])
    it([det("horn", 5)])
    assert it([det("horn", 6)]) == []


def test_side_branch_turn_after_sign():
    # T자·옆길: 오른쪽 경계는 그대로이고 왼쪽만 열린다 (비전 상태는 ONE_SIDE)
    from drive.vision import ONE_SIDE
    c = make()
    c.on_sign(ev("TURN", "LEFT"))
    for _ in range(config.SIDE_CLOSED_FRAMES):
        assert c.update(LANE, 0.0, ["LR", "LR", "LR"]).action == "PID"
    acts = [c.update(ONE_SIDE, 0.0, ["-R", "-R", "-R"]).action for _ in range(config.SIDE_OPEN_FRAMES)]
    assert acts[-1] == "TURN" and c.pending_turn is None


def test_side_branch_ignored_without_closed_road_first():
    # 교차로를 막 빠져나올 때처럼 처음부터 한쪽이 열려 있으면 회전하지 않는다
    from drive.vision import ONE_SIDE
    c = make()
    c.on_sign(ev("TURN", "RIGHT"))
    acts = [c.update(ONE_SIDE, 0.0, ["L-", "L-", "LR"]).action for _ in range(10)]
    assert "TURN" not in acts and c.pending_turn == "RIGHT"


def test_spin_continues_until_new_road_is_ahead():
    # 최소 회전 시간이 지나도 새 길이 정면(중간·먼 띠 양쪽 경계, 오차 작음)에 안 보이면 계속 돈다
    from drive.vision import ONE_SIDE
    c = make()
    c.on_sign(ev("TURN", "LEFT"))
    c.update(INTERSECTION, None, ["--", "--", "--"])
    for _ in range(config.TURN_ENTRY_FRAMES + config.TURN_FRAMES + 5):
        cmd = c.update(INTERSECTION, 0.8, ["L-", "L-", "L-"])
    assert cmd.action == "TURN" and cmd.steering < 0
    acts = [c.update(ONE_SIDE, 0.05, ["L-", "LR", "LR"]).action for _ in range(config.TURN_DONE_CONFIRM)]
    assert acts[-1] == "PID"


def test_brief_road_glimpse_does_not_end_spin():
    # 도는 중 대각선 너머가 한 프레임 길처럼 보여도 회전을 끝내지 않는다
    c = make()
    c.on_sign(ev("TURN", "LEFT"))
    c.update(INTERSECTION, None, ["--", "--", "--"])
    run(c, config.TURN_ENTRY_FRAMES + config.TURN_FRAMES, INTERSECTION, None)
    assert c.update(LANE, 0.0, ["LR", "LR", "LR"]).action == "TURN"
    assert c.update(INTERSECTION, None, ["--", "--", "--"]).action == "TURN"
    assert c._turn is not None and c._turn[1] == "SPIN"


def test_side_branch_already_open_when_sign_seen():
    # 표지판을 옆길 바로 앞에 두면, 표지판을 알아볼 때 이미 옆길이 열려 있다. 그래도 돈다
    from drive.vision import ONE_SIDE
    c = make()
    for _ in range(config.SIDE_CLOSED_FRAMES):
        c.update(LANE, 0.0, ["LR", "LR", "LR"])
    for _ in range(5):
        c.update(ONE_SIDE, 0.0, ["-R", "-R", "-R"])   # 옆길이 먼저 열림
    c.on_sign(ev("TURN", "LEFT"))
    acts = [c.update(ONE_SIDE, 0.0, ["-R", "-R", "-R"]).action for _ in range(config.SIDE_OPEN_FRAMES)]
    assert acts[-1] == "TURN"


def test_turn_sign_ignored_while_crossing():
    # 직진으로 교차로를 지나는 중에 건너편 길의 우회전 표지판이 보여도 방향을 바꾸지 않는다
    c = make()
    c.on_sign(ev("TURN", "STRAIGHT"))
    run(c, 5, INTERSECTION, None)
    c.on_sign(ev("TURN", "RIGHT"))
    assert "TURN" not in run(c, 5, INTERSECTION, None)


def test_side_branch_when_hugging_far_edge():
    # 우회전 옆길에서 왼쪽 선에 붙어 가면 가까운 띠에는 오른쪽 경계가 늘 화면 밖이다. 중간 띠의 양쪽 경계로 기록을 센다
    from drive.vision import ONE_SIDE
    c = make()
    c.on_sign(ev("TURN", "RIGHT"))
    for _ in range(config.SIDE_CLOSED_FRAMES):
        assert c.update(ONE_SIDE, 0.0, ["L-", "LR", "LR"]).action == "PID"
    acts = [c.update(ONE_SIDE, 0.0, ["L-", "L-", "L-"]).action for _ in range(config.SIDE_OPEN_FRAMES)]
    assert acts[-1] == "TURN"


def test_side_window_restarts_when_sign_seen_again():
    # 느린 실차는 표지판을 처음 본 뒤 옆길까지 대기 시간보다 오래 걸린다. 다시 보면 대기 시간을 처음부터 센다
    from drive.vision import ONE_SIDE
    c = make()
    c.on_sign(ev("TURN", "LEFT"))
    for i in range(config.SIDE_TURN_WINDOW_FRAMES + 50):
        if i % 42 == 0:
            c.on_sign(ev("TURN", "LEFT"))
        c.update(LANE, 0.0, ["LR", "LR", "LR"])
    acts = [c.update(ONE_SIDE, 0.0, ["-R", "-R", "-R"]).action for _ in range(config.SIDE_OPEN_FRAMES)]
    assert acts[-1] == "TURN"


def test_hold_straight_just_before_intersection():
    # 교차로 바로 앞(중간·먼 띠 열림)에서는 가까운 띠의 한쪽 경계만 보고 조향하지 않는다
    from drive.vision import ONE_SIDE
    c = make()
    cmd = c.update(ONE_SIDE, 0.4, ["-R", "--", "--"])
    assert cmd.action == "PID" and cmd.steering == 0.0


def test_no_new_turn_until_new_lane_after_turn():
    # 좌회전을 끝낸 차가 아직 교차로 안에서 다음 길의 우회전 표지판을 봐도, 새 차선에 들어서기 전에는 돌지 않는다
    from drive.vision import ONE_SIDE
    c = make()
    c.on_sign(ev("TURN", "LEFT"))
    c.update(INTERSECTION, None, ["--", "--", "--"])
    for _ in range(config.TURN_ENTRY_FRAMES + config.TURN_FRAMES + 2):
        c.update(INTERSECTION, 0.0, ["--", "LR", "LR"])
    assert c._turn is None and c._post_turn
    c.on_sign(ev("TURN", "RIGHT"))
    assert c.pending_turn == "RIGHT"
    acts = [c.update(INTERSECTION, None, ["--", "--", "LR"]).action for _ in range(10)]
    acts += [c.update(ONE_SIDE, 0.0, ["L-", "L-", "L-"]).action for _ in range(10)]
    assert "TURN" not in acts
    for _ in range(config.POST_TURN_LANE_FRAMES if hasattr(config, "POST_TURN_LANE_FRAMES") else 8):
        c.update(LANE, 0.0, ["LR", "LR", "LR"])
    assert not c._post_turn and c.pending_turn == "RIGHT"


def test_brief_edge_loss_is_not_a_side_branch():
    # 왼쪽 선에 붙어 가다 잠깐 틀어져 중간 띠의 오른쪽 경계가 몇 프레임 화면 밖으로 나가도 우회전하지 않는다
    from drive.vision import ONE_SIDE
    c = make()
    c.on_sign(ev("TURN", "RIGHT"))
    acts = []
    for _ in range(3):
        acts += [c.update(ONE_SIDE, 0.0, ["L-", "LR", "LR"]).action for _ in range(10)]
        acts += [c.update(ONE_SIDE, 0.0, ["L-", "L-", "LR"]).action for _ in range(config.SIDE_OPEN_FRAMES - 1)]
    assert "TURN" not in acts


def test_later_sign_waits_until_current_direction_is_used():
    # 직진 표지판을 보고 교차로로 가는 중에 다음 교차로의 우회전 표지판이 보여도, 이번 교차로는 직진하고
    # 우회전은 그 다음에 쓴다
    c = make()
    c.on_sign(ev("TURN", "STRAIGHT"))
    run(c, 30)
    c.on_sign(ev("TURN", "RIGHT"))
    assert c.pending_turn == "STRAIGHT"
    acts = run(c, 20, INTERSECTION, None)
    assert "TURN" not in acts and "CROSS" in acts
    run(c, 3)
    assert c.pending_turn == "RIGHT"


def test_stale_sign_gives_way_to_later_sign():
    # 앞 방향 표지판을 오래 못 봤고 교차로도 없었으면 (잘못 본 것), 받아 둔 방향으로 바꾼다
    c = make()
    c.on_sign(ev("TURN", "LEFT"))
    c.on_sign(ev("TURN", "RIGHT"))
    run(c, config.PENDING_STALE_FRAMES + 1)
    assert c.pending_turn == "RIGHT"


def test_nearest_turn_sign_wins_in_one_frame():
    # 한 화면에 좌회전(가까움, 큰 박스)과 우회전(멀리, 작은 박스)이 보이면 가까운 것만 센다
    it = SignInterpreter(config)
    evs = []
    for fid in range(3):
        evs += it([{"cls": "left", "conf": 0.7, "box_h": 90, "box_y2": 300, "frame_id": fid},
                   {"cls": "right", "conf": 0.9, "box_h": 50, "box_y2": 200, "frame_id": fid}])
    assert [e.value for e in evs if e.kind != "TURN_SEEN"] == ["LEFT"]


def test_center_first_slows_and_steers_by_position():
    # 가운데 찾기 모드(켰을 때): 곧은 길에서 차가 많이 치우쳐 있으면 천천히 가며 치우침 쪽 반대로 조향한다
    from drive.vision import ONE_SIDE
    old = config.CENTER_FIRST
    config.CENTER_FIRST = True
    try:
        c = make()
        cmd = c.update(ONE_SIDE, 0.0, ["L-", "LR", "LR"], near=-0.4)
        assert cmd.throttle == config.CENTER_THROTTLE and cmd.steering < 0
        cmd = c.update(LANE, 0.0, ["LR", "LR", "LR"], near=0.0)
        assert cmd.throttle != config.CENTER_THROTTLE or cmd.steering == 0.0
    finally:
        config.CENTER_FIRST = old


def test_spin_continues_while_view_is_all_green():
    # 느리게 돌아 TURN_SPIN_MAX_FRAMES 가 지나도 화면이 블록의 초록만 보이면 직진으로 넘어가지 않고 계속 돈다
    from drive.vision import OFF_ROAD
    c = make()
    c.on_sign(ev("TURN", "LEFT"))
    c.update(INTERSECTION, None, ["--", "--", "--"])
    for _ in range(config.TURN_ENTRY_FRAMES + config.TURN_SPIN_MAX_FRAMES + 5):
        cmd = c.update(OFF_ROAD, None, ["--", "--", "--"])
    assert cmd.action == "TURN" and cmd.steering < 0 and c._turn[1] == "SPIN"


def test_hold_steering_briefly_when_road_disappears_in_curve():
    # 커브를 꺾던 중 잠깐 도로가 안 보이면 직전 조향을 유지하고, 계속 안 보이면 정지
    from drive.vision import OFF_ROAD
    c = make()
    last = c.update(LANE, 0.5, ["LR", "LR", "LR"])
    held = [c.update(OFF_ROAD, None, ["--", "--", "--"]) for _ in range(config.LOST_HOLD_FRAMES)]
    assert all(h.action == "PID" and h.steering == last.steering for h in held)
    assert c.update(OFF_ROAD, None, ["--", "--", "--"]).action == "STOP"


def test_block_view_mid_turn_does_not_end_spin():
    # 실차 사진: 왼쪽으로 45도쯤 돌면 블록을 정면으로 본다. 띠 경계는 LR, 오차 +0.20 이지만 상태는 OFF_ROAD.
    # 새 길로 보지 않고 계속 왼쪽으로 돈다
    from drive.vision import OFF_ROAD
    c = make()
    c.on_sign(ev("TURN", "LEFT"))
    c.update(INTERSECTION, None, ["--", "--", "--"])
    run(c, config.TURN_ENTRY_FRAMES + config.TURN_FRAMES, INTERSECTION, None)
    cmds = [c.update(OFF_ROAD, 0.197, ["LR", "LR", "LR"]) for _ in range(20)]
    assert all(m.action == "TURN" and m.steering < 0 for m in cmds)


def test_confusing_view_right_after_turn_keeps_turning():
    # 회전을 끝낸 직후 헷갈리는 화면이 나오면 PID(반대 조향)나 정지 대신 하던 방향으로 계속 돈다
    from drive.vision import OFF_ROAD
    c = make()
    c.on_sign(ev("TURN", "LEFT"))
    c.update(INTERSECTION, None, ["--", "--", "--"])
    run(c, config.TURN_ENTRY_FRAMES + config.TURN_FRAMES, INTERSECTION, None)
    for _ in range(config.TURN_DONE_CONFIRM):
        c.update(LANE, 0.0, ["LR", "LR", "LR"])
    assert c._turn is None and c._post_turn
    m = c.update(OFF_ROAD, 0.197, ["LR", "LR", "LR"])
    assert m.action == "TURN" and m.steering < 0
    assert c.update(LANE, 0.0, ["LR", "LR", "LR"]).action == "PID"


def test_side_branch_without_closed_history_far_from_intersection():
    # 실차 사진: 오른쪽 옆길이 계속 L-/L-/L- 로만 보이고 양쪽 경계(LR) 기록이 없다. 교차로에서 멀면 그래도 돈다
    from drive.vision import ONE_SIDE
    c = make()
    for _ in range(config.SIDE_AFTER_CROSS_FRAMES + 50):
        c.update(ONE_SIDE, 0.05, ["L-", "L-", "LR"])
    c.on_sign(ev("TURN", "RIGHT"))
    acts = [c.update(ONE_SIDE, 0.05, ["L-", "L-", "L-"]).action for _ in range(config.SIDE_OPEN_FRAMES)]
    assert acts[-1] == "TURN"


def test_open_side_right_after_intersection_is_not_a_branch():
    # 교차로를 막 나오면 한쪽이 열려 보인다. 그때는 옆길로 보지 않는다
    from drive.vision import ONE_SIDE
    c = make()
    run(c, 5, INTERSECTION, None)
    c.update(ONE_SIDE, 0.05, ["L-", "L-", "L-"])       # 교차로를 막 나옴
    c.on_sign(ev("TURN", "RIGHT"))
    assert c.pending_turn == "RIGHT"
    acts = [c.update(ONE_SIDE, 0.05, ["L-", "L-", "L-"]).action for _ in range(20)]
    assert "TURN" not in acts


def test_kick_when_spin_is_stuck():
    # 회전 중 화면이 그대로면(차가 블록 앞에서 멈춤) 잠깐 세게 민 뒤 원래 세기로 돌아온다
    from drive.vision import OFF_ROAD
    c = make()
    c.on_sign(ev("TURN", "LEFT"))
    c.update(INTERSECTION, None, ["--", "--", "--"])
    run(c, config.TURN_ENTRY_FRAMES, INTERSECTION, None)
    thr = [c.update(OFF_ROAD, 0.197, ["LR", "LR", "LR"]).throttle for _ in range(40)]
    first = thr.index(config.TURN_KICK_THROTTLE)
    kick = thr[first:first + config.TURN_KICK_FRAMES]
    assert kick == [config.TURN_KICK_THROTTLE] * config.TURN_KICK_FRAMES          # 짧게만
    assert thr[first + config.TURN_KICK_FRAMES] == config.TURN_THROTTLE           # 다시 원래 세기
    assert c.notice


def test_no_kick_while_view_changes():
    # 실제로 돌고 있으면(화면이 바뀜) 세게 밀지 않는다
    from drive.vision import OFF_ROAD
    c = make()
    c.on_sign(ev("TURN", "LEFT"))
    c.update(INTERSECTION, None, ["--", "--", "--"])
    run(c, config.TURN_ENTRY_FRAMES, INTERSECTION, None)
    thr = [c.update(OFF_ROAD, 0.1 + 0.03 * i, ["LR", "LR", "LR"]).throttle for i in range(20)]
    assert max(thr) == config.TURN_THROTTLE


def test_no_side_turn_when_missing_edge_is_just_off_screen():
    # 오른쪽 경계가 화면 밖이라 안 보이는 것("L?")은 열린 길이 아니다. 경적을 우회전으로 잘못 봐도 돌지 않는다
    from drive.vision import ONE_SIDE
    c = make()
    c._since_cross = 10 ** 6
    c.on_sign(ev("TURN", "RIGHT"))
    acts = [c.update(ONE_SIDE, 0.05, ["L-", "L-", "L-"], None, ["L?", "L?", "L?"]).action for _ in range(30)]
    assert "TURN" not in acts
    acts = [c.update(ONE_SIDE, 0.05, ["L-", "L-", "L-"], None, ["L-", "L-", "L-"]).action
            for _ in range(config.SIDE_OPEN_FRAMES)]
    assert acts[-1] == "TURN"


def test_real_openings_uses_expected_edge_position():
    from types import SimpleNamespace as NS
    from drive.controller import real_openings
    b = lambda e, l, r, learned: NS(edges=e, left=l, right=r, learned=learned)
    # 실차 오른쪽 옆길: 왼쪽 32 + 폭 264 = 296 < 320-10 -> 진짜 열림
    assert real_openings(NS(bands=[b("L-", 32, None, 264)]), config) == ["L-"]
    # 왼쪽에 붙음: 왼쪽 80 + 264 = 344 > 320 -> 오른쪽 경계는 화면 밖일 뿐
    assert real_openings(NS(bands=[b("L-", 80, None, 264)]), config) == ["L?"]
    # 커브: 오른쪽 236 - 264 < 0 -> 왼쪽 경계는 화면 밖
    assert real_openings(NS(bands=[b("-R", None, 236, 264)]), config) == ["?R"]


def test_turn_sign_at_horn_position_is_dropped():
    # 경적이 보였던 자리에서 곧 비슷한 크기의 우회전이 보이면 같은 경적 표지판으로 본다
    it = SignInterpreter(config)
    evs = []
    for fid in range(0, 12, 2):
        evs += it([{"cls": "horn", "conf": 0.7, "box_h": 50, "box_w": 50, "box_cx": 500, "box_y2": 200, "frame_id": fid}])
    for fid in range(12, 30, 2):
        evs += it([{"cls": "right", "conf": 0.6, "box_h": 55, "box_w": 52, "box_cx": 510, "box_y2": 210, "frame_id": fid}])
    assert not [e for e in evs if e.kind == "TURN"]


def test_turn_sign_elsewhere_after_horn_is_kept():
    it = SignInterpreter(config)
    it([{"cls": "horn", "conf": 0.7, "box_h": 50, "box_w": 50, "box_cx": 500, "box_y2": 200, "frame_id": 0}])
    evs = []
    for fid in range(2, 10, 2):
        evs += it([{"cls": "right", "conf": 0.8, "box_h": 60, "box_w": 55, "box_cx": 150, "box_y2": 220, "frame_id": fid}])
    assert [e.value for e in evs if e.kind != "TURN_SEEN"] == ["RIGHT"]


def test_turn_sign_cut_at_frame_edge_is_ignored():
    # 실차: 화면 왼쪽 끝에 반쯤 걸린 경적을 right 로 봄 (상자 x 0~29). 끝에 닿은 회전 표지판은 버린다
    it = SignInterpreter(config)
    evs = []
    for fid in range(0, 10, 2):
        evs += it([{"cls": "right", "conf": 0.7, "box_h": 102, "box_w": 29, "box_cx": 14.5, "box_y2": 169, "frame_id": fid}])
    assert evs == []
    for fid in range(10, 20, 2):   # 화면 안으로 다 들어오면 받는다
        evs += it([{"cls": "right", "conf": 0.7, "box_h": 90, "box_w": 70, "box_cx": 120, "box_y2": 200, "frame_id": fid}])
    assert [e.value for e in evs if e.kind != "TURN_SEEN"] == ["RIGHT"]


def test_invalid_both_edge_band_does_not_end_spin():
    # 실차: 30~40도 돌았을 때 블록 양옆 좁은 틈을 LR 로 읽음 (비전은 폭이 안 맞아 버림, center 없음).
    # band_edges 가 "lr" 로 바꾸므로 교차로 상태여도 회전을 끝내지 않는다
    from types import SimpleNamespace as NS
    from drive.controller import band_edges
    r = NS(bands=[NS(edges="LR", center=None), NS(edges="LR", center=None), NS(edges="LR", center=190.0)])
    assert band_edges(r) == ["lr", "lr", "LR"]
    c = make()
    c.on_sign(ev("TURN", "LEFT"))
    c.update(INTERSECTION, None, ["--", "--", "--"])
    run(c, config.TURN_ENTRY_FRAMES + config.TURN_FRAMES, INTERSECTION, None)
    cmds = [c.update(INTERSECTION, 0.2, band_edges(r)) for _ in range(10)]
    assert all(m.action == "TURN" and m.steering < 0 for m in cmds)


def test_position_term_pulls_back_to_centre():
    # 내다본 오차가 0 이어도 차 위치가 치우쳐 있으면(near) 그 반대쪽 도로 중앙으로 조향한다 (부호는 near 와 같다)
    c = make()
    m = c.update(LANE, 0.0, ["LR", "LR", "LR"], near=0.3)
    assert m.steering > 0


def test_slow_spin_ramps_up_and_does_not_exit_toward_old_road():
    # 실차 로그: 0.32 로 3초에 30도만 돌고, 60 프레임에 직진으로 넘어가 원래 길(오차 +1.0)로 오른쪽 꺾음.
    # 이제는 세기를 0.42 까지 올리며, 새 길이 정면 근처에 오기 전에는 직진으로 넘어가지 않는다
    c = make()
    c.on_sign(ev("TURN", "LEFT"))
    c.update(INTERSECTION, None, ["--", "--", "--"])
    run(c, config.TURN_ENTRY_FRAMES, INTERSECTION, None)
    # 화면은 조금씩 바뀐다 (느리게라도 돈다) -> 멈춤 감지(세게 밀기)와 구분
    cmds = [c.update(INTERSECTION, 0.4 + 0.01 * (i % 50), ["--", "L-", "L-"])
            for i in range(config.TURN_SPIN_MAX_FRAMES + 30)]
    assert all(m.action == "TURN" and m.steering < 0 for m in cmds)
    assert cmds[-1].throttle == config.TURN_THROTTLE_MAX
    assert cmds[10].throttle == config.TURN_THROTTLE
    c.update(INTERSECTION, 0.3, ["--", "LR", "LR"])   # 새 길이 정면 근처 -> 이제 회전을 마무리
    assert c._turn is None or c._turn[1] != "SPIN"


def test_oblique_turn_sign_is_ignored():
    # 비스듬히 본 직진 표지판을 right 로 읽음 (상자가 가늘다). 가로/세로 0.7 미만이면 버린다
    it = SignInterpreter(config)
    evs = []
    for fid in range(0, 10, 2):
        evs += it([{"cls": "right", "conf": 0.7, "box_h": 80, "box_w": 40, "box_cx": 400, "box_y2": 200, "frame_id": fid}])
    assert evs == []
    for fid in range(10, 20, 2):
        evs += it([{"cls": "right", "conf": 0.7, "box_h": 80, "box_w": 76, "box_cx": 400, "box_y2": 200, "frame_id": fid}])
    assert [e.value for e in evs if e.kind != "TURN_SEEN"] == ["RIGHT"]


def test_lane_offset_follows_pending_turn():
    # 평소 살짝 오른쪽, 좌회전이 정해지면 왼쪽, 우회전이면 오른쪽에 붙는다. 회전 직후에는 가운데
    c = make()
    assert c.lane_offset() == config.LANE_OFFSET
    c.on_sign(ev("TURN", "LEFT"))
    assert c.lane_offset() == -config.TURN_PREP_OFFSET
    m = c.update(LANE, 0.0, ["LR", "LR", "LR"])
    assert m.steering < 0          # 가운데에 있어도 왼쪽으로 붙으려고 조향
    c2 = make()
    c2.on_sign(ev("TURN", "RIGHT"))
    assert c2.lane_offset() == config.TURN_PREP_OFFSET


def test_turn_sign_seen_while_crossing_used_when_blocked_ahead():
    # 실차: T자 건너편 우회전 표지판이 교차로에 들어선 뒤에야 이벤트가 됨 -> 막힌 쪽으로 직진하다 LOST.
    # 받아 둔 방향으로, 앞이 막히면(먼 띠 초록 GG 또는 LOST) 바로 돈다
    from drive.vision import LOST
    c = make()
    run(c, config.CROSS_LATE_SIGN_FRAMES + 5, INTERSECTION, None)   # 표지판 없이 교차로 직진 중 (들어선 지 오래됨)
    c.on_sign(ev("TURN", "RIGHT"))
    assert c.pending_turn is None
    assert "TURN" not in run(c, 5, INTERSECTION, None)
    m = c.update(INTERSECTION, None, ["--", "--", "GG"])
    assert m.action == "TURN" and c._turn[0] == "RIGHT"
    c2 = make()
    run(c2, config.CROSS_LATE_SIGN_FRAMES + 5, INTERSECTION, None)
    c2.on_sign(ev("TURN", "LEFT"))
    assert c2.update(LOST, None, ["--", "--", "--"]).action == "TURN" and c2._turn[0] == "LEFT"


def test_turn_sign_while_crossing_open_ahead_keeps_straight():
    # 가운데 십자 교차로(앞이 열림)에서는 건너편 표지판을 봐도 계속 직진하고, 다음 교차로에 쓴다
    c = make()
    c.on_sign(ev("TURN", "STRAIGHT"))
    run(c, 3, INTERSECTION, None)
    c.on_sign(ev("TURN", "RIGHT"))
    assert "TURN" not in [c.update(INTERSECTION, None, ["--", "--", "--"]).action for _ in range(10)]
    run(c, 2)
    assert c.pending_turn == "RIGHT"


def test_straight_used_up_at_side_branch_then_next_sign_applies():
    # 직진 표지판을 보고 옆길(진짜 열린 길)을 지나치면 직진을 쓴 것. 보류했던 우회전이 다음에 쓰인다
    from drive.vision import ONE_SIDE
    c = make()
    c._since_cross = 10 ** 6
    c.on_sign(ev("TURN", "STRAIGHT"))
    c.on_sign(ev("TURN", "RIGHT"))
    assert c.pending_turn == "STRAIGHT"
    for _ in range(config.SIDE_OPEN_FRAMES):
        c.update(ONE_SIDE, 0.0, ["-R", "-R", "-R"], None, ["-R", "-R", "-R"])
    assert c.pending_turn == "RIGHT"
    acts = [c.update(ONE_SIDE, 0.0, ["-R", "-R", "-R"], None, ["-R", "-R", "-R"]).action for _ in range(15)]
    assert "TURN" not in acts                         # 같은 옆길에서 바로 돌지는 않는다


def test_same_sign_straight_and_right_picks_higher_confidence():
    # 같은 표지판에 straight(0.85)와 right(0.55, 상자가 약간 큼)가 겹쳐 나오면 straight
    it = SignInterpreter(config)
    evs = []
    for fid in range(0, 6, 2):
        evs += it([{"cls": "straight", "conf": 0.85, "box_h": 70, "box_w": 66, "box_cx": 400, "box_y2": 200, "frame_id": fid},
                   {"cls": "right", "conf": 0.55, "box_h": 74, "box_w": 70, "box_cx": 402, "box_y2": 202, "frame_id": fid}])
    assert [e.value for e in evs if e.kind != "TURN_SEEN"] == ["STRAIGHT"]


def test_vision_blocked_t_junction_is_intersection():
    # 가까운 띠는 양옆이 열리고 먼 띠는 초록(트랙 테두리) 위에서 시작 -> 교차로 (예전: LOST)
    from types import SimpleNamespace as NS
    from drive.vision import LaneDetector
    det = LaneDetector(config, flip=False)
    near = NS(edges="--", note="", center=None, wide=False, y=195)
    bands = [near, NS(edges="--", note="", center=None, wide=False, y=168),
             NS(edges="--", note="start on green", center=None, wide=False, y=141)]
    assert det._candidate(bands, near, False, 0.0) == INTERSECTION


def test_t_end_exit_turns_after_reaching_the_border():
    # 막힌 T자 끝(먼 띠 위 초록 띠 >= TEND_AHEAD_GREEN)에서 빠져나갈 때는 정해진 진입 프레임이 지나도 직진하고,
    # 먼 띠가 테두리(GG)에 닿은 뒤 TEND_EXTRA_FRAMES 더 가서 돈다. 십자 교차로는 예전 그대로
    c = make()
    c.on_sign(ev("TURN", "RIGHT"))
    c.update(INTERSECTION, None, ["--", "--", "--"], ahead=0.85)
    acts = [c.update(INTERSECTION, None, ["--", "--", "--"], ahead=0.85) for _ in range(config.TURN_ENTRY_FRAMES + 5)]
    assert all(m.steering == 0.0 for m in acts)                     # 아직 직진
    gg = [c.update(INTERSECTION, None, ["--", "--", "GG"], ahead=0.95) for _ in range(config.TEND_EXTRA_FRAMES + 1)]
    assert gg[-1].steering > 0                                       # 테두리에 닿은 뒤 우회전
    c2 = make()
    c2.on_sign(ev("TURN", "RIGHT"))
    c2.update(INTERSECTION, None, ["--", "--", "--"], ahead=0.5)
    acts = [c2.update(INTERSECTION, None, ["--", "--", "--"], ahead=0.5) for _ in range(config.TURN_ENTRY_FRAMES + 2)]
    assert acts[-1].steering > 0                                     # 십자 교차로: 정해진 진입 뒤 회전


def test_t_end_turns_when_block_covers_front_from_turn_side():
    """막힌 T자 끝: 앞을 막은 블록이 회전할 쪽에서 차 정면까지만 덮어도(먼 띠 '-R', 오른쪽 경계가 가운데보다 왼쪽) 테두리에
    닿은 것으로 보고 TEND_EXTRA_FRAMES 뒤 돈다 (실차 run_20261130_225505 109초: GG 가 안 나와 90 프레임을 다 가서 블록 바로
    앞에서 돎). 반대쪽에서 들어온 초록("L")은 예전처럼 세지 않는다 (같은 주행의 다른 우회전 두 번은 그대로 잘 돌았다)."""
    c = make()
    c.on_sign(ev("TURN", "RIGHT"))
    c.update(INTERSECTION, None, ["--", "--", "--"], ahead=0.85)
    acts = [c.update(INTERSECTION, None, ["--", "--", "-R"], ahead=0.85, wall="L") for _ in range(config.TURN_ENTRY_FRAMES)]
    assert all(m.steering == 0.0 for m in acts)                     # 반대쪽 초록: 아직 직진
    side = [c.update(INTERSECTION, None, ["--", "--", "-R"], ahead=0.85, wall="R")
            for _ in range(config.TEND_EXTRA_FRAMES + 1)]
    assert side[-1].steering > 0 and c._turn[1] == "SPIN"


def test_far_wall_reads_far_band_front():
    from types import SimpleNamespace as B
    from drive.controller import far_wall
    near = B(left=None, right=None, note="")
    assert far_wall(B(bands=[near, near, B(left=None, right=154, note="")]), config) == "R"   # 실차 109초 먼 띠
    assert far_wall(B(bands=[near, near, B(left=None, right=180, note="")]), config) is None  # 아직 정면 앞
    assert far_wall(B(bands=[near, near, B(left=220, right=None, note="")]), config) == "L"
    assert far_wall(B(bands=[near, near, B(left=40, right=300, note="")]), config) is None
    assert far_wall(B(bands=[near, near, B(left=None, right=None, note="start on green")]), config) is None


def test_late_turn_sign_right_after_entering_intersection():
    # 정한 방향 없이 교차로에 막 들어섰는데 회전 표지판이 늦게 확정됨 -> 그 방향으로 돈다 (남은 진입만큼 직진 후)
    c = make()
    run(c, 8, INTERSECTION, None)
    c.on_sign(ev("TURN", "RIGHT"))
    acts = [c.update(INTERSECTION, None, ["--", "--", "--"]) for _ in range(config.TURN_ENTRY_FRAMES)]
    assert acts[0].action == "TURN" and acts[-1].steering > 0


def test_side_opening_seen_before_sign_counts():
    # 옆길이 표지판보다 먼저 열려 있었으면, 표지판이 와도 처음부터 다시 세지 않고 바로 돈다
    from drive.vision import ONE_SIDE
    c = make()
    c._since_cross = 10 ** 6
    for _ in range(config.SIDE_OPEN_FRAMES + 6):
        c.update(ONE_SIDE, 0.0, ["L-", "L-", "L-"], None, ["L?", "L-", "L-"])
    c.on_sign(ev("TURN", "RIGHT"))
    m = c.update(ONE_SIDE, 0.0, ["L-", "L-", "L-"], None, ["L?", "L?", "L?"])   # 모두 "모름"이어도 지우지 않는다
    assert m.action == "TURN"


def test_pending_turn_and_blocked_ahead_turns_instead_of_stopping():
    # 우회전이 정해졌고 오른쪽이 열려 보였는데 앞이 섬으로 막혀 OFF_ROAD -> 멈추지 않고 우회전
    from drive.vision import ONE_SIDE, OFF_ROAD
    c = make()
    c._since_cross = 10 ** 6
    c.on_sign(ev("TURN", "RIGHT"))
    c._side_runs["L-"] = 3          # 오른쪽 옆길이 막 열려 보였다 (회전 조건까지는 못 감)
    m = c.update(OFF_ROAD, None, ["--", "--", "--"])
    assert m.action == "TURN" and c._turn[0] == "RIGHT"
    c2 = make()                      # 그쪽이 열린 적이 없으면 예전처럼 정지
    c2.on_sign(ev("TURN", "RIGHT"))
    assert c2.update(OFF_ROAD, None, ["--", "--", "--"]).action == "STOP"


def test_close_sign_shortens_side_entry():
    # 옆길 회전을 정하고 직진하는 중에 표지판이 60px 를 넘으면 직진을 줄이고 곧 돈다
    c = make()
    c._start_turn("RIGHT", 60, "옆길")
    c._turn_ambiguous = True          # 경계로는 판단이 안 되는 옆길 (모두 "모름")
    run(c, 10, INTERSECTION, None)
    c.on_sign(SignEvent("TURN", "RIGHT", "right", 0.8, 0, (500, 60, 563, 123)))
    acts = [c.update(INTERSECTION, None, ["--", "--", "--"]) for _ in range(config.SIGN_NEAR_ENTRY_FRAMES + 2)]
    assert acts[-1].steering > 0


def test_ambiguous_wide_open_side_waits_for_close_sign():
    # 실차 run_041701 (빨강): 오른쪽이 오래 "모름" -> 옆길 회전을 정해도 바로 돌지 않고, 표지판이 60px 를 넘을 때 돈다
    from drive.vision import ONE_SIDE
    c = make()
    c._since_cross = 10 ** 6
    for _ in range(300):
        c.update(ONE_SIDE, 0.0, ["L-", "L-", "L-"], None, ["L?", "L?", "L?"])
    c.on_sign(SignEvent("TURN", "RIGHT", "right", 0.8, 0, (400, 70, 445, 115)))      # 45px
    c.update(ONE_SIDE, 0.0, ["L-", "L-", "LR"], None, ["L?", "L?", "LR"])
    assert c._turn is not None and c._turn[1] == "ENTRY" and c._turn[3] == config.SIDE_AMBIG_ENTRY_FRAMES
    run(c, 30, INTERSECTION, None)
    assert c._turn[1] == "ENTRY"                                                     # 아직 직진
    c.on_sign(SignEvent("TURN", "RIGHT", "right", 0.8, 0, (500, 60, 563, 123)))      # 63px
    acts = [c.update(INTERSECTION, None, ["--", "--", "--"]) for _ in range(config.SIGN_NEAR_ENTRY_FRAMES + 2)]
    assert acts[-1].steering > 0


def test_side_seek_arcs_then_line_traces():
    # SIDE_SEEK: 옆길 회전을 정하면 직진 뒤 제자리 회전 대신 살짝 꺾으며 전진하고, 회전할 쪽 초록과 새 길이 보이면 PID
    old = config.SIDE_SEEK
    config.SIDE_SEEK = True
    try:
        c = make()
        c._start_turn("RIGHT", 3, "옆길")
        c._seek = True
        run(c, 3, INTERSECTION, None)
        arc = c.update(INTERSECTION, None, ["--", "--", "--"])
        assert arc.action == "TURN" and 0 < arc.steering < 1.0 and arc.throttle == config.SEEK_THROTTLE
        run(c, config.SEEK_MIN_FRAMES, INTERSECTION, None)
        assert c.update(LANE, 0.0, ["LR", "LR", "LR"]).action == "PID"
    finally:
        config.SIDE_SEEK = old


def test_after_curve_shift_toward_inside():
    # 오른쪽 커브(오차가 계속 +)를 크게 돌고 나오면 한동안 커브 안쪽(오른쪽)으로 붙는다. 커브 도는 중에는 붙지 않는다
    c = make()
    for _ in range(config.CURVE_HIST_FRAMES + 5):
        c.update(LANE, 0.5, ["LR", "LR", "LR"])
    assert c._in_curve_now and c.lane_offset() == config.LANE_OFFSET
    for _ in range(config.CURVE_HIST_FRAMES + 5):
        c.update(LANE, 0.05, ["LR", "LR", "LR"])
    assert c._curve_exit > 0 and c.lane_offset() == config.CURVE_EXIT_OFFSET


def test_after_curve_follow_line_before_side_turn():
    # 커브 직후 안쪽으로 붙는 동안 커브 안쪽 모서리가 "열림"처럼 보여도 바로 돌지 않는다.
    # 회전할 쪽 경계를 양쪽 경계로 다시 본 뒤 열리는 옆길에서 돈다
    from drive.vision import ONE_SIDE
    c = make()
    c._since_cross = 10 ** 6
    c.on_sign(ev("TURN", "RIGHT"))
    for _ in range(config.CURVE_HIST_FRAMES + 5):
        c.update(ONE_SIDE, 0.5, ["L-", "L-", "L-"], None, ["L-", "L-", "L-"])     # 오른쪽 커브
    acts = [c.update(ONE_SIDE, 0.05, ["L-", "L-", "L-"], None, ["L-", "L-", "L-"]).action
            for _ in range(config.CURVE_HIST_FRAMES + 10)]                          # 커브 끝, 오른쪽이 열려 보임
    assert "TURN" not in acts
    for _ in range(config.SIDE_CLOSED_FRAMES + 2):
        c.update(LANE, 0.0, ["LR", "LR", "LR"], None, ["LR", "LR", "LR"])         # 블록 경계를 다시 봄
    acts = [c.update(ONE_SIDE, 0.0, ["L-", "L-", "L-"], None, ["L-", "L-", "L-"]).action
            for _ in range(config.SIDE_OPEN_FRAMES)]                                # 진짜 옆길
    assert acts[-1] == "TURN"


def test_cross_timeout_with_held_turn_turns_instead_of_stop():
    # 실차 run_060243: 교차로 직진 중 우회전 표지판이 늦게 확정돼 보류 -> 직진이 최대 시간을 넘으면 정지 대신 우회전
    c = make()
    run(c, config.CROSS_LATE_SIGN_FRAMES + 5, INTERSECTION, None)
    c.on_sign(ev("TURN", "RIGHT"))
    acts = [c.update(INTERSECTION, None, ["--", "-R", "-R"]) for _ in range(config.INTERSECTION_MAX_FRAMES)]
    assert "STOP" not in [a.action for a in acts] and c._turn is not None and c._turn[0] == "RIGHT"


def test_same_sign_right_after_turn_is_ignored():
    # 실차 run_060120: 우회전 직후 같은 우회전 표지판을 다시 보고 우회전이 또 예약됨 -> 무시
    c = make()
    c.on_sign(ev("TURN", "RIGHT"))
    c.update(INTERSECTION, None, ["--", "--", "--"])
    run(c, config.TURN_ENTRY_FRAMES + config.TURN_FRAMES, INTERSECTION, None)
    for _ in range(config.TURN_DONE_CONFIRM):
        c.update(LANE, 0.0, ["LR", "LR", "LR"])
    assert c._post_turn
    c.on_sign(ev("TURN", "RIGHT"))
    assert c.pending_turn is None
    c.on_sign(ev("TURN", "LEFT"))     # 다른 방향은 받는다
    assert c.pending_turn == "LEFT"


def test_keep_crossing_when_lost_but_road_ahead():
    """십자 교차로 직진 중 가까운 · 중간 띠가 비고 먼 띠만 건너편 길(LR)을 보면 비전은 LOST 를 낸다. 서지 않고 계속 간다
    (실차 run_20261111_191835: 초록불인데 교차로 한가운데서 정지)."""
    c = make()
    for _ in range(5):
        c.update(INTERSECTION, None, edges=["--", "--", "--"])
    acts = [c.update(LOST, None, edges=["--", "--", "LR"]).action for _ in range(10)]
    assert "STOP" not in acts and acts[-1] == "CROSS"


def test_wide_road_turn_when_sign_leaves_frame():
    """넓은 바깥 도로: 경계가 내내 L-/L-/-R 로 안 바뀌어도, 우회전 표지판이 크게 보였다가 오른쪽 끝으로 빠져
    SIGN_GONE_FRAMES 동안 안 보이면 돈다 (실차 run_20261111_202356 옆길 지나침)."""
    from drive.signs import SignEvent
    c = Controller(config)
    c.set_running(True)
    edges = ["L-", "L-", "-R"]
    opens = ["L?", "L?", "-R"]   # 넓은 길: 블록 쪽 경계는 화면 밖이라 "모름"
    for _ in range(60):
        c.update("ONE_SIDE", -0.17, edges, opens=opens)
    c.on_sign(SignEvent("TURN", "RIGHT", "right", 0.8, 1, (500, 100, 560, 160)))
    c.on_sign(SignEvent("TURN_SEEN", "RIGHT", "right", 0.8, 1, (500, 100, 600, 200)))
    started = None
    for i in range(config.SIGN_GONE_FRAMES + 5):
        c.update("ONE_SIDE", -0.17, edges, opens=opens)
        if c.turn_started and started is None:
            started = i
    assert started is not None and started >= config.SIGN_GONE_FRAMES - 1


def test_sign_leaving_opposite_side_turns_later():
    """반대쪽(왼쪽) 끝으로 빠진 우회전 표지판(옆길 정면 건너편에 둔 표지판)도 표지판 사라짐으로 돈다. 단 SIGN_GONE_OPP_EXTRA
    만큼 더 가서 돌기 시작한다 (실차 1126: 좌회전 표지판을 T자 건너편으로 옮기자 회전 시점을 못 잡고 지나침)."""
    from drive.signs import SignEvent
    c = Controller(config)
    c.set_running(True)
    edges = ["L-", "L-", "-R"]
    opens = ["L?", "L?", "-R"]   # 넓은 길: 블록 쪽 경계는 화면 밖이라 "모름"
    for _ in range(60):
        c.update("ONE_SIDE", -0.17, edges, opens=opens)
    c.on_sign(SignEvent("TURN", "RIGHT", "right", 0.8, 1, (40, 100, 100, 160)))
    c.on_sign(SignEvent("TURN_SEEN", "RIGHT", "right", 0.8, 1, (10, 100, 110, 200)))
    started = None
    for _ in range(config.SIGN_GONE_FRAMES + 5):
        c.update("ONE_SIDE", -0.17, edges, opens=opens)
        if c.turn_started and started is None:
            started = c.turn_started
    assert started is not None and "반대쪽" in started[1]
    assert c._turn[3] == config.SIGN_GONE_ENTRY + config.SIGN_GONE_OPP_EXTRA


def _left_sign_gone_setup():
    """넓은 길: 왼쪽이 열려 보이다가(커브 출구) 좌회전 표지판이 오른쪽 끝(건너편 테두리)으로 빠진다."""
    from drive.signs import SignEvent
    c = Controller(config)
    c.set_running(True)
    for _ in range(60):
        c.update("ONE_SIDE", 0.17, ["-R", "-R", "LR"], status=["OS", "OS", "SS"])
    c.on_sign(SignEvent("TURN", "LEFT", "left", 0.8, 1, (540, 100, 600, 160)))
    c.on_sign(SignEvent("TURN_SEEN", "LEFT", "left", 0.8, 1, (530, 100, 630, 200)))
    return c


def test_sign_gone_turn_waits_while_turn_side_green_visible():
    """표지판 사라짐으로 돌 때가 됐어도 회전할 쪽(왼쪽) 초록이 가까운·중간 띠에 다 보이면 돌지 않고 차선을 따라간다.
    초록이 두 띠에서 SIGN_GONE_OPEN_FRAMES 연속 사라지면 그때 돌기 시작한다 (실차 run_20261130_222949: 섬으로 돌아 들어감)."""
    c = _left_sign_gone_setup()
    green = dict(edges=["L-", "L-", "L-"], status=["SO", "SU", "SU"])
    acts = []
    for _ in range(config.SIGN_GONE_FRAMES + 100):
        acts.append(c.update("ONE_SIDE", 0.2, **green).action)
    assert "TURN" not in acts and c._turn is None
    assert c._green_wait is not None and c.pending_turn == "LEFT"
    started = None
    for i in range(config.SIGN_GONE_OPEN_FRAMES + 2):
        c.update("ONE_SIDE", 0.0, ["--", "--", "L-"], status=["OO", "UU", "SU"])
        if c.turn_started and started is None:
            started = i
    assert started == config.SIGN_GONE_OPEN_FRAMES - 1
    assert "초록이 사라짐" in c.turn_started[1]
    assert c._turn[3] == config.SIGN_GONE_OPEN_ENTRY and c._turn[1] == "ENTRY"


def test_sign_gone_green_wait_gives_up():
    """초록이 SIGN_GONE_WAIT_MAX 동안 안 사라지면 기다림을 그만두고 회전하지 않는다."""
    c = _left_sign_gone_setup()
    acts = [c.update("ONE_SIDE", 0.2, ["L-", "L-", "L-"], status=["SO", "SU", "SU"]).action
            for _ in range(config.SIGN_GONE_FRAMES + config.SIGN_GONE_WAIT_MAX + 5)]
    assert "TURN" not in acts and c._green_wait is None and c._turn is None


def test_sign_gone_wait_only_when_turn_side_green_on_near_and_mid():
    """기다리는 것은 회전할 쪽 경계가 가까운·중간 띠에 다 보일 때뿐이다. 한 띠라도 안 보이거나 상태를 모르면 예전처럼 돈다.
    옆길 건너편 모서리가 방금 다시 보여 ENTRY_SYNC 회전 시점이 아직 안 지났으면(모서리 초록이 보여도) 기다리지 않는다."""
    c = make()
    c._status = ["SO", "SU", "SU"]
    assert c._sign_gone_must_wait("LEFT")
    assert not c._sign_gone_must_wait("RIGHT")          # 오른쪽은 열림/모름
    c._edge_back[(0, "L")] = config.ENTRY_SYNC_NEAR      # 가까운 띠에 건너편 모서리가 방금 보임
    assert not c._sign_gone_must_wait("LEFT")
    c._edge_back[(0, "L")] = config.ENTRY_SYNC_NEAR + 27   # 실차 222949: 1.8초 전에 본 섬 앞 끝
    assert c._sign_gone_must_wait("LEFT")
    c._status = ["OS", "SU", "SU"]
    assert not c._sign_gone_must_wait("LEFT")
    c._status = None
    assert not c._sign_gone_must_wait("LEFT")


def test_wide_road_small_sign_does_not_turn_at_false_intersection():
    """넓은 바깥 도로에서 회전 표지판이 지금 보이는데 아직 작으면(SIGN_FAR_H 미만) 교차로로 잡혀도 돌지 않고 차선을 따라간다
    (sim 커브 뒤 우회전: 흔들리며 커브를 나오다 교차로로 잡혀 옆길 30~50cm 앞에서 돎). 크면 돈다."""
    from drive.signs import SignEvent
    for h, should_turn in ((45, False), (70, True)):
        c = Controller(config)
        c.set_running(True)
        for _ in range(60):
            c.update("ONE_SIDE", 0.05, ["-R", "-R", "LR"], opens=["?R", "?R", "LR"])
        c.on_sign(SignEvent("TURN", "RIGHT", "right", 0.8, 1, (400, 120, 400 + h, 120 + h)))
        c.on_sign(SignEvent("TURN_SEEN", "RIGHT", "right", 0.8, 1, (400, 120, 400 + h, 120 + h)))
        cmd = c.update("INTERSECTION", 0.05, ["--", "L-", "L-"], opens=["--", "L?", "L?"])
        assert (c._turn is not None) == should_turn, (h, cmd)


def test_low_conf_red_on_green_light_still_counts_as_off():
    """빨간불에 선 뒤 신호가 초록으로 바뀌었는데 모델이 같은 신호등을 낮은 신뢰도의 빨간불로도 낼 때:
    그 빨간불은 "아직 켜짐"으로 세지 않아 꺼짐(OFF)이 나온다 (실차 run_20261114_214334: 20초 대기)."""
    it = SignInterpreter(config)
    red = lambda f, c=0.8: {"cls": "red_light", "conf": c, "box_h": 80, "box_w": 40, "box_cx": 320, "box_y2": 200, "frame_id": f}
    green = lambda f, c=0.4: {"cls": "green_light", "conf": c, "box_h": 50, "box_w": 40, "box_cx": 320, "box_y2": 200, "frame_id": f}
    evs = it([red(1)]) + it([red(3)])
    assert [e.value for e in evs if e.kind == "LIGHT"] == ["RED"]
    out = []
    for f in range(10, 40, 7):
        out += it([red(f, 0.25), green(f)])
    vals = [e.value for e in out if e.kind == "LIGHT"]
    assert vals and vals[0] in ("GREEN", "OFF")


def test_horn_sounds_once_per_sign():
    """같은 경적 표지판을 쿨다운마다 다시 봐도 한 번만 울린다."""
    c = Controller(config)
    c.set_running(True)
    c.on_sign(ev("HORN"))
    assert c._horn_frames == config.HORN_FRAMES
    for _ in range(60):
        c.update("LANE", 0.0, ["LR", "LR", "LR"])
    c.on_sign(ev("HORN"))
    assert c._horn_frames == 0


def test_horn_cut_at_frame_edge_is_ignored():
    """화면 끝에 잘린 경적 상자는 버린다 (오른쪽 끝만 보이면 우회전과 헷갈림)."""
    it = SignInterpreter(config)
    evs = []
    for f in (1, 3, 5):
        evs += it([{"cls": "horn", "conf": 0.7, "box_h": 50, "box_w": 30, "box_cx": 625, "box_y2": 200, "frame_id": f}])
    assert [e for e in evs if e.kind == "HORN"] == []


def test_right_overlapping_horn_in_same_frame_is_dropped():
    """같은 화면에서 경적 상자와 겹치는 우회전 검출은 경적을 잘못 본 것이라 버린다."""
    it = SignInterpreter(config)
    evs = []
    for f in (1, 3, 5):
        evs += it([{"cls": "horn", "conf": 0.55, "box_h": 50, "box_w": 50, "box_cx": 400, "box_y2": 200, "frame_id": f},
                   {"cls": "right", "conf": 0.6, "box_h": 52, "box_w": 50, "box_cx": 402, "box_y2": 201, "frame_id": f}])
    assert [e for e in evs if e.kind == "TURN"] == []


def test_red_seen_again_right_after_green_start_is_ignored(monkeypatch):
    """빨간불에 섰다가 꺼짐으로 출발한 직후 같은 신호등의 꺼진 빨강 등을 빨간불로 다시 봐도 서지 않는다
    (실차 run_20261115_230402: 2초 뒤 다시 서서 21초 대기). 한참 뒤의 빨간불은 다시 받는다."""
    monkeypatch.setattr(config, "RED_RIGHT_TURN", False)   # 예전 규칙: 초록불·꺼짐까지 선다
    c = make()
    c.on_sign(ev("LIGHT", "RED"))
    c.on_sign(ev("CROSSWALK"))
    assert run(c, 3)[-1] == "RED"
    c.on_sign(ev("LIGHT", "OFF"))
    run(c, 30)
    c.on_sign(ev("LIGHT", "RED"))
    c.on_sign(ev("CROSSWALK"))
    assert "RED" not in run(c, 5)
    run(c, config.LIGHT_RESTART_IGNORE_FRAMES)
    c.on_sign(ev("LIGHT", "RED"))
    c.on_sign(ev("CROSSWALK"))
    assert run(c, 3)[-1] == "RED"


def test_near_band_cut_intersection_turns_later():
    """교차로가 --/LR/LR (가까운 띠만 잘림) 으로 잡히면 진입을 NEAR_CUT_EXTRA_ENTRY 만큼 늘려 늦게 돈다
    (실차 빨강 경로 우회전이 3~5초 일찍 돌았다). 보통 교차로(--/--/LR)는 그대로."""
    def frames_to_turn(first_edges):
        c = make()
        c.pending_turn = "RIGHT"
        for _ in range(60):
            c.update(LANE, 0.0, ["LR", "LR", "LR"])
        for i in range(400):
            edges = first_edges if i == 0 else ["--", "--", "LR"]
            cmd = c.update(INTERSECTION, None, edges)
            if cmd.action == "TURN" and abs(cmd.steering) > 0.5:   # 진입(직진)을 마치고 실제로 돌기 시작
                return i
        return None
    normal, cut = frames_to_turn(["--", "--", "LR"]), frames_to_turn(["--", "LR", "LR"])
    assert normal is not None and cut is not None
    assert abs((cut - normal) - config.NEAR_CUT_EXTRA_ENTRY) <= 2


def test_near_band_cut_does_not_delay_left_turn():
    """가까운 띠만 잘린 교차로라도 좌회전은 늦추지 않는다 (NEAR_CUT_EXTRA_DIRS, 실차 run_20261116_005205)."""
    def frames_to_turn(first_edges):
        c = make()
        c.pending_turn = "LEFT"
        for _ in range(60):
            c.update(LANE, 0.0, ["LR", "LR", "LR"])
        for i in range(400):
            cmd = c.update(INTERSECTION, None, first_edges if i == 0 else ["--", "--", "-R"])
            if cmd.action == "TURN" and abs(cmd.steering) > 0.5:
                return i
        return None
    assert abs(frames_to_turn(["--", "LR", "LR"]) - frames_to_turn(["--", "--", "-R"])) <= 2


def test_blocked_t_uses_latest_turn_sign():
    """막힌 T자: 앞서 정해 둔 우회전이 남아 있어도 T자 앞에서 마지막으로 확정된 좌회전 표지판을 따른다
    (실차 1126: 좌회전 표지판을 T자 건너편으로 옮기자 우회전)."""
    c = make()
    c.on_sign(ev("TURN", "RIGHT"))
    run(c, 10)
    c.on_sign(ev("TURN", "LEFT"))          # 앞 방향이 남아 있어 '다음 교차로용'으로 받아 둔다
    assert c.pending_turn == "RIGHT"
    run(c, 10)
    c.update(INTERSECTION, None, ["--", "--", "--"], ahead=0.9)
    assert c._turn is not None and c._turn[0] == "LEFT"


def test_blocked_t_keeps_direction_when_no_recent_other_sign():
    c = make()
    c.on_sign(ev("TURN", "RIGHT"))
    run(c, 10)
    c.update(INTERSECTION, None, ["--", "--", "--"], ahead=0.9)
    assert c._turn is not None and c._turn[0] == "RIGHT"


def test_same_sign_majority_vote():
    """같은 표지판을 좌·우로 섞어 읽으면 더 많이 읽힌 방향을 쓴다. 좌회전 2번 뒤 우회전 1번은 좌회전으로 본다."""
    it = SignInterpreter(config)
    lr = lambda c, f, cx=420: {"cls": c, "conf": 0.8, "box_w": 70, "box_h": 70, "box_cx": cx, "box_y2": 200, "frame_id": f}  # noqa: E731
    evs = it([lr("left", 1)]) + it([lr("left", 4)])
    assert [e.value for e in evs if e.kind == "TURN"] == ["LEFT"]
    out = it([lr("right", 20, cx=440)])
    assert not [e for e in out if e.kind in ("TURN", "TURN_SEEN") and e.value == "RIGHT"]


def test_first_misread_is_corrected_by_majority_and_pending_fixed():
    """처음에 우회전으로 잘못 읽어도 같은 표지판을 좌회전으로 더 많이 읽으면 좌회전 이벤트가 나고, 컨트롤러는 다음 교차로용으로
    미루지 않고 정한 방향을 좌회전으로 바로잡는다 (실차 run_20261126_125325)."""
    it = SignInterpreter(config)
    c = make()
    lr = lambda cl, f: {"cls": cl, "conf": 0.8, "box_w": 70, "box_h": 70, "box_cx": 450, "box_y2": 200, "frame_id": f}  # noqa: E731
    for d in (lr("right", 1), lr("right", 4), lr("left", 12), lr("left", 20), lr("left", 28), lr("left", 60), lr("left", 64)):
        for e in it([d]):
            c.on_sign(e)
        run(c, 2)
    assert c.pending_turn == "LEFT"


def test_real_opposite_sign_elsewhere_still_counts():
    it = SignInterpreter(config)
    lr = lambda c, f, cx: {"cls": c, "conf": 0.8, "box_w": 70, "box_h": 70, "box_cx": cx, "box_y2": 200, "frame_id": f}  # noqa: E731
    it([lr("left", 1, 100)]); it([lr("left", 4, 100)])
    out = it([lr("right", 20, 500)]) + it([lr("right", 24, 500)])
    assert [e.value for e in out if e.kind == "TURN"] == ["RIGHT"]


def test_centered_big_turn_sign_means_blocked_t():
    """테두리 초록 비율이 모자라도, 정한 방향 표지판이 화면 가운데에 크게 보였으면 막힌 T자로 본다
    (실차 run_20261126_122857 84초: 일반 교차로로 일찍 돌아 블록 모서리를 밟음)."""
    from drive.signs import SignEvent
    for cx, tend in ((320, True), (580, False)):
        c = make()
        c.on_sign(SignEvent("TURN", "RIGHT", "right", 0.8, 1, (cx - 40, 100, cx + 40, 190)))
        c.on_sign(SignEvent("TURN_SEEN", "RIGHT", "right", 0.8, 1, (cx - 40, 100, cx + 40, 190)))
        run(c, 5)
        c.update(INTERSECTION, None, ["--", "--", "--"], ahead=0.3)
        assert c._turn is not None and ("막힌 T자" in c.turn_started[1]) == tend, cx


def test_oblique_box_of_already_confirmed_turn_sign_is_tracked():
    """이미 확정한 좌회전 표지판은 비스듬해 가늘어져도 계속 따라간다 (TURN_SEEN). 처음 보는 가는 상자는 여전히 버린다."""
    it = SignInterpreter(config)
    d = lambda c, f, w: {"cls": c, "conf": 0.8, "box_w": w, "box_h": 80, "box_cx": 500, "box_y2": 200, "frame_id": f}  # noqa: E731
    assert not [e for e in it([d("right", 1, 45)]) if e.kind == "TURN_SEEN"]     # 처음부터 가늘면 버림
    it([d("left", 10, 70)]); it([d("left", 13, 70)])                               # 좌회전 확정
    seen = [e for e in it([d("left", 60, 45)]) if e.kind == "TURN_SEEN"]
    assert seen and seen[0].value == "LEFT"


def test_straight_sign_is_kept_on_wide_road_with_one_side_out_of_frame():
    """넓은 바깥 도로에서 한쪽 경계가 화면 밖(-R)이어도 직진 예약을 지우지 않는다 (실차 1126: 교차로 전에 직진을 잊음)."""
    c = make()
    for _ in range(60):
        c.update(LANE, 0.0, ["-R", "-R", "LR"], widths=[290, 260, 190])
    c.on_sign(ev("TURN", "STRAIGHT"))
    for _ in range(40):
        c.update(LANE, 0.0, ["-R", "-R", "LR"], widths=[290, 260, 190])
    assert c.pending_turn == "STRAIGHT"


def test_big_sign_gone_mid_frame_still_turns_and_failure_is_logged():
    """아주 크게 보인 표지판은 화면 끝에 닿지 않고 사라져도 지나친 것으로 본다. 작은 표지판이면 돌지 않고, 왜 안 돌았는지 남긴다."""
    from drive.signs import SignEvent
    for h, should in ((100, True), (40, False)):
        c = Controller(config)
        c.set_running(True)
        edges, opens = ["L-", "L-", "-R"], ["L?", "L?", "-R"]
        for _ in range(60):
            c.update("ONE_SIDE", -0.17, edges, opens=opens)
        box = (420, 100, 420 + h * 0.8, 100 + h)
        c.on_sign(SignEvent("TURN", "RIGHT", "right", 0.8, 1, box))
        c.on_sign(SignEvent("TURN_SEEN", "RIGHT", "right", 0.8, 1, box))
        started, notes = None, []
        for _ in range(config.SIGN_GONE_MAX_AGE + 5):
            c.update("ONE_SIDE", -0.17, edges, opens=opens)
            if c.notice:
                notes.append(c.notice)
            if c.turn_started and started is None:
                started = c.turn_started
        assert (started is not None) == should, h
        if not should:
            assert any("표지판 사라짐 회전 안 함" in n for n in notes)


def test_blocked_t_lower_threshold_on_wide_road_only():
    """넓은 길에서는 앞 테두리 0.58 이상이면 막힌 T자 (실차 0.61~0.81). 좁은 길은 0.75 그대로."""
    for widths, tend in (([290, 270, 190], True), ([233, 189, 150], False)):
        c = make()
        c.on_sign(ev("TURN", "RIGHT"))
        for _ in range(5):
            c.update(LANE, 0.0, ["LR", "LR", "LR"], widths=widths)
        c.update(INTERSECTION, None, ["--", "--", "--"], ahead=0.65, widths=widths)
        assert c._turn is not None and ("막힌 T자" in c.turn_started[1]) == tend, widths


def test_sign_gone_flips_toward_open_side_when_turn_side_closed():
    """정한 방향(오른쪽)이 내내 막혀 있고 왼쪽만 열려 있었으면, 같은 표지판을 반대로 읽은 것으로 보고 왼쪽으로 돈다
    (실차 140253: 오른쪽 테두리의 좌회전 표지판을 right 로 다섯 번 읽음). 양쪽 다 막혀 있으면 돌지 않는다."""
    from drive.signs import SignEvent
    for edges, expect in ((["-R", "-R", "LR"], "LEFT"), (["LR", "LR", "LR"], None)):
        c = Controller(config)
        c.set_running(True)
        for _ in range(120):
            c.update("ONE_SIDE", 0.0, edges, widths=[290, 265, 190])
        c.on_sign(SignEvent("TURN", "RIGHT", "right", 0.8, 1, (500, 100, 600, 200)))
        c.on_sign(SignEvent("TURN_SEEN", "RIGHT", "right", 0.8, 1, (540, 100, 630, 200)))
        started = None
        for _ in range(config.SIGN_GONE_MAX_AGE + 5):
            c.update("ONE_SIDE", 0.0, edges, widths=[290, 265, 190])
            if c.turn_started and started is None:
                started = c.turn_started
        if expect is None:
            assert started is None or "표지판" not in started[1]
        else:
            assert started is not None and started[0] == expect, started

def test_wide_road_turn_toward_closed_side_is_flipped():
    """넓은 길에서 회전할 쪽(오른쪽)이 내내 막혀 있고 왼쪽만 열려 있었으면 교차로에서 왼쪽으로 돈다 (실차 135543)."""
    c = make()
    w = [290, 270, 190]
    for _ in range(80):
        c.update("ONE_SIDE", 0.0, ["-R", "-R", "-R"], widths=w)
    c.on_sign(ev("TURN", "RIGHT"))
    for _ in range(60):
        c.update("ONE_SIDE", 0.0, ["-R", "-R", "LR"], widths=w)
    for _ in range(200):
        c.update(INTERSECTION, None, ["--", "--", "-R"], widths=w)
        if c._turn is not None:
            break
    assert c._turn is not None and c._turn[0] == "LEFT"


def test_t_end_turn_with_both_sides_closed_is_not_flipped():
    """양쪽 다 막혀 있던 길(T자로 가는 세로 도로)은 뒤집지 않는다."""
    c = make()
    w = [290, 270, 190]
    for _ in range(150):
        c.update(LANE, 0.0, ["LR", "LR", "LR"], widths=w)
    c.on_sign(ev("TURN", "RIGHT"))
    c.update(INTERSECTION, None, ["--", "--", "--"], ahead=0.8, widths=w)
    assert c._turn is not None and c._turn[0] == "RIGHT"


def test_same_sign_opposite_read_is_dropped_when_turn_starts():
    """좌회전 표지판을 한 번 right 로 잘못 읽어 '다음 교차로용'으로 받아 둔 것은 좌회전을 시작할 때 버린다
    (실차 142434: 좌회전 직후 받아 둔 우회전으로 큰길로 되돌아감)."""
    from drive.signs import SignEvent
    c = make()
    c.on_sign(SignEvent("TURN", "LEFT", "left", 0.8, 1, (430, 100, 500, 170)))
    run(c, 10)
    c.on_sign(SignEvent("TURN", "RIGHT", "right", 0.7, 30, (580, 100, 650, 170)))   # 같은 자리 바로잡기(1.5배)보다는 멂
    assert c._deferred_turn == "RIGHT"
    c._start_turn("LEFT", 5, "시험")
    assert c._deferred_turn is None


def test_wide_road_crossing_lasts_longer_before_stop():
    """넓은 길 감속 직진은 INTERSECTION_MAX_FRAMES_WIDE 까지 간다 (실차 1129: 6초 만에 횡단보도 위에서 정지)."""
    c = make()
    w = [290, 270, 190]
    for _ in range(10):
        c.update(LANE, 0.0, ["LR", "LR", "LR"], widths=w)
    acts = [c.update(INTERSECTION, None, ["--", "LR", "LR"], widths=w).action
            for _ in range(config.INTERSECTION_MAX_FRAMES + 20)]
    assert "STOP" not in acts


def test_near_cut_delay_counts_from_first_intersection_frame():
    """가까운 띠만 잘린 교차로의 늦추기는 처음 잡힌 순간부터 센다: 그 뒤 회전 시작이 미뤄진 프레임만큼 줄어든다
    (실차 run_20261129_231956)."""
    c = make()
    c.pending_turn = "RIGHT"
    for _ in range(10):
        c.update(LANE, 0.0, ["LR", "LR", "LR"])
    c.update(INTERSECTION, None, ["--", "LR", "LR"])   # 교차로로 처음 잡힘 (가까운 띠만 잘림)
    c._turn = None
    c._run_frames += 30                                # 30 프레임 미뤄진 것처럼
    c._intersection(["--", "-R", "LR"])
    assert c._turn is not None
    assert c._turn[3] == config.TURN_ENTRY_FRAMES + config.NEAR_CUT_EXTRA_ENTRY - 30 - 1 or \
        abs(c._turn[3] - (config.TURN_ENTRY_FRAMES + config.NEAR_CUT_EXTRA_ENTRY - 30)) <= 2


def test_car_position_estimate_ignored_when_it_contradicts_lane_error():
    """차 위치 추정(near)이 내다본 오차와 반대 방향으로 크게 다르면 쓰지 않는다: 도로가 오른쪽이면 오른쪽으로 조향
    (실차 run_20261129_233338: 회전 뒤 조향이 오차와 반대여서 지그재그)."""
    c = make()
    for _ in range(80):
        cmd = c.update(ONE_SIDE, 0.30, ["L-", "L-", "LR"], near=-0.70)
    assert cmd.action == "PID" and cmd.steering > 0


# ---------------------------------------------------------------- 회전 시작점을 옆길 건너편 모서리에 맞추기 (2026-11-30)
def _spin_frame(c, frames):
    """frames: (state, edges, status) 목록을 차례로 넣고, 제자리 회전(|조향| = 1)이 시작된 프레임 번호를 돌려준다."""
    for i, (state, edges, status) in enumerate(frames):
        cmd = c.update(state, None, edges, status=status)
        if cmd.action == "TURN" and abs(cmd.steering) > 0.5:
            return i
    return None


def test_pivot_synced_to_far_corner_seen_in_mid_band():
    """회전할 쪽 경계가 중간 띠에서 '진짜 열림'으로 오래 이어지다(옆길 입구) 다시 보이면(건너편 모서리), 진입 길이와 상관없이
    그 뒤 ENTRY_SYNC_MID 프레임에 돈다."""
    c = make()
    c._start_turn("RIGHT", 300, "교차로")
    mouth = [(INTERSECTION, ["--", "L-", "LR"], ["UU", "SO", "SS"])] * (config.ENTRY_SYNC_GONE_MIN + 5)
    corner = [(INTERSECTION, ["--", "LR", "LR"], ["UU", "SS", "SS"])] * 80
    i = _spin_frame(c, mouth + corner)
    assert i is not None
    assert abs(i - (len(mouth) + config.ENTRY_SYNC_MID)) <= 2


def test_edge_out_of_frame_is_not_a_landmark():
    """경계가 화면 밖이라 안 보인 것("U")은 옆길 입구로 세지 않는다: 다시 보여도 회전 시점을 바꾸지 않는다
    (넓은 길에서 차가 한쪽에 있으면 반대쪽 경계는 늘 화면 밖이다)."""
    c = make()
    c._start_turn("RIGHT", 100, "교차로")
    unknown = [(INTERSECTION, ["--", "L-", "LR"], ["UU", "SU", "SS"])] * 40
    seen = [(INTERSECTION, ["--", "LR", "LR"], ["UU", "SS", "SS"])] * 100
    i = _spin_frame(c, unknown + seen)
    assert i is not None and i >= 98


def test_entry_waits_while_mid_band_still_in_the_mouth():
    """진입이 끝났는데 중간 띠가 아직 옆길 입구(회전할 쪽 진짜 열림)면 ENTRY_HOLD_MAX 까지 더 간다 (일찍 돌아 안쪽 모서리를 밟지 않게)."""
    c = make()
    c._start_turn("RIGHT", 5, "교차로")
    mouth = [(INTERSECTION, ["--", "L-", "LR"], ["UU", "SO", "SS"])] * 200
    i = _spin_frame(c, mouth)
    assert i is not None and 5 + config.ENTRY_HOLD_MAX - 2 <= i <= 5 + config.ENTRY_HOLD_MAX + 3


def test_blocked_t_turn_is_not_synced():
    """막힌 T자에서 받아 둔 방향으로 도는 회전은 건너편 모서리가 없으니 맞추지 않는다."""
    c = make()
    c._start_turn("RIGHT", 3, "막힌 T자")
    mouth = [(INTERSECTION, ["--", "L-", "LR"], ["UU", "SO", "SS"])] * 50
    i = _spin_frame(c, mouth)
    assert i is not None and i <= 5


def test_relaxed_turn_exit_counts_as_post_turn():
    """덜 맞춘 채(EXIT 경로) 끝난 회전도 회전 직후로 다룬다: 차 위치 보정·설 자리를 쓰지 않고 새 회전을 시작하지 않는다
    (실차 22번 중 17번이 이 경로였고 직후 조향이 반대로 나가거나 바로 다음 회전이 나왔다)."""
    c = make()
    c._turn = ["RIGHT", "EXIT", 0, 40]
    assert c._turning(LANE, 0.3, ["L-", "L-", "LR"]) is None
    assert c._turn is None and c._post_turn and c._post_dir == "RIGHT"
    cmd = c.update(ONE_SIDE, 0.3, ["L-", "L-", "LR"], near=-0.7)
    assert cmd.action == "PID" and cmd.steering > 0      # 내다본 오차만 따라간다 (near -0.7 은 쓰지 않음)


def test_edge_status_marks_real_opening_and_out_of_frame():
    from drive.controller import edge_status
    from drive.vision import Band
    from types import SimpleNamespace

    def band(left, right, learned, start=160):
        b = Band("b", 100, 12, 1.0, start=start, learned=learned)
        b.left, b.right = left, right
        if left is not None and right is not None:
            b.center = (left + right) / 2
        return b
    res = SimpleNamespace(bands=[band(40, None, 200),      # 오른쪽 경계가 있어야 할 자리 240: 화면 안 -> 진짜 열림
                                 band(100, None, 260),     # 360: 화면 밖 -> 모름
                                 band(None, None, 200),    # 60 / 260: 양쪽 다 화면 안 -> 둘 다 진짜 열림
                                 band(None, None, 320),    # 0 / 320: 화면 밖 -> 모름
                                 band(60, 250, 200)])
    assert edge_status(res, config) == ["SO", "SU", "OO", "UU", "SS"]


STRAIGHT = ["LR", "LR", "LR"]


def _cruise_run(c, n, error=0.0, edges=STRAIGHT):
    return [c.update(LANE, error, edges) for _ in range(n)]


def test_cruise_raises_speed_on_a_straight_after_a_second():
    c = make()
    cmds = _cruise_run(c, config.CRUISE_AFTER_FRAMES)
    base = cmds[-1].throttle
    assert all(abs(x.throttle - base) < 1e-9 for x in cmds)          # 출발 뒤 1초는 그대로
    cmds = _cruise_run(c, 40)
    ts = [x.throttle for x in cmds]
    assert all(b - a <= config.CRUISE_RAMP + 1e-9 for a, b in zip([base] + ts, ts))   # 조금씩 올린다
    assert abs(ts[-1] - config.CRUISE_THROTTLE) < 1e-9
    assert all(x.action == "PID" for x in cmds)


def test_cruise_drops_at_once_when_the_road_is_not_straight():
    for breaker in ("edges", "steer", "pending", "seen", "red", "slow"):
        c = make()
        _cruise_run(c, 80)
        assert abs(c.update(LANE, 0.0, STRAIGHT).throttle - config.CRUISE_THROTTLE) < 1e-9
        if breaker == "edges":
            t = c.update(LANE, 0.0, ["LR", "LR", "L-"]).throttle
        elif breaker == "steer":
            x = c.update(LANE, 0.6, STRAIGHT)
            assert abs(x.steering) > config.CRUISE_MAX_STEER
            c2 = make()
            t, base = x.throttle, c2.update(LANE, 0.6, STRAIGHT).throttle
            assert abs(t - base) < 1e-9
            continue
        elif breaker == "pending":
            c.pending_turn = "LEFT"
            t = c.update(LANE, 0.0, STRAIGHT).throttle
        elif breaker == "seen":
            c.on_sign(ev("TURN_SEEN", "LEFT"))
            t = c.update(LANE, 0.0, STRAIGHT).throttle
        elif breaker == "red":
            c._red_on = True
            t = c.update(LANE, 0.0, STRAIGHT).throttle
        else:
            c.on_sign(ev("SPEED", 0.2))
            t = c.update(LANE, 0.0, STRAIGHT).throttle
        # 예약된 회전이 있으면 설 자리가 바뀌어 바깥 바퀴 밀기(0.37)가 켜질 수 있다: 세기 대신 순항 올림이 꺼졌는지를 본다
        assert c._cruise_add == 0.0 and (breaker == "pending" or t < config.BASE_THROTTLE + 0.01), breaker


def test_cruise_starts_over_after_a_stop():
    c = make()
    _cruise_run(c, 80)
    c.on_sign(ev("STOP"))
    assert c.update(LANE, 0.0, STRAIGHT).action == "STOP"
    run(c, config.STOP_WAIT_FRAMES)
    cmds = _cruise_run(c, config.CRUISE_AFTER_FRAMES)
    assert all(x.throttle < config.BASE_THROTTLE + 0.01 for x in cmds if x.action == "PID")   # 다시 출발한 뒤 1초는 평소 세기


def test_cruise_off_when_zero(monkeypatch):
    monkeypatch.setattr(config, "CRUISE_THROTTLE", 0.0)
    c = make()
    cmds = _cruise_run(c, 100)
    assert max(x.throttle for x in cmds) < config.BASE_THROTTLE + 0.01


def _spin_cmds(c, n=40):
    """표지판 좌회전 -> 교차로에서 진입 직진 -> 회전. 진입 프레임 수와 회전 구간 명령을 돌려준다."""
    c.on_sign(ev("TURN", "LEFT"))
    entry = 0
    for _ in range(400):
        c.update(INTERSECTION, None)
        if c._turn is not None and c._turn[1] == "SPIN":
            break
        entry += 1
    assert c._turn is not None and c._turn[1] == "SPIN"
    return entry, [c.update(INTERSECTION, None) for _ in range(n)]


def test_turn_spins_in_place_after_going_further_and_stopping(monkeypatch):
    monkeypatch.setattr(config, "TURN_SPIN_INNER", None)
    base_entry, base = _spin_cmds(make())
    assert all(x.inner is None and x.throttle > 0 for x in base)       # 예전 방식: 안쪽 바퀴 정지, 바로 돈다
    monkeypatch.setattr(config, "TURN_SPIN_INNER", -0.30)
    entry, cmds = _spin_cmds(make())
    assert entry == base_entry + config.TURN_SPIN_ENTRY_EXTRA           # 그만큼 더 직진한다
    pause = config.TURN_SPIN_PAUSE_FRAMES
    assert all(x.throttle == 0.0 and x.steering == 0.0 and x.action == "TURN" for x in cmds[:pause])   # 돌기 전에 선다
    spin = cmds[pause:pause + 10]
    assert all(x.inner == -0.30 and x.throttle >= config.TURN_THROTTLE and x.steering == -config.TURN_STEERING for x in spin)
