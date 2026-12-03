"""PID 조향, 속도 계산, 상태별 동작, 표지판 이벤트 처리 (교차로 회전, 정지, 신호등, 정지선).

PID 사용 방식은 Donkeycar LineFollower (donkeycar/parts/line_follower.py,
https://github.com/autorope/donkeycar)를 참고했다.
Copyright (c) 2017 Will Roscoe, MIT License. 전문은 drive/LICENSE-donkeycar 참고.

원본과 다른 점:
  - 목표는 항상 화면 중앙(오차 0). 첫 프레임 위치를 목표로 삼는 TARGET_PIXEL=None 방식은 쓰지 않는다.
  - 도로를 못 찾으면 직전 조향/속도를 유지하지 않고 정지한다.
  - dt를 1/LOOP_HZ로 고정해 넘긴다 (offline에서도 같은 D항).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

from simple_pid import PID

from drive.motors import mix
from drive.vision import INTERSECTION, LANE, LOST, OFF_ROAD, ONE_SIDE

PID_STATES = (LANE, ONE_SIDE)


def near_error(res, cfg):
    """차가 도로 가운데에서 얼마나 벗어났는지 추정 (-1~1, 가까운 띠 화면 폭 기준). 없으면 None.
    카메라는 앞만 본다. 차가 가운데 쪽으로 비스듬히 향하면 가까운 띠의 도로 중앙은 화면 가운데에 와도 차는 아직
    치우쳐 있다. 그래서 가까운 띠와 중간 띠의 도로 중앙을 이은 선을 차 쪽으로 CENTER_EXTRAP 배 연장한다."""
    if not res.bands or res.bands[0].center is None:
        return None
    half = cfg.PROC_SIZE[0] / 2.0
    e_near = (res.bands[0].center - half) / half
    e = e_near
    if len(res.bands) > 1 and res.bands[1].center is not None:
        e_mid = (res.bands[1].center - half) / half
        e = e_near + getattr(cfg, "CENTER_EXTRAP", 1.0) * (e_near - e_mid)
    return max(-1.0, min(1.0, e))


def pair_error(res, cfg):
    """양쪽 경계를 모두 찾은 가장 가까운 띠의 두 경계 가운데 (-1~1). 폭이 익힌 도로 폭과 안 맞아 비전이 버린 띠(center 없음)도
    쓴다: 교차로를 건너며 앞의 넓은 길을 보면 폭이 다르지만 두 경계의 가운데는 맞다. 없으면 None. 교차로 직진 라인트레이싱용."""
    half = cfg.PROC_SIZE[0] / 2.0
    for b in res.bands:
        if b.left is not None and b.right is not None and b.right - b.left >= getattr(cfg, "MIN_ROAD_WIDTH_PX", 30):
            return max(-1.0, min(1.0, ((b.left + b.right) / 2.0 - half) / half))
    return None


def far_wall(res, cfg):
    """먼 띠에서 차 정면(화면 가운데)이 한쪽에서 들어온 초록에 덮였나. 오른쪽 경계만 있고 그 경계가 가운데보다 왼쪽이면 "R"
    (초록이 오른쪽에서 가운데를 넘어옴), 왼쪽 경계만 있고 가운데보다 오른쪽이면 "L", 아니면 None.
    막힌 T자 끝 회전용: 앞을 막은 블록이 화면 한쪽만 덮으면 띠가 도로 위에서 시작해 "GG" 가 끝내 안 나온다."""
    if not res.bands:
        return None
    b = res.bands[-1]
    if getattr(b, "note", "") == "start on green":
        return None
    half = cfg.PROC_SIZE[0] / 2.0
    if b.right is not None and b.left is None and b.right <= half:
        return "R"
    if b.left is not None and b.right is None and b.left >= half:
        return "L"
    return None


def band_edges(res):
    """컨트롤러에 넘기는 띠별 경계. 양쪽 경계를 찾았지만 폭이 평소 도로 폭과 안 맞아 비전이 버린 띠(center 없음)는
    "lr" 로 바꾼다. 실차: 왼쪽으로 30~40도 돌았을 때 블록 양옆 좁은 틈을 "LR" 로 넘겨, 새 길로 보고 회전을 끝냈다."""
    # 초록 위에서 시작한 띠(앞이 트랙 테두리·블록으로 막힘)는 "GG"
    return ["GG" if getattr(b, "note", "") == "start on green" else
            "lr" if b.edges == "LR" and b.center is None else b.edges for b in res.bands]


def real_openings(res, cfg):
    """띠마다 경계가 없는 쪽이 '진짜 열린 길'인지. 반대쪽 경계 + 평소 도로 폭으로 없는 경계가 있어야 할 자리를 구해,
    그 자리가 화면 안쪽(SIDE_OPEN_MARGIN px 이상)인데 경계가 없으면 열린 길이다. 화면 밖이면 차가 비스듬하거나
    한쪽에 붙어서 안 보이는 것이라 알 수 없다. 결과는 edges 와 같은 꼴: "L-" 은 오른쪽이 진짜 열림, "L?" 는 모름."""
    w = cfg.PROC_SIZE[0]
    margins = getattr(cfg, "SIDE_OPEN_MARGIN", (10, 30, 30))
    out = []
    for i, b in enumerate(res.bands):
        m = margins[min(i, len(margins) - 1)]
        e = b.edges
        if e == "L-" and b.left is not None and b.learned:
            e = "L-" if b.left + b.learned <= w - m else "L?"
        elif e == "-R" and b.right is not None and b.learned:
            e = "-R" if b.right - b.learned >= m else "?R"
        out.append(e)
    return out


def edge_status(res, cfg):
    """띠마다 왼쪽·오른쪽 경계의 상태 두 글자. "S" 보임, "O" 진짜 열림(경계가 있어야 할 자리가 화면 안인데 없다),
    "U" 모름(있어야 할 자리가 화면 밖이거나 판단할 수 없다). 예: "SO" = 왼쪽 경계는 보이고 오른쪽은 진짜 열림.
    real_openings 와 같은 기준이되 양쪽 다 없는 띠("--")도 직전 중앙 ± 익힌 폭/2 로 판단한다. 넓은 바깥 도로(28cm)는
    가까운 띠에서 폭이 화면을 거의 채워, 경계가 안 보여도 화면 밖에 있을 뿐인 경우가 많다 -> 그때는 "U"."""
    w = cfg.PROC_SIZE[0]
    margins = getattr(cfg, "SIDE_OPEN_MARGIN", (10, 30, 30))
    out = []
    for i, b in enumerate(res.bands):
        m = margins[min(i, len(margins) - 1)]
        if getattr(b, "note", "") == "start on green" or (b.edges == "LR" and b.center is None):
            out.append("UU")
            continue
        L = "S" if b.left is not None else "U"
        R = "S" if b.right is not None else "U"
        if b.learned:
            if b.left is not None and b.right is None:
                R = "O" if b.left + b.learned <= w - m else "U"
            elif b.right is not None and b.left is None:
                L = "O" if b.right - b.learned >= m else "U"
            elif b.left is None and b.right is None:
                L = "O" if b.start - b.learned / 2.0 >= m else "U"
                R = "O" if b.start + b.learned / 2.0 <= w - m else "U"
        out.append(L + R)
    return out


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


@dataclass
class Command:
    throttle: float = 0.0
    steering: float = 0.0
    action: str = "STOP"   # PID / CROSS / TURN (움직임) | STOP / PAUSE / RED / FINISH (정지)
    horn: bool = False
    inner: Optional[float] = None   # 정하면 안쪽 바퀴(조향 쪽) PWM 을 이 값으로 (음수 = 역회전). 회전 중 밀기에서만 쓴다


class Controller:
    def __init__(self, cfg):
        self.cfg = cfg
        self.dt = 1.0 / cfg.LOOP_HZ
        # simple_pid의 오차는 (setpoint - input). 도로가 오른쪽(error>0)이면 오른쪽(+)으로
        # 돌아야 하므로 setpoint=0, input=-error로 넣어 출력 = Kp * error 가 되게 한다.
        self.pid = PID(cfg.PID_P, cfg.PID_I, cfg.PID_D, setpoint=0.0,
                       sample_time=None, output_limits=(-1.0, 1.0))
        self.running = False        # 시작은 항상 정지 상태
        self.pending_turn = None    # 표지판으로 받은, 다음 교차로에서 실행할 방향
        self.speed_scale = 1.0      # 서행 표지판 속도 배율
        self.finished = False       # 정지선 도착. set_running(True)로 다시 출발할 때까지 정지
        self._horn_frames = 0
        self._cross_frames = 0
        self._last_action = None
        self._run_frames = 0        # 출발 후 프레임 수 (출발 지점 정지선 무시용)
        self._speed_frames = 0
        self._speed_ignore = 0      # 감속을 켠 뒤 같은 서행 표지판을 무시하는 남은 프레임
        self._widths = None         # 비전이 익힌 띠별 도로 폭 (update 마다 받음)
        self._horn_ignore = 0       # 경적을 울린 뒤 같은 경적 표지판을 무시하는 남은 프레임
        self._red_ignore = 0        # 빨간불 대기를 마치고 출발한 뒤 빨간불을 무시하는 남은 프레임
        self._deferred_same_sign = False  # 받아 둔 방향이 지금 표지판과 같은 자리에서 본 반대 판독이다
        self._near_term = 0.0       # 직전 프레임에 조향에 더한 차 위치 보정 (한 프레임에 크게 튀지 않게)
        # 띠(0 가까운, 1 중간, 2 먼)·쪽(L/R)별: 경계가 안 보인 연속 프레임, 오래 안 보이다 다시 보인 뒤 지난 프레임(없으면 None)
        self._edge_gone = {(b, s): 0 for b in range(3) for s in "LR"}
        self._edge_back = {(b, s): None for b in range(3) for s in "LR"}
        self._edge_unknown = {(b, s): 0 for b in range(3) for s in "LR"}
        self._sync_ok = False       # 이번 회전 진입을 옆길 건너편 모서리(경계가 다시 보임)에 맞춰도 되는지
        self._entry_hold = 0        # 진입이 끝났는데 옆길 건너편 모서리가 아직 안 와서 더 간 프레임
        self._near_cut = False      # 이번 교차로가 --/LR/LR (가까운 띠만 잘림) 으로 잡혔다
        self._prev_vis_state = None
        self._wait = None           # (종류, 남은 프레임): "STOP" 정지 표지판, "RED" 빨간불
        self._red_on = False        # 빨간불을 봤고 아직 안 꺼졌다. 멀리서 봐도 바로 서지 않고 횡단보도 앞에서 선다
        self._crosswalk_age = None  # 차 바로 앞 횡단보도(CROSSWALK 이벤트)를 본 뒤 지난 프레임
        self._turn = None           # 교차로 회전 진행: [방향, 단계, 단계 프레임]
        self._finish_frames = None  # 정지선을 본 뒤 남은 주행 프레임
        self._stop_ignore = 0       # 정지 표지판 대기를 마친 뒤 같은 표지판을 무시할 남은 프레임
        self._pending_seen = None   # 나이를 세는 중인 pending_turn
        self._pending_age = 0       # pending_turn 을 받은 뒤 지난 프레임
        self._side_open = 0         # 회전할 쪽이 연속으로 열려 보인 프레임
        self._side_closed = 0       # 그 전에 양쪽 경계가 다 보인 프레임 (옆길은 닫혀 있다가 열린다)
        self.turn_started = None    # 회전을 막 시작했으면 (방향, 이유, 띠 경계)
        self._centering = False     # 도로 가운데 찾기 모드
        self._post_dir = None       # 막 끝낸 회전 방향
        self._turn_dir_now = None   # 지금 하고 있는 회전 방향
        self._last_turn_dir = None  # 마지막으로 끝난 회전 방향
        self._since_turn_end = 10 ** 6
        self._ahead = None          # 비전 ahead_green (앞이 막혔는지)
        self._tend = False          # 지금 회전이 막힌 T자 끝에서 빠져나가는 것인지
        self._gg_seen = 0
        self._stuck = 0             # 회전 중 화면이 그대로인 프레임 (차가 안 돎)
        self._kick_inner = None     # 밀기 중 안쪽 바퀴 PWM (역회전)
        self._kick = 0              # 세게 미는 남은 프레임
        self._steer_i = 0.0         # 오차가 한쪽으로 남아 쌓인 조향 (STEER_I)
        self._last_view = None
        self.notice = None          # main.py 가 로그로 찍고 지우는 알림
        self._since_cross = 0       # 마지막 교차로·회전 뒤 지난 프레임
        self._straight_open = 0     # 직진 예약 중 옆길이 열려 보인 프레임
        self._open_skip = 0         # 옆길을 알아볼 때 건너뛴 가까운 띠 수
        self._side_runs = {"-R": 0, "L-": 0}   # 그쪽이 열려 보인 프레임 수 (표지판과 상관없이)
        self._side_ages = {"-R": 0, "L-": 0}   # 열리기 시작한 뒤 지난 프레임
        self._side_late = 0         # 표지판보다 먼저 열려 있던 프레임 (그만큼 덜 직진)
        self._side_real = {"-R": 0, "L-": 0}   # 이번 열림 동안 진짜 열림을 본 프레임
        self._unknown_runs = {"-R": 0, "L-": 0}   # 모든 띠에서 그쪽 경계가 안 보인 연속 프레임
        self._last_error = None
        self._sign_h = None         # 마지막 회전 표지판 상자 높이 (640x480 기준)
        self._seen_dir = None       # TURN_SEEN: 마지막으로 보인 회전 표지판 방향
        self._seen_age = 999        # 그 표지판을 마지막으로 본 뒤 지난 프레임
        self._seen_max_h = 0.0      # 그 표지판이 보인 동안 가장 큰 상자 높이
        self._seen_box = None       # 그 표지판의 마지막 상자
        self._seen_last_h = 0.0     # 그 표지판의 마지막 상자 높이
        self._sign_far_frames = 0   # 표지판이 아직 멀어 교차로 회전을 미룬 연속 프레임
        self._seen_straight = False # 마지막으로 봤을 때 곧게 가고 있었다
        self._seen_steer_max = 9.0  # 마지막으로 봤을 때 최근 조향 크기 최댓값
        self._steer_hist = deque(maxlen=getattr(cfg, "SIGN_GONE_STEADY_FRAMES", 60))
        # 최근 프레임마다 왼쪽·오른쪽이 한 띠에서라도 열렸는지 (경계가 없음). 회전할 쪽이 내내 막혀 있으면 그쪽엔 길이 없다
        self._side_open_hist = {"L": deque(maxlen=getattr(cfg, "TURN_SIDE_OPEN_FRAMES", 150)),
                                "R": deque(maxlen=getattr(cfg, "TURN_SIDE_OPEN_FRAMES", 150))}
        self._turn_ambiguous = False  # 지금 옆길 회전이 경계로 판단이 안 되는 상태에서 정해졌는지 (표지판 크기로 시점 보정)
        self._late_entry = None     # 교차로에 들어선 뒤 늦게 온 회전 표지판: 남은 진입 프레임
        self._wide_wait = 0         # 넓은 길에서 옆길 끝이 아직 안 보여 회전 시작을 미룬 프레임
        self._opens = None          # 이번 프레임 띠별 진짜 열림 (real_openings)
        self._since_curve = 999     # 커브(_in_curve_now)였던 뒤 지난 프레임
        self._curve_hold = 0        # 커브 중 교차로로 잡혀 직전 조향을 유지한 연속 프레임
        self._status = None         # 이번 프레임 띠별 경계 상태 (edge_status)
        self._wall = None           # 이번 프레임 far_wall(): 먼 띠 정면을 덮은 초록이 들어온 쪽 ("L"/"R")
        self._turn_wide = False     # 지금 회전을 넓은 바깥 도로에서 시작했다 (ENTRY_SYNC_WIDE_LEFT_ADJ)
        self._green_at = None       # 마지막 초록불 이벤트의 _run_frames
        self._red_right = False     # 빨간불 1초 정지 뒤 우회전을 정했고 아직 그 우회전을 마치지 않았다 (RED_RIGHT_TURN)
        self._red_stop_fixed = False  # 지금 빨간불 정지는 정해진 시간만 선다 (초록불·꺼짐에 일찍 출발하지 않음)
        # 표지판 사라짐으로 돌 때가 됐는데 회전할 쪽 초록이 아직 보여 기다리는 중: [방향, 기다린 프레임, 초록 없는 연속 프레임]
        self._green_wait = None
        self._far_open_hist = deque(maxlen=60)   # 최근 프레임마다 먼 띠가 회전할 쪽만 진짜 열렸는지
        self._near_lr_age = 0       # 가까운 띠가 양쪽 경계(LR)를 본 뒤 지난 프레임 (출발 직후는 넓은 길로 보지 않는다)
        self._far_lr_run = 0        # 먼 띠가 연속으로 LR 인 프레임
        self._err_hist = deque(maxlen=getattr(self.cfg, "CURVE_HIST_FRAMES", 20))   # 커브 판단용 최근 오차
        self._in_curve_now = False
        self._curve_dir = 0         # +1 오른쪽 커브, -1 왼쪽 커브
        self._curve_exit = 0        # 커브가 끝난 뒤 안쪽으로 붙을 남은 프레임
        self._seek = False          # 지금 옆길 회전이 "살짝 꺾으며 초록 찾기" 방식인지
        self._done_run = 0          # 회전 끝 조건이 연속으로 맞은 프레임
        self._last_pid = None       # 마지막으로 도로를 보고 낸 PID 명령 (잠깐 초록만 보일 때 유지)
        self._lost_hold = 0
        self._deferred_turn = None  # 앞 표지판 방향을 쓰기 전에 본 다른 방향 (다음 교차로용)
        self._last_sign_dir = None  # 마지막으로 확정된 좌·우회전 표지판 방향 (받아 두기만 한 것 포함)
        self._last_sign_age = 999
        self._pending_stale = 0     # pending_turn 표지판을 마지막으로 본 뒤 지난 프레임
        self._post_turn = False  # 회전을 막 끝내 아직 교차로 안 (비전은 INTERSECTION 이지만 새 길을 따라간다)
        self._post_lane = self._post_frames = 0
        self._open_run = 0          # 가까운 띠가 연속으로 양쪽 경계가 아닌 프레임

    # ------------------------------------------------------------ 표지판 이벤트
    def on_sign(self, ev):
        cfg = self.cfg
        if ev.kind == "TURN_SEEN":
            if self._turn is None:
                h = (ev.box[3] - ev.box[1]) if ev.box else 0.0
                if ev.value != self._seen_dir:
                    self._seen_dir, self._seen_max_h = ev.value, 0.0
                self._seen_age = 0
                self._seen_max_h = max(self._seen_max_h, h)
                self._seen_box = ev.box
                self._seen_last_h = h
                # 커브를 돌며 차가 돌아서 표지판이 옆으로 빠진 것은 옆길에 다가간 것이 아니다 (sim 커브 뒤 우회전: 일찍 돎)
                # 커브 뒤 좌우로 크게 흔들린 직후도 제외한다: 곧게 감속 직진하는 동안 차가 비스듬하면 표지판이 일찍 옆으로 빠졌다
                # (sim 커브 뒤 우회전 23번: 조향 ±0.7 로 흔들린 뒤 24도 틀어진 채 직진, x 57 에서 표지판이 오른쪽 끝으로 빠짐)
                self._seen_steer_max = max(self._steer_hist, default=0.0)
                self._seen_straight = self._since_curve > getattr(cfg, "WIDE_AFTER_CURVE_FRAMES", 30) and \
                    max(self._steer_hist, default=0.0) < getattr(cfg, "SIGN_GONE_STEER", 0.6)
            return
        if ev.kind == "TURN":
            if getattr(self, "_red_right", False):
                # 빨간불 1초 정지 뒤 우회전을 정했다: 우회전을 마칠 때까지 회전 표지판은 받지 않는다. 정지 자리 옆 직진 표지판을
                # 다시 보면 다음 교차로용으로 받아 둬서 엉뚱한 곳에서 직진·회전하게 된다
                return
            # 교차로를 지나는 중(직진·회전)에는 방향을 바꾸지 않는다. 교차로 건너편 길의 표지판이 보여
            # 직진 중에 우회전으로 바뀌어 선을 가로지른 일이 있었다
            if self._turn is None and ev.value == self._last_turn_dir and \
                    self._since_turn_end < getattr(cfg, "POST_TURN_SAME_SIGN_FRAMES", 60):
                # 방금 돈 방향과 같은 표지판을 회전 직후 다시 봤다 = 방금 그 표지판 (실차 run_060120: 우회전 직후 같은 표지판을
                # 다시 보고 우회전이 또 예약됨)
                return
            if self._turn is None and ev.value in ("LEFT", "RIGHT"):
                self._last_sign_dir, self._last_sign_age = ev.value, 0
            if self._turn is not None:
                # 옆길 회전을 정하고 직진(ENTRY) 중인데 같은 방향 표지판이 충분히 커졌다(가깝다) -> 직진을 줄이고 곧 돈다
                box = getattr(ev, "box", None)
                if box and ev.value == self._turn[0] and self._turn[1] == "ENTRY" and not self._tend \
                        and self._turn_ambiguous \
                        and box[3] - box[1] >= getattr(cfg, "SIGN_NEAR_TURN_H", 60):
                    self._turn[3] = min(self._turn[3], self._turn[2] + getattr(cfg, "SIGN_NEAR_ENTRY_FRAMES", 5))
                    self.notice = f"표지판 가까움 ({box[3] - box[1]:.0f}px) -> 직진 줄임"
                return
            if self._cross_frames and self.pending_turn is None and ev.value in ("LEFT", "RIGHT") \
                    and self._cross_frames <= getattr(cfg, "CROSS_LATE_SIGN_FRAMES", 20):
                # 정한 방향 없이 교차로에 막 들어섰는데 회전 표지판이 늦게 확정됐다 (표지판이 옆길 바로 앞에 있음).
                # 직진 표지판을 보고 들어간 경우는 아래처럼 직진을 지킨다
                self.pending_turn = ev.value
                self._late_entry = max(getattr(cfg, "SIDE_MIN_ENTRY_FRAMES", 5),
                                       cfg.TURN_ENTRY_FRAMES - self._cross_frames)
                self._cross_frames = 0
                return
            if self._cross_frames:
                # 교차로를 직진하는 중에는 방향을 바꾸지 않는다 (가운데 교차로에서 건너편 길의 우회전 표지판을 보고
                # 대각선으로 꺾은 일). 다만 버리지 않고 받아 둔다: 앞이 막힌 T자면 직진할 수 없으니 이 방향으로 돈다.
                # 실차: T자 건너편 우회전 표지판이 교차로에 들어선 뒤에야 커져서 무시됐고, 막힌 쪽으로 직진하다 LOST
                if ev.value in ("LEFT", "RIGHT"):
                    self._deferred_turn = ev.value
                return
            box = getattr(ev, "box", None)
            pb = getattr(self, "_pending_box", None)
            if self.pending_turn in ("LEFT", "RIGHT") and ev.value in ("LEFT", "RIGHT") and ev.value != self.pending_turn \
                    and box and pb and self._pending_stale <= getattr(cfg, "SIGN_CORRECT_FRAMES", 100) \
                    and abs((box[0] + box[2]) / 2 - (pb[0] + pb[2]) / 2) < 1.5 * max(box[2] - box[0], pb[2] - pb[0], 1):
                # 방금 정한 방향과 반대인데 같은 자리의 표지판이다 = 같은 표지판을 다수결로 다시 읽은 것. 다음 교차로용으로
                # 미루지 않고 바로잡는다 (실차 125325: 좌회전 표지판을 처음에 right 로 읽음)
                self.notice = f"같은 표지판 다시 읽음: {self.pending_turn} -> {ev.value}"
                self.pending_turn, self._pending_box, self._pending_stale = ev.value, box, 0
                self._sign_h = box[3] - box[1]
                return
            if self.pending_turn is not None and ev.value != self.pending_turn and \
                    self._pending_stale < getattr(cfg, "PENDING_STALE_FRAMES", 200):
                # 앞 표지판 방향을 아직 쓰지 않았다 (그 교차로·옆길을 아직 안 지남). 뒤 표지판은 다음 교차로 것이므로
                # 받아 두었다가 앞 방향을 쓴 뒤에 적용한다. 앞 표지판은 교차로 약 30cm 전에 화면 밖으로 나가므로
                # "안 보이면 바로 바꾸기"는 하지 않는다
                self._deferred_turn = ev.value
                # 지금 정한 방향의 표지판과 같은 자리에서 본 반대 방향이면 같은 표지판을 잘못 읽은 것일 수 있다: 표시해 두고
                # 정한 방향으로 돌기 시작할 때 버린다 (실차 142434: 좌회전 표지판을 한 번 right 로 읽어 받아 뒀다가, 좌회전 직후
                # 그 우회전으로 큰길로 되돌아감)
                pb = getattr(self, "_pending_box", None)
                self._deferred_same_sign = bool(
                    box and pb and ev.value in ("LEFT", "RIGHT") and self.pending_turn in ("LEFT", "RIGHT")
                    and abs((box[0] + box[2]) / 2 - (pb[0] + pb[2]) / 2)
                    < getattr(cfg, "SAME_SIGN_X_RATIO", 3.0) * max(box[2] - box[0], pb[2] - pb[0], 1))
                return
            if ev.value != self.pending_turn:
                self._deferred_turn = None
            self._pending_stale = 0              # 이 방향 표지판을 방금 봤다
            self.pending_turn = ev.value
            box = getattr(ev, "box", None)
            self._sign_h = (box[3] - box[1]) if box else None   # 표지판이 가까울수록 크다 (옆길 회전 시점)
            self._pending_box = box
            # 같은 표지판을 다시 보면 옆길 대기 시간을 처음부터 센다. 실차는 느려서(약 5cm/s) 표지판을 처음 본 뒤
            # 옆길까지 대기 시간보다 오래 걸린 일이 있었다 (우회전 표지판을 7번 보고도 옆길을 지나침)
            self._pending_age = 0
        elif ev.kind == "HORN":
            # 한 표지판에 한 번만: 차가 느려 같은 경적 표지판이 몇 초 동안 보여 쿨다운(40)마다 다시 울렸다 (실차 run_20261114_214334: 7번)
            # 무시하는 동안 또 보이면 무시 시간을 처음부터 다시 센다 (아래 SPEED 와 같은 이유)
            if self._horn_ignore == 0:
                self._horn_frames = cfg.HORN_FRAMES
            self._horn_ignore = getattr(cfg, "HORN_IGNORE_FRAMES", 0)
        elif ev.kind == "SPEED":
            # 한 표지판에 한 번만: 감속 중이거나 막 끝난 직후에 같은 표지판을 다시 봐도 감속을 다시 켜거나 늘리지 않는다.
            # 무시하는 동안 또 보이면 무시 시간을 처음부터 다시 센다: 표지판은 25px 부터 잡혀 지나갈 때까지 15~20초 보이는데
            # 무시가 8초에서 끝나, 실차에서 한 표지판에 감속이 2~3번 켜졌다 (2026-12-03). 표지판이 안 보인 지 SPEED_IGNORE_FRAMES 가
            # 지나야 다음 표지판으로 본다
            if self._speed_ignore == 0:
                self.speed_scale = float(ev.value)
                self._speed_frames = cfg.SPEED_FRAMES
            self._speed_ignore = getattr(cfg, "SPEED_IGNORE_FRAMES", 0)
        elif ev.kind == "STOP":
            # 이미 서 있거나 막 출발했으면 같은 표지판을 다시 본 것이다 (차 앞에 그대로 보인다)
            if not (self._wait and self._wait[0] == "STOP") and self._stop_ignore == 0:
                self._wait = ["STOP", cfg.STOP_WAIT_FRAMES]
        elif ev.kind == "LIGHT":
            # 신호등은 커서 멀리서도 빨간불이 확정된다. 보자마자 서면 횡단보도 한참 앞에서 섰다 (실차).
            # 그래서 빨간불은 기억만 해 두고, 차 바로 앞 횡단보도(CROSSWALK)가 같이 보일 때 선다
            if ev.value == "RED":
                if getattr(self, "_red_right", False):
                    return      # 이 빨간불로 이미 1초 정지·우회전을 정했다: 정지를 늘리거나 다시 서지 않는다
                if self._red_ignore:
                    return      # 방금 초록·꺼짐으로 출발했다: 같은 신호등의 꺼진 빨강 등을 켜진 빨간불로 다시 본 것이다
                if not self._before_cross():
                    if self._just_entered_cross():
                        # 교차로에 막 들어섰을 때 빨간불이 확정됐다: 그 자리에서 선다. 신호등이 교차로 건너편에 있어 표지판 모델이
                        # 교차로 입구에 와서야 알아본다 (실차 run_20261130_230835: 57.6초 처음 검출, 확정 58.9초 = 직진 1.4초째,
                        # 그 전에는 신뢰도 0.2 로도 검출 없음). 예전에는 '이미 교차로 안'으로 보고 빨간불에 지나갔다
                        self._red_on = True
                        self._stop_for_red("교차로에 막 들어섰을 때 빨간불 확정")
                    return      # 이미 교차로 안: 신호가 바뀌어도 서지 않고 빠져나간다
                self._red_on = True
                if self._wait and self._wait[0] == "RED":
                    self._wait[1] = cfg.LIGHT_MAX_WAIT_FRAMES   # 아직 빨간불: 최대 대기를 처음부터 센다
                elif self._crosswalk_age is not None and \
                        self._crosswalk_age <= getattr(cfg, "RED_CROSSWALK_HOLD_FRAMES", 30):
                    self._stop_for_red("횡단보도 앞에서 빨간불 확정")
            else:   # GREEN, 또는 OFF (빨간불이 LIGHT_OFF_RUNS 번 연속 안 보임 = 꺼짐)
                self._red_on = False
                if ev.value == "GREEN":
                    self._green_at = self._run_frames
                if self._wait and self._wait[0] == "RED" and not getattr(self, "_red_stop_fixed", False):
                    self._wait = None   # 바로 출발
                    self._red_ignore = getattr(cfg, "LIGHT_RESTART_IGNORE_FRAMES", 0)
                    self.notice = "초록불 -> 출발" if ev.value == "GREEN" else "빨간불 꺼짐 -> 출발"
        elif ev.kind == "CROSSWALK":
            self._crosswalk_age = 0
            if self._red_on and self._before_cross() and not (self._wait and self._wait[0] == "RED"):
                self._stop_for_red("횡단보도 앞")
        elif ev.kind == "FINISH":
            if self._run_frames >= cfg.FINISH_ARM_FRAMES and self._finish_frames is None:
                extra = 0
                if ev.box is not None:   # 멀리서(작은 y2) 확정했으면 그만큼 더 간다
                    extra = round(getattr(cfg, "FINISH_FRAMES_PER_PX", 0.0)
                                  * max(0.0, getattr(cfg, "FINISH_REF_Y2", 0) - ev.box[3]))
                self._finish_frames = cfg.FINISH_DELAY_FRAMES + extra

    def _before_cross(self):
        """아직 교차로에 들어서지 않았는지 (빨간불에 설 수 있는 곳). 교차로를 직진·회전 중이거나 회전을 막 끝냈으면
        이미 지나온 것이다. 회전을 정하고 직진(ENTRY)하는 중은 아직 앞으로 본다 (옆길 회전은 옆길 전부터 ENTRY 다)."""
        return not self._cross_frames and not self._post_turn and (self._turn is None or self._turn[1] == "ENTRY")

    def _just_entered_cross(self):
        """회전 없이 교차로 직진을 시작한 지 RED_CROSS_GRACE_FRAMES 안인가 (빨간불을 늦게 알아봐도 설 수 있는 곳).
        그 전 RED_CROSS_GRACE_FRAMES 안에 초록불을 봤으면 초록불에 들어선 것이라 아니다 (들어선 뒤 바뀐 신호)."""
        grace = getattr(self.cfg, "RED_CROSS_GRACE_FRAMES", 0)
        green_at = getattr(self, "_green_at", None)
        return bool(grace) and 0 < self._cross_frames <= grace and self._turn is None and not self._post_turn \
            and (green_at is None or self._run_frames - green_at > 2 * grace)

    def _stop_for_red(self, why):
        cfg = self.cfg
        if getattr(cfg, "RED_RIGHT_TURN", False):
            self._stop_red_then_right(why)
            return
        self._wait = ["RED", cfg.LIGHT_MAX_WAIT_FRAMES]
        self.notice = f"빨간불: {why} -> 정지 (꺼질 때까지)"

    def _stop_red_then_right(self, why):
        """빨간불 미션 규칙 (RED_RIGHT_TURN): RED_RIGHT_STOP_FRAMES 동안 선 뒤 초록불과 상관없이 이 교차로에서 우회전한다
        (가운데 교차로 좁은 길 -> 좁은 길). 직진·좌회전 예약은 우회전으로 바꾼다. 서 있는 시간은 초록불·꺼짐·빨간불을 다시
        봐도 늘거나 줄지 않는다. 우회전을 마칠 때까지 회전 표지판(정지 자리 옆 직진 표지판 등)은 받지 않는다."""
        cfg = self.cfg
        n = getattr(cfg, "RED_RIGHT_STOP_FRAMES", 20)
        self._wait = ["RED", n]
        self._red_stop_fixed = True
        self._red_right = True
        if self._turn is not None and self._turn[1] == "ENTRY" and self._turn[0] != "RIGHT":
            self._turn = None           # 다른 방향으로 진입 중이던 회전은 버린다 (아직 돌기 전)
        if self._turn is None:
            self.pending_turn = "RIGHT"
            self._pending_box, self._pending_stale, self._sign_h = None, 0, None
            if self._cross_frames:
                # 교차로에 막 들어선 뒤 섰다: 들어온 만큼 진입 직진을 줄인다 (늦게 확정된 회전 표지판과 같은 방식)
                self._late_entry = max(getattr(cfg, "SIDE_MIN_ENTRY_FRAMES", 5),
                                       cfg.TURN_ENTRY_FRAMES - self._cross_frames)
                self._cross_frames = 0
        if self._deferred_turn == "STRAIGHT":
            self._deferred_turn = None
        self.notice = f"빨간불: {why} -> {n / getattr(cfg, 'LOOP_HZ', 20):.0f}초 정지 후 우회전"

    # ------------------------------------------------------------ 주행 시작/정지
    def set_running(self, on):
        self.running = on
        self.pid.reset()
        self._steer_i = 0.0
        if on and self.finished:
            self.finished = False
            self._finish_frames = None
            self._run_frames = 0

    def reset(self):
        self.pid.reset()
        self._steer_i = 0.0
        self._cross_frames = 0
        self._turn = None
        self._post_turn = False
        self._deferred_turn = None
        self._green_wait = None
        self._red_right = False
        self._red_stop_fixed = False

    def sign_paused(self):
        """YOLO 를 쉬어야 하는지. 회전(TURN) 중과 출발 직후는 모터 전류가 가장 커서, YOLO 의 CPU 부하가 겹치면
        배터리 전압이 떨어져 Pi 가 꺼진다. 이 구간에는 표지판도 필요 없다 (회전 방향은 이미 정해져 있다)."""
        if not getattr(self.cfg, "SIGN_PAUSE_IN_TURN", True):
            return False
        if self._wait:
            return False    # 서 있으면 모터 전류가 없다. 빨간불에 서 있는 동안(회전 진입 중이라도) 신호가 바뀌는 것을 봐야 한다
        return self._turn is not None or (self.running and self._run_frames < getattr(self.cfg, "SIGN_PAUSE_START_FRAMES", 0))

    # ------------------------------------------------------------ 매 프레임
    def throttle_for(self, steering):
        cfg = self.cfg
        t = cfg.BASE_THROTTLE * self.speed_scale * (1.0 - cfg.SLOW_K * abs(steering))
        return clamp(t, self._min_throttle(), cfg.MAX_THROTTLE)

    def _cruise(self, throttle, state, steering, edges):
        """곧은 차선 구간에서 바퀴 세기를 CRUISE_THROTTLE 까지 올린다 (조건은 config.CRUISE_THROTTLE 설명).
        조건이 CRUISE_AFTER_FRAMES 연속으로 맞은 뒤부터 조금씩 올리고, 한 번이라도 깨지면 원래 세기로 돌아간다."""
        cfg = self.cfg
        top = getattr(cfg, "CRUISE_THROTTLE", 0.0)
        ok = (top > throttle and state == LANE and bool(edges) and all(e == "LR" for e in edges)
              and abs(steering) <= getattr(cfg, "CRUISE_MAX_STEER", 0.08)
              and self.pending_turn is None and self._turn is None and not self._post_turn
              and not self._red_on and self.speed_scale == 1.0 and self._finish_frames is None
              and self._seen_age > getattr(cfg, "CRUISE_SIGN_HOLD_FRAMES", 40))
        if getattr(self, "_cruise_tick", None) != self._ticks - 1:
            self._cruise_ok, self._cruise_add = 0, 0.0   # 직전 프레임이 차선 주행이 아니었다 (정지·교차로·회전 뒤)
        self._cruise_tick = self._ticks
        if not ok:
            self._cruise_ok, self._cruise_add = 0, 0.0
            return throttle
        self._cruise_ok += 1
        if self._cruise_ok <= getattr(cfg, "CRUISE_AFTER_FRAMES", 20):
            return throttle
        self._cruise_add = min(top - throttle, self._cruise_add + getattr(cfg, "CRUISE_RAMP", 0.003))
        return throttle + self._cruise_add

    def _outer_push(self, throttle, steering):
        """차선 주행 조향이 OUTER_PUSH_FROM 이상이면 바깥 바퀴 세기를 OUTER_PUSH_MIN 쪽으로 올린다 (OUTER_PUSH_FULL 에서 다 올림).
        안쪽 바퀴는 원래 섞기(motors.mix) 값 그대로 둔다. 실차에서 안쪽 바퀴가 거의 멈춘 채 바깥 0.33 은 차를 거의 못 돌렸고
        0.37 은 돌렸다 (config STEER_I 설명). 서행 표지판 구간에서는 올리지 않는다.
        반환: (바깥 바퀴 세기, 안쪽 바퀴 세기. 올리지 않으면 None)"""
        cfg = self.cfg
        push = getattr(cfg, "OUTER_PUSH_MIN", 0.0)
        lo, hi = getattr(cfg, "OUTER_PUSH_FROM", 0.08), getattr(cfg, "OUTER_PUSH_FULL", 0.15)
        s = abs(steering)
        if not push or s < lo or throttle <= 0 or throttle >= push or (self._speed_frames and self.speed_scale < 1.0):
            return throttle, None
        f = 1.0 if hi <= lo else min(1.0, (s - lo) / (hi - lo))
        left, right = mix(throttle, steering, getattr(cfg, "TURN_MODE", "pivot"),
                          getattr(cfg, "INNER_MIN_THROTTLE", 0.0), getattr(cfg, "PIVOT_STEER", 1.0))
        return throttle + f * (push - throttle), (left if steering < 0 else right)

    def _min_throttle(self):
        """서행 표지판 감속 중에는 MIN_THROTTLE(0.28) 보다 낮게 내린다. 0.28 로 묶으면 평소 0.30 과 차이가 없어
        육안으로 감속이 안 보였다 (실차 2026-11-11). 이미 굴러가는 바퀴는 0.24 근처까지 돌고(sim PWM_KEEP),
        바퀴 속도는 (세기 - 0.24) 에 비례해 0.252 면 평소(0.30)의 약 20% 다. 1초 뒤 0.30 으로 돌아오면 멈췄더라도 다시 간다."""
        if self._speed_frames and self.speed_scale < 1.0:
            return getattr(self.cfg, "SPEED_MIN_THROTTLE", self.cfg.MIN_THROTTLE)
        return self.cfg.MIN_THROTTLE

    def _center_first(self, state, error, edges):
        """곧은 길(중간·먼 띠 양쪽 경계)에서 오차가 CENTER_START_ERROR 를 넘으면 가운데 찾기 모드를 켜고,
        CENTER_DONE_ERROR 아래로 들어오면 끈다. 커브·교차로·회전 직후에는 쓰지 않는다 (커브는 바깥 바퀴를 밀어야 한다)."""
        cfg = self.cfg
        # 가장자리에 붙으면 가까운 띠에는 한쪽 경계가 화면 밖이다 (ONE_SIDE). 앞쪽(중간·먼 띠)에 양쪽 경계가
        # 보이면 곧은 길로 본다
        straight = (state in PID_STATES and not self._post_turn and edges and len(edges) >= 3
                    and edges[1] == "LR" and edges[2] == "LR")
        if not straight or not getattr(cfg, "CENTER_FIRST", True):
            self._centering = False
        elif self._centering:
            self._centering = abs(error) >= getattr(cfg, "CENTER_DONE_ERROR", 0.06)
        else:
            self._centering = abs(error) > getattr(cfg, "CENTER_START_ERROR", 0.15)
        return self._centering

    def lane_offset(self):
        """차선 안에서 설 자리 (+ 오른쪽, - 왼쪽, 오차 단위).
        - 기본 LANE_OFFSET: 표지판은 오른쪽 길가에 있다. 왼쪽으로 치우치면 표지판·교차로를 놓쳤다 (실차)
        - 회전이 정해지면 그쪽으로 TURN_PREP_OFFSET 만큼 붙는다 (왼쪽으로 돌 땐 왼쪽에 붙어야 잘 돈다)
        - 회전 직후에는 0 (새 길 가운데를 먼저 잡는다)"""
        cfg = self.cfg
        if self._post_turn:
            return 0.0
        prep = getattr(cfg, "TURN_PREP_OFFSET", 0.0)
        if self.pending_turn in ("LEFT", "RIGHT") and self._widths and len(self._widths) > 1 and self._widths[1] \
                and self._widths[1] >= getattr(cfg, "WIDE_ROAD_MID_PX", 230):
            # 넓은 바깥 도로에서는 회전할 쪽 경계에 더 붙는다: 가까운·중간 띠가 그 경계를 봐야 옆길 입구와 건너편 모서리가 보인다
            prep = getattr(cfg, "TURN_PREP_OFFSET_WIDE", prep)
        if self.pending_turn == "LEFT":
            base = -prep
        elif self.pending_turn == "RIGHT":
            base = prep
        else:
            base = getattr(cfg, "LANE_OFFSET", 0.0)
        if self._curve_exit > 0:
            # 커브를 크게 돌고 나오면 바깥 라인에 붙어 다음 옆길을 못 찾았다 (실차: 왼쪽 위 커브 뒤 오른쪽 옆길).
            # 커브가 끝난 뒤 한동안 커브 안쪽(돈 쪽)으로 붙는다. 회전 예약 쪽과 같으면 더 큰 쪽을 쓴다
            add = self._curve_dir * getattr(cfg, "CURVE_EXIT_OFFSET", 0.0)
            base = max(base, add) if add > 0 else min(base, add)
        return base

    def _track_curve(self, state, error):
        """최근 오차 평균이 한쪽으로 CURVE_ERR 이상이면 커브를 도는 중이다 (실차 커브: 오차 -0.4~-0.8 이 계속).
        커브가 끝나면(평균이 CURVE_END_ERR 아래) CURVE_EXIT_FRAMES 동안 커브 안쪽으로 붙는다 (lane_offset)."""
        if self._curve_exit > 0:
            self._curve_exit -= 1
        if state not in PID_STATES or error is None or self._turn is not None or self._post_turn:
            self._err_hist.clear()
            self._in_curve_now = False
            return
        self._err_hist.append(error)
        if len(self._err_hist) < self._err_hist.maxlen:
            return
        m = sum(self._err_hist) / len(self._err_hist)
        if abs(m) >= getattr(self.cfg, "CURVE_ERR", 0.25) and self._curve_exit == 0:
            # (안쪽으로 붙는 동안에는 다시 판단하지 않는다: 설 자리를 옮길 때 오차가 출렁여 커브로 다시 보였다)
            self._in_curve_now, self._curve_dir = True, (1 if m > 0 else -1)
        elif self._in_curve_now and abs(m) < getattr(self.cfg, "CURVE_END_ERR", 0.1):
            self._in_curve_now = False
            self._curve_exit = getattr(self.cfg, "CURVE_EXIT_FRAMES", 120)
        if self._in_curve_now or self._curve_exit == getattr(self.cfg, "CURVE_EXIT_FRAMES", 120):
            # 커브 중·커브가 막 끝날 때는 교차로를 막 나온 것처럼 다룬다. 커브 안쪽 둥근 모서리가 물러나 보이는 것을
            # 옆길 열림으로 세어, 안쪽으로 붙자마자 진짜 옆길 전에 돌았다 (실차). 회전할 쪽 경계를 다시 양쪽 경계로 본 뒤
            # 열리는 것만 옆길로 센다. 그동안은 표지판 방향을 기억한 채 선을 따라간다
            self._since_cross = 0
            self._side_closed = 0
            for pat in ("-R", "L-"):
                self._side_runs[pat] = self._side_ages[pat] = self._side_real[pat] = self._unknown_runs[pat] = 0

    def _spin_throttle(self, error, edges, n=0):
        """제자리 회전 세기. 한쪽 바퀴를 세우고 도는 4륜 차는 바퀴를 바닥에 끌어야 해서, 0.32 로는 도중에 멈출 수 있다
        (실차: 45도쯤에서 못 돎). 화면(오차·띠 경계)이 TURN_STUCK_FRAMES 동안 그대로면 멈춘 것으로 보고
        TURN_KICK_FRAMES 동안 TURN_KICK_THROTTLE 로 민다. 세게 미는 시간을 짧게 두어 전압 강하를 줄인다."""
        cfg = self.cfg
        view = (None if error is None else round(error, 2), tuple(edges or ()))
        self._stuck = self._stuck + 1 if view == self._last_view else 0
        self._last_view = view
        if self._kick == 0 and self._stuck >= getattr(cfg, "TURN_STUCK_FRAMES", 8):
            self._kick = getattr(cfg, "TURN_KICK_FRAMES", 6)
            self._stuck = 0
            self.notice = f"회전 중 화면이 {getattr(cfg, 'TURN_STUCK_FRAMES', 8)} 프레임 그대로 -> 세게 밀기"
        if self._kick > 0:
            self._kick -= 1
            self._kick_inner = getattr(cfg, "TURN_KICK_INNER", None)
            return self._slow(getattr(cfg, "TURN_KICK_THROTTLE", 0.42))
        self._kick_inner = None
        # 오래 돌고 있으면(실차: 0.32 로 3초에 30도) 세기를 조금씩 올린다. 잘 도는 회전은 그 전에 끝나 영향이 없다
        boost = max(0, n - getattr(cfg, "TURN_BOOST_AFTER", 35)) * getattr(cfg, "TURN_BOOST_PER_FRAME", 0.005)
        return self._slow(min(cfg.TURN_THROTTLE + boost, getattr(cfg, "TURN_THROTTLE_MAX", 0.42)))

    def _slow(self, throttle):
        return clamp(throttle * self.speed_scale, self._min_throttle(), self.cfg.MAX_THROTTLE)

    def _start_turn(self, direction, entry_frames=None, why="교차로", edges=None):
        if getattr(self, "_deferred_same_sign", False) and self._deferred_turn in ("LEFT", "RIGHT") \
                and self._deferred_turn != direction:
            self.notice = f"같은 표지판의 반대 판독 {self._deferred_turn} 버림 ({direction} 로 돎)"
            self._deferred_turn = None
        self._deferred_same_sign = False
        self._green_wait = None
        self._done_run = 0
        self._wide_wait = 0
        self._far_open_hist.clear()
        self._far_lr_run = 0
        self._seen_dir, self._seen_age, self._seen_max_h = None, 999, 0.0
        self._seek = False
        self._turn_ambiguous = False
        self._stuck = self._kick = 0
        self._last_view = None
        self._turn = [direction, "ENTRY", 0, entry_frames or self.cfg.TURN_ENTRY_FRAMES]
        self._entry_hold = 0
        self._spin_at = None
        self._sync_ok = not any(k in why for k in ("막힌", "막혀", "직진이 안 끝나"))
        # 넓은 바깥 도로 옆길 회전(커브 직후에 나오는 곳)만 진입 직진 중 차선을 약하게 따라간다 (ENTRY_STEER_GAIN)
        self._entry_follow = why.startswith("넓은 길") or "넓은 길" in why
        self.pending_turn = None
        w = self._widths[1] if getattr(self, "_widths", None) and len(self._widths) > 1 and self._widths[1] else None
        self._turn_wide = bool(w and w >= getattr(self.cfg, "WIDE_ROAD_MID_PX", 230))   # 넓은 바깥 도로에서 시작한 회전
        if w:
            why += f" [중간 띠 폭 {w:.0f}px]"   # 넓은 길(WIDE_ROAD_MID_PX)로 봤는지 로그에서 확인
        if getattr(self, "_ahead", None) is not None:
            why += f" [앞 테두리 {self._ahead:.2f}]"   # 막힌 T자 판정(TEND_AHEAD_GREEN)을 로그에서 확인
        self.turn_started = (direction, why, "/".join(edges) if edges else "")   # main.py 가 로그로 찍고 지운다

    def _side_is_open(self, seen, open_pat, n=2):
        """회전할 쪽이 열렸는지. 가까운 n 개 띠가 모두 열림(open_pat)이면 열림.
        차가 반대쪽 선에 붙으면 경계가 있어야 할 자리가 화면 밖이라 "모름"("L?"/"?R")이 된다. 화면 밖으로 나가는 것은
        늘 가까운 띠부터다 (sim: 바깥 라인에 3cm 넘게 붙으면 오른쪽 옆길을 100% 놓침, 실제 띠: L?/L?/L-, L?/L-/L-).
        그래서 가까운 쪽에서부터 이어진 "모름"만 건너뛰고, 그 다음 띠부터 n 개가 열림이면(띠가 모자라면 남은 것 모두) 열림.
        커브는 가까운 띠가 열림인데 중간 띠가 "모름"(-R/?R/-R)이라 여기에 걸리지 않는다.
        건너뛴 띠 수를 self._open_skip 에 남긴다 (먼 띠로 알아봤으면 옆길이 그만큼 멀다)."""
        unknown = "L?" if open_pat == "L-" else "?R"
        look = list(seen[:n + 1])
        k = 0
        while k < len(look) and k < n and look[k] == unknown:
            k += 1
        rest = look[k:k + n] if k else look[:n]
        ok = bool(rest) and all(e == open_pat for e in rest)
        if ok:
            self._open_skip = k
        return ok

    def _recent_cross_now(self):
        return self._since_cross < getattr(self.cfg, "SIDE_AFTER_CROSS_FRAMES", 60)

    def _side_branch(self, edges, opens=None):
        """T자·옆길 교차로: 한쪽 경계는 그대로인데 회전할 쪽만 열리면 비전은 ONE_SIDE 로 본다.
        회전 표지판을 본 직후(SIDE_TURN_WINDOW_FRAMES 안)에 그쪽이 SIDE_OPEN_FRAMES 연속 열리면 교차로로 본다.
        edges: 띠별 "LR"/"-R"/"L-"/"--" (가까운 띠 먼저)."""
        cfg = self.cfg
        if self.pending_turn != self._pending_seen:
            self._pending_seen, self._pending_age, self._side_open = self.pending_turn, 0, 0
        self._pending_age += 1
        # 양쪽 경계를 본 기록은 표지판을 보기 전부터 센다. 표지판을 옆길 바로 앞에 두면, 표지판을 알아볼 때쯤
        # 이미 옆길이 열려 있다 (실차에서 표지판을 뒤로 옮겨야 돌던 원인). 다만 열린 지 오래됐으면 기록을 지운다.
        # 차가 회전할 쪽 반대편 경계에 붙어 가면 가까운 띠에는 회전할 쪽 경계가 화면 밖이라 늘 열려 보인다
        # (실차: 우회전 옆길에서 왼쪽 선에 붙어 있으면 옆길을 못 알아봄). 그래서 중간 띠의 양쪽 경계도 기록으로 센다
        if edges and (edges[0] == "LR" or (len(edges) > 1 and edges[1] == "LR")):
            self._side_closed += 1
            self._open_run = 0
        else:
            self._open_run += 1
            if self._open_run > getattr(cfg, "SIDE_OPEN_MAX_AGE", 40):
                self._side_closed = 0
        # 양쪽 옆길이 열려 보이는 것은 표지판이 오기 전부터 센다. 표지판이 옆길 바로 앞에 있으면 확정될 때쯤 차는 이미
        # 옆길 옆이라 먼 띠는 그 너머 블록(LR)을 본다 (sim·실차: 위 바깥 도로에서 오른쪽 옆길을 지나침)
        seen_all = opens if opens is not None else edges
        if edges:
            self._track_sides(seen_all, getattr(cfg, "SIDE_OPEN_BANDS", 2))
        if self.pending_turn == "STRAIGHT" and edges and not self._recent_cross_now() and not self._is_wide():
            # 넓은 바깥 도로에서는 하지 않는다: 한쪽 경계가 늘 화면 밖이라 옆길이 없어도 -R/L- 가 이어져, 교차로에 가기 전에
            # 직진을 지웠다 (실차 1126: 직진 표지판을 보고도 교차로에서 직진을 잊음). 직진은 교차로를 지날 때 지운다
            # 직진 표지판을 보고 옆길(진짜 열린 길)을 지나친다 -> 직진을 쓴 것. 예전에는 십자 교차로에서만 지워져서,
            # 뒤에 본 회전 표지판이 다음 교차로용으로 오래 보류되어 우회전 옆길을 지나쳤다
            seen = opens if opens is not None else edges
            n = getattr(cfg, "SIDE_OPEN_BANDS", 2)
            opened = all(e == "-R" for e in seen[:n]) or all(e == "L-" for e in seen[:n])
            self._straight_open = self._straight_open + 1 if opened else 0
            if self._straight_open >= getattr(cfg, "SIDE_OPEN_FRAMES", 10):
                self.pending_turn, self._straight_open = None, 0
                self._since_cross, self._side_closed = 0, 0    # 이 옆길에서 바로 다음 방향으로 돌지 않게
                return False
        if self.pending_turn not in ("LEFT", "RIGHT") or not edges or \
                self._pending_age > getattr(cfg, "SIDE_TURN_WINDOW_FRAMES", 0):
            self._side_open = 0
            return False
        open_pat = "-R" if self.pending_turn == "LEFT" else "L-"
        n = getattr(cfg, "SIDE_OPEN_BANDS", 2)
        # 교차로를 막 빠져나올 때도 한쪽이 열려 보이므로, 양쪽 경계를 먼저 충분히 본 뒤에 열린 것만 센다
        # 교차로나 회전을 마친 지 SIDE_AFTER_CROSS_FRAMES 가 지났으면 그 기록이 없어도 된다. 실차는 느려서
        # 표지판이 확정되기 전에 열린 구간이 40 프레임을 넘거나, 왼쪽에 붙어 와서 기록이 아예 없을 수 있다
        # (실차 사진: 오른쪽 옆길이 계속 L- 로 보이는데 직진)
        recent_cross = self._recent_cross_now()
        if self._side_closed < getattr(cfg, "SIDE_CLOSED_FRAMES", 5) and recent_cross:
            self._side_open = 0
            return False
        # opens: real_openings() 결과. 경계가 화면 밖이라 안 보이는 것("L?")은 열린 길로 세지 않는다. 경적을 우회전으로
        # 잘못 봤을 때 오른쪽에 길이 없는데도 돌던 것을 막는다
        self._side_open = self._side_runs[open_pat]
        if len(self._err_hist) >= 5 and abs(sum(self._err_hist) / len(self._err_hist)) >= getattr(cfg, "CURVE_ERR", 0.25):
            return False        # 커브를 도는 중 (커브 판정 20 프레임이 차기 전이라도): 옆길로 돌지 않는다
        if self._side_open >= getattr(cfg, "SIDE_OPEN_FRAMES", 3):
            # 표지판보다 먼저 열려 있었으면(age 가 길면) 옆길에 그만큼 가깝다 -> 직진을 줄인다
            self._side_late = max(0, self._side_ages[open_pat] - getattr(cfg, "SIDE_OPEN_FRAMES", 3))
            return True
        return False

    def _side_ambiguous(self, opens):
        """이번 열림이 진짜 열림을 거의 못 보고 "모름"만으로 쌓였으면 경계로는 옆길 위치를 알 수 없다.
        (실차 run_041701: 280 프레임 동안 오른쪽이 모두 "모름". sim 바깥 붙은 경우는 먼 띠에서 진짜 열림을 여러 번 본다)"""
        pat = "L-" if self.pending_turn == "RIGHT" else "-R"
        return self._side_real[pat] < getattr(self.cfg, "SIDE_REAL_MIN_FRAMES", 3)

    def _track_sides(self, seen, n):
        """양쪽(-R 왼쪽 열림, L- 오른쪽 열림)이 열려 보인 횟수와 열리기 시작한 뒤 지난 프레임을 센다.
        가까운 띠들이 모두 "모름"인 프레임은 지우지 않고 넘어간다 (바깥 라인에 붙으면 자주 나온다)."""
        for pat in ("-R", "L-"):
            unknown = "L?" if pat == "L-" else "?R"
            look = list(seen[:n + 1])
            if any(e in ("LR", "lr") for e in look[:n]):
                state = False
            elif self._side_is_open(seen, pat, n):
                state = True
                self._side_real[pat] += 1      # 진짜 열림(경계가 있어야 할 자리가 화면 안인데 없음)을 본 프레임
            elif look[:n] and all(e == unknown for e in look[:n]):
                state = None
            else:
                state = False
            straight = self._last_error is not None and abs(self._last_error) < getattr(self.cfg, "SIDE_ALL_UNKNOWN_MAX_ERR", 0.25)
            if state is None and straight and all(e in (unknown, pat) for e in look):
                # (곧게 갈 때만. 커브를 돌 때도 바깥 경계가 오래 화면 밖이지만 그때는 오차가 크다)
                # 모든 띠에서 그쪽 경계가 계속 안 보이면 열린 길이다 (실차 run_041701: 우회전 예약 중 L-/L-/L- 가 120 프레임
                # 넘게 이어졌는데 모두 "모름"이라 옆길로 세지 않고 지나침)
                self._unknown_runs[pat] += 1
                if self._unknown_runs[pat] >= getattr(self.cfg, "SIDE_ALL_UNKNOWN_FRAMES", 25):
                    state = True
            else:
                self._unknown_runs[pat] = 0
            if state is False:
                self._side_runs[pat] = self._side_ages[pat] = self._side_real[pat] = 0
                continue
            if state:
                self._side_runs[pat] += 1
            if self._side_runs[pat]:
                self._side_ages[pat] += 1

    def _turning(self, state, error=None, edges=None):
        """교차로 회전. ENTRY: 교차로 안쪽까지 직진 -> SPIN: 한쪽 바퀴 위주로 회전 -> EXIT: 차선이 보일 때까지 서행 직진.
        SPIN 은 TURN_FRAMES 를 채운 뒤에도, 새 길이 양쪽 경계와 함께 화면 가운데(|오차| < TURN_DONE_ERROR)에
        보일 때까지 계속 돈다 (최대 TURN_SPIN_MAX_FRAMES). 바닥에서 바퀴가 미끄러져 덜 돌았는데 한쪽 경계만 보고
        PID 로 넘어가면, 원래 길을 따라가 버린다 (실차에서 좌회전을 "하다 만" 원인)."""
        cfg = self.cfg
        direction, phase, n, entry = self._turn
        self._turn[2] += 1
        if phase == "ENTRY" and getattr(self, "_spin_at", None) is not None:
            # 돌 자리는 이미 정해졌다: 제자리 회전을 위해 조금 더 곧게 가는 중
            if n + 1 >= self._spin_at:
                self._spin_at = None
                self._turn[1:3] = ["SPIN", 0]
            return Command(throttle=self._slow(cfg.INTERSECTION_THROTTLE), steering=0.0, action="TURN")
        if phase == "ENTRY":
            side_wall = getattr(cfg, "TEND_SIDE_WALL", False) and \
                getattr(self, "_wall", None) == ("R" if direction == "RIGHT" else "L")
            if self._tend and edges and (edges[-1] == "GG" or side_wall):
                # 막힌 T자 끝에서 빠져나갈 때: 먼 띠가 테두리에 닿은 뒤 TEND_EXTRA_FRAMES 더 가서 돈다 (사람 운전과 같은 시점).
                # 안으로 들어가는 회전보다 늦게 돈다. 앞을 막은 블록이 회전할 쪽에서 차 정면까지만 덮어도(side_wall) 닿은 것으로
                # 본다 (실차 run_20261130_225505 109초: 블록이 화면 오른쪽 60%만 덮어 GG 가 안 나와 최대 90 프레임을 다 가서
                # 블록 바로 앞에서 돌았다)
                self._gg_seen += 1
                if self._gg_seen >= getattr(cfg, "TEND_EXTRA_FRAMES", 4):
                    entry = n + 1
            if self._sync_ok and not self._tend and edges and getattr(cfg, "ENTRY_SYNC", False):
                # 회전 시작점을 옆길 건너편 모서리에 맞춘다: 회전할 쪽 경계가 옆길 입구만큼 안 보이다가 중간/가까운 띠에 다시
                # 보이면, 그 뒤 정해진 프레임에 돈다. 어떤 규칙으로 회전이 정해졌든(교차로·먼 띠·표지판 사라짐·가까운 띠 잘림)
                # 같은 자리에서 돌게 된다. 실차는 규칙마다 진입 길이가 달라 같은 옆길을 일찍도 늦게도 돌았다
                side = "R" if direction == "RIGHT" else "L"
                late_max = getattr(cfg, "ENTRY_SYNC_LATE_MAX", 40)
                # 넓은 바깥 도로 좌회전은 건너편 모서리에 맞춘 회전 시점을 ENTRY_SYNC_WIDE_LEFT_ADJ 프레임 당긴다 (config 설명)
                adj = getattr(cfg, "ENTRY_SYNC_WIDE_LEFT_ADJ", 0) if direction == "LEFT" and getattr(self, "_turn_wide", False) else 0
                bands = [(0, getattr(cfg, "ENTRY_SYNC_NEAR", 9)), (1, getattr(cfg, "ENTRY_SYNC_MID", 27))]
                if getattr(cfg, "ENTRY_SYNC_FAR", None) is not None:
                    # 건너편 모서리가 먼 띠에 다시 보인 뒤 ENTRY_SYNC_FAR 프레임에도 돈다 (셋 중 가장 이른 때). 막힌 T자 회전이
                    # 벽이 먼 띠에 닿을 때 돌아 깨끗한 것과 같은 기준이다 (config 설명)
                    bands.append((2, cfg.ENTRY_SYNC_FAR))
                cands = []
                for b, k in bands:
                    k = max(0, k + adj)
                    age = self._edge_back.get((b, side))
                    if age is not None and age <= k + late_max:
                        cands.append(n + 1 + max(0, k - age))
                if cands:
                    entry = self._turn[3] = min(cands)
                else:
                    # 아직 건너편 모서리가 중간 띠에 안 왔는데(회전할 쪽이 중간 띠에서 계속 열려 있음) 진입이 끝나려 하면 더 간다
                    if n + 1 >= entry and self._edge_gone[(1, side)] > 0 \
                            and state in PID_STATES + (INTERSECTION,) \
                            and self._entry_hold < getattr(cfg, "ENTRY_HOLD_MAX", 0):
                        self._entry_hold += 1
                        entry = self._turn[3] = n + 2
            if n + 1 >= entry:
                # 제자리 회전(TURN_SPIN_INNER)이면 차 중심이 앞으로 밀리지 않으므로, 예전에 돌기 시작하던 자리에서
                # TURN_SPIN_ENTRY_EXTRA 프레임 더 곧게 간 뒤 돈다 (위 if phase == "ENTRY" 첫머리에서 센다)
                extra = getattr(cfg, "TURN_SPIN_ENTRY_EXTRA", 0) \
                    if getattr(cfg, "TURN_SPIN_INNER", None) is not None and not self._seek else 0
                if extra > 0:
                    self._spin_at = n + 1 + extra
                    return Command(throttle=self._slow(cfg.INTERSECTION_THROTTLE), steering=0.0, action="TURN")
                self._turn[1:3] = ["ARC" if self._seek else "SPIN", 0]
            # 차선이 보이면 직진하는 동안에도 약하게 차선을 따라 차를 바로 세운다. 커브를 막 나와 비스듬한 채 조향 0 으로 가면
            # 그 각도대로 돌아 회전이 어긋났다 (실차 1129: 곧게 들어오면 잘 도는데 커브 뒤에는 이상하게 돎)
            steer = 0.0
            g = getattr(cfg, "ENTRY_STEER_GAIN", 0.0)
            if g and (getattr(self, "_entry_follow", False) or (getattr(cfg, "ENTRY_FOLLOW_ALL", False) and self._sync_ok
                                                                 and not self._tend)) \
                    and state in PID_STATES and error is not None:
                lim = getattr(cfg, "ENTRY_STEER_MAX", 0.4)
                steer = clamp(cfg.PID_P * error * g, -lim, lim)
            return Command(throttle=self._slow(cfg.INTERSECTION_THROTTLE), steering=steer, action="TURN")
        if phase == "ARC":
            # 옆으로 살짝 꺾으며 전진한다. 회전할 쪽 초록 경계가 가까운 띠에 다시 보이고 앞쪽(중간 띠)에 새 길의 양쪽
            # 경계가 보이면 라인 트레이싱(PID)으로 넘어간다
            side = "R" if direction == "RIGHT" else "L"
            found = (n + 1 >= getattr(cfg, "SEEK_MIN_FRAMES", 10) and edges and len(edges) >= 2
                     and side in edges[0] and edges[0] != "lr" and edges[1] == "LR" and state in PID_STATES)
            if found or n + 1 >= getattr(cfg, "SEEK_MAX_FRAMES", 200):
                self._turn = None
                self._post_turn, self._post_dir = True, direction
                self._post_lane = self._post_frames = 0
                return None
            st = getattr(cfg, "SEEK_STEER", 0.3) * (1 if direction == "RIGHT" else -1)
            return Command(throttle=self._slow(getattr(cfg, "SEEK_THROTTLE", 0.36)), steering=st, action="TURN")
        if phase == "SPIN":
            if n + 1 >= cfg.TURN_FRAMES:
                # 차는 아직 교차로 안이라 가까운 띠는 열려 있다. 앞쪽(중간·먼) 띠에 새 길의 양쪽 경계가 보이고
                # 도로 중앙이 화면 가운데 근처면 회전을 끝낸다 (상태값은 3프레임 확인 때문에 늦어서 띠를 직접 본다)
                # 비전이 OFF_ROAD/LOST 가 아닐 때만 (교차로 안이라 INTERSECTION 은 괜찮다). 45도쯤 블록을 정면으로
                # 보면 띠 경계는 "LR" 인데(블록 가운데를 좁은 길로 읽음) 상태는 OFF_ROAD 다. 그걸 새 길로 보고 끝내면
                # 반대로 조향하다 멈췄다
                done = (state in PID_STATES + (INTERSECTION,) and error is not None and edges is not None and len(edges) >= 3
                        and edges[1] == "LR" and edges[2] == "LR" and abs(error) < getattr(cfg, "TURN_DONE_ERROR", 0.35))
                near_err = getattr(cfg, "TURN_DONE_NEAR_ERROR", 0.0)
                if not done and near_err and state in PID_STATES + (INTERSECTION,) and error is not None \
                        and edges is not None and len(edges) >= 3 and edges[0] == "LR" and edges[1] == "LR" \
                        and abs(error) < near_err:
                    # 새 길이 좁아 먼 띠가 그 너머 교차로를 보면("--") 위 조건이 안 맞는다. 가까운·중간 띠가 새 길 양쪽 경계를
                    # 보면 끝낸다 (실차 run_20261129_234517: 1.6초 더 돌아 넘어간 뒤 블록 모서리를 밟음, config 설명)
                    done = True
                # 45도 근처에서는 교차로 대각선 너머 블록 두 개 사이가 잠깐 길처럼 보일 수 있다. 연속으로 보여야 끝낸다
                self._done_run = self._done_run + 1 if done else 0
                if self._done_run >= getattr(cfg, "TURN_DONE_CONFIRM", 3):
                    self._done_run = 0
                    self._turn = None
                    self._side_closed = 0
                    self._post_turn = True   # 새 차선에 들어설 때까지는 새 회전을 시작하지 않고 PID 로 간다
                    self._post_dir = direction
                    self._post_lane = self._post_frames = 0
                    return None   # 새 길이 정면에 보인다 -> 이번 프레임부터 PID
                if n + 1 >= getattr(cfg, "TURN_SPIN_MAX_FRAMES", cfg.TURN_FRAMES):
                    # 도는 도중(약 45도)에는 화면이 블록의 초록만 보인다. 그때 직진(EXIT)으로 넘어가면 블록으로
                    # 들어가 멈춘다 (실차). 도로가 하나도 안 보이면 TURN_SPIN_HARD_MAX_FRAMES 까지 계속 돈다
                    # 새 길이 대충이라도 정면에 오기 전에는 직진으로 넘어가지 않는다. 실차: 0.32 로 30도밖에 못 돈 채
                    # 60 프레임이 지나 직진 -> PID 가 원래 길(오른쪽, 오차 +1.0)을 따라 오른쪽으로 꺾었다
                    near_aligned = (state in PID_STATES + (INTERSECTION,) and error is not None
                                    and abs(error) < getattr(cfg, "TURN_EXIT_ERROR", 0.5)
                                    and bool(edges) and any(e == "LR" for e in edges[1:3]))
                    if near_aligned or n + 1 >= getattr(cfg, "TURN_SPIN_HARD_MAX_FRAMES", 200):
                        self._turn[1:3] = ["EXIT", 0]
            s = cfg.TURN_STEERING if direction == "RIGHT" else -cfg.TURN_STEERING
            spin_inner = getattr(cfg, "TURN_SPIN_INNER", None)
            pause = getattr(cfg, "TURN_SPIN_PAUSE_FRAMES", 0) if spin_inner is not None else 0
            if self._turn is not None and self._turn[1] == "SPIN" and n < pause:
                self._stuck, self._last_view = 0, None
                return Command(throttle=0.0, steering=0.0, action="TURN")   # 돌기 전에 잠깐 선다
            thr = self._spin_throttle(error, edges, n)
            if spin_inner is not None and n < pause + getattr(cfg, "TURN_STUCK_FRAMES", 8):
                self._stuck = 0     # 선 뒤 바퀴 세기가 다시 올라오는 동안은 화면이 그대로여도 멈춘 것으로 보지 않는다
            inner = self._kick_inner if self._kick_inner is not None else spin_inner
            return Command(throttle=thr, steering=s, action="TURN", inner=inner)
        # EXIT
        if state in PID_STATES:
            self._turn = None
            self._side_closed = 0
            if getattr(cfg, "POST_TURN_AFTER_EXIT", True):
                # 덜 맞춘 채 끝난 회전(새 길이 정면 근처에만 옴)도 회전 직후로 다룬다: 새 차선을 잡을 때까지 설 자리·차 위치 보정을
                # 쓰지 않고 내다본 오차만 따라가며, 새 회전을 시작하지 않는다. 예전에는 정확히 끝난 회전만 그랬다 (실차 22번 중 17번이
                # 이 경로로 끝났고, 직후 엉뚱한 조향이나 바로 다음 회전이 나왔다)
                self._post_turn, self._post_dir = True, direction
                self._post_lane = self._post_frames = 0
            return None   # 차선을 다시 잡았다 -> 이번 프레임부터 PID
        if n >= cfg.TURN_EXIT_MAX_FRAMES:
            self._turn = None
            return Command(action="STOP")
        return Command(throttle=self._slow(cfg.INTERSECTION_THROTTLE), steering=0.0, action="TURN")

    def _wide_by_width(self):
        """중간 띠에서 익힌 도로 폭만 보고 넓은 길인지 (폭을 모르면 True: 예전처럼 막지 않는다)."""
        w = self._widths[1] if self._widths and len(self._widths) > 1 else None
        return True if not w else w >= getattr(self.cfg, "WIDE_ROAD_MID_PX", 217)

    def _is_wide(self):
        """넓은 바깥 도로(28cm)인가. 중간 띠에서 익힌 도로 폭이 WIDE_ROAD_MID_PX 이상이면 넓은 길
        (실측 중간 띠: 21cm 189px, 28cm 245px). 폭을 모르면 예전처럼 가까운 띠가 오래 양쪽 경계를 못 봤는지로 본다.
        실차 run_20261114_214334: 21cm 길 왼쪽 옆길에서 가까운 띠가 오래 한쪽만 봐서 넓은 길로 잘못 보고,
        이미 열린 옆길 앞에서 3.7초 곧게 기다렸다가 늦게 돌아 건너편 경계를 밟았다."""
        # 두 조건을 모두 본다. 폭만 보면 28cm -> 18cm 옆길 우회전(sim)에서 기다림이 켜져 늦게 돌아 경계를 더 밟았다
        long_one_side = self._near_lr_age > getattr(self.cfg, "WIDE_NEAR_LR_AGE", 40)
        w = self._widths[1] if self._widths and len(self._widths) > 1 else None
        if w:
            return long_one_side and w >= getattr(self.cfg, "WIDE_ROAD_MID_PX", 217)
        return long_one_side

    def _wide_side_wait(self, edges, in_cross=False):
        """넓은 바깥 도로(28cm)에서 좁은 옆길로 돌기 전, 아직 회전을 시작하면 안 되는지.
        A. 먼 띠까지 회전할 쪽만 열려 있다(중간 띠는 같은 모양이거나 아직 양쪽 경계 LR): 옆길 끝(건너편 블록)이 아직 멀다.
           가까운 띠는 넓은 길이라 반대쪽 경계가 화면 밖("--", 우회전이면 "-R")이거나 같은 모양이다.
           가운데 십자 교차로는 중간 띠가 양쪽 다 열려("--") 여기에 걸리지 않는다.
        B. (교차로로 잡혔을 때만) 가까운 띠만 "--" 이고 중간 · 먼 띠는 양쪽 경계(LR): 길이 그대로 이어진다. 넓은 길이거나
           커브를 막 나와 비스듬해 가까운 띠 양쪽이 화면 밖으로 나간 것이다 (실차 2026-11-11 18:51 영상: 커브 출구
           횡단보도에서 우회전을 시작해 블록 모서리로 들어감, sim 에서 같은 장면 재현).
        기다리는 동안은 곧게 감속 직진한다: PID 로 가면 한쪽 경계만 보고 잡은 중앙이 옆길 쪽으로 쏠려 비스듬히 들어갔다."""
        if self.pending_turn not in ("LEFT", "RIGHT") or not edges or len(edges) < 3 or len(edges[0]) != 2:
            return False
        if self._wide_wait >= getattr(self.cfg, "WIDE_SIDE_WAIT_MAX", 0):
            return False
        open_pat = "L-" if self.pending_turn == "RIGHT" else "-R"
        near, mid, far = edges[0], edges[1], edges[2]
        # 먼 띠는 진짜 열림(real_openings)이어야 한다. 커브는 먼 띠 경계가 화면 밖이라 "모름"(L?/?R)으로 나와 제외된다
        opens = self._opens
        far_real = opens[2] if opens and len(opens) >= 3 else far
        # C. (교차로로 잡혔을 때만) 가까운 띠에 아직 회전할 쪽 경계가 보이면 옆길이 가까운 띠까지도 안 왔다
        #    (실차 run_20261111_191835 5303 프레임: -R/--/L- 에서 교차로로 잡혀 우회전, 옆길 앞 블록 모서리로 들어감)
        turn_side_seen = near[1] == "R" if self.pending_turn == "RIGHT" else near[0] == "L"
        # 폭으로 좁은 길이면 기다리지 않는다 (실차 21cm 왼쪽 옆길에서 3.7초 기다려 늦게 돎). 가까운 띠 기록까지 보면
        # 28cm 길 초입에서 너무 늦게 켜져 sim 28->21 회전이 일찍 돌았다
        if not self._wide_by_width():
            return False
        wait = (near != "LR" and mid in (open_pat, "LR") and far == open_pat and far_real == open_pat) or \
            (in_cross and near != "LR" and mid == "LR" and far == "LR") or \
            (in_cross and near != "LR" and turn_side_seen and far == open_pat and far_real == open_pat) or \
            (in_cross and self._is_wide()
             and far == open_pat and far_real == open_pat)
        # D. 마지막 줄: 넓은 바깥 도로(가까운 띠가 한참 양쪽 경계를 못 봄)에서 교차로로 잡혔는데 먼 띠가 회전할 쪽만 열려 있으면
        #    옆길 끝이 아직 멀다 (실차 run_20261111_193404 7767: -R/-R/L- -> --/--/L- 에서 돌아 일찍 들어감).
        #    가운데 십자 교차로는 들어가기 직전 가까운 띠가 양쪽 경계를 보므로 여기에 걸리지 않는다
        if wait:
            self._wide_wait += 1
        return wait

    def _track_far_close(self, edges, opens):
        """넓은 바깥 도로용 기록: 먼 띠가 회전할 쪽만 열렸는지, 가까운 띠가 양쪽 경계를 봤는지, 먼 띠 LR 연속 수."""
        if not edges or len(edges) < 3:
            return
        open_pat = "L-" if self.pending_turn == "RIGHT" else "-R"
        far_real = opens[2] if opens and len(opens) >= 3 else edges[2]
        # 커브를 나오는 동안 먼 띠는 커브 자체 때문에 회전할 쪽이 열려 보인다 -> 커브가 끝나고 핸들이 곧을 때만 센다
        straight = self._since_curve > getattr(self.cfg, "WIDE_AFTER_CURVE_FRAMES", 30) and \
            (self._last_pid is None or abs(self._last_pid.steering) < getattr(self.cfg, "CURVE_HOLD_STEER", 0.3))
        self._far_open_hist.append(self.pending_turn in ("LEFT", "RIGHT") and far_real == open_pat and straight)
        self._near_lr_age = 0 if edges[0] == "LR" else self._near_lr_age + 1
        self._far_lr_run = self._far_lr_run + 1 if edges[2] == "LR" else 0

    def _far_closed_after_open(self):
        """넓은 바깥 도로(28cm)에서 옆길을 지나치지 않게: 가까운 띠는 블록 쪽 경계가 화면 밖이라 옆길 입구를 못 본다
        (바깥에 붙어 가면 내내 "모름"). 대신 먼 띠는 옆길이 열렸다가(회전할 쪽만 열림) 옆길 끝(건너편 블록)을 지나면
        다시 LR 이 된다. 그 순간부터 WIDE_FAR_CLOSE_ENTRY 프레임 뒤 돈다 (sim: 먼 띠 LR 이 x 약 76, 옆길 21cm 는 89.5~110.5).
        좁은 길은 옆길 전에 가까운 띠가 양쪽 경계(LR)를 보므로 여기에 걸리지 않는다 (기존 옆길 규칙을 쓴다)."""
        if self.pending_turn not in ("LEFT", "RIGHT") or not getattr(self.cfg, "WIDE_FAR_CLOSE_ENTRY", 0):
            return False
        if self._sign_far():
            return False
        return (sum(self._far_open_hist) >= getattr(self.cfg, "WIDE_FAR_OPEN_MIN", 3)
                and self._far_lr_run >= 2
                and self._is_wide()
                and self._since_curve > getattr(self.cfg, "CURVE_TURN_BLOCK_FRAMES", 10))

    def _tend_sign_ahead(self):
        """정한 방향의 회전 표지판이 최근(TEND_SIGN_SEEN_FRAMES 안) 화면 가운데 근처에 크게 보였나 (T자 끝 정면 표지판)."""
        cfg = self.cfg
        if not getattr(cfg, "TEND_SIGN_MIN_H", 0):
            return False
        box, w = self._seen_box, cfg.CAMERA_SIZE[0]
        if box is None or self._seen_dir != self.pending_turn \
                or self._seen_age > getattr(cfg, "TEND_SIGN_SEEN_FRAMES", 40):
            return False
        cx = (box[0] + box[2]) / 2
        return abs(cx - w / 2) <= getattr(cfg, "TEND_SIGN_CENTER", 0.25) * w and \
            self._seen_max_h >= cfg.TEND_SIGN_MIN_H

    def _flip_closed_side_turn(self):
        """넓은 바깥 도로의 옆길은 트랙 안쪽에만 있다 (바깥쪽은 테두리). 교차로에 오기 전 CLOSED_SIDE_FRAMES 동안 회전할 쪽은
        한 번도 안 열렸고 반대쪽만 열렸으면, 표지판 방향을 잘못 읽은 것으로 보고 열린 쪽으로 돈다 (실차 135543: 오른쪽 테두리에
        둔 좌회전 표지판을 right 로 읽고 교차로 규칙으로 바깥 테두리 쪽으로 돎)."""
        cfg = self.cfg
        n = getattr(cfg, "CLOSED_SIDE_FRAMES", 0)
        if not n or not self._is_wide():
            return
        skip = getattr(cfg, "CLOSED_SIDE_SKIP", 15)   # 교차로로 잡히는 순간(양쪽 다 열림)은 뺀다
        key = "R" if self.pending_turn == "RIGHT" else "L"
        other = "L" if key == "R" else "R"
        hist_t = list(self._side_open_hist[key])[:-skip] if len(self._side_open_hist[key]) > skip else []
        hist_o = list(self._side_open_hist[other])[:-skip] if len(self._side_open_hist[other]) > skip else []
        if len(hist_t) >= n and not any(hist_t[-n:]) and sum(hist_o[-n:]) >= n // 2:
            new = "LEFT" if self.pending_turn == "RIGHT" else "RIGHT"
            self.notice = f"넓은 길 {self.pending_turn} 쪽은 내내 막힘 -> {new} 로 돎 (표지판 오인)"
            self.pending_turn = new

    def _prefer_last_sign(self):
        """앞이 막힌 T자에서 돌 방향을 정할 때: 최근(TEND_LAST_SIGN_FRAMES 안)에 확정된 좌·우회전 표지판이 지금 정한 방향과
        다르면 그 표지판을 따른다. T자 바로 앞 표지판이 이 T자 것이다. 예전 방향이 쓰이지 않고 남아 있으면 새 표지판이
        '다음 교차로용'으로 밀려나 반대로 돌 수 있었다 (실차 1126: 좌회전 표지판을 T자 건너편으로 옮기자 우회전)."""
        last = self._last_sign_dir
        if last in ("LEFT", "RIGHT") and last != self.pending_turn and \
                self._last_sign_age <= getattr(self.cfg, "TEND_LAST_SIGN_FRAMES", 200):
            self.notice = f"막힌 T자: 정한 방향 {self.pending_turn} 대신 마지막 표지판 {last}"
            if self._deferred_turn == last:
                self._deferred_turn = None
            self.pending_turn = last

    def _intersection(self, edges=None):
        if self.pending_turn in (None, "STRAIGHT") and self._deferred_turn in ("LEFT", "RIGHT") \
                and edges and edges[-1] == "GG" and not self._cross_frames:
            # 앞이 막힌 T자라 직진할 수 없다. 받아 둔 다음 방향이 이 교차로 것이다
            self.pending_turn, self._deferred_turn = self._deferred_turn, None
        if self.pending_turn in ("LEFT", "RIGHT") and self._last_pid is not None and \
                (self._since_curve <= getattr(self.cfg, "CURVE_TURN_BLOCK_FRAMES", 10)
                 or (abs(self._last_pid.steering) >= getattr(self.cfg, "CURVE_HOLD_STEER", 0.3)
                     and self._near_lr_age > getattr(self.cfg, "WIDE_NEAR_LR_AGE", 40))) \
                and self._curve_hold < getattr(self.cfg, "CURVE_HOLD_MAX_FRAMES", 40):
            self._curve_hold += 1
            # 커브를 도는 중(또는 막 끝남)에 교차로로 잡혔다: 넓은 바깥 도로를 비스듬히 보면 가까운 띠 양쪽이 화면 밖으로 나간다.
            # 커브 건너편 옆길 표지판을 이미 봐서 회전 방향이 정해져 있으면 커브 안에서 돌아 블록으로 들어갔다 (sim).
            # 직전 PID 조향을 유지하며 커브를 마저 돈다
            return Command(throttle=self._last_pid.throttle, steering=self._last_pid.steering, action="PID")
        if self.pending_turn in ("LEFT", "RIGHT"):
            # 빨간불 1초 정지 뒤 우회전(RED_RIGHT_TURN)은 표지판 오인 뒤집기·넓은 길 기다림·가까운 띠 잘림 늦추기·T자 표지판
            # 고르기를 쓰지 않고 그대로 우회전한다 (가운데 교차로 좁은 길 -> 좁은 길)
            red = getattr(self, "_red_right", False) and self.pending_turn == "RIGHT"
            if not red:
                self._flip_closed_side_turn()
            thr = getattr(self.cfg, "TEND_AHEAD_GREEN", 0.75)
            w = self._widths[1] if self._widths and len(self._widths) > 1 else None
            if w and w >= getattr(self.cfg, "WIDE_ROAD_MID_PX", 230):
                thr = getattr(self.cfg, "TEND_AHEAD_GREEN_WIDE", thr)
            tend = self._ahead is not None and self._ahead >= thr
            if not tend and self._tend_sign_ahead():
                # T자 끝의 회전 표지판은 바깥 테두리 위, 차 정면에 크게 보인다 (십자 교차로 표지판은 모서리=옆). 테두리 초록
                # 비율이 기준에 못 미쳐도 막힌 T자로 본다 (실차 run_20261126_122857 84초: 일반 교차로로 40 프레임 만에 돌아
                # 오른쪽 블록 모서리를 밟음. 같은 T자를 150초에는 막힌 T자로 잡아 잘 돌았다)
                tend = True
            # 넓은 바깥 도로(28cm)에서 좁은 옆길(21cm)로 돌 때: 가까운 띠는 반대쪽 경계가 화면 밖이라("--", 우회전이면 "-R")
            # 옆길 입구가 보이자마자 교차로로 잡힌다. 그때 먼 띠까지 회전할 쪽이 열려 있으면 옆길 끝(건너편 블록)이
            # 아직 멀다 -> 먼 띠에 회전할 쪽 경계가 다시 보일 때까지 회전 시작을 미룬다 (sim: 이 경우 20cm 일찍 돌아 모서리를 밟았다)
            if not tend and not red and self._wide_side_wait(edges, in_cross=True):
                return Command(throttle=self._slow(self.cfg.INTERSECTION_THROTTLE), steering=0.0, action="CROSS")
            self._wide_wait = 0
            late, self._late_entry = self._late_entry, None
            if tend and not red:
                self._prefer_last_sign()
            entry = getattr(self.cfg, "TURN_ENTRY_TEND_MAX", 90) if tend else late
            why = "막힌 T자 끝" if tend else ("교차로 (표지판 늦게 확정)" if late else "교차로")
            if red:
                why = "빨간불 정지 뒤 우회전" + (" (막힌 T자 끝)" if tend else " (교차로 안에서 섬)" if late else "")
            elif not tend and not late and self._near_cut and \
                    self.pending_turn in getattr(self.cfg, "NEAR_CUT_EXTRA_DIRS", ("LEFT", "RIGHT")):
                # 이 교차로는 가까운 띠 경계만 화면 밖으로 잘리고 중간·먼 띠는 양쪽 경계가 보일 때(--/LR/LR) 잡혔다: 옆길이 아직
                # 앞이다 (띠 21/26/34cm 앞, 옆길 폭 18~21cm). 실차 run_20261115_232905 등: 그대로 진입을 세면 3~5초 일찍 돌아
                # 안쪽 모서리를 밟았다
                # 늦추기는 교차로로 처음 잡힌 순간부터 센다. 그 뒤 '표지판 아직 멂' 등으로 회전 시작이 미뤄졌으면 그만큼 뺀다
                # (실차 run_20261129_231956: 1.5초 미뤄진 뒤 85 프레임을 새로 세어 옆길을 지나침)
                waited = max(0, self._run_frames - getattr(self, "_near_cut_at", self._run_frames))
                entry = self.cfg.TURN_ENTRY_FRAMES + max(0, getattr(self.cfg, "NEAR_CUT_EXTRA_ENTRY", 0) - waited)
                why = "교차로 (가까운 띠만 잘림: 늦게)"
            elif not tend and not late and self.pending_turn == "LEFT":
                w = self._widths[1] if self._widths and len(self._widths) > 1 else None
                if w and w >= getattr(self.cfg, "WIDE_ROAD_MID_PX", 230):
                    # 넓은 바깥 도로에서 일반 교차로로 잡힌 좌회전 (파랑 경로: 오른쪽 바깥 도로 -> 가운데 가로 도로 18cm).
                    # 실차에서 살짝 늦게 돌아 건너편 섬을 밟았다 (run_20261116_010356)
                    entry = self.cfg.TURN_ENTRY_FRAMES + getattr(self.cfg, "WIDE_LEFT_ENTRY_ADJ", 0)
                    why = "교차로 (넓은 길 좌회전: 일찍)"
            self._near_cut = False
            self._start_turn(self.pending_turn, entry, why, edges)
            self._tend, self._gg_seen = tend, 0
            return self._turning(INTERSECTION, edges=edges)
        # 직진 표지판 또는 표지판 없음: 감속 직진, INTERSECTION_MAX_FRAMES를 넘으면 정지
        self._cross_frames += 1
        limit = self.cfg.INTERSECTION_MAX_FRAMES
        w = self._widths[1] if self._widths and len(self._widths) > 1 else None
        if w and w >= getattr(self.cfg, "WIDE_ROAD_MID_PX", 230):
            # 넓은 바깥 도로에서 옆길 입구·횡단보도를 직진으로 지날 때는 가까운 띠가 오래 "--" 라 교차로가 길다
            # (실차 run_20261129_203904: 6초 넘어 횡단보도 위에서 정지, 밀어 주니 감)
            limit = getattr(self.cfg, "INTERSECTION_MAX_FRAMES_WIDE", limit)
        following = bool(getattr(self.cfg, "CROSS_FOLLOW_GAIN", 0.0)) and getattr(self, "_pair", None) is not None
        if self._cross_frames > limit and (self._deferred_turn in ("LEFT", "RIGHT") or not following):
            # 양쪽 경계를 보는 띠를 따라가는 동안(라인트레이싱)은 시간이 지나도 서지 않는다. 넓은 바깥 도로는 차가 가운데면
            # 가까운 띠에 경계가 안 들어와 비전이 직선 내내 교차로로 본다 (실차 run_20261130_222621: 12초 따라가다 정지)
            if self._deferred_turn in ("LEFT", "RIGHT"):
                # 교차로를 한참 직진했는데도 끝나지 않는다 (T자). 직진 중 받아 둔 회전 방향으로 돈다
                # (실차 run_060243: 우회전 표지판이 직진 중에 확정돼 보류됐고, 교차로 안에서 정지)
                d, self._deferred_turn, self._cross_frames = self._deferred_turn, None, 0
                self._start_turn(d, getattr(self.cfg, "TURN_BLOCKED_ENTRY_FRAMES", 3), "직진이 안 끝나 받아 둔 방향으로", edges)
                return self._turning(INTERSECTION, edges=edges)
            return Command(action="STOP")
        steer = 0.0
        gain = getattr(self.cfg, "CROSS_FOLLOW_GAIN", 0.0)
        if gain and getattr(self, "_pair", None) is not None:
            # 회전 규칙이 없는 교차로 직진의 기본은 라인트레이싱: 양쪽 경계가 다 보이는 띠의 가운데로 살짝 맞춘다.
            # 한쪽 경계만 보일 때는 익힌 폭으로 정한 가운데가 틀리기 쉬워 곧게 간다 (config CROSS_FOLLOW_GAIN 설명)
            lim = getattr(self.cfg, "CROSS_FOLLOW_MAX_STEER", 0.3)
            steer = clamp(gain * self._pair, -lim, lim)
        return Command(throttle=self._slow(self.cfg.INTERSECTION_THROTTLE), steering=steer, action="CROSS")

    def _sign_gone(self):
        """넓은 바깥 도로(28cm)에서 경계로 옆길 입구를 끝내 못 볼 때의 마지막 수단: 회전 표지판이 충분히 크게(가깝게) 보였다가
        SIGN_GONE_FRAMES 동안 안 보이면(화면 옆으로 빠짐) 옆길에 거의 왔다. 표지판은 옆길 건너편 모서리에 있다.
        실차 run_20261111_202356: 가까운 띠는 블록 쪽 경계가 화면 밖, 먼 띠는 반대쪽만 보여 경계가 내내 L-/L-/-R 로
        안 바뀌었고, 우회전 표지판을 7초 동안 보고도 옆길을 지나쳤다.
        정한 방향 쪽이 내내 막혀 있고 반대쪽만 열려 있었으면(넓은 길 옆길은 안쪽에만 있다) 같은 표지판을 반대로 읽은 것으로 보고
        반대 방향으로도 따져 본다 (실차 140253: 오른쪽 테두리의 좌회전 표지판을 right 로 다섯 번 읽고 옆길을 지나침)."""
        cfg = self.cfg
        if not getattr(cfg, "SIGN_GONE_ENTRY", 0) or self.pending_turn not in ("LEFT", "RIGHT"):
            return False
        ok, checks, box = self._sign_gone_check(self.pending_turn, flipped=False)
        if ok:
            return True
        other = "LEFT" if self.pending_turn == "RIGHT" else "RIGHT"
        if getattr(cfg, "CLOSED_SIDE_FRAMES", 0) and self._closed_vs_open(self.pending_turn):
            ok2, _, _ = self._sign_gone_check(other, flipped=True)
            if ok2:
                self.notice = f"넓은 길 {self.pending_turn} 쪽은 내내 막힘 -> {other} 로 돎 (표지판 오인)"
                self.pending_turn = other
                return True
        if box is not None and self._seen_age == getattr(cfg, "SIGN_GONE_MAX_AGE", 60) and self._seen_dir in ("LEFT", "RIGHT"):
            # 표지판이 사라진 뒤 돌지 못하고 시간이 지났다: 어떤 조건이 빠졌는지 남긴다 (다음 실측에서 원인을 바로 보려고)
            bad = [k for k, v in checks if not v]
            self.notice = f"표지판 사라짐 회전 안 함 ({self.pending_turn}): " + ", ".join(bad) + \
                f" [상자 x {box[0]:.0f}~{box[2]:.0f}]"
        return False

    def _side_status(self, direction, bands=2):
        """회전할 쪽 경계의 띠별 상태 글자 ("S" 보임, "O" 진짜 열림, "U" 모름). 상태를 모르면 None."""
        st = getattr(self, "_status", None)
        if not st or len(st) < bands:
            return None
        i = 1 if direction == "RIGHT" else 0
        return [s[i] if len(s) == 2 else "U" for s in st[:bands]]

    def _sign_gone_must_wait(self, direction):
        """표지판 사라짐으로 돌 때가 됐어도 아직 돌면 안 되나. 회전할 쪽 초록 경계가 가까운·중간 띠에 다 보이면 그쪽은
        막혀 있다. 단 옆길 건너편 모서리가 방금 다시 보여 건너편 모서리 맞추기(ENTRY_SYNC)의 회전 시점이 아직 안 지났으면
        그대로 둔다 (그때도 모서리 초록이 보인다).
        실차 run_20261130_222949: 커브 출구에서 왼쪽 경계가 6초 동안 안 보이다 섬 앞 끝이 보이자 그것을 건너편 모서리로 보고,
        1.8초 뒤 표지판 사라짐으로 회전이 정해지자 직진 없이 바로 돌아 섬으로 들어갔다. 진짜 옆길은 섬 끝 너머였다."""
        if not getattr(self.cfg, "SIGN_GONE_WAIT_GREEN", False) or direction not in ("LEFT", "RIGHT"):
            return False
        side = self._side_status(direction)
        if side is None or not all(s == "S" for s in side):
            return False
        key = "R" if direction == "RIGHT" else "L"
        for b, k in ((0, getattr(self.cfg, "ENTRY_SYNC_NEAR", 9)), (1, getattr(self.cfg, "ENTRY_SYNC_MID", 27))):
            age = self._edge_back.get((b, key))
            if age is not None and age <= k:
                return False
        return True

    def _green_wait_step(self, state, error, edges):
        """표지판 사라짐 회전을 보류한 동안 매 프레임. 회전할 쪽 초록이 가까운·중간 띠 모두에서 SIGN_GONE_OPEN_FRAMES 연속
        안 보이면(옆길 입구) SIGN_GONE_OPEN_ENTRY 프레임 직진 뒤 돈다. 그동안은 평소처럼 차선을 따라간다 (None 을 돌려준다)."""
        cfg = self.cfg
        d, waited, gone = self._green_wait
        if self.pending_turn != d:
            self._green_wait = None    # 방향이 바뀌었거나 다른 규칙이 회전을 썼다
            return None
        waited += 1
        side = self._side_status(d)
        gone = gone + 1 if side is not None and all(s != "S" for s in side) else 0
        self._green_wait = [d, waited, gone]
        if gone >= getattr(cfg, "SIGN_GONE_OPEN_FRAMES", 10) and state in PID_STATES + (INTERSECTION,):
            self._start_turn(d, getattr(cfg, "SIGN_GONE_OPEN_ENTRY", 62),
                             f"넓은 길 옆길 (표지판 사라진 뒤 {waited}프레임 기다려 그쪽 초록이 사라짐)", edges)
            return self._turning(state, error, edges)
        if waited >= getattr(cfg, "SIGN_GONE_WAIT_MAX", 200):
            self._green_wait = None
            self.notice = f"표지판 사라짐 회전 안 함 ({d}): {waited}프레임 동안 그쪽 초록이 안 사라짐"
        return None

    def _closed_vs_open(self, direction):
        """direction 쪽은 최근 CLOSED_SIDE_FRAMES 동안 한 번도 안 열렸고 반대쪽은 절반 넘게 열렸나."""
        n = getattr(self.cfg, "CLOSED_SIDE_FRAMES", 0)
        key = "R" if direction == "RIGHT" else "L"
        other = "L" if key == "R" else "R"
        ht, ho = list(self._side_open_hist[key])[-n:], list(self._side_open_hist[other])[-n:]
        return n > 0 and len(ht) >= n and not any(ht) and sum(ho) >= n // 2

    def _sign_gone_check(self, direction, flipped):
        cfg = self.cfg
        # 회전할 쪽 화면 끝으로 빠져나간 표지판을 센다. 표지판이 옆길 정면 건너편(바깥 테두리)에 있으면 반대쪽으로 빠지고
        # (실차 1126), 이때는 SIGN_GONE_OPP_EXTRA 만큼 더 가서 돈다. 아주 크게(SIGN_GONE_NEAR_H 이상) 보였다가 사라졌으면
        # 화면 끝에 닿지 않았어도 지나친 것으로 보고, 상자 가운데가 화면 어느 쪽이었는지로 쪽을 정한다
        box, w, m = self._seen_box, cfg.CAMERA_SIZE[0], getattr(cfg, "SIGN_GONE_EDGE", 100)
        if box is None:
            return False, [], None
        right = direction == "RIGHT"
        turn_side = box[2] >= w - m if right else box[0] <= m
        opp_side = box[0] <= m if right else box[2] >= w - m
        near_h = getattr(cfg, "SIGN_GONE_NEAR_H", 0)
        if near_h and self._seen_max_h >= near_h and not turn_side and not opp_side:
            cx = (box[0] + box[2]) / 2
            turn_side = cx >= w / 2 if right else cx < w / 2
            opp_side = not turn_side
        opp = bool(opp_side and not turn_side and getattr(cfg, "SIGN_GONE_OPP_EXTRA", None) is not None)
        self._sign_gone_opp = opp
        # 반대쪽으로 빠지는 표지판(옆길 건너편 테두리)은 커브 출구에서 읽게 되는 자리가 있어 조향 기준을 완화한다.
        # 이때는 SIGN_GONE_OPP_EXTRA 만큼 더 가서 돌아 커브 직후 일찍 돌지 않는다
        straight = self._seen_straight or (opp and self._since_curve > getattr(cfg, "WIDE_AFTER_CURVE_FRAMES", 30)
                                           and getattr(self, "_seen_steer_max", 9.0) < getattr(cfg, "SIGN_GONE_STEER_OPP", 0.9))
        checks = [
            ("표지판 방향", flipped or self._seen_dir == direction),
            ("화면 끝", turn_side or opp),
            ("곧게 달리며 봄", straight),
            (f"크기 {self._seen_max_h:.0f}px", self._seen_max_h >= getattr(cfg, "SIGN_GONE_MIN_H", 50)),
            ("넓은 길", self._is_wide()),
            ("커브 뒤", self._since_curve > getattr(cfg, "WIDE_AFTER_CURVE_FRAMES", 30)),
            # 회전할 쪽이 최근 한 번도 안 열렸으면 그쪽엔 길이 없다 (실차 134443)
            ("회전 쪽 열림", any(self._side_open_hist["R" if right else "L"])),
        ]
        age_ok = getattr(cfg, "SIGN_GONE_FRAMES", 20) <= self._seen_age <= getattr(cfg, "SIGN_GONE_MAX_AGE", 60)
        return age_ok and all(v for _, v in checks), checks, box

    def _sign_far(self):
        """넓은 바깥 도로에서 회전 표지판이 지금 보이는데 아직 작다(멀다) -> 옆길이 아직 멀다.
        커브를 나오며 좌우로 흔들리면 넓은 길 가까운 띠 양쪽이 화면 밖으로 나가 교차로로 잡히고, 먼 띠도 커브 때문에
        열려 보인다. 그때 돌면 옆길 30~50cm 앞 블록으로 들어갔다 (sim 커브 뒤 우회전 60번 중 12번).
        실차 빨강 우회전 표지판은 45 -> 46 -> 50 -> 63px 이고 63px 가 옆길 앞이라 SIGN_FAR_H(55) 아래면 멀다."""
        cfg = self.cfg
        if not getattr(cfg, "SIGN_FAR_H", 0) or self.pending_turn not in ("LEFT", "RIGHT"):
            return False
        return (self._seen_dir == self.pending_turn
                and self._seen_age <= getattr(cfg, "SIGN_FAR_SEEN_FRAMES", 15)
                and self._seen_last_h < cfg.SIGN_FAR_H
                and self._is_wide()
                and self._sign_far_frames < getattr(cfg, "SIGN_FAR_MAX_FRAMES", 80))

    def _tick_timers(self):
        self._seen_age = min(self._seen_age + 1, 999)
        self._last_sign_age = min(self._last_sign_age + 1, 999)
        if self._speed_frames:
            self._speed_frames -= 1
            if self._speed_frames == 0:
                self.speed_scale = 1.0
        if self._stop_ignore:
            self._stop_ignore -= 1
        if self._speed_ignore:
            self._speed_ignore -= 1
        if self._horn_ignore:
            self._horn_ignore -= 1
        if self._red_ignore:
            self._red_ignore -= 1
        if self._wait:
            self._wait[1] -= 1
            if self._wait[1] <= 0:
                if self._wait[0] == "STOP":
                    self._stop_ignore = getattr(self.cfg, "STOP_IGNORE_FRAMES", 0)
                elif self._wait[0] == "RED":
                    self._red_on = False    # 빨간불을 오래 다시 못 봤다: 이 빨간불은 놓고 간다 (교차로 입구에서 또 서지 않게)
                    self._red_ignore = getattr(self.cfg, "LIGHT_RESTART_IGNORE_FRAMES", 0)
                    self._red_stop_fixed = False
                self._wait = None

    def update(self, state: Optional[str], error: Optional[float], edges=None, near=None, opens=None,
               ahead=None, widths=None, status=None, pair=None, wall=None) -> Command:
        """edges: 비전 띠별 경계 문자열 목록 (가까운 띠 먼저). 주면 T자·옆길 교차로 회전도 한다.
        widths: 비전이 띠별로 익힌 도로 폭(px, 320 기준). 넓은 바깥 도로(28cm)인지 가리는 데 쓴다.
        pair: pair_error() 값. 회전 규칙 없이 교차로를 직진할 때 라인트레이싱에 쓴다.
        wall: far_wall() 값. 막힌 T자 끝 회전의 회전 시점에 쓴다."""
        self._ticks = getattr(self, "_ticks", 0) + 1
        self._widths = widths
        self._pair = pair
        self._status = status
        self._wall = wall
        if self._red_right and self._turn is None and self.pending_turn != "RIGHT" and not self._wait:
            self._red_right = False     # 빨간불 뒤 우회전을 마쳤다: 회전 표지판을 다시 받는다
        if edges:
            self._side_open_hist["L"].append(any("L" not in e and e != "GG" for e in edges))
            self._side_open_hist["R"].append(any("R" not in e and e != "GG" for e in edges))
        if status:
            # 옆길 입구와 건너편 모서리 찾기: 경계가 '진짜 열림'으로 ENTRY_SYNC_GONE_MIN 프레임 넘게 이어지다(옆길 입구) 다시 보이면
            # 건너편 모서리다. 화면 밖이라 안 보이는 것("U")은 세지 않는다 (넓은 길에서 차가 한쪽에 있으면 반대쪽 경계는 늘 화면 밖)
            gone_min = getattr(self.cfg, "ENTRY_SYNC_GONE_MIN", 25)
            for b, st in enumerate(status[:3]):
                for i, s in enumerate("LR"):
                    key = (b, s)
                    if st[i] == "S":
                        if self._edge_gone[key] >= gone_min:
                            self._edge_back[key] = 0
                        elif self._edge_back[key] is not None:
                            self._edge_back[key] += 1
                        self._edge_gone[key] = 0
                        self._edge_unknown[key] = 0
                    elif st[i] == "O":
                        self._edge_gone[key] += 1
                        self._edge_back[key] = None
                        self._edge_unknown[key] = 0
                    else:
                        self._edge_unknown[key] += 1
                        self._edge_back[key] = None
                        if self._edge_unknown[key] > getattr(self.cfg, "ENTRY_SYNC_UNKNOWN_MAX", 10):
                            self._edge_gone[key] = 0      # 오래 판단할 수 없었다: 열림을 세던 것을 버린다
        # 교차로로 처음 잡힌 순간 가까운 띠만 잘린 모양(--/LR/LR)이었는지 기억한다 (회전 진입을 늘린다)
        if state == INTERSECTION and self._prev_vis_state != INTERSECTION:
            self._near_cut = bool(edges and len(edges) >= 3 and edges[0] == "--" and all(e == "LR" for e in edges[1:]))
            self._near_cut_at = self._run_frames
        elif state != INTERSECTION and self._turn is None and not self._cross_frames:
            self._near_cut = False
        self._prev_vis_state = state
        self._ahead = ahead
        self._opens = opens
        self._last_error = error
        if self._crosswalk_age is not None:
            self._crosswalk_age += 1
        # 커브 판단은 설 자리를 반영한 오차(PID 가 맞추려는 값)로 한다. 곧은 길에서 한쪽에 서 있으면 원래 오차는 남지만 이 값은 0 근처다
        if state == LOST and self._cross_frames and self._turn is None and edges and len(edges) >= 3 \
                and (edges[-1] in ("LR", "L-", "-R") or pair is not None) and getattr(self.cfg, "CROSS_KEEP_ON_LOST", True):
            # (pair: 폭이 안 맞아 비전이 버렸어도 양쪽 경계를 보는 띠가 있다. 실차 run_20261130_221802: 그 띠만 남아 LOST -> 정지)
            # 교차로를 직진하는 중 가까운 · 중간 띠가 둘 다 비고 먼 띠만 건너편 길을 보면 비전은 LOST 로 낸다.
            # 그때 서지 않고 교차로 직진을 이어 간다 (실차 run_20261111_191835 2760 프레임: 초록불인데 신호등 앞
            # 교차로 한가운데서 정지, 약 20초 서 있음). 교차로 직진 최대 시간(INTERSECTION_MAX_FRAMES)은 그대로 적용된다
            state = INTERSECTION
        self._track_curve(state, None if error is None else error + self.lane_offset())
        self._since_curve = 0 if self._in_curve_now else self._since_curve + 1
        if state != INTERSECTION:
            self._curve_hold = 0
        self._track_far_close(edges, opens)
        horn = self._horn_frames > 0
        if horn:
            self._horn_frames -= 1
        cmd = None
        if self.running and not self.finished and not self._wait and self._red_on and state == INTERSECTION \
                and self._before_cross():
            # 빨간불인데 횡단보도를 못 잡은 채 교차로 입구까지 왔다 (실차 카메라는 횡단보도를 놓칠 수 있다).
            # 횡단보도 바로 뒤라 조금 늦지만, 신호를 어기고 교차로에 들어가지 않게 여기서 선다
            self._stop_for_red("횡단보도는 못 봤지만 교차로 입구")
        if not self.running:
            cmd = Command(action="PAUSE")
        elif self.finished:
            cmd = Command(action="FINISH")
        elif self._wait:
            self._tick_timers()
            cmd = Command(action=self._wait[0] if self._wait else "STOP")
        else:
            self._run_frames += 1
            self._tick_timers()
            if self._finish_frames is not None:
                self._finish_frames -= 1
                if self._finish_frames < 0:
                    self.finished = True
                    cmd = Command(action="FINISH")
            if self._post_turn:
                # 회전을 끝낸 차는 아직 교차로 안에 있다 (실차는 느려서 오래 머문다). 그때 다음 길의 회전 표지판을
                # 보고 바로 회전을 시작하면 교차로 안에서 엉뚱한 쪽으로 돈다. 새 차선(가까운 띠 양쪽 경계)을
                # POST_TURN_LANE_FRAMES 연속 볼 때까지는 회전을 시작하지 않는다. 표지판 방향은 받아 둔다
                self._post_frames += 1
                lane = state == LANE and bool(edges) and edges[0] == "LR"
                self._post_lane = self._post_lane + 1 if lane else 0
                if self._post_lane >= getattr(self.cfg, "POST_TURN_LANE_FRAMES", 8) or \
                        self._post_frames > getattr(self.cfg, "POST_TURN_MAX_FRAMES", 150):
                    self._post_turn = False
                    self._side_closed = 0
            if cmd is None and self._turn is None and not self._post_turn and state in PID_STATES \
                    and self._side_branch(edges, opens):
                # 먼 띠로 옆길을 알아봤으면(가까운 띠 "모름") 옆길이 그만큼 멀다 -> 더 직진 (SIDE_SKIP_EXTRA_FRAMES).
                # 표지판보다 옆길이 먼저 열려 있었으면 그만큼 옆길에 가깝다 -> 덜 직진
                amb = self._side_ambiguous(opens)
                late = self._side_late if self._side_late <= getattr(self.cfg, "SIDE_LATE_MAX_FRAMES", 40) else 0
                entry = getattr(self.cfg, "SIDE_TURN_ENTRY_FRAMES", 53) + \
                    self._open_skip * getattr(self.cfg, "SIDE_SKIP_EXTRA_FRAMES", 0) - late
                entry = max(getattr(self.cfg, "SIDE_MIN_ENTRY_FRAMES", 5), entry)
                if amb:
                    # 가까운·중간 띠 모두 "모름": 경계로는 옆길이 어디인지 모른다 (실차 run_041701: 표지판 전 280 프레임 동안
                    # 오른쪽이 안 보였다). 표지판이 가까워질 때(SIGN_NEAR_TURN_H) 직진을 줄여 돈다. 안 커지면 이만큼 뒤에 돈다
                    entry = getattr(self.cfg, "SIDE_AMBIG_ENTRY_FRAMES", 120)
                why = "옆길" + (f" (먼 띠 {self._open_skip}칸)" if self._open_skip else "") + \
                    (f" (표지판 전부터 열림 {late}프레임)" if late else "") + (" (경계 모름: 표지판 크기로)" if amb else "")
                if getattr(self.cfg, "SIDE_SEEK", False) and not amb:
                    # 살짝 꺾으며 초록 찾기 방식: 초록이 없어진 뒤 카메라가 보는 거리만큼 직진 (열림 확인에 쓴 프레임은 뺀다)
                    entry = max(1, getattr(self.cfg, "SEEK_STRAIGHT_FRAMES", 60) - getattr(self.cfg, "SIDE_OPEN_FRAMES", 10))
                    why += " (살짝 꺾으며 초록 찾기)"
                self._start_turn(self.pending_turn, entry, why, edges)
                self._turn_ambiguous = amb
                self._seek = getattr(self.cfg, "SIDE_SEEK", False) and not amb
            if cmd is None and self._turn is None and self._cross_frames and self._deferred_turn in ("LEFT", "RIGHT") \
                    and (state in (OFF_ROAD, LOST) or (edges and "GG" in edges)):
                # 직진하다 앞이 막혔다 (T자 끝) -> 받아 둔 방향으로 바로 돈다
                d, self._deferred_turn, self._cross_frames = self._deferred_turn, None, 0
                self.pending_turn = d
                self._prefer_last_sign()
                d, self.pending_turn = self.pending_turn, None
                self._start_turn(d, getattr(self.cfg, "TURN_BLOCKED_ENTRY_FRAMES", 3), "막힌 T자", edges)
            if cmd is None and self._turn is None and not self._post_turn and not self._cross_frames \
                    and self.pending_turn in ("LEFT", "RIGHT") and state in (OFF_ROAD, LOST):
                # 회전이 정해졌는데 앞이 막혔다 (섬·블록 정면, 실차 IMG_2399: 우회전 표지판 섬 앞에서 정지).
                # 그쪽 옆길이 최근 열려 보였으면 멈추지 않고 그쪽으로 돈다
                pat = "-R" if self.pending_turn == "LEFT" else "L-"
                if self._side_ages[pat] > 0 or self._side_runs[pat] > 0:
                    d = self.pending_turn
                    self._start_turn(d, getattr(self.cfg, "TURN_BLOCKED_ENTRY_FRAMES", 3), "앞이 막혀 정한 방향으로", edges)
            if cmd is None and self._turn is None and not self._post_turn and state in PID_STATES \
                    and self._far_closed_after_open():
                self._start_turn(self.pending_turn, getattr(self.cfg, "WIDE_FAR_CLOSE_ENTRY", 40),
                                 "넓은 길 옆길 (먼 띠가 옆길 끝을 지남)", edges)
                cmd = self._turning(state, error, edges)
            if cmd is None and self._turn is None and not self._post_turn and state in PID_STATES \
                    and self._green_wait is None and self._sign_gone():
                opp = getattr(self, "_sign_gone_opp", False)
                entry = getattr(self.cfg, "SIGN_GONE_ENTRY", 20) + (getattr(self.cfg, "SIGN_GONE_OPP_EXTRA", 0) if opp else 0)
                if self._sign_gone_must_wait(self.pending_turn):
                    # 회전할 쪽 초록이 가까운·중간 띠에 다 보인다: 옆길이 아직 앞이다. 차선을 따라가다 초록이 사라지면 돈다
                    # (실차 run_20261130_222949: 섬이 세 띠에 다 보이는데 바로 돌아 섬으로 들어감, config SIGN_GONE_WAIT_GREEN)
                    self._green_wait = [self.pending_turn, 0, 0]
                    self.notice = f"표지판 사라짐 회전 보류 ({self.pending_turn}): 그쪽 초록이 아직 보임 -> 사라지면 돎"
                else:
                    self._start_turn(self.pending_turn, entry,
                                     f"넓은 길 옆길 (표지판 {self._seen_max_h:.0f}px 뒤 {'반대쪽 ' if opp else ''}화면 밖)", edges)
                    cmd = self._turning(state, error, edges)
            if cmd is None and self._turn is None and not self._post_turn and self._green_wait is not None:
                cmd = self._green_wait_step(state, error, edges)
            if cmd is None and self._turn is None and not self._post_turn and state in PID_STATES \
                    and self._wide_side_wait(edges):
                cmd = Command(throttle=self._slow(self.cfg.INTERSECTION_THROTTLE), steering=0.0, action="PID")
            if cmd is None and self._turn is not None:
                cmd = self._turning(state, error, edges)
            if state == INTERSECTION or self._turn is not None or self._post_turn:
                self._side_closed = 0   # 교차로를 나올 때 한쪽이 열려 보이는 것을 옆길로 보지 않게
                self._since_cross = 0
            else:
                self._since_cross += 1
            far_sign = cmd is None and state == INTERSECTION and self._turn is None and not self._post_turn \
                and error is not None and self._sign_far()
            if not far_sign and state != INTERSECTION:
                self._sign_far_frames = 0
            if cmd is None:
                if self._post_turn and state not in PID_STATES + (INTERSECTION,) \
                        and self._post_frames <= getattr(self.cfg, "POST_TURN_MAX_FRAMES", 150):
                    # 회전을 끝낸 직후 다시 헷갈리는 화면(OFF_ROAD/LOST)이 나오면, 도로가 보일 때까지 하던 방향으로 계속 돈다
                    s = self.cfg.TURN_STEERING if self._post_dir == "RIGHT" else -self.cfg.TURN_STEERING
                    cmd = Command(throttle=self._slow(self.cfg.TURN_THROTTLE), steering=s, action="TURN")
                elif (state in PID_STATES or self._post_turn or far_sign) and error is not None:
                    if far_sign:
                        self._sign_far_frames += 1
                        if self._sign_far_frames == 1:
                            self.notice = f"표지판 아직 멂 ({self._seen_last_h:.0f}px) -> 교차로로 안 보고 차선 따라감"
                    if self._last_action != "PID":
                        self.pid.reset()  # 정지/교차로에서 돌아올 때 이전 적분/미분값을 버린다
                        self._steer_i = 0.0
                    # 차선 안에서 설 자리. 오차에 더하면 차가 그만큼 오른쪽(+)/왼쪽(-)에 선다
                    offset = self.lane_offset()
                    error = error + offset
                    if near is not None:
                        near = near + offset
                    steering = float(self.pid(-error, dt=self.dt))
                    hold = (state == ONE_SIDE and not self._post_turn and edges and len(edges) >= 3
                            and edges[1] == "--" and edges[2] == "--" and getattr(self.cfg, "HOLD_BEFORE_CROSS", True))
                    if hold:
                        # 교차로가 바로 앞(중간·먼 띠 모두 열림)이면 가까운 띠의 한쪽 경계만 남는다. 블록 모서리가
                        # 둥글어서 그 경계가 바깥으로 물러나 보이고, 그걸 따라 조향하면 10~15도 틀어진 채 교차로에
                        # 들어가 직진 중 선을 넘는다. 그동안은 핸들을 곧게 둔다
                        steering = 0.0
                    k = getattr(self.cfg, "CENTER_K", 0.0)
                    dis = getattr(self.cfg, "NEAR_DISAGREE", 0.0)
                    if dis and near is not None and abs(near - error) > dis and near * error < 0:
                        # 차 위치 추정(가까운·중간 띠 중앙을 이은 선)이 내다본 오차와 반대 방향으로 크게 다르면 추정이 틀린 것이다.
                        # 한쪽 경계만 보일 때 각 띠 중앙을 '경계 + 익힌 폭/2' 로 정하는데, 넓은 길에서 좁은 길로 돌면 익힌 폭이
                        # 안 맞아 띠마다 어긋난다. 실차 run_20261129_233338: 회전 뒤 336 프레임 중 200 프레임 조향이 오차와
                        # 반대여서 회전을 마저 못 하고 경계를 밟으며 지그재그로 감
                        near = None
                    if near is not None and getattr(self.cfg, "NEAR_SAME_EDGES", False) and edges and len(edges) >= 2 \
                            and edges[0] != edges[1]:
                        # 가까운 띠와 중간 띠가 본 경계 종류가 다르면(한쪽은 양쪽 경계, 한쪽은 한쪽 경계 + 익힌 폭) 두 중앙을 이은
                        # 선은 익힌 폭 오차만큼 틀어진다 -> 쓰지 않는다
                        near = None
                    if not (k and near is not None and state in PID_STATES and not self._post_turn):
                        self._near_term = 0.0
                    if k and near is not None and state in PID_STATES and not self._post_turn:
                        # 차 위치 보정은 천천히 변하는 값이다. 크기와 프레임당 변화를 묶어, 띠 중앙 추정이 한 프레임 튀어도
                        # 조향이 -0.7 씩 튀어 안쪽 바퀴가 서는 일이 없게 한다 (실차 run_20261129_234517: 오차 0 근처에서 조향 -0.72)
                        lim = getattr(self.cfg, "NEAR_MAX", 1.0)
                        step = getattr(self.cfg, "NEAR_SLEW", 2.0)
                        term = clamp(k * near, -lim, lim)
                        term = clamp(term, self._near_term - step, self._near_term + step)
                        self._near_term = term
                        near = term / k
                        # 내다본 오차만 쓰면 차가 이미 그쪽을 향할 때 치우쳐 있어도 "가운데"로 나온다. 커브에서 안쪽으로
                        # 파고들거나(sim) 바깥 테두리로 밀려(실차) 표지판·교차로를 놓쳤다. 차 위치의 치우침도 더한다
                        steering = clamp(steering + k * near, -1.0, 1.0)
                    ki = getattr(self.cfg, "STEER_I", 0.0)
                    if ki and state in PID_STATES and not self._post_turn and not hold:
                        # 오차가 한쪽으로 남아 있으면 조향을 조금씩 키운다. 작은 조향은 실차를 거의 못 돌려(STEER_I 설명)
                        # 커브 뒤 바깥에 붙은 채 7초를 갔다. 반대쪽으로 넘어가면(오차 부호가 바뀌면) 0부터 다시 쌓는다
                        if self._steer_i * error < 0:
                            self._steer_i = 0.0
                        if abs(error) >= getattr(self.cfg, "STEER_I_DEADBAND", 0.0):
                            lim = getattr(self.cfg, "STEER_I_MAX", 0.12)
                            self._steer_i = clamp(self._steer_i + ki * error * self.dt, -lim, lim)
                        steering = clamp(steering + self._steer_i, -1.0, 1.0)
                    else:
                        self._steer_i = 0.0
                    throttle = self.throttle_for(steering)
                    centering = self._center_first(state, near if near is not None else error, edges)
                    if not centering:
                        throttle = self._cruise(throttle, state, steering, edges)
                    if centering:
                        # 도로 가운데에서 벗어나 있으면 (가장자리로 가면 표지판이 화면 밖으로 빠진다) 앞으로 가는 것보다
                        # 가운데로 돌아오는 것을 먼저 한다: 천천히 가면서 조향을 키운다. 가운데에 오면 원래 속도로
                        # 내다본 오차(error)는 차가 가운데 쪽으로 비스듬히 향하기만 해도 0 이 되어 조향을 멈춘다.
                        # 가까운 띠의 치우침(near)은 차가 실제로 도로 어디에 있는지라 그걸로 조향한다
                        e = near if near is not None else error
                        steering = clamp(getattr(self.cfg, "CENTER_GAIN", 1.5) * e, -1.0, 1.0)
                        throttle = self._slow(getattr(self.cfg, "CENTER_THROTTLE", self.cfg.MIN_THROTTLE))
                    a = getattr(self.cfg, "STEER_SMOOTH", 1.0)
                    if a < 1.0 and self._last_pid is not None:
                        # 조향 저역 통과: 카메라 잡음과 지연으로 조향이 프레임마다 좌우로 튀는 것(지그재그)을 줄인다
                        steering = a * steering + (1.0 - a) * self._last_pid.steering
                    inner = None
                    if not centering:
                        throttle, inner = self._outer_push(throttle, steering)
                    cmd = Command(throttle=throttle, steering=steering, action="PID", inner=inner)
                elif state == INTERSECTION and self._post_turn:
                    cmd = Command(throttle=self._slow(self.cfg.INTERSECTION_THROTTLE), steering=0.0, action="PID")
                elif state == INTERSECTION:
                    cmd = self._intersection(edges)
                elif self._last_pid is not None and self._lost_hold < getattr(self.cfg, "LOST_HOLD_FRAMES", 8) \
                        and abs(self._last_pid.steering) >= getattr(self.cfg, "LOST_HOLD_MIN_STEER", 0.3):
                    # 커브를 꺾던 중 화면이 잠깐 초록만 보이면(블록을 정면으로 봄) 그 화면이 지나갈 때까지
                    # 직전 조향을 유지한다. LOST_HOLD_FRAMES 가 지나도 도로가 안 보이면 정지
                    self._lost_hold += 1
                    cmd = Command(throttle=self._last_pid.throttle, steering=self._last_pid.steering, action="PID")
                elif state in PID_STATES and edges and all(e == "--" for e in edges):
                    # 상태는 아직 차선인데 이번 프레임 띠가 모두 열렸다 = 교차로에 막 들어서는 중 (상태 확정은 3프레임 늦다).
                    # 여기서 한 프레임이라도 서면 모터 세기가 0부터 다시 올라간다. 그 사이 이런 프레임이 또 오면 정지 바퀴를 돌릴 세기에
                    # 끝내 못 닿아 교차로 입구에 영영 서 있었다 (sim: 빨간불에 섰다 출발한 뒤). 교차로 감속 직진처럼 곧게 간다
                    cmd = Command(throttle=self._slow(self.cfg.INTERSECTION_THROTTLE), steering=0.0, action="CROSS")
                else:
                    # OFF_ROAD, LOST, 상태 없음, 또는 이번 프레임에 도로 중앙이 없음 -> 즉시 정지
                    cmd = Command(action="STOP")
        if state != INTERSECTION and self._turn is None:
            if self._cross_frames:
                self.pending_turn = None  # 교차로를 지나면 저장한 방향을 비운다
            self._cross_frames = 0
        if self.pending_turn is not None:
            self._pending_stale += 1
            if self._deferred_turn and self._pending_stale >= getattr(self.cfg, "PENDING_STALE_FRAMES", 200):
                self.pending_turn, self._deferred_turn, self._pending_stale = self._deferred_turn, None, 0
        elif self._deferred_turn and not self._cross_frames:
            # 앞 방향을 썼다 (회전을 시작했거나 교차로를 지났다) -> 받아 둔 다음 교차로 방향을 적용
            self.pending_turn, self._deferred_turn, self._pending_stale = self._deferred_turn, None, 0
        if cmd.action != "PID":
            self._last_pid = None                       # 회전·직진·정지 등은 유지할 PID 가 없다
        elif (state in PID_STATES or self._post_turn) and error is not None:
            self._last_pid, self._lost_hold = cmd, 0    # 도로를 보고 낸 PID
        # 회전이 어떤 경로로 끝났든 (새 길 찾음 / EXIT / 정지) 끝난 뒤 지난 프레임을 센다 (같은 표지판 다시 보기 무시용)
        if self._turn is not None:
            self._turn_dir_now = self._turn[0]
        elif self._turn_dir_now is not None:
            self._last_turn_dir, self._turn_dir_now, self._since_turn_end = self._turn_dir_now, None, 0
        else:
            self._since_turn_end += 1
        # 최근 조향 크기 (표지판 사라짐 규칙이 "곧게 왔는지" 볼 때 쓴다. 회전·정지 중은 넣지 않는다)
        if self._turn is None and cmd.action in ("PID", "CROSS"):
            self._steer_hist.append(abs(cmd.steering))
        self._last_action = cmd.action
        cmd.horn = horn
        return cmd
