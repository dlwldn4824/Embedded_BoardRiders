"""녹색 경계 사이 검은 도로의 중앙 찾기와 상태 판정. GPIO 의존 없음.

Donkeycar LineFollower (donkeycar/parts/line_follower.py, https://github.com/autorope/donkeycar)를
바탕으로 했다. 가로 띠를 잘라 색 마스크를 만들고 그 위치로 조향한다는 구조만 가져왔고,
노란 선의 최대값 대신 양쪽 녹색 경계 사이의 중앙을 찾는다.
원본은 RGB->HSV를 쓰지만 여기서는 카메라 프레임이 BGR이므로 BGR->LAB을 쓴다.
Copyright (c) 2017 Will Roscoe, MIT License. 전문은 drive/LICENSE-donkeycar 참고.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import cv2
import numpy as np

LANE = "LANE"
ONE_SIDE = "ONE_SIDE"
INTERSECTION = "INTERSECTION"
OFF_ROAD = "OFF_ROAD"
LOST = "LOST"


def preprocess(frame, size, flip_code=-1):
    """flip -> PROC_SIZE로 리사이즈. 결과는 BGR."""
    if frame.ndim == 3 and frame.shape[2] == 4:
        frame = frame[:, :, :3]
    if flip_code is not None:
        frame = cv2.flip(frame, flip_code)
    w, h = size
    if frame.shape[1] != w or frame.shape[0] != h:
        frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
    return frame


def _kernel(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def red_line_y(bgr, cfg):
    """화면 아래쪽 도로 위에 가로로 긴 가는 빨간 줄(정지선 테이프)이 있으면 그 세로 위치(0~1, 위가 0)를, 없으면 None.
    빨강: 색상 0~10 또는 165~ , 채도 40 이상, 밝기 55 이상, R 이 G·B 보다 15 이상 크다 (실차 정지선은 저채도 분홍빛 빨강).
    FINISH_COLOR_ROWS 사이의 행 중 빨간 화소가 폭의 FINISH_COLOR_MIN_ROW 이상인 행들을 이어 붙여, 두께가
    FINISH_COLOR_MAX_THICK 이하이고 좌우 길이가 FINISH_COLOR_MIN_SPAN 이상이면 정지선이다 (두꺼운 빨간 물체는 아니다).
    줄 바로 위·아래(각 4줄)가 어두운 도로여야 한다 (평균 밝기 FINISH_COLOR_MAX_AROUND_V 이하). 실차 run_20261203_183016:
    차를 들어 옮기는 손이 화면 아래를 가려 정지선으로 잡혔다 (손 주변 밝기 128~151, 정지선 주변 69~108).
    bgr 은 바로 세운(flip 한) 카메라 프레임."""
    h, w = bgr.shape[:2]
    lo, hi = getattr(cfg, "FINISH_COLOR_ROWS", (0.50, 0.93))
    a, z = int(lo * h), int(hi * h)
    pad_a, pad_z = max(0, a - 8), min(h, z + 8)          # 위·아래 밝기를 보려고 조금 넓게 자른다
    big = bgr[pad_a:pad_z]
    hsv_big = cv2.cvtColor(big, cv2.COLOR_BGR2HSV)
    off = a - pad_a
    hsv = hsv_big[off:off + (z - a)]
    roi = big[off:off + (z - a)]
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    b, g, r = (roi[..., i].astype(np.int16) for i in range(3))
    m = ((hue <= 10) | (hue >= 165)) & (sat >= 40) & (val >= 55) & (r >= g + 15) & (r >= b + 15)
    rows = np.where(m.sum(axis=1) >= getattr(cfg, "FINISH_COLOR_MIN_ROW", 0.25) * w)[0]
    if len(rows) == 0:
        return None
    max_thick = max(3, getattr(cfg, "FINISH_COLOR_MAX_THICK", 0.06) * h)
    max_v = getattr(cfg, "FINISH_COLOR_MAX_AROUND_V", 0)
    v_big = hsv_big[..., 2]
    start = prev = rows[0]
    for y in list(rows[1:]) + [None]:
        if y is not None and y - prev <= 2:
            prev = y
            continue
        if prev - start + 1 <= max_thick:
            xs = np.where(m[start:prev + 1].any(axis=0))[0]
            x0, x1 = xs.min(), xs.max()
            if x1 - x0 >= getattr(cfg, "FINISH_COLOR_MIN_SPAN", 0.30) * w:
                s, e = start + off, prev + off                 # hsv_big 기준 행
                up = v_big[max(0, s - 6):max(0, s - 2), x0:x1 + 1]
                dn = v_big[e + 3:e + 7, x0:x1 + 1]
                dark = not max_v or all(band.size == 0 or band.mean() <= max_v for band in (up, dn))
                if dark:
                    return (a + (start + prev) / 2.0) / h
        if y is not None:
            start = prev = y
    return None


def green_mask(bgr, a_thr, open_k=0, close_k=0):
    """LAB a* < a_thr 인 픽셀을 255로. 열기로 노이즈를, 닫기로 녹색 위 구멍을 정리한다."""
    a = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 1]
    _, mask = cv2.threshold(a, a_thr - 1, 255, cv2.THRESH_BINARY_INV)
    if open_k > 1:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _kernel(open_k))
    if close_k > 1:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _kernel(close_k))
    return mask


def find_edges(col, start, min_run):
    """1차원 녹색 여부 배열에서 start부터 좌/우로 탐색해
    녹색이 min_run 이상 이어지는 첫 구간의 안쪽 끝 위치를 돌려준다. 없으면 None."""
    n = len(col)
    min_run = max(1, int(min_run))
    if min_run > n:
        return None, None
    g = np.asarray(col, dtype=np.int32)
    # full[i]: col[i : i+min_run]이 모두 녹색
    full = np.flatnonzero(np.convolve(g, np.ones(min_run, np.int32), mode="valid") >= min_run)
    left_win = full[full + min_run - 1 <= start]
    right_win = full[full >= start]
    left = int(left_win[-1] + min_run - 1) if left_win.size else None
    right = int(right_win[0]) if right_win.size else None
    return left, right


@dataclass
class Band:
    name: str
    y: int
    h: int
    weight: float
    start: int = 0
    left: Optional[int] = None
    right: Optional[int] = None
    width: Optional[int] = None       # 양쪽 경계가 있을 때 측정한 폭
    learned: Optional[float] = None   # 이 띠의 학습된 도로 폭
    center: Optional[float] = None    # 유효할 때만 값이 있다
    wide: bool = False                # 폭이 평소의 WIDTH_RATIO배 이상
    note: str = ""                    # 무효 사유 (overlay용)

    @property
    def edges(self):
        return ("L" if self.left is not None else "-") + ("R" if self.right is not None else "-")


@dataclass
class VisionResult:
    image: np.ndarray                 # 전처리된 BGR (PROC_SIZE)
    mask: np.ndarray                  # 녹색 마스크
    bands: List[Band] = field(default_factory=list)
    center: Optional[float] = None    # 최종 도로 중앙 x
    error: Optional[float] = None     # (center - 화면중앙) / (화면폭/2), -1~1
    candidate: Optional[str] = None   # 이 프레임만 보고 낸 상태 (None: 유효한 띠 없음)
    ahead_green: float = 0.0          # 먼 띠 위쪽 초록 띠 비율 (앞이 막혔는지)
    state: Optional[str] = None       # 떨림 방지를 거친 상태
    offroad_ratio: float = 0.0
    dark: bool = False

    @property
    def edges_found(self):
        return "/".join(b.edges for b in self.bands)


class LaneDetector:
    """매 프레임 process(frame)을 부른다. 띠별 직전 중앙과 도로 폭, 상태를 기억한다.
    cfg 값은 매 프레임 다시 읽으므로 tune.py에서 실행 중에 바꿀 수 있다."""

    def __init__(self, cfg, flip=True):
        self.cfg = cfg
        self.flip = flip
        self.reset()

    def reset(self):
        n = len(self.cfg.BANDS)
        self._starts = [self.cfg.PROC_SIZE[0] / 2.0] * n
        self.widths = (list(self.cfg.ROAD_WIDTH_INIT) + [None] * n)[:n]
        self.state = None
        self._pending = None
        self._pending_count = 0
        self._no_valid = 0

    # ------------------------------------------------------------ 스캔
    def _scan(self, i, b, col, w):
        cfg = self.cfg
        start = int(round(min(max(self._starts[i], 0), w - 1)))
        if col[start]:
            start = w // 2  # 직전 중앙이 녹색 위면 화면 중앙에서 다시 탐색
        b.start = start
        b.learned = self.widths[i]
        if col[start]:
            b.note = "start on green"
            return
        b.left, b.right = find_edges(col, start, cfg.MIN_RUN)
        learned = self.widths[i]

        if b.left is not None and b.right is not None:
            b.width = b.right - b.left
            if learned is None:
                if b.width >= cfg.MIN_ROAD_WIDTH_PX:
                    self.widths[i] = float(b.width)
                    b.center = (b.left + b.right) / 2.0
                else:
                    b.note = "narrow"
            elif b.width >= cfg.WIDTH_RATIO * learned:
                b.wide = True
                b.note = "wide"
            elif b.width < cfg.WIDTH_MIN_RATIO * learned:
                b.note = "narrow"
            else:
                a = cfg.WIDTH_EMA_ALPHA
                self.widths[i] = (1 - a) * learned + a * b.width
                b.center = (b.left + b.right) / 2.0
        elif learned is not None and b.left is not None:
            b.center = b.left + learned / 2.0
        elif learned is not None and b.right is not None:
            b.center = b.right - learned / 2.0
        b.learned = self.widths[i]

    # ------------------------------------------------------------ 상태
    def _confirm(self, cand):
        if self.state is None:
            self.state = cand
        elif cand == self.state:
            self._pending, self._pending_count = None, 0
        else:
            if cand == self._pending:
                self._pending_count += 1
            else:
                self._pending, self._pending_count = cand, 1
            if self._pending_count >= self.cfg.STATE_CONFIRM_FRAMES:
                self.state = cand
                self._pending, self._pending_count = None, 0

    def _candidate(self, bands, near, dark, offroad_ratio):
        if dark:
            return None
        if offroad_ratio >= self.cfg.OFFROAD_GREEN_RATIO:
            return OFF_ROAD
        valid = [b for b in bands if b.center is not None]
        if not valid:
            # 교차로 안: 모든 띠를 정상적으로 훑었는데 양쪽 다 녹색 경계가 없다 (도로가 사방으로 열림).
            # 교차로에 들어갈 때는 먼 띠부터 열리므로, 가까운 띠까지 열리는 순간 여기로 온다.
            if all(b.edges == "--" and not b.note for b in bands):
                return INTERSECTION
            # 앞이 막힌 T자: 가까운 띠는 양옆이 열렸는데 먼 띠는 초록(트랙 테두리) 위에서 시작한다. 예전에는 교차로로 안 봐서
            # LOST -> 정지했고, 우회전 표지판을 봤어도 돌지 못했다 (실차)
            if near.edges == "--" and not near.note and any(b.note == "start on green" for b in bands):
                return INTERSECTION
            return None
        if near.wide or (near.edges == "--" and not near.note):
            # 가까운 띠는 양쪽이 열렸는데 먼 띠는 도로가 보인다 -> 교차로.
            # 바깥 도로(28cm)에서는 차가 조금 비스듬하면 가까운 띠 경계만 화면 밖으로 나가 --/LR/LR 이 된다 (옆길은 아직 앞).
            # 이것도 교차로로 둔다: 실차에서 옆길이 세 띠 모두 열린 채(L-/L-/L-)로 가면 이것 말고는 회전 신호가 없어,
            # 빼면 표지판을 보고도 돌지 않았다. 대신 controller 가 이 경우 진입을 NEAR_CUT_EXTRA_ENTRY 만큼 늘려 늦게 돈다
            return INTERSECTION
        primary = max(valid, key=lambda b: b.y)
        return LANE if primary.edges == "LR" else ONE_SIDE

    # ------------------------------------------------------------ 메인
    def process(self, frame):
        cfg = self.cfg
        if len(cfg.BANDS) != len(self._starts):
            self.reset()
        img = preprocess(frame, cfg.PROC_SIZE, cfg.FLIP_CODE if self.flip else None)
        h, w = img.shape[:2]
        mask = green_mask(img, cfg.A_THR, cfg.OPEN_KERNEL, cfg.CLOSE_KERNEL)
        limit = h - cfg.BOTTOM_EXCLUDE
        mask[limit:] = 0
        dark = float(img.mean()) < cfg.DARK_MEAN_THR

        bands = []
        for i, spec in enumerate(cfg.BANDS):
            y = int(min(max(spec["y"], 0), limit - 1))
            bh = int(max(1, min(spec["h"], limit - y)))
            b = Band(spec.get("name", str(i)), y, bh, float(spec.get("weight", 1.0)))
            if not dark:
                col = (mask[y:y + bh] > 0).mean(axis=0) >= cfg.COLUMN_GREEN_RATIO
                self._scan(i, b, col, w)
            else:
                b.note = "dark"
            bands.append(b)

        res = VisionResult(image=img, mask=mask, bands=bands, dark=dark)
        valid = [b for b in bands if b.center is not None]
        if valid:
            total = sum(b.weight for b in valid)
            res.center = sum(b.center * b.weight for b in valid) / total
            # LANE_CENTER_OFFSET: 차를 도로 한가운데에 똑바로 놓았을 때 화면에 나오는 오차. 카메라가 차 중심에서
            # 비껴 달렸거나 살짝 돌아가 있으면 0 이 아니고, 그만큼 차가 한쪽 선에 붙어 간다
            res.error = float(np.clip((res.center - w / 2.0) / (w / 2.0) - getattr(self.cfg, "LANE_CENTER_OFFSET", 0.0),
                                      -1.0, 1.0))
        for i, b in enumerate(bands):
            if b.center is not None:
                self._starts[i] = b.center
            else:
                self._starts[i] = res.center if res.center is not None else w / 2.0

        # 화면 중앙 아래쪽(가장 가까운 띠) 탐색 시작점이 녹색 위인지
        near = max(bands, key=lambda b: b.y)
        x0 = max(0, int(w / 2 - cfg.OFFROAD_HALF_W))
        x1 = min(w, int(w / 2 + cfg.OFFROAD_HALF_W) + 1)
        probe = mask[near.y:near.y + near.h, x0:x1]
        res.offroad_ratio = float((probe > 0).mean()) if probe.size else 0.0

        # 먼 띠 위쪽에 화면을 가로지르는 초록(트랙 테두리)이 있으면 앞이 막힌 T자다. 가운데 60% 폭에서 줄마다 초록 비율의
        # 최댓값 (먼 띠 위 30줄). 실차: 막힌 T자 중앙값 0.83, 십자 교차로 최대 0.49. sim: 막힌 T자 1.0, 십자 최대 0.68
        far = min(bands, key=lambda b: b.y)
        y0 = max(0, far.y - getattr(cfg, "AHEAD_PROBE_H", 30))
        x0, x1 = int(w * 0.2), int(w * 0.8)
        strip = mask[y0:far.y, x0:x1]
        res.ahead_green = float((strip > 0).mean(axis=1).max()) if strip.size else 0.0
        res.candidate = self._candidate(bands, near, dark, res.offroad_ratio)
        self._no_valid = self._no_valid + 1 if res.candidate is None else 0
        if res.candidate is None:
            if self._no_valid >= cfg.LOST_FRAMES:
                self.state = LOST  # LOST_FRAMES 자체가 확인 기간이므로 바로 바꾼다
                self._pending, self._pending_count = None, 0
        else:
            self._confirm(res.candidate)
        res.state = self.state
        return res
