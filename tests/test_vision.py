from types import SimpleNamespace

from drive import config
import numpy as np

from drive.vision import INTERSECTION, LANE, Band, LaneDetector, RedLineWatch, find_red_line


def _band(name, y, edges, learned):
    b = Band(name, y, 12, 1.0, learned=learned)
    if "L" in edges:
        b.left = 10
    if "R" in edges:
        b.right = 300
    if edges == "LR":
        b.center = 155.0
    return b


def _cand(near_learned, mid_learned, far_learned, edges, state=None):
    det = LaneDetector(config)
    det.state = state
    bands = [_band("near", 195, edges[0], near_learned), _band("mid", 168, edges[1], mid_learned),
             _band("far", 141, edges[2], far_learned)]
    return det._candidate(bands, bands[0], False, 0.0)


def test_near_band_cut_is_still_intersection():
    # 가까운 띠 경계만 잘린 --/LR/LR 도 교차로로 둔다 (실차에서 옆길 회전 신호가 이것뿐인 경우가 있다).
    # 늦게 도는 것은 controller 가 진입을 늘려 처리한다
    assert _cand(294, 245, 188, ["--", "LR", "LR"]) == INTERSECTION


def test_near_and_mid_open_is_intersection():
    assert _cand(233, 189, 150, ["--", "--", "LR"]) == INTERSECTION


def test_wide_road_side_road_in_mid_band_is_intersection():
    assert _cand(294, 245, 188, ["--", "L-", "LR"]) == INTERSECTION


def test_inside_intersection_near_open_stays_intersection():
    # 교차로 안: 가까운 띠는 교차로 위, 중간·먼 띠는 건너편 도로 -> 교차로 유지 (풀면 회전 진입이 끊긴다)
    assert _cand(233, 189, 150, ["--", "LR", "LR"], state=INTERSECTION) == INTERSECTION


def _road():
    # 어두운 도로 (실차 녹화의 도로 색: B 48, G 57, R 35)
    img = np.zeros((240, 320, 3), np.uint8)
    img[:] = (48, 57, 35)
    return img


def test_red_solid_line_is_found():
    # 실차 rec_run14 의 정지선: 폭 190px, 두께 3줄, 색 (B 100, G 96, R 140) 정도
    img = _road()
    img[190:193, 64:256] = (100, 96, 140)
    box = find_red_line(img, config)
    assert box is not None
    assert box[0] == 64 and box[2] == 256 and 188 <= box[1] <= 190 and 193 <= box[3] <= 195


def test_tilted_red_line_is_found():
    # 차가 비스듬히 들어오면 선이 기운다 (190px 에 20줄)
    img = _road()
    for x in range(64, 256):
        y = 175 + (x - 64) * 20 // 192
        img[y:y + 3, x] = (100, 96, 140)
    assert find_red_line(img, config) is not None


def test_pink_dashed_line_is_not_the_finish_line():
    # 분홍 점선은 정지선이 아니다: 12px 선, 8px 틈
    img = _road()
    for x in range(64, 256, 20):
        img[190:193, x:x + 12] = (180, 110, 200)
    assert find_red_line(img, config) is None
    # 번져서 이어져 보여도 분홍(B 가 G 보다 큼)이면 아니다
    img[190:193, 64:256] = (150, 110, 180)
    assert find_red_line(img, config) is None


def test_red_blob_and_short_red_are_not_the_finish_line():
    img = _road()
    img[170:215, 200:320] = (60, 50, 150)      # 화면 옆의 빨간 덩어리 (옷, 물체): 두껍다
    assert find_red_line(img, config) is None
    img = _road()
    img[212:220, 200:285] = (60, 50, 120)      # 화면 아래 차체: 폭 85px
    assert find_red_line(img, config) is None
    img = _road()
    img[100:103, 64:256] = (100, 96, 140)      # 찾는 줄 범위 밖 (멀리)
    assert find_red_line(img, config) is None


def test_red_line_watch_fires_once_until_line_is_gone():
    w = RedLineWatch(config)
    box = (64, 190, 256, 193)
    assert w.update(box) is None               # 한 번 보인 것으로는 확정하지 않는다
    assert w.update(box) == box                # 두 번째에 확정
    assert all(w.update(box) is None for _ in range(50))   # 선 위에 서 있는 동안 다시 알리지 않는다
    assert all(w.update(None) is None for _ in range(config.RED_LINE_REARM_FRAMES))
    assert w.update(box) is None and w.update(box) == box  # 사라진 뒤 다시 보이면 다시 알린다


def test_red_line_watch_ignores_a_single_flash():
    w = RedLineWatch(config)
    box = (64, 190, 256, 193)
    assert w.update(box) is None
    assert all(w.update(None) is None for _ in range(config.RED_LINE_WINDOW))
    assert w.update(box) is None               # 창 밖의 예전 한 번과는 합치지 않는다
