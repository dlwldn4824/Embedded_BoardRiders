"""주행 코드의 모든 설정 상수.

좌표와 픽셀 값은 모두 처리 해상도(PROC_SIZE, 기본 320x240) 기준이다.
"""

# ---------------------------------------------------------------- 카메라 / 전처리
CAMERA_SIZE = (640, 480)      # 기준 해상도. 표지판 박스 기준값(SIGN_*)과 시뮬레이터 카메라가 이 단위다
# 실제로 찍는 해상도. 320x240 이면 카메라 읽기·뒤집기·YOLO 전처리 연산이 1/4 로 줄어든다.
# 차선 비전은 원래 320x240 으로 줄여 쓰고, YOLO 도 320 입력이라 정확도 차이는 없다. 640 모델을 쓸 때는 (640, 480).
CAMERA_CAPTURE_SIZE = (320, 240)
PROC_SIZE = (320, 240)        # 리사이즈 후 처리 해상도 (width, height)
FLIP_CODE = -1                # 카메라가 거꾸로 달려 있어 상하좌우 반전
BOTTOM_EXCLUDE = 20           # 화면 맨 아래 차체가 찍히는 줄 수, 계산에서 제외
FRAME_TIMEOUT_S = 0.3         # 이 시간 동안 새 프레임이 없으면 정지

# ---------------------------------------------------------------- 녹색 마스크 (LAB a*)
# a* < A_THR 이면 녹색. run_20261028_190928 측정: 녹색 55~75, 도로/바닥/횡단보도 105~130
# (도로가 113까지 내려가는 프레임이 있어 115는 너무 가깝다). 빈 구간 80~100의 가운데.
A_THR = 95
OPEN_KERNEL = 5               # 열기: 작은 녹색 노이즈 제거 (0 또는 1이면 생략)
CLOSE_KERNEL = 15             # 닫기: 녹색 위 파란 원 같은 구멍 메우기 (0 또는 1이면 생략)
DARK_MEAN_THR = 20            # 회색조 평균이 이보다 어두우면 무효 프레임 (카메라 가림)

# ---------------------------------------------------------------- 스캔 띠
# y: 띠 윗줄, h: 높이, weight: 도로 중앙 가중 평균에 쓰는 가중치 (가까울수록 크게)
# y + h 는 PROC_SIZE[1] - BOTTOM_EXCLUDE(=220) 이하여야 한다.
BANDS = [
    {"name": "near", "y": 195, "h": 12, "weight": 0.5},
    {"name": "mid",  "y": 168, "h": 12, "weight": 0.3},
    {"name": "far",  "y": 141, "h": 12, "weight": 0.2},
]
COLUMN_GREEN_RATIO = 0.5      # 띠 안에서 한 열의 녹색 비율이 이 이상이면 그 열은 녹색
MIN_RUN = 8                   # 녹색이 연속 MIN_RUN px 이상이어야 경계로 인정

# 띠별 도로 폭 초기값(px, BANDS 순서). None이면 첫 양쪽 검출에서 학습한다.
# run_20261028_190928 직선 구간(260~290번)에서 잰 값. 띠 y를 바꾸면 tune.py의 w 키 출력으로 다시 잰다.
# 값이 없으면 커브에서 출발할 때 가까운 띠가 한쪽 경계만 보여 한참 동안 쓸 수 없다.
ROAD_WIDTH_INIT = [264, 206, 143]
WIDTH_EMA_ALPHA = 0.1         # 도로 폭 이동평균 갱신 비율
MIN_ROAD_WIDTH_PX = 30        # 이보다 좁으면 도로로 보지 않음 (학습 전 첫 측정 보호)
WIDTH_RATIO = 1.6             # 폭이 평소의 이 배 이상이면 넓어짐 (가까운 띠: 교차로)
WIDTH_MIN_RATIO = 0.5         # 폭이 평소의 이 배 미만이면 잘못 잡힌 것으로 보고 무효

# ---------------------------------------------------------------- 상태 판정
STATE_CONFIRM_FRAMES = 3      # 같은 후보 상태가 N프레임 연속일 때만 상태 변경
LOST_FRAMES = 5               # 유효한 띠가 없는 프레임이 이만큼 연속이면 LOST
OFFROAD_HALF_W = 12           # 화면 중앙 아래(가까운 띠) 탐색 시작점 검사 폭의 절반
OFFROAD_GREEN_RATIO = 0.6     # 그 영역의 녹색 비율이 이 이상이면 OFF_ROAD

# ---------------------------------------------------------------- 제어
LOOP_HZ = 20                  # 주행 루프 주기 고정 (PID D항이 주기에 영향을 받음)
PID_P = 1.5                   # 1.3 에서 올림: 실차 커브 출구에서 바깥쪽에 붙었다. 좌우로 흔들리면 낮춘다
PID_I = 0.0
PID_D = 0.0
STEER_SMOOTH = 1.0            # PID 조향 저역 통과 (새 값 비중). 1.0 이면 끔. 낮출수록 지그재그는 줄고 반응은 늦어진다
# 차를 도로 한가운데에 똑바로 놓고 python3 -m drive.main --mode dry 화면의 err 값을 읽어 넣는다 (예: err +0.12 면 0.12).
# 실차는 직선에서도 한쪽 선에 붙어 갔다. 카메라가 비껴 달린 만큼을 빼 준다
LANE_CENTER_OFFSET = 0.0
# 차선 안에서 설 자리 (+ 오른쪽, - 왼쪽, 오차 단위). sim 에서 0.04 가 약 1.5cm. 차 폭 15cm, 도로 20cm 라 양쪽 여유 2.5cm
LANE_OFFSET = 0.025             # 평소: 살짝 오른쪽, 약 1cm (표지판이 오른쪽 길가에 있다. 왼쪽으로 치우치면 표지판·교차로를 놓쳤다)
TURN_PREP_OFFSET = 0.10         # 좌/우회전이 정해지면 그쪽으로 붙는다 (sim: 좌회전 예약 시 왼쪽 약 1cm)
# 커브를 크게 돌고 나오면 바깥 라인에 붙어 다음 옆길을 못 찾았다 (노랑 커브 뒤 빨강 우회전). 최근 CURVE_HIST_FRAMES 오차 평균이
# CURVE_ERR 이상이면 커브, CURVE_END_ERR 아래로 내려오면 커브 끝. 그 뒤 CURVE_EXIT_FRAMES 동안 커브 안쪽으로 CURVE_EXIT_OFFSET 만큼 붙는다
CURVE_HIST_FRAMES = 20
CURVE_ERR = 0.25
CURVE_END_ERR = 0.2             # 실차 로그: 0.2 면 노랑 커브 뒤 붙기가 빨강 우회전 표지판보다 50~85 프레임 먼저 켜진다 (0.1 은 표지판과 같거나 늦음)
CURVE_EXIT_OFFSET = 0.15
CURVE_EXIT_FRAMES = 120
POST_TURN_SAME_SIGN_FRAMES = 60  # 회전을 마친 뒤 이 프레임 안에 같은 방향 표지판을 다시 보면 방금 그 표지판으로 보고 무시
# 가운데 찾기: 곧은 길에서 차가 가운데를 벗어나면(추정 치우침 > START) 천천히 가며 치우침으로 조향해 먼저 가운데로 돌아온다.
# 실차 속도 sim 에서는 켜도 가운데로 오는 거리가 같고(20~40cm) 바퀴가 선을 넘는 프레임만 늘어 기본은 끈다. 실차에서 시험용
CENTER_FIRST = False
CENTER_START_ERROR = 0.15       # 가까운 띠 기준 약 2cm
CENTER_DONE_ERROR = 0.06
CENTER_GAIN = 1.5
# 차 위치 추정(near)이 내다본 오차와 부호가 반대이고 차이가 이보다 크면 그 프레임은 near 를 쓰지 않는다. 0 이면 끔
NEAR_DISAGREE = 0.7             # 실차 233338 회전 뒤 엇갈림 중앙값 0.9. 0.5 는 sim 교차로가 57->56 으로 떨어짐
CENTER_EXTRAP = 1.0            # 가까운·중간 띠 도로 중앙을 이은 선을 차 쪽으로 늘리는 비율 (차 위치 추정)
CENTER_K = 1.0                 # 차 위치의 치우침을 조향에 더하는 배율 (항상). 내다본 오차만 쓰면 커브에서 안쪽으로 파고들거나
                               # 바깥 테두리로 밀려 표지판·교차로를 놓쳤다. 실차 속도 sim 바깥 한 바퀴: 바퀴가 도로 안 63 -> 70%
CENTER_THROTTLE = 0.28          # MIN_THROTTLE. 이보다 낮으면 바퀴가 멈춘다
BASE_THROTTLE = 0.3            # 0.35 는 출발 때 Pi 가 꺼졌다. 커브는 SLOW_K 로 바깥 바퀴를 더 밀어 보완
SLOW_K = -0.4                 # 조향 비례 속도: BASE * (1 - SLOW_K * |steering|). 음수면 커브에서 바깥 바퀴가 빨라져 더 빨리 돈다
# 모터가 실제로 도는 최소 PWM. 바퀴를 띄우고 `python3 -m drive.motors --sweep`으로
# 실측해서 넣는다. 배터리 전압에 따라 달라진다.
MIN_THROTTLE = 0.28           # 0.25 는 실차에서 교차로 감속 중 바퀴가 멈췄다 (손으로 밀어 주면 다시 감)
MAX_THROTTLE = 0.5
# 곧은 차선 구간에서만 바퀴 세기를 BASE_THROTTLE 에서 이 값까지 올린다 (주행 시간 단축). 0 이면 끔. seongho-drive 6626771 의 순항과 같다.
# 바퀴 속도는 (세기 - 0.24) 에 비례한다: 0.342 는 평소(0.30)의 1.7배 (2026-12-03), 0.36 은 2배.
# 올리는 조건: 상태 LANE, 세 띠 모두 양쪽 경계, 조향 CRUISE_MAX_STEER 이하, 예약된 회전·회전 직후·빨간불·서행·정지선 처리 중이 아님,
# 회전 표지판을 본 지 CRUISE_SIGN_HOLD_FRAMES 이상. 이 조건이 CRUISE_AFTER_FRAMES 연속이면 프레임마다 CRUISE_RAMP 씩 올리고,
# 하나라도 깨지면 바로 BASE_THROTTLE 로 돌아간다. 교차로·회전은 프레임 수로 거리를 맞춰 두었으므로 건드리지 않는다 (회전 시점 그대로)
CRUISE_THROTTLE = 0.342
CRUISE_AFTER_FRAMES = 20        # 1초
CRUISE_RAMP = 0.003             # 프레임당 올리는 세기 (0.042 올리는 데 0.7초)
CRUISE_MAX_STEER = 0.08         # OUTER_PUSH_FROM 과 같다: 커브에서 바깥 바퀴를 미는 구간과 겹치지 않는다
CRUISE_SIGN_HOLD_FRAMES = 40    # 회전 표지판이 보이면 2초 동안은 올리지 않는다 (확정 전에 교차로에 닿지 않게)
INTERSECTION_THROTTLE = 0.32  # 교차로 감속 직진 속도. 0.28 은 실차에서 멈춰 섰다
INTERSECTION_MAX_FRAMES = 120  # 감속 직진 최대 프레임 수(6초), 넘으면 정지. 속도를 낮춰 4초에서 늘림
INTERSECTION_MAX_FRAMES_WIDE = 240  # 넓은 바깥 도로(중간 띠 폭 WIDE_ROAD_MID_PX 이상)에서 감속 직진 최대 (12초)

# ---------------------------------------------------------------- 모터 / 부저 (gpiozero BCM 번호)
PWMA, AIN1, AIN2 = 18, 22, 27   # A = 왼쪽 바퀴
PWMB, BIN1, BIN2 = 23, 25, 24   # B = 오른쪽 바퀴
PWM_FREQUENCY = 100             # gpiozero PWMOutputDevice 기본값
TURN_MODE = "pivot"             # "keep_inner": 조향이 PIVOT_STEER 보다 작으면 안쪽 바퀴를 INNER_MIN_THROTTLE 아래로 안 내림 (sim 에서 차이 없음, 실차 시험용)
INNER_MIN_THROTTLE = 0.27
PIVOT_STEER = 0.8
# TURN_MODE: 'pivot' 안쪽 바퀴 감속 / 'spin' 안쪽 바퀴 역회전까지
# 오른쪽 바퀴 PWM 배율. 바닥에 놓고 감속 직진(INTERSECTION_THROTTLE)을 2m 시켜 봤을 때
# 오른쪽으로 휘면 올리고 왼쪽으로 휘면 내린다 (데드밴드 때문에 1/세기비 보다 작은 값이 맞다).
# sim: 좌우 차 8% 안은 보정 없이 교차로 통과, 15% 차는 1.03~1.09 로 보정하면 통과.
RIGHT_WHEEL_TRIM = 1.0
MOTOR_WATCHDOG_S = 0.5          # 이 시간 동안 모터 명령이 없으면 스스로 정지
# 바퀴 세기를 올릴 때 1초에 이만큼까지만 올린다 (내릴 때는 바로). 출발 순간 모터가 전류를 한꺼번에 끌어
# 배터리 전압이 떨어지고 Pi 가 꺼지는 것을 줄인다. 0 이면 끈다. 1.5 면 BASE_THROTTLE 0.3 까지 약 0.2초.
MOTOR_RAMP_PER_S = 1.0          # 출발 전류를 더 줄이려고 1.5 에서 낮춤 (0.3 까지 약 0.3초)
BUZZER_PIN = 12
HORN_TONE_HZ = 440              # TonalBuzzer 기본 음역(220~880Hz) 안의 값
HORN_FRAMES = 20                # 경적 표지판 하나에 울리는 프레임 수 (1초). 0.3초는 실차에서 들리지 않았다
HORN_IGNORE_FRAMES = 200        # 경적을 울린 뒤 이 프레임(10초) 동안 같은 경적 표지판을 다시 봐도 울리지 않는다

# ---------------------------------------------------------------- 표지판 (YOLO)
# 검출 클래스 이름 -> (이벤트 종류, 값). 클래스 이름은 sign/ 의 YOLO 데이터셋(10 클래스)과 같다.
# crosswalk 는 차 바로 앞에 온 것만 이벤트가 된다. 빨간불은 이 이벤트가 올 때 선다 (횡단보도 앞 정지).
SIGN_CLASS_EVENTS = {
    "crosswalk": ("CROSSWALK", None),
    "left": ("TURN", "LEFT"),
    "straight": ("TURN", "STRAIGHT"),
    "right": ("TURN", "RIGHT"),
    "horn": ("HORN", None),
    "speed_20": ("SPEED", 0.2),   # 20% 로 감속. MIN_THROTTLE(0.28) 아래로는 내려가지 않는다 (실제로는 0.28)
    "stop": ("STOP", None),
    "red_light": ("LIGHT", "RED"),
    "green_light": ("LIGHT", "GREEN"),
    "red_line": ("FINISH", None),
}
# 박스 기준은 검출기 입력(바로 세운 640x480) 픽셀. 실제 트랙에서 반드시 다시 잰다.
SIGN_MIN_CONF = 0.5
SIGN_MIN_BOX_H = 40             # 박스가 이 높이(px) 이상일 때만 (충분히 가까울 때만) 반응
SIGN_CLASS_RULES = {            # 클래스별로 다르게 둘 값만 적는다 (min_conf, min_h, min_y2, center: 상자가 화면 가운데 세로선을 덮어야 함)
    # 납작한 선이라 높이 대신 화면 아래쪽까지 왔는지로 판단. y2 405 아래는 차체라 380 이면 y2 380~400(약 2cm, 0.4초)
    # 에서만 셀 수 있어 2번 연속 검출이 빠듯했다 (재현율 0.72). 330 부터(약 29cm 앞, sim 카메라 모델) 세고 확정 창을
    # 30 프레임으로 넓혀 한 번 놓쳐도 확정되게 한다. 서는 위치는 FINISH_REF_Y2 로 맞춘다
    # min_conf 0.4 -> 0.3 (2026-12-01, v5 모델): v5 는 정지선 점수를 낮게 준다. val 정지선 40개에서 v5 0.3 은 34개(오검출 21),
    # v3 0.4 는 32개(오검출 46). v3 모델에 0.3 을 써도 35개(오검출 52)라 어느 모델이든 0.3 으로 둔다
    "red_line": {"min_h": 0, "min_y2": 330, "min_conf": 0.3, "window": 30},
    # 바닥에 그려져 있어 상자 아래 끝(y2)이 곧 횡단보도까지 거리다. 실차 카메라는 화면 아래 약 70px(y 405~)에 차체가 보여
    # y2 가 400 근처에서 멈춘다 (발표용 캡처처럼 480 까지 내려오지 않는다). 실차 사진(20261110_s02 사이드이동4 0번,
    # 횡단보도 바로 앞): 줄무늬 y 283~398, x 205~605. 350 을 넘고 2번 검출로 확정되기까지 약 3cm 더 가서 y2 390 근처에서 선다.
    # 더 가까이 서려면 올린다 (395 이상이면 차체에 가려 영영 안 넘을 수 있다). 옆길 횡단보도는 화면 가운데를 안 덮어 제외
    "crosswalk": {"min_y2": 365, "center": True},   # 350 -> 365: 횡단보도 쪽으로 살짝 더 붙어 선다 (395 이상은 차체에 가려 안 넘을 수 있음)
    "red_light": {"min_h": 60},
    "horn": {"min_h": 25},          # 반대편 섬에 있는 경적 표지판은 40px 까지 커지기 전에 화면 밖으로 나갔다
    "speed_20": {"min_h": 25},      # 표지판에 닿기 전에 감속이 켜지도록 멀리서(작게 보일 때) 반응
    "green_light": {"min_h": 60},
}
SIGN_CONFIRM_HITS = 2           # 같은 클래스가 SIGN_CONFIRM_WINDOW 프레임 안에서 이만큼 검출돼야 이벤트
SIGN_CONFIRM_WINDOW = 15
# 비슷한 자리에서 이 프레임 안에 이어 보인 좌·우 검출은 같은 표지판으로 보고 판독 다수결로 방향을 정한다 (약 1.5초)
TURN_FLIP_FRAMES = 45
# 정한 방향과 반대인 표지판이 이 프레임 안에 같은 자리에서 확정되면(다수결이 바뀜) 다음 교차로용으로 미루지 않고 바로잡는다
SIGN_CORRECT_FRAMES = 100
# 같은 방향 표지판을 이 프레임(약 10초) 안에 확정했으면, 비스듬해 가늘어진 상자도 가로/세로 SIGN_TURN_TRACK_ASPECT 까지 받는다
SIGN_TRACK_FRAMES = 300
SIGN_TURN_TRACK_ASPECT = 0.5
# 회전 표지판이 회전 반대쪽 화면 끝으로 사라져도(옆길 정면 건너편 테두리에 둔 표지판) 표지판 사라짐 규칙으로 돈다.
# 그때 SIGN_GONE_ENTRY 에 더하는 프레임. 표지판이 건너편에 있으면 차 중심보다 약 30cm 앞에서 화면 밖으로 나가
# 옆길 중앙까지 더 가야 한다. 일찍 돌면 올리고 늦게 돌면 내린다. None 이면 반대쪽은 세지 않는다 (예전 동작)
SIGN_GONE_OPP_EXTRA = 30
# 반대쪽으로 빠지는 표지판일 때 '곧게 달리며 봄' 조향 기준 (평소 SIGN_GONE_STEER 0.6). 커브 출구에서 읽게 되는 자리용
SIGN_GONE_STEER_OPP = 0.9
# 회전 표지판이 이 높이(px, 640x480 기준) 이상으로 보였다가 사라지면 화면 끝에 닿지 않았어도 지나친 것으로 본다. 0 이면 끔
SIGN_GONE_NEAR_H = 90
# 표지판 사라짐으로 돌 때, 회전할 쪽이 최근 이 프레임 안에 한 띠에서라도 열려 보였어야 한다 (막힌 쪽으로 돌지 않게)
TURN_SIDE_OPEN_FRAMES = 150
# 넓은 길 교차로: 그 전 이 프레임 동안 회전할 쪽이 한 번도 안 열렸고 반대쪽은 절반 넘게 열렸으면 반대로 돈다 (0 이면 끔)
CLOSED_SIDE_FRAMES = 100
HORN_CONFUSE_FRAMES = 30        # 경적이 보였던 자리에서 이 프레임 안에 보인 비슷한 크기의 회전 표지판은 경적으로 본다
SIGN_EDGE_CUT_KINDS = ("TURN", "HORN")   # 화면 끝에 잘린 상자를 버리는 이벤트 종류. 경적 오른쪽 끝만 보이면 우회전으로 헷갈렸다
SIGN_EDGE_MARGIN = 4            # 회전 표지판 상자가 화면 좌우 끝에서 이 px(640 기준) 안에 닿으면 잘린 것으로 보고 버린다
SIGN_TURN_MIN_ASPECT = 0.7      # left/right 상자의 가로/세로가 이보다 작으면(비스듬히 봄) 버린다. 학습 데이터 좌·우 표지판은 95% 가 0.73 이상
SIGN_COOLDOWN_FRAMES = 40       # 같은 클래스 이벤트를 다시 받기까지 기다릴 프레임 수
SIGN_IMGSZ = 320                # YOLO 입력 크기. Pi 는 weights/sign_v5_26n_320_int8.tflite (320, 이전 sign_v3_26n_320_int8.tflite). 640 모델이면 640 과 CAMERA_CAPTURE_SIZE (640, 480)
# YOLO 를 돌리는 최소 간격(초). 매 프레임 돌리면 CPU 4코어가 꽉 차 전력이 모자랄 수 있다.
# 0.25 = 1초에 최대 4번. SIGN_CONFIRM_WINDOW(15프레임=0.75초) 안에 2번 잡히려면 0.35 이하로 둔다.
SIGN_DETECT_INTERVAL_S = 0.35   # 전력 절약용으로 0.25 에서 올림. 이보다 크면 정지선 등을 놓친다
# YOLO 스레드가 쓸 CPU 코어. None 이면 제한하지 않는다. 주행 루프는 나머지 코어도 쓸 수 있다.
SIGN_CPU_CORES = (0,)           # 전력 절약용으로 1코어만. 검출이 0.35초 안에 안 끝나면 (0, 1) 로 되돌린다
# True: YOLO 를 별도 프로세스에서 돌린다 (주행 루프가 느려지지 않음). False: 예전처럼 스레드.
SIGN_USE_PROCESS = True
# 회전 중과 출발 직후 SIGN_PAUSE_START_FRAMES 동안 YOLO 를 쉰다 (모터 전류가 클 때 CPU 부하를 겹치지 않게)
SIGN_PAUSE_IN_TURN = True
SIGN_PAUSE_START_FRAMES = 0      # 출발 직후 쉴 프레임. 출발점에 신호등이 있으면 빨간불을 놓칠 수 있어 기본은 0

# ---------------------------------------------------------------- 표지판 동작 (LOOP_HZ 프레임 단위)
SPEED_FRAMES = 20               # 서행 표지판을 보면 감속을 1초 유지
# 감속을 한 번 켠 뒤 이 프레임 동안은 같은 서행 표지판을 다시 봐도 무시한다 (약 8초). 차가 느려(약 5cm/s) 표지판이
# 몇 초 동안 계속 보이는데, 쿨다운(40)이 지날 때마다 다시 감속이 켜지거나 1초가 연장되면 안 된다
SPEED_IGNORE_FRAMES = 160
SPEED_MIN_THROTTLE = 0.245      # 감속 중 바퀴 세기 하한. 바퀴 속도는 (세기 - 0.24) 에 비례해 평소(0.30)의 약 8%. 0.252(약 20%)는 실차에서 감속이 거의 안 보였다. 바퀴가 서도 1초 뒤 0.30 으로 돌아와 다시 간다
STOP_WAIT_FRAMES = 60           # 정지 표지판 앞 정지 (3초)
# 정지 대기 중과, 대기를 마치고 출발한 뒤 이 프레임 동안은 정지 표지판을 무시한다 (5초).
# 없으면 차 앞에 그대로 보이는 같은 표지판을 쿨다운(40) 뒤 다시 보고 영원히 선다 (sim 에서 재현).
STOP_IGNORE_FRAMES = 100
# 빨간불: 신호등은 커서 멀리서도 확정된다 (실차: 횡단보도 한참 앞에서 섰다). 그래서 빨간불은 기억만 하고, 가까운 횡단보도
# (CROSSWALK)가 같이 보이면 그 앞에서 서서 빨간불이 꺼질 때까지 기다린다. 횡단보도를 못 잡으면 교차로 입구(INTERSECTION)에서 선다
# 2026-12-01 규칙: 빨간불을 보면 횡단보도 앞(못 보면 교차로 입구)에서 RED_STOP_FRAMES 만큼 섰다가 다음 교차로에서 RED_TURN 으로 돈다.
# 서 있는 동안 신호가 바뀌어도 그대로 돈다. 초록불이면 서지 않고 그대로 간다. None 이면 예전처럼 꺼질 때까지 기다렸다 간다
RED_TURN = "RIGHT"
RED_STOP_FRAMES = 60            # 잠깐 정지 (3초, 정지 표지판과 같다)
# 출발한 뒤 이 프레임(20초) 동안은 빨간불과 회전 표지판을 무시한다 (회전을 시작하면 표지판 무시는 바로 풀린다).
# 신호가 아직 빨간불이라 교차로 입구에서 또 서거나, 교차로 건너편 표지판으로 방향이 바뀌지 않게 한다
RED_TURN_IGNORE_FRAMES = 400
LIGHT_MAX_WAIT_FRAMES = 200     # 빨간불 최대 대기 (10초, 예전 20초). 빨간불을 다시 볼 때마다 처음부터 센다 (안 보인 채 멈춰 있지 않게)
LIGHT_RED_KEEP_CONF = 0.3       # 이보다 낮은 신뢰도의 빨간불, 또는 같은 화면 초록불보다 낮은 빨간불은 "아직 켜짐"으로 세지 않는다
GREEN_WAIT_MIN_CONF = 0.35      # 빨간불에 서 있는 동안 초록불 신뢰도 기준 (평소 0.5)
GREEN_WAIT_MIN_H = 30           # 빨간불에 서 있는 동안 초록불 상자 높이 기준 (평소 60px)
# 빨간불 대기를 마치고(초록불·꺼짐·최대 대기) 출발한 뒤 이 프레임 동안은 빨간불을 무시한다 (약 5초, 교차로 입구를 지난다).
# 실차 run_20261115_230402: 꺼짐으로 출발한 2초 뒤 초록불 신호등의 꺼진 빨강 등을 빨간불(0.69)로 다시 봐서 21초 섰다
LIGHT_RESTART_IGNORE_FRAMES = 100
LIGHT_OFF_RUNS = 4              # 빨간불이 이만큼 연속 검출(약 0.35~0.5초에 한 번)에서 안 보이면 꺼진 것 -> 초록불을 못 봐도 출발
LIGHT_EDGE_MARGIN = 64          # 단, 마지막 빨간불 상자가 화면 좌·우·위 끝에서 이 px(640 기준) 안이었으면 화면 밖으로 나간 것일 수 있어
                                # 꺼진 것으로 보지 않는다 (초록불이나 최대 대기로 출발). 검출 사이에 상자가 한 번에 화면 밖으로 빠질 만큼 넉넉히
RED_CROSSWALK_HOLD_FRAMES = 30  # 횡단보도를 본 뒤 이 프레임 안에 빨간불이 확정돼도 선다 (빨간불을 늦게 알아본 경우)
FINISH_ARM_FRAMES = 200         # 출발 후 이 프레임 전에는 정지선을 무시 (출발 지점의 선)
FINISH_DELAY_FRAMES = 6         # 정지선을 보고 이만큼 더 간 뒤 정지 (선이 차 앞에 올 때까지). 상자 y2 가 FINISH_REF_Y2 일 때
# 정지선을 확정한 상자 아래 끝(y2)이 FINISH_REF_Y2 보다 위(멀리)면 1px 마다 FINISH_FRAMES_PER_PX 프레임 더 간다.
# sim 미션에서 예전(min_y2 380)과 평균 정지 위치가 같아지는 값 (0.36: 평균 3.7cm 일찍 섬, 0.9: 같음). 실차에서 일찍 서면 올린다
FINISH_REF_Y2 = 380
FINISH_FRAMES_PER_PX = 0.9
# 교차로 회전: ENTRY 직진 -> SPIN 회전 -> EXIT 차선 다시 잡기. sim 으로 먼저 맞추고 실차에서 다시 맞춘다.
TURN_ENTRY_FRAMES = 47          # 40 -> 47 (2026-11-30): 실차 루프는 20Hz 인데 sim 은 17Hz 로 맞췄었다. 같은 거리를 가도록 20/17 배. 아래 WIDE_FAR_CLOSE_ENTRY(50->59), SIDE_TURN_ENTRY_FRAMES(53->62), SIGN_GONE_ENTRY(15->18)도 같다
#         # 실차 속도(약 5cm/s, 17Hz)를 넣은 sim 에서 맞춘 값. 18 은 빠른 가상 차 기준이라 실차에서 너무 일찍 돌았다
# 교차로가 --/LR/LR (가까운 띠 경계만 화면 밖) 으로 잡혔을 때 진입에 더하는 프레임 (약 3.5초). 옆길이 아직 앞이라
# 바로 세면 실차 빨강 경로 우회전이 3~5초 일찍 돌았다. 아직 일찍 돌면 올리고, 늦게 돌면 내린다
# 앞이 막힌 T자에서 돌 방향: 이 프레임(약 10초) 안에 확정된 좌·우회전 표지판이 정한 방향과 다르면 그 표지판을 따른다
TEND_LAST_SIGN_FRAMES = 200
NEAR_CUT_EXTRA_ENTRY = 85       # 70 -> 85: 빨강 경로 우회전이 아직 살짝 일찍 돌았다 (실차 1116)
# 넓은 바깥 도로에서 일반 교차로로 잡힌 좌회전(파랑 경로)의 진입 보정 프레임. 음수면 일찍 돈다 (실차: 살짝 늦게 돌아 밟음).
WIDE_LEFT_ENTRY_ADJ = -6       # 18cm 길은 21cm 보다 중앙이 1.5cm 가까워 약 6 프레임. sim 28->21 좌회전(보라)은 바깥쪽 4cm 에서만 밟음 47->65
# 위를 적용할 회전 방향. 일찍 돈 것은 우회전(빨강 경로)뿐이고, 첫 좌회전(오른쪽 바깥 도로 -> 18cm)은 원래 늦는 편이라
# 같이 늦추면 너무 늦게 돌아 도로를 벗어났다 (실차 run_20261116_005205)
NEAR_CUT_EXTRA_DIRS = ("RIGHT",)
# 회전 전 직진(ENTRY) 중 차선이 보이면 PID_P x 오차 x 이 배율로 약하게 차선을 따라간다 (최대 ENTRY_STEER_MAX). 0 이면 예전처럼 곧게
# 회전 시작점 맞추기: 회전할 쪽 경계가 ENTRY_SYNC_GONE_MIN 프레임 넘게 안 보이다(옆길 입구) 다시 보이면(건너편 모서리),
# 가까운 띠면 ENTRY_SYNC_NEAR, 중간 띠면 ENTRY_SYNC_MID 프레임 뒤에 돈다. 그보다 ENTRY_SYNC_LATE_MAX 넘게 지났으면 쓰지 않는다.
# 진입이 끝났는데 중간 띠에 건너편 모서리가 아직 안 왔으면 ENTRY_HOLD_MAX 프레임까지 더 간다
ENTRY_SYNC = True
ENTRY_SYNC_NEAR = 9
ENTRY_SYNC_MID = 27
ENTRY_SYNC_GONE_MIN = 25
ENTRY_SYNC_LATE_MAX = 40
ENTRY_HOLD_MAX = 60
ENTRY_SYNC_UNKNOWN_MAX = 10     # 경계를 판단할 수 없는 프레임이 이만큼 이어지면 열림을 세던 것을 버린다
ENTRY_FOLLOW_ALL = True         # 건너편 모서리에 맞추는 회전은 모두, 진입 직진 중 차선을 약하게 따라간다
POST_TURN_AFTER_EXIT = True
TURN_PREP_OFFSET_WIDE = 0.10
# 차 위치 보정(CENTER_K x near)의 크기 한도, 프레임당 변화 한도, 가까운·중간 띠 경계 종류가 같을 때만 쓰기
NEAR_MAX = 1.0
NEAR_SLEW = 2.0
NEAR_SAME_EDGES = False
ENTRY_STEER_GAIN = 0.5
ENTRY_STEER_MAX = 0.4
TURN_FRAMES = 25               # 최소 회전 프레임 (실차 약 35도/s, 17Hz 에서 약 50도). 12 는 25도라 대각선을 새 길로 보고 끝낼 수 있었다
TURN_DONE_CONFIRM = 3          # 새 길이 정면에 보이는 것이 이만큼 연속이어야 회전을 끝낸다
TURN_STEERING = 1.0             # pivot: 1.0 이면 안쪽 바퀴 정지
TURN_THROTTLE = 0.32          # 0.4 는 회전 순간 바깥 바퀴 전류가 커서 Pi 가 꺼졌다
TURN_STUCK_FRAMES = 8           # 회전 중 화면이 이만큼 그대로면 차가 안 도는 것 (바퀴를 끌다 멈춤)
TURN_KICK_THROTTLE = 0.42       # 그때 잠깐 미는 세기. 0.4 를 계속 쓰면 Pi 가 꺼졌으므로 짧게만
# 밀기 동안 안쪽 바퀴 PWM. None 이면 예전처럼 안쪽 바퀴를 세운 채 바깥 바퀴만 세게 민다. -0.28 이면 안쪽 바퀴를 역회전해
# 제자리에서 돈다 (실차 시험용: 좌회전·T자 우회전마다 5~7번 밀고 앞으로 밀려 경계를 밟았다). sim 에서는 -0.28 이
# 미션 경로 경계 밟음을 914 -> 1079 프레임으로 늘려 기본은 끈다. 0.27 이 멈춘 바퀴가 다시 도는 세기
TURN_KICK_INNER = None
TURN_KICK_FRAMES = 6            # 약 0.35 초
TURN_EXIT_MAX_FRAMES = 30       # 회전 후 이만큼 지나도 차선을 못 잡으면 정지
TURN_SPIN_MAX_FRAMES = 60       # TURN_FRAMES 뒤에도 새 길이 정면에 안 보이면 이만큼까지 계속 돈다 (3초)
TURN_SPIN_HARD_MAX_FRAMES = 200 # 새 길이 정면 근처(오차 < TURN_EXIT_ERROR, 앞쪽 띠 LR)에 오기 전에는 직진으로 넘어가지 않고 이만큼까지 돈다
TURN_EXIT_ERROR = 0.5
TURN_BLOCKED_ENTRY_FRAMES = 3   # 직진하다 앞이 막힌 T자에서 받아 둔 방향으로 돌 때 더 들어갈 프레임 (이미 교차로 끝까지 왔다)
# 막힌 T자 끝에서 빠져나가는 회전: 교차로를 알아볼 때 먼 띠 위 초록 비율(ahead_green)이 TEND_AHEAD_GREEN 이상이면,
# 정해진 진입 프레임 대신 먼 띠가 테두리(GG)에 닿은 뒤 TEND_EXTRA_FRAMES 더 가서 돈다 (최대 TURN_ENTRY_TEND_MAX)
TEND_AHEAD_GREEN = 0.75
# 중간 띠 도로 폭이 WIDE_ROAD_MID_PX 이상일 때의 기준. 실차 1126 로그 [앞 테두리]: 막힌 T자 0.61~0.81 (그때 폭 268~280px),
# 빨강 옆길 0.63. sim 십자 교차로(21cm, 189px)는 0.68 까지 나와 0.75 를 그대로 쓴다
TEND_AHEAD_GREEN_WIDE = 0.58
# 위 비율이 모자라도, 정한 방향의 회전 표지판이 TEND_SIGN_SEEN_FRAMES 안에 화면 가운데(좌우 TEND_SIGN_CENTER 폭 안)에서
# TEND_SIGN_MIN_H px 이상으로 보였으면 막힌 T자로 본다 (T자 끝 표지판은 차 정면 바깥 테두리 위). 0 이면 끔
TEND_SIGN_MIN_H = 70
TEND_SIGN_SEEN_FRAMES = 40
TEND_SIGN_CENTER = 0.25
AHEAD_PROBE_H = 30              # 먼 띠 위 몇 줄까지 보는지 (320x240 기준)
TEND_EXTRA_FRAMES = 4
TURN_ENTRY_TEND_MAX = 90
TURN_BOOST_AFTER = 35           # 회전이 이 프레임보다 오래 걸리면 세기를 올린다 (실차: 0.32 로 3초에 30도밖에 못 돎)
TURN_BOOST_PER_FRAME = 0.005    # 프레임마다 올리는 양. 0.32 -> 0.42 까지 약 20 프레임
TURN_THROTTLE_MAX = 0.42        # 실차 로그: 0.42 로 3초 돌려도 Pi 가 꺼지지 않았다
LOST_HOLD_FRAMES = 8            # 커브를 꺾던 중(조향 >= LOST_HOLD_MIN_STEER) 도로가 안 보이면 직전 조향을 이만큼 유지 (약 0.5초)
LOST_HOLD_MIN_STEER = 0.3
TURN_DONE_ERROR = 0.35          # 회전 끝 판정: 양쪽 경계가 보이고(LANE) 도로 중앙 오차가 이보다 작을 때
# T자·옆길 교차로: 한쪽 경계는 계속 보이고 회전할 쪽만 열리는 곳 (비전은 ONE_SIDE 로 본다).
# 회전 표지판을 본 뒤 SIDE_TURN_WINDOW_FRAMES 안에, 가까운 SIDE_OPEN_BANDS 개 띠에서 회전할 쪽 경계가
# SIDE_OPEN_FRAMES 연속 사라지면 회전을 시작한다. 0 이면 끈다. 바깥 커브도 한쪽이 열려 보이므로 창을 짧게 둔다.
PENDING_STALE_FRAMES = 200      # 정한 방향의 표지판을 이만큼(약 12초) 다시 못 봤고 교차로도 없었으면, 받아 둔 다른 방향으로 바꾼다
SIDE_TURN_WINDOW_FRAMES = 150   # 표지판을 마지막으로 본 뒤 약 9초 (실차가 느려서 100 은 옆길 전에 끝났다)
SIDE_OPEN_BANDS = 2
SIDE_OPEN_FRAMES = 10            # 3 이면 왼쪽 선에 붙어 가다 잠깐 틀어져 오른쪽 경계가 화면 밖으로 나간 것도 옆길로 볼 수 있다
SIDE_CLOSED_FRAMES = 5          # 열리기 전에 양쪽 경계가 이만큼 보여야 한다 (교차로를 막 나올 때 오작동 방지)
SIDE_AFTER_CROSS_FRAMES = 60    # 교차로·회전 뒤 이만큼 지났으면 양쪽 경계 기록 없이도 열린 쪽을 옆길로 본다
SIDE_OPEN_MARGIN = (10, 30, 30) # 띠별: 없는 경계가 있어야 할 자리가 화면 안쪽으로 이만큼(px, 320 기준) 들어와야 진짜 열린 길
SIDE_OPEN_MAX_AGE = 40          # 표지판을 보기 전에 이미 열려 있던 옆길도 인정하는 기간 (2초). 더 오래 열려 있었으면 무시
SIDE_TURN_ENTRY_FRAMES = 62     # 옆길 회전을 정한 뒤 직진할 프레임. 실차(IMG_2397 28~33초): 53 에서 안쪽 섬 모서리를 2~3cm 밟음 = 약 7~10 프레임 일찍. sim 에서도 60 이 바퀴가 선을 가장 적게 넘음
SIDE_SKIP_EXTRA_FRAMES = 0      # 먼 띠로 옆길을 알아봤을 때 띠 하나마다 더 직진할 프레임. sim 에서는 늘리면 성공률이 떨어져(20: 4/6, 35: 0/6) 0. 실차에서 너무 일찍 돌면 10 씩 올려 본다
SIDE_MIN_ENTRY_FRAMES = 5       # 표지판보다 옆길이 먼저 열려 있었을 때 줄일 수 있는 진입 프레임의 최소값
SIDE_LATE_MAX_FRAMES = 40       # 표지판 전부터 열린 시간이 이보다 길면 옆길이 아니라 넓게 열린 곳이라 직진을 줄이지 않는다
SIDE_AMBIG_ENTRY_FRAMES = 120   # 경계로 옆길 위치를 모를 때(가까운·중간 띠 모두 "모름") 표지판이 커지지 않으면 이만큼 직진 뒤 돈다
SIDE_REAL_MIN_FRAMES = 3        # 열림 동안 진짜 열림을 이보다 적게 봤으면 "경계로 모름"으로 본다
WIDE_SIDE_WAIT_MAX = 120         # 넓은 길(가까운 띠 "--")에서 먼 띠까지 회전할 쪽이 열려 있으면 회전 시작을 미루는 최대 프레임.
                                 # 바깥 28cm -> 가운데 21cm 회전(보라)이 옆길 입구에서 바로 돌아 모서리를 밟던 문제. 0 이면 끈다
WIDE_FAR_CLOSE_ENTRY = 59       # 넓은 바깥 도로: 먼 띠가 옆길이 열렸다가 다시 LR 이 되면(옆길 끝을 지남) 이만큼 뒤 돈다. 0 이면 끔. 40 -> 50: sim 에서 28->21 우회전이 21cm 길 중앙보다 약 3cm 일찍 끝났다 (50: 약 1cm). 옆길 회전 경계 밟음 55 -> 7 프레임
                                # 표지판을 잘 못 볼 때의 대비 (끄면 sim 표지판 없는 28->21 7가지 위치 14 -> 12 / 14)
WIDE_FAR_OPEN_MIN = 3           # 그 전 60프레임 안에 먼 띠가 회전할 쪽만 진짜 열린 프레임이 이만큼 있어야 한다
WIDE_NEAR_LR_AGE = 40           # 가까운 띠가 양쪽 경계를 본 지 이만큼 지났을 때만 (좁은 길은 기존 옆길 규칙)
CURVE_TURN_BLOCK_FRAMES = 10    # 커브 중이거나 커브가 끝난 지 이만큼 안 됐으면 교차로로 잡혀도 회전을 시작하지 않는다
CURVE_HOLD_STEER = 0.3          # 직전 PID 조향이 이보다 크면 커브를 도는 중으로 본다 (교차로로 잡혀도 직전 조향 유지)
CURVE_HOLD_MAX_FRAMES = 40      # 위처럼 직전 조향을 유지하는 최대 연속 프레임
WIDE_AFTER_CURVE_FRAMES = 30    # 커브가 끝나고 이만큼 지나야 먼 띠의 옆길 열림을 센다
# 옆길 회전 방식 (실차 비교용, 기본 끔). True 면: 회전할 쪽 초록이 없어진 뒤 카메라가 보는 거리(SEEK_STRAIGHT_FRAMES,
# 약 18cm)만큼 직진 -> 제자리 회전 대신 살짝 꺾으며 전진(SEEK_STEER, SEEK_THROTTLE) -> 회전할 쪽 초록과 새 길이 보이면 라인 트레이싱.
# 카메라는 차 중심보다 약 20~24cm 앞 바닥을 보므로, 초록이 없어지는 순간에는 옆길이 아직 앞에 있다
SIDE_SEEK = False
SEEK_STRAIGHT_FRAMES = 60
SEEK_STEER = 0.3                # 안쪽 바퀴가 멈추지 않을 만큼만 (SEEK_THROTTLE 0.36 x 0.7 = 0.25)
SEEK_THROTTLE = 0.36
SEEK_MIN_FRAMES = 10
SEEK_MAX_FRAMES = 200
SIDE_ALL_UNKNOWN_FRAMES = 25    # 모든 띠에서 그쪽 경계가 "모름"인 채 이만큼 이어지면 열린 길로 센다 (바깥 라인에 붙어 오른쪽 옆길을 지나침)
SIDE_ALL_UNKNOWN_MAX_ERR = 0.25  # 위 조건은 오차가 이보다 작을 때(곧게 갈 때)만 센다. 커브(실차 오차 0.4~0.8)는 제외
# 옆길 회전을 경계로 판단이 안 되는 상태(가까운·중간 띠 모두 "모름")에서 정하고 직진하는 중, 같은 방향 표지판이 이만큼(px, 640x480)
# 커지면 직진을 줄이고 곧 돈다. 실차 run_041701 우회전 표지판: 45 -> 46 -> 50 -> 63px, 63px(4번째 사진)이 돌아야 할 때
SIGN_NEAR_TURN_H = 60
SIGN_NEAR_ENTRY_FRAMES = 1      # 표지판이 가까워진 뒤 더 직진할 프레임 (실차 로그 재생: 1 이면 3738 에서 회전, 목표 3733~3736)
CROSS_LATE_SIGN_FRAMES = 40     # 정한 방향 없이 교차로에 들어선 지 이 프레임 안에 회전 표지판이 확정되면 그 방향으로 돈다

# ---------------------------------------------------------------- 화면 / 기록
DISPLAY_SCALE = 2               # 오버레이 창 확대 배율
DISPLAY_EVERY = 1               # N프레임마다 한 번만 화면 갱신 (SSH X11 등 느린 화면용)
LOG_DIR = "logs"
SAVE_SIGN_SHOTS = True          # 회전 표지판 이벤트마다 그 순간 화면(검출 상자 표시)을 logs/sign_shots/ 에 저장

# ---------------------------------------------------------------- 키 (cv2.waitKey 값)
# 아래 방향키는 Pi(GTK)에서 84. Windows에서는 waitKey가 방향키를 주지 않으므로 space를 쓴다.
KEY_TOGGLE_RUN = (ord("s"),)
KEY_ESTOP = (84, ord(" "))
KEY_QUIT = (ord("q"),)
KEY_TOGGLE_MASK = (ord("m"),)
KEY_PLAYBACK_PAUSE = (ord("p"),)  # offline: 재생 멈춤/재개
KEY_PLAYBACK_STEP = (ord("n"),)   # offline: 멈춘 상태에서 한 프레임 진행

# --record 저장 (무거우면 주행이 밀리므로 줄여서 저장)
RECORD_EVERY = 3       # 3 프레임마다 1장
RECORD_SCALE = 0.5     # 640x480 -> 320x240
RECORD_QUALITY = 70    # JPG 품질

# 넓은 바깥 도로 옆길 마지막 수단: 회전 표지판이 SIGN_GONE_MIN_H px 이상으로 보였다가 SIGN_GONE_FRAMES 동안 안 보이면
# SIGN_GONE_ENTRY 프레임 직진 뒤 돈다. 가까운 띠가 한참 양쪽 경계를 못 본 넓은 길에서만, 커브 직후는 제외. 0 이면 끈다
SIGN_GONE_ENTRY = 18             # 1 -> 15 (약 0.75초): 빨강 경로 우회전(표지판 사라짐으로 시작)이 살짝 일찍 돌았다 (실차 run_20261116_004953)
SIGN_GONE_MIN_H = 60      # 실차 빨강 우회전: 표지판 45 -> 46 -> 50 -> 63px, 63px 가 옆길 앞 (docs/real-car-2026-11-10.md 9장)
SIGN_GONE_FRAMES = 60        # 30 이면 sim 28->18 옆길 우회전에서 교차로가 잡히기 5cm 전에 돌아 경계를 밟았다 (72 -> 18 프레임)
SIGN_GONE_MAX_AGE = 90
SIGN_GONE_EDGE = 100     # 마지막 상자가 회전할 쪽 화면 끝에서 이 px(640 기준) 안에 있어야 한다
SIGN_GONE_STEADY_FRAMES = 60  # 마지막으로 봤을 때 최근 이만큼의 조향이 모두 SIGN_GONE_STEER 아래여야 곧게 온 것
SIGN_GONE_STEER = 0.6        # sim 은 곧은 길에서도 조향이 0.3~0.5 로 흔들린다. 커브 뒤 크게 흔들린 경우(0.7)만 뺀다

# 넓은 바깥 도로에서 회전 표지판이 지금 보이는데 SIGN_FAR_H px 보다 작으면(멀면) 교차로로 잡혀도 돌지 않고 차선을 따라간다.
# 실차 빨강 우회전: 45 -> 46 -> 50 -> 63px, 63px 가 옆길 앞. 0 이면 끈다
SIGN_FAR_H = 55
SIGN_FAR_SEEN_FRAMES = 15     # 표지판을 이 프레임 안에 봤어야 "지금 보인다"
SIGN_FAR_MAX_FRAMES = 80      # 이렇게 미루는 최대 연속 프레임
# 중간 띠에서 익힌 도로 폭이 이 px(320 기준) 이상이면 넓은 바깥 도로. 실측 21cm 189px, 28cm 245px.
# 실차 로그(run_20261116_004953, 005205) 회전 때 바깥 도로 중간 띠 폭: 251~281px (사진 실측 245 보다 약 10% 크게 익힌다).
# 21cm 도로도 같은 비율이면 약 208px 이라 둘 사이 230 으로 둔다 (205 면 21cm 도로까지 넓은 길로 볼 수 있다)
WIDE_ROAD_MID_PX = 230
