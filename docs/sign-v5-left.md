# 표지판 v5: 실차 카메라의 좌회전 표지판 (2026-12-01)

## 문제
길 건너편(화면 오른쪽 끝)에 작게 보이는 좌회전 표지판을 Pi 모델(`sign_v3_26n_320_int8.tflite`)이 right 로 읽었다.
차를 세워 두고 찍은 녹화 336장(160x120, 2배로 키워 넣음)에서 conf 0.5 이상으로 right 52장, left 1장이었다.
기존 학습 데이터에는 실차 카메라로 찍은 회전 표지판이 없다.

## 데이터 (`sign/make_v5.py`)
- 녹화 336장 중 306장에 left 상자를 붙였다 (파란 판을 색으로 찾고 확대 시트로 확인). 손으로 표지판을 돌리는 구간(411~495)과 흐린 1장은 뺐다.
- 멈춘 구간은 3장마다 1장만 써서 train 117장, 프레임 구간으로 나눈 val 55장이다.
- 사진 한 장으로 네 가지를 만든다: 원본(left, 화면 오른쪽), 전체 좌우 반전(right, 왼쪽), 표지판 상자 안만 반전(right, 오른쪽), 둘 다(left, 왼쪽).
- 나머지는 v3 와 같다 (yolo_clean_v2 train, red_line 3배, 실차 배경 282장). train 목록 2705줄.
- 원본 녹화와 라벨은 `data/raw/rec_sign_left_20261130` 에 있다 (로컬 전용).

전체 반전만 넣은 1차 학습은 쓰지 않는다. "화면 왼쪽 끝 표지판 = right" 로 배워, 11/26 녹화에서 왼쪽 끝에 비스듬히 걸린 left 를 71장 right 로 읽었다.

## 학습 · 변환
```bash
python sign/make_v5.py --ref runs/sign/v2/weights/best.pt
python sign/train.py --data data/yolo_v5/data.yaml --model weights/sign_v3_26n.pt --imgsz 320 --name v5_26n_320 --epochs 30 --hsv-v 0.6
cd sign && python export_int8.py ../runs/sign/v5_26n_320/weights/best.pt --imgsz 320 --out ../weights/sign_v5_26n_320_int8.tflite
```
`export_int8.py` 는 지금 ultralytics(8.4.106 이상)에서 상자를 xyxy 로 내보내 val mAP 가 0 이 되던 것을 고쳤다 (`decode_bboxes` 에 세 번째 인자를 넘기지 않는다).

## 결과 (Pi 모델끼리 비교, INT8 320)

| 항목 | v3 26n 320 | v5 26n 320 |
|---|---|---|
| 표준 val mAP50 / mAP50-95 | 0.932 / 0.628 | 0.952 / 0.645 |
| 새 녹화 336장: left / right (conf 0.5) | 1 / 52 | 315 / 6 |
| 새 녹화 val 구간 220장 mAP50 | 0.819 | 0.995 |
| 11/26 녹화, 정면 left 36장 | left 4 | left 36 |
| 11/26 녹화, 왼쪽 끝에 비스듬한 left 106장 | left 1, right 0 | left 58, right 12 (모두 주행 코드에서 걸러짐) |
| 11/10 실차 사진 455장, 걸러내기 통과 left / right | 32 / 120 | 37 / 120 |
| 11/10 실차 사진, 경적 표지판 | 0 | 7 (실제 경적 표지판) |
| 11/10 실차 사진, 가운데를 덮는 횡단보도 y2 ≥ 365 | 24 | 26 |
| 학습에 안 쓴 실차 주행 344장 오검출 | 0 | 0 |

11/26 녹화는 학습에 넣지 않았다. "걸러짐"은 `SIGN_EDGE_MARGIN`, `SIGN_TURN_MIN_ASPECT`, `SIGN_MIN_BOX_H` 기준이다.

표준 val 에서 conf 기준별 맞춘 수 (괄호는 오검출):

| 클래스 | 모델 | 0.3 | 0.4 | 0.5 |
|---|---|---|---|---|
| red_line (40개) | v3 | 35 (52) | 32 (46) | 28 (32) |
| red_line (40개) | v5 | 34 (21) | 27 (13) | 23 (6) |
| crosswalk (293개) | v3 | 244 (162) | 236 (133) | 223 (114) |
| crosswalk (293개) | v5 | 244 (105) | 234 (77) | 217 (44) |

v5 는 정지선 점수를 낮게 준다. 그래서 `SIGN_CLASS_RULES["red_line"]["min_conf"]` 를 0.4 에서 0.3 으로 내렸다.

## 남은 것
- 실차에서 아직 돌려 보지 않았다.
- 새 녹화는 차가 서 있는 한 장면이다. 다른 위치·거리의 좌·우 표지판은 11/26 녹화와 11/10 사진으로만 확인했다.
- 손으로 표지판을 돌리는 구간에서 right 4장이 걸러내기를 통과한다 (비스듬한 left).
- 멀리 있는 직진 표지판(높이 40px 미만)을 right 로 읽는 것은 v3 와 같고 조금 더 잦다. 높이 기준에서 걸러진다.

## Pi 실행
```bash
python3 -m drive.main --mode real --lite-gui --signs weights/sign_v5_26n_320_int8.tflite
```
