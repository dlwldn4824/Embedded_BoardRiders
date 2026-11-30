"""v5 학습 목록: v3 방식 + 실차 카메라로 찍은 좌회전 표지판 (2026-11-30).

왜: 길 건너편(화면 오른쪽 끝)에 작게 보이는 좌회전 표지판을 Pi 모델(v3 26n 320 INT8)이 right 로 읽었다.
   녹화 336장 중 239장이 right, left 는 5장이었다. 기존 학습 데이터에는 실차 카메라로 찍은 회전 표지판이 없다.

1. 실차 좌회전 표지판 (--real, jpg 와 같은 이름 .txt 라벨. 차는 서 있고 표지판만 조금씩 움직인 녹화)
   - 거의 같은 장면이 이어지므로 멈춰 있는 구간은 --static-step 장마다 1장만 쓴다.
   - 프레임 번호 구간으로 train / val 을 나눈다 (연속 프레임이 섞이지 않게).
2. 사진 한 장으로 네 가지를 만든다. 표지판 위치·배경과 방향이 묶이지 않게 하려는 것이다.
   - 원본 (left, 화면 오른쪽) / 전체 좌우 반전 (right, 화면 왼쪽)
   - 표지판 상자 안만 좌우 반전 (right, 화면 오른쪽) / 전체 반전 + 상자 안 반전 (left, 화면 왼쪽)
   전체 반전만 넣었더니 "화면 왼쪽 끝 표지판 = right" 로 배웠다 (11/26 녹화에서 비스듬한 left 를 right 0.6~0.97 로 읽음).
3. 나머지는 v3 와 같다: yolo_clean_v2 train, red_line 오버샘플링, (--ref 를 주면) 실차 배경.
4. val 은 v2/v3 와 같다. 실차 프레임 val 은 data_real.yaml 로 따로 잰다.

사용법:
    python sign/make_v5.py --ref runs/sign/v2/weights/best.pt
    → data/yolo_v5/{data.yaml, data_real.yaml, train.txt, real/...}
학습 (Pi 모델과 같은 320, v3 가중치에서 이어서):
    python sign/train.py --data data/yolo_v5/data.yaml --model weights/sign_v3_26n.pt --imgsz 320 \\
        --name v5_26n_320 --epochs 30 --hsv-v 0.6
    python sign/export_int8.py runs/sign/v5_26n_320/weights/best.pt --imgsz 320 --out weights/sign_v5_26n_320_int8.tflite
"""
import argparse
import os
import re
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
LEFT, RED_LINE, RIGHT = 3, 5, 6
# 프레임 번호 구간. 207~408: 사람이 표지판을 놓는 중 (표지판 위치·각도가 조금씩 다름), 498~: 멈춘 화면
VAL_RANGES = ((360, 408), (1100, 1212))
STATIC_FROM = 498


def read_rows(p):
    return [l.split() for l in p.read_text().splitlines() if len(l.split()) >= 5]


def flip_in_boxes(img, rows):
    """left/right 상자 안쪽만 좌우 반전한 사진. 흰 판이 네모라 상자 밖과 이음매가 거의 없다."""
    out = img.copy()
    h, w = img.shape[:2]
    for c, x, y, bw, bh in rows:
        if int(c) not in (LEFT, RIGHT):
            continue
        x, y, bw, bh = float(x) * w, float(y) * h, float(bw) * w, float(bh) * h
        x1, y1, x2, y2 = max(0, int(x - bw / 2)), max(0, int(y - bh / 2)), min(w, int(np.ceil(x + bw / 2))), min(h, int(np.ceil(y + bh / 2)))
        out[y1:y2, x1:x2] = img[y1:y2, x1:x2][:, ::-1]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=ROOT / "data/yolo_clean_v2")
    ap.add_argument("--real", type=Path, default=ROOT / "data/raw/rec_sign_left_20261130")
    ap.add_argument("--static-step", type=int, default=3, help="멈춘 구간은 이 장마다 1장")
    ap.add_argument("--real-repeat", type=int, default=1)
    ap.add_argument("--red-line-repeat", type=int, default=3)
    ap.add_argument("--bg-run", type=Path, default=ROOT / "data/raw/run_20261028_191415")
    ap.add_argument("--ref", type=Path, default=None, help="주면 v3 처럼 실차 배경도 넣는다 (배경 고를 기준 모델)")
    ap.add_argument("--out", type=Path, default=ROOT / "data/yolo_v5")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    lines, n_red = [], 0
    for img in sorted((args.src / "images/train").iterdir()):
        lab = args.src / "labels/train" / (img.stem + ".txt")
        has_red = lab.exists() and any(r[0] == str(RED_LINE) for r in read_rows(lab))
        lines += [img] * (args.red_line_repeat if has_red else 1)
        n_red += has_red

    # 실차 좌회전 표지판 + 좌우 반전(right). 라벨은 사진 옆에 같은 이름 .txt 로 둔다 (경로에 /images/ 가 없으면 ultralytics 가 그렇게 찾는다)
    real = {"train": out / "real/train", "val": out / "real/val"}
    for d in real.values():
        d.mkdir(parents=True, exist_ok=True)
        for f in d.iterdir():
            f.unlink()
    n_real = {"train": 0, "val": 0}
    k_static = 0
    for jpg in sorted(args.real.glob("*.jpg")):
        lab = jpg.with_suffix(".txt")
        if not lab.exists():
            continue
        i = int(jpg.stem)
        split = "val" if any(a <= i <= b for a, b in VAL_RANGES) else "train"
        if split == "train" and i >= STATIC_FROM:
            k_static += 1
            if (k_static - 1) % args.static_step:
                continue
        img = cv2.imdecode(np.fromfile(str(jpg), np.uint8), cv2.IMREAD_COLOR)
        rows = read_rows(lab)
        d = real[split]
        cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(d / f"{jpg.stem}.jpg"))
        (d / f"{jpg.stem}.txt").write_text("\n".join(" ".join(r) for r in rows) + "\n")
        swap = lambda c: str(RIGHT if int(c) == LEFT else LEFT if int(c) == RIGHT else c)  # noqa: E731
        boxed = flip_in_boxes(img, rows)                 # 표지판 상자 안만 반전: 방향만 바뀌고 위치·배경은 그대로
        variants = {
            "_flipR": (cv2.flip(img, 1), [f"{swap(c)} {1 - float(x):.6f} {y} {w} {h}" for c, x, y, w, h in rows]),
            "_boxR": (boxed, [f"{swap(c)} {x} {y} {w} {h}" for c, x, y, w, h in rows]),
            "_flipL": (cv2.flip(boxed, 1), [f"{c} {1 - float(x):.6f} {y} {w} {h}" for c, x, y, w, h in rows]),
        }
        for suf, (im2, lab2) in variants.items():
            cv2.imencode(".jpg", im2, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(d / f"{jpg.stem}{suf}.jpg"))
            (d / f"{jpg.stem}{suf}.txt").write_text("\n".join(lab2) + "\n")
        n_real[split] += 1
    lines += sorted(real["train"].glob("*.jpg")) * args.real_repeat

    bg = []
    if args.ref:
        from ultralytics import YOLO
        m = YOLO(args.ref)
        frames = sorted(args.bg_run.glob("*.png"))
        idx = lambda p: int(re.search(r"_(\d+)_", p.name).group(1))  # noqa: E731
        empty, cw = [], []
        for f in frames:
            img = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR)
            r = m.predict(img, imgsz=640, conf=0.05, verbose=False)[0]
            if not len(r.boxes):
                empty.append(f)
            if any(m.names[int(c)] == "crosswalk" and cf >= 0.25 for c, cf in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist())):
                cw.append(idx(f))
        bg = [f for f in empty if all(abs(idx(f) - c) > 10 for c in cw)]
        lines += bg

    rel = lambda p: "./" + Path(os.path.relpath(p, out)).as_posix()  # noqa: E731
    (out / "train.txt").write_text("\n".join(rel(p) for p in lines) + "\n", encoding="utf-8")
    src_yaml = yaml.safe_load((args.src / "data.yaml").read_text(encoding="utf-8"))
    base = {"path": ".", "nc": src_yaml["nc"], "names": src_yaml["names"]}
    (out / "data.yaml").write_text(yaml.safe_dump(
        {**base, "train": str((out / "train.txt").resolve()), "val": str((args.src / "images/val").resolve())},
        allow_unicode=True, sort_keys=False), encoding="utf-8")
    (out / "data_real.yaml").write_text(yaml.safe_dump(
        {**base, "train": str(real["val"].resolve()), "val": str(real["val"].resolve())},
        allow_unicode=True, sort_keys=False), encoding="utf-8")

    print(f"red_line 이미지 {n_red}장 x {args.red_line_repeat}")
    print(f"실차 좌회전 표지판: train {n_real['train']}장 x 4가지 x {args.real_repeat}, val {n_real['val']}장 x 4가지")
    print(f"실차 배경 {len(bg)}장")
    print(f"train 목록 {len(lines)}줄 → {out / 'train.txt'}")


if __name__ == "__main__":
    main()
