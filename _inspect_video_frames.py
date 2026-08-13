from pathlib import Path

import cv2
import numpy as np


root = Path(r"E:\fwwb\_video_inspect_602168_01")
out = root / "frames"
out.mkdir(exist_ok=True)

for video in sorted(root.glob("*.mp4"))[:4]:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"failed: {video.name}")
        continue
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    indices = np.linspace(0, max(count - 1, 0), 12, dtype=int)
    tiles = []
    for index in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.resize(frame, (320, 180))
        label = f"{index / fps:.1f}s" if fps else str(index)
        cv2.putText(frame, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        tiles.append(frame)
    cap.release()
    if not tiles:
        continue
    while len(tiles) < 12:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.concatenate(tiles[i : i + 4], axis=1) for i in range(0, 12, 4)]
    sheet = np.concatenate(rows, axis=0)
    target = out / f"{video.stem}.png"
    cv2.imwrite(str(target), sheet)
    print(f"{video.name}: frames={count}, fps={fps:.3f}, size={width}x{height}, sheet={target}")
