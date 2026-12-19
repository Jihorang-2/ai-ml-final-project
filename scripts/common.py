"""Common project settings. All paths are relative to this project, not the current drive."""
from pathlib import Path
import json, csv, hashlib, os
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BUILD = ROOT / "work"
RESULT = ROOT / "results"
WEIGHTS = ROOT / "checkpoints"
PRIVATE = ROOT / "private"
CLASSES = ["arm_raise", "jumping_jack", "squat"]
KO = ["팔 올리기", "팔벌려뛰기", "스쿼트"]
LABELS = {c: i for i, c in enumerate(CLASSES)}
SIZE, STRIDE, FPS = 30, 15, 15
VERSIONS = {"A": ("raw", 128, 64), "B": ("height", 128, 64),
            "C": ("smooth", 128, 64), "D": ("smooth", 64, 32)}
EXT = {".mp4", ".mov", ".m4v", ".avi", ".mkv"}
for folder in [BUILD, RESULT, WEIGHTS, PRIVATE]:
    folder.mkdir(parents=True, exist_ok=True)

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for data in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()

def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def save(p, obj):
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, p)

def write_csv(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def window_starts(frames):
    # Never cross a missing frame or an original video boundary.
    cuts = np.r_[0, np.flatnonzero(np.diff(frames) != 1) + 1, len(frames)]
    return [int(i) for lo, hi in zip(cuts[:-1], cuts[1:])
            for i in range(lo, hi - SIZE + 1, STRIDE)]

def sources():
    out = []
    for group in ["raw", "test"]:
        for cls in CLASSES:
            folder = DATA / (group + "_videos") / cls
            folder.mkdir(exist_ok=True, parents=True)
            files = sorted((f for f in folder.iterdir() if f.suffix.lower() in EXT
                            and f.is_file() and not f.name.startswith(".")), key=lambda p:p.name.lower())
            print(f"{group:4}  {cls:<14} {len(files)}")
            for file in files:
                out.append((group, cls, file))
    return out

def check_counts(pairs):
    errors = []
    for c in CLASSES:
        n, m = pairs.count(("raw",c)), pairs.count(("test",c))
        if n < 2 or m < 1 or n+m < 5:
            errors.append(f"{c}: 학습·검증 {n}개, 테스트 {m}개")
    if errors:
        raise ValueError("동작마다 별도 영상이 합계 5개 이상이고 학습·검증용은 2개 이상, 테스트용은 1개 이상이어야 합니다.\n" + "\n".join(errors))

def load_npz(p):
    with np.load(p, allow_pickle=False) as data:
        a = np.asarray(data["data"], dtype=np.float32)
        total = int(data["total"])
    if a.ndim != 2 or a.shape[1] != 6 or not len(a) or len(a)%33 or not np.isfinite(a).all():
        raise ValueError(f"잘못된 좌표 파일 {p.name}")
    a = a.reshape(-1,33,6)
    frames = a[:,0,0].astype(int)
    if (not (a[:,:,0] == frames[:,None]).all() or not (a[:,:,1] == np.arange(33)).all()
        or not (np.diff(frames)>0).all() or frames[0]<0 or frames[-1]>=total):
        raise ValueError(f"관절 또는 프레임 순서를 확인하세요. {p.name}")
    return frames, a[:,:,2:5], a[:,:,5], total
