"""Read the user's MP4/MOV locally. Keep source filenames out of the public folder."""
from common import *
import subprocess, sys
from contextlib import contextmanager

@contextmanager
def video_stream(path, size, rate):
    import imageio_ffmpeg as ff
    w,h = size
    # Decode with the rotation recorded by the phone, keep aspect ratio and cover the whole canvas with padding.
    vf = (f"fps={rate},scale={w}:{h}:force_original_aspect_ratio=decrease:"
          f"force_divisible_by=2,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=0x141923,setsar=1")
    args = [ff.get_ffmpeg_exe(), "-v","error","-nostdin","-i",str(path),"-an",
            "-vf",vf,"-f","rawvideo","-pix_fmt","rgb24","pipe:1"]
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, bufsize=4*w*h)
    def frames():
        while True:
            buf = proc.stdout.read(w*h*3)
            if not buf: break
            if len(buf)!=w*h*3: raise ValueError("영상 일부를 읽지 못했습니다. "+path.name)
            yield np.frombuffer(buf,dtype=np.uint8).reshape(h,w,3)
        if proc.wait(): raise RuntimeError("영상 열기 실패 "+path.name)
    try:
        yield frames()
    finally:
        proc.stdout.close()
        if proc.poll() is None: proc.terminate()
        proc.wait()

def extract(path, dest):
    import mediapipe as mp
    rows, total = [], 0
    with mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1,
            smooth_landmarks=True, enable_segmentation=False,
            min_detection_confidence=.5, min_tracking_confidence=.5) as model, \
            video_stream(path,(640,640),FPS) as images:
        for frame, image in enumerate(images):
            total = frame + 1
            result = model.process(image)
            if result.pose_world_landmarks:
                for i,lm in enumerate(result.pose_world_landmarks.landmark):
                    rows.append([frame,i,lm.x,-lm.y,lm.z,lm.visibility])
    if not rows: raise ValueError(f"{path.name}에서 몸을 찾지 못했습니다. 밝은 곳에서 전신을 촬영하세요.")
    if not window_starts(np.array([r[0] for r in rows[::33]])):
        raise ValueError(f"{path.name}에서 연속 2초 이상 몸을 찾지 못했습니다. 전신이 잘 보이는 영상으로 바꿔 주세요.")
    dest.parent.mkdir(exist_ok=True,parents=True)
    tmp=dest.with_suffix(".part.npz")
    np.savez_compressed(tmp, data=np.asarray(rows,np.float32), total=total, fps=FPS)
    tmp.replace(dest)

def main():
    videos = sources()
    check_counts([(g,c) for g,c,_ in videos])
    seen, todo = {}, []
    for g,c,p in videos:
        key = digest(p)
        if key in seen:
            raise ValueError(f"같은 파일이 두 번 들어있습니다. {seen[key]} / {p.name}")
        seen[key] = p.name
        uid = g + "_" + c + "_" + key[:12]
        rel = f"{g}_keypoints/{c}/{uid}.npz"
        todo.append((uid,rel,g,c,p))
    out, lookup = [],{}
    for i,(uid,rel,g,c,p) in enumerate(todo,1):
        print(f"[{i}/{len(todo)}] {c} / {p.name}",flush=True)
        dest = DATA / rel
        if not dest.exists(): extract(p,dest)
        fr,xyz,vis,total = load_npz(dest)
        if not window_starts(fr):
            raise ValueError(f"{p.name}에 연속 30프레임이 없습니다. 다시 촬영하거나 다른 영상을 사용하세요.")
        foot = float(vis[:,[31,32]].mean())
        print(f"  {len(fr)}/{total} frames, foot visibility {foot:.2f}",flush=True)
        if foot < .5 or len(fr)<total*.80:
            print("  [확인 권장] 손끝과 발끝이 보이는지 원본을 확인하세요.")
        out.append(dict(id=uid, group=g, label=c, file=rel))
        lookup[uid] = p.relative_to(ROOT).as_posix()
    # Keep only the numeric take index for display. The source path mapping stays private.
    import re
    takes={}
    for uid,rel,g,c,path in todo:
        match=re.search(r"(\d+)$",path.stem)
        if match and len(match.group(1))<=3:takes[uid]=int(match.group(1))
    save(DATA/"takes.json",takes)
    save(DATA/"clips.json",out)
    save(PRIVATE/"source_paths.json",lookup)
    print("키포인트 저장 완료")
if __name__=="__main__": main()
