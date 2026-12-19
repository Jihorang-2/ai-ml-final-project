"""Render the real test clips or replay only the public pose tracks. No sound."""
import sys, subprocess
from functools import lru_cache
from contextlib import nullcontext
from itertools import repeat
from common import *
import cv2, imageio_ffmpeg as ff
from PIL import ImageFont, Image, ImageDraw
from matplotlib import get_data_path
from p1_create_raw_keypoints import video_stream

W,H,OUT=1280,720,24
navy=(10,23,38); muted=(165,190,211); white=(242,248,255)
mint=(92,230,184); red=(255,137,109); sky=(106,200,253)
font_dir=Path(get_data_path())/"fonts"/"ttf"

@lru_cache(maxsize=30)
def face(size,strong):
    return ImageFont.truetype(str(font_dir/("DejaVuSans-Bold.ttf" if strong else "DejaVuSans.ttf")),size)

@lru_cache(maxsize=512)
def text_patch(s,size,strong,ink):
    f=face(size,strong)
    w=int(f.getlength(s)+5)
    im=Image.new("L",(w,size*2),0)
    ImageDraw.Draw(im).text((0,0),s,font=f,anchor="lt",fill=255)
    return np.asarray(im)[:,:,None].astype(np.float32)/255,w

def put(canvas,x,y,s,size=20,ink=white,strong=False,right=False):
    mask,w=text_patch(str(s),size,strong,ink)
    if right:x-=w-4
    ref=canvas[y:y+size*2,x:x+w]
    a=mask[:len(ref),:ref.shape[1]]
    ref[:]=a*np.array(ink,np.float32)+(1-a)*ref

def label(cls):
    return cls.replace("_"," ").title()

def rule(a,x1,y,x2,c=(48,66,85)):
    cv2.line(a,(x1,y),(x2,y),c,1)

def pose(a,coords,x0,x1):
    img=a[:,x0:x1]
    cx=(x1-x0)//2; ground=612
    # Orthographic view of the 3D points. The vertical coordinate is relative to the lower foot.
    cv2.ellipse(img,(cx,ground),(148,19),0,0,360,(26,53,75),-1,cv2.LINE_AA)
    cv2.ellipse(img,(cx,ground),(148,19),0,0,360,(52,89,111),1,cv2.LINE_AA)
    if coords is None:
        put(img,cx-85,342,"No pose detected",18,muted)
        return
    x,y,z=coords.T
    u=.966*x+.259*z
    v=.966*z-.259*x
    pts=np.rint(np.stack([cx+u*216,ground-y*216+v*24],1)).astype(int)
    head=tuple(pts[[0,7,8]].mean(0).round().astype(int))
    neck=tuple(pts[[11,12]].mean(0).round().astype(int))
    hips=tuple(pts[[23,24]].mean(0).round().astype(int))
    cv2.line(img,neck,head,(152,182,201),5,cv2.LINE_AA)
    cv2.line(img,neck,hips,(114,150,186),5,cv2.LINE_AA)
    for i,j in [(11,12),(23,24),(11,23),(12,24)]:
        cv2.line(img,pts[i],pts[j],(152,182,201),6,cv2.LINE_AA)
    for first,shade in ((11,sky),(12,(236,179,93))):
        for z1,z2 in [(0,2),(2,4),(4,8),(12,14),(14,16),(16,18),(18,20),(16,20)]:
            cv2.line(img,pts[first+z1],pts[first+z2],shade,6 if z2<17 else 4,cv2.LINE_AA)
    for i in [11,12,13,14,15,16,23,24,25,26,27,28,31,32]:
        cv2.circle(img,pts[i],6,navy,-1,cv2.LINE_AA)
        cv2.circle(img,pts[i],4,white,-1,cv2.LINE_AA)
    cv2.circle(img,head,16,(181,214,233),-1,cv2.LINE_AA)

def result(a,v,y,title,details):
    put(a,852,y,title,18,muted)
    if v is None:
        put(a,852,y+37,"No window",33,white,True)
        return
    col=mint if v["correct"] else red
    put(a,852,y+34,label(v["predicted"]),37,col,True)
    put(a,852,y+87,"MATCH" if v["correct"] else "ERROR",18,col,True)
    put(a,1242,y+87,f"{v['confidence']:.1%}",20,col,True,True)
    if details:
        cv2.rectangle(a,(853,y+121),(1242,y+126),(42,61,78),-1)
        cv2.rectangle(a,(853,y+121),(853+round(389*v["confidence"]),y+126),col,-1)
        
def main(pose_only=False):
    pred=read(RESULT/"predictions.json")
    paths={} if pose_only else read(PRIVATE/"source_paths.json")
    takes=read(DATA/"takes.json") if (DATA/"takes.json").exists() else {}
    dest=PRIVATE/("pose_demo.mp4" if pose_only else "demo.mp4")
    tmp=dest.with_suffix(".partial.mp4")
    videos=sorted(pred["videos"],key=lambda r:(LABELS[r["actual"]],takes.get(r["id"],0),r["id"]))
    saved=[];n=0;seen_error=False;timeline=[]
    lengths={}
    for v in videos:
        uid=v["id"]
        with np.load(DATA/"test_keypoints"/v["actual"]/(uid+".npz"),allow_pickle=False) as d:
            lengths[uid]=round(int(d["total"])/FPS*OUT)
    # Crop preparation time for presentation only. Every valid window is still scored.
    crop=sum(lengths.values())>=OUT*(62+len(videos)*4.5)
    args=[ff.get_ffmpeg_exe(),"-v","error","-y","-nostdin","-f","rawvideo","-pix_fmt","rgb24",
          "-s","1280x720","-r",str(OUT),"-i","pipe:0","-an","-c:v","libx264","-threads","4",
          "-preset","veryfast","-crf","19","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)]
    proc=subprocess.Popen(args,stdin=subprocess.PIPE)
    try:
        for no,v in enumerate(videos,1):
            uid=v["id"]; L=lengths[uid]
            if not pose_only:
                path=ROOT/paths[uid]
                if not path.is_file() or not uid.endswith(digest(path)[:12]):
                    raise ValueError("현재 영상이 좌표를 추출한 원본과 다릅니다. "+path.name)
            windows=[r for r in pred["windows"] if r["id"]==uid]
            with np.load(BUILD/(uid+".npz"),allow_pickle=False) as d:
                pts={int(t):p for t,p in zip(d["frames"],d["height"])}
            start,stop=(2*OUT,L-int(2.5*OUT)) if crop and L>=7*OUT else (0,L)
            stop=min(stop,start+176*OUT//len(videos))
            first_demo_frame=n
            print(f"데모 제작 {no}/{len(videos)}  {uid}",flush=True)
            base=np.empty((H,W,3),np.uint8);base[:]=navy
            x0=0 if pose_only else 406
            base[:,x0:814]=(16,36,55)
            put(base,x0+26,39,"3D KEYPOINTS",17,sky,True)
            cv2.circle(base,(x0+32,668),5,sky,-1,cv2.LINE_AA)
            put(base,x0+45,661,"Left",16,muted)
            cv2.circle(base,(x0+110,668),5,(236,179,93),-1,cv2.LINE_AA)
            put(base,x0+123,661,"Right",16,muted)
            put(base,852,39,f"TEST  {no:02d} / {len(videos):02d}",18,sky,True)
            if uid in takes:put(base,1242,39,"TAKE  "+str(takes[uid]).zfill(2),17,muted,True,True)
            rule(base,852,79,1242)
            put(base,852,105,"Actual action",18,muted)
            put(base,852,141,label(v["actual"]),37,white,True)
            rule(base,852,204,1242)
            result(base,v,230,"Video prediction",True)
            rule(base,852,382,1242)
            rule(base,852,561,1242)
            put(base,852,588,"All 2-second windows",17,muted)
            put(base,1242,588,f"{sum(w['correct'] for w in windows)} / {len(windows)} correct",16,white,True,True)
            cells=np.linspace(853,1246,len(windows)+1,dtype=int)
            for i,w in enumerate(windows):
                cv2.rectangle(base,(int(cells[i]),631),(int(cells[i+1])-5,643),mint if w["correct"] else red,-1)
            put(base,852,664,"MATCH",14,mint,True)
            put(base,949,664,"ERROR",14,red,True)
            got=set()
            with (nullcontext(repeat(None)) if pose_only else video_stream(path,(406,720),OUT)) as images:
                for f,im in enumerate(images):
                    if f<start:continue
                    if f>=stop:
                        if pose_only:break
                        continue
                    t=f*FPS/OUT
                    active=[(i,w) for i,w in enumerate(windows) if w["start"]<=t<w["end"]]
                    idx,cur=min(active,key=lambda k:abs(k[1]["start"]+SIZE/2-t)) if active else (-1,None)
                    canvas=base.copy()
                    if not pose_only:canvas[:,:406]=im
                    pose(canvas,pts.get(int(t)),x0,814)
                    put(canvas,786,661,f"{f/OUT:04.1f} s",18,white,True,True)
                    result(canvas,cur,410,"2-second prediction",True)
                    if cur:
                        xi=int((cells[idx]+cells[idx+1]-5)//2)
                        cv2.fillConvexPoly(canvas,np.array([[xi-6,621],[xi+6,621],[xi,628]],np.int32),white,cv2.LINE_AA)
                        put(canvas,1242,663,f"{cur['start']/FPS:.1f} - {cur['end']/FPS:.1f} s",16,muted,False,True)
                    proc.stdin.write(canvas.tobytes())
                    err=not v["correct"] or bool(cur and not cur["correct"])
                    if err:seen_error=True
                    if not pose_only and cur and (err not in got or f==((start+stop)//2)):
                        shot=PRIVATE/(uid+"_"+str(f)+".jpg")
                        shot.write_bytes(cv2.imencode(".jpg",canvas[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,95])[1].tobytes())
                        saved.append(dict(id=uid,error=err,file=shot.name,source_second=round(f/OUT,3),
                                          demo_second=round(n/OUT,3),video=v,window=cur))
                        got.add(err)
                    n+=1
            timeline.append(dict(id=uid,take=takes.get(uid),demo_start=first_demo_frame/OUT,
                demo_end=n/OUT,source_start=start/OUT,source_end=(start+n-first_demo_frame)/OUT))
    finally:
        proc.stdin.close()
        rc=proc.wait()
    if rc or not n:raise RuntimeError("데모 변환 실패")
    tmp.replace(dest)
    checks=dict(seconds=n/OUT,has_failure=seen_error,length_ok=60*OUT<=n<=180*OUT,
                captures=saved,model=pred["model"],timeline=timeline)
    save(PRIVATE/("pose_demo_info.json" if pose_only else "demo_info.json"),checks)
    print(f"{dest.name}  {n/OUT:.2f}초, 오답 표시 {seen_error}")
    return checks
if __name__=="__main__":main("--pose-only" in sys.argv)
