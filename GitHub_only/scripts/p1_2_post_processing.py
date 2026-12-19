"""Week 11 height adjustment and a 5-frame mean for the ablation study."""
from common import *

def height(seq):
    y0 = np.minimum(seq[:,31,1],seq[:,32,1])
    out = seq.copy()
    out[:,:,1] = np.maximum(seq[:,:,1]-y0[:,None],0)
    return out

def mean5(seq,fr):
    cuts=np.r_[0,np.flatnonzero(np.diff(fr)!=1)+1,len(seq)]
    out=np.empty_like(seq)
    for i,j in zip(cuts[:-1],cuts[1:]):
        s=np.pad(seq[i:j],((2,2),(0,0),(0,0)),mode="edge")
        out[i:j]=np.mean([s[k:k+j-i] for k in range(5)],axis=0)
    return out

def change(x,fr):
    ok=(np.diff(fr)[:-1]==1)&(np.diff(fr)[1:]==1)
    return float(np.linalg.norm(np.diff(x,n=2,axis=0)[ok],axis=2).mean())

def main():
    items=read(DATA/"clips.json")
    check_counts([(r["group"],r["label"]) for r in items])
    stats=[]; seen=set()
    for row in items:
        i=row["id"]
        fr,raw,vis,total=load_npz(DATA/row["file"])
        if not window_starts(fr): raise ValueError(f"연속 프레임이 부족합니다. {i}")
        if i in seen: raise ValueError("중복 ID "+i)
        seen.add(i)
        h=height(raw)
        s=height(mean5(h,fr))
        np.savez_compressed(BUILD/(i+".npz"),frames=fr,raw=raw,height=h,smooth=s)
        stats.append(dict(id=i,detected=len(fr),total=total,seconds=round(total/FPS,3),
            left=float(vis[:,31].mean()),right=float(vis[:,32].mean()),
            raw_change=change(raw,fr),height_change=change(h,fr),smooth_change=change(s,fr)))
    write_csv(RESULT/"quality.csv",stats)
    print(f"후처리 완료: {len(items)}개 파일. 원본, 높이 보정, 5프레임 평균을 따로 저장했습니다.")

if __name__=="__main__":main()
