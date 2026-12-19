"""Split original videos first, then form 30-frame windows at stride 15."""
from common import *

def main():
    rng=np.random.default_rng(42)
    clips=read(DATA/"clips.json")
    check_counts([(r["group"],r["label"]) for r in clips])
    records=[]
    for c in CLASSES:
        trainval=sorted([r["id"] for r in clips if r["group"]=="raw" and r["label"]==c])
        rng.shuffle(trainval)
        val=set(trainval[:max(1,round(.2*len(trainval)))])
        for r in sorted((v for v in clips if v["label"]==c),key=lambda v:v["id"]):
            i=r["id"]
            split="test" if r["group"]=="test" else ("val" if i in val else "train")
            with np.load(BUILD/(i+".npz"),allow_pickle=False) as d:
                fr=d["frames"]
                starts=np.array(window_starts(fr),int)
                if not len(starts): raise ValueError("유효한 구간이 없습니다. "+i)
                w=starts[:,None]+np.arange(SIZE)
                arrays={key:d[key][w].reshape(-1,SIZE,99) for key in ["raw","height","smooth"]}
                np.savez_compressed(BUILD/(i+"_windows.npz"),starts=fr[starts],**arrays)
                records.append(dict(id=i,label=c,split=split,windows=len(w)))
    save(DATA/"labels.json",LABELS)
    save(DATA/"split.json",records)
    write_csv(RESULT/"split.csv",records)
    for s in ["train","val","test"]:
        refs=[r for r in records if r["split"]==s]
        print(s,"videos:",len(refs),"windows:",sum(r["windows"] for r in refs))

def arrays(split,feature):
    grouped=[]
    for r in read(DATA/"split.json"):
        if r["split"]!=split: continue
        with np.load(BUILD/(r["id"]+"_windows.npz"),allow_pickle=False) as d:
            grouped.append((r,d[feature],d["starts"]))
    return grouped
if __name__=="__main__":main()
