"""Recreate the report's checks from the same keys and predictions. No model selection here."""
from common import *

def main():
    lookup=read(DATA/"takes.json") if (DATA/"takes.json").exists() else {}
    pred=read(RESULT/"predictions.json")
    quality=list(csv.DictReader((RESULT/"quality.csv").open(encoding="utf-8-sig")))
    table=[];stats={}
    for item in read(DATA/"split.json"):
        uid=item["id"]
        with np.load(BUILD/(uid+".npz"),allow_pickle=False) as z:
            frames=z["frames"]
            # Same seven seconds across all clips. This is descriptive only.
            sel=(frames>=FPS*2)&(frames<FPS*9)
            xyz=z["height"][sel]
        windows=[w for w in pred["windows"] if w["id"]==uid]
        v=next((r for r in pred["videos"] if r["id"]==uid),{})
        table.append(dict(id=uid,label=item["label"],take=lookup.get(uid,""),split=item["split"],
                     frames_2_to_9=len(xyz),shoulder_dx=float(abs(xyz[:,11,0]-xyz[:,12,0]).mean()) if len(xyz) else "",
                     ankle_dx=float(abs(xyz[:,27,0]-xyz[:,28,0]).mean()) if len(xyz) else "",
                     windows=item["windows"],correct_windows=sum(r["correct"] for r in windows) if windows else "",
                     prediction=v.get("predicted",""),probability=v.get("confidence","")))
    table.sort(key=lambda r:(r["label"],r['take'] or 0))
    for key in ("all","train","val","test",*CLASSES):
        ids={v["id"] for v in table if key in ("all",v["split"],v["label"])}
        q=[row for row in quality if row["id"] in ids]
        stats[key]=dict(videos=len(ids),detected=sum(int(x['detected']) for x in q),
            total=sum(int(x['total']) for x in q),
            **{k:float(np.mean([float(x[k]) for x in q])) for k in
            ["left","right","raw_change","height_change","smooth_change"]})
    write_csv(RESULT/"details.csv",table)
    save(RESULT/"diagnostics.json",stats)
    print("분석 결과 저장 완료. results/details.csv, results/diagnostics.json")
if __name__=="__main__":main()
