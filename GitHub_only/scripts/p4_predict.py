"""Run all stored classifiers on unseen clips. Test does not select the model."""
from common import *
import torch
from p2_create_dataset import arrays
from p3_train_mlp import ActionMLP

def main():
    torch.set_num_threads(4)
    labels=read(DATA/"labels.json")
    sel=read(RESULT/"selection.json")
    chosen=sel["chosen"]
    if sel.get("training_split")!=[r for r in read(DATA/"split.json") if r["split"]!="test"]:
        raise ValueError("학습 또는 검증 영상이 바뀌었습니다. python run.py --replay 명령으로 다시 학습하세요.")
    if labels!=LABELS: raise ValueError("labels.json 불일치")
    summary={}; videos=[]; segments=[]
    for key,(feature,a,b) in VERSIONS.items():
        model=ActionMLP((a,b),len(labels))
        model.load_state_dict(torch.load(WEIGHTS/f"{key}.pth",map_location="cpu",weights_only=True))
        model.eval()
        cm=np.zeros((3,3),int);win_cm=cm.copy()
        for clip,x,starts in arrays("test",feature):
            truth=labels[clip["label"]]
            with torch.no_grad():
                p=torch.softmax(model(torch.from_numpy(x)),dim=1).numpy()
            avg=p.mean(axis=0)
            pred=int(avg.argmax())
            cm[truth,pred]+=1
            videos.append(dict(model=key,id=clip["id"],actual=CLASSES[truth],
                               predicted=CLASSES[pred],confidence=float(avg[pred]),correct=int(pred==truth)))
            for start,probs in zip(starts,p):
                guess=int(probs.argmax())
                win_cm[truth,guess]+=1
                segments.append(dict(model=key,id=clip["id"],start=int(start),end=int(start)+SIZE,
                        actual=CLASSES[truth],predicted=CLASSES[guess],
                        confidence=float(probs[guess]),correct=int(guess==truth)))
        summary[key]=dict(video_correct=int(cm.trace()),video_count=int(cm.sum()),
                 video_acc=float(cm.trace()/cm.sum()),matrix=cm.tolist(),
                 win_correct=int(win_cm.trace()),win_count=int(win_cm.sum()),
                 win_acc=float(win_cm.trace()/win_cm.sum()),window_matrix=win_cm.tolist())
        print(f"{key} | test videos {cm.trace()}/{cm.sum()} | test windows {win_cm.trace()}/{win_cm.sum()}")
    save(RESULT/"test.json",summary)
    write_csv(RESULT/"video_predictions.csv",videos)
    write_csv(RESULT/"window_predictions.csv",segments)
    winrows=[r for r in segments if r["model"]==chosen]
    vidrows=[r for r in videos if r["model"]==chosen]
    save(RESULT/"predictions.json",dict(model=chosen,videos=vidrows,windows=winrows))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.6),layout="constrained")
    for axis,field,title in zip(axes,["matrix","window_matrix"],["Videos","2-second windows"]):
        m=np.array(summary[chosen][field])
        axis.imshow(m,cmap="Blues",vmin=0,vmax=max(m.max(),1))
        for i in range(3):
            for j in range(3):
                axis.text(j,i,str(m[i,j]),ha="center",va="center",fontsize=17,
                      color="white" if m[i,j]>m.max()*.55 else "#123047")
        axis.set_xticks(range(3),CLASSES,fontsize=9)
        axis.set_yticks(range(3),CLASSES,fontsize=9)
        axis.set_title(f"Model {chosen} / {title}",pad=13)
        axis.set_xlabel("Predicted");axis.set_ylabel("Actual")
    fig.savefig(RESULT/"confusion_matrix.png",dpi=160)
    plt.close(fig)
    if all(r["correct"] for r in winrows+vidrows):
        print("실제 오답이 없습니다. 모델을 고정한 채 다른 각도나 속도로 별도 테스트 영상을 더 촬영하세요.")
if __name__=="__main__":main()
