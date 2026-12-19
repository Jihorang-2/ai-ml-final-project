"""Class baseline and three controlled alternatives. Choose the model on validation only."""
from common import *
from p2_create_dataset import arrays
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset

class ActionMLP(nn.Module):
    def __init__(self, middle=(128,64),num_classes=3):
        super().__init__()
        a,b=middle
        self.network=nn.Sequential(nn.Flatten(),nn.Linear(SIZE*99,a),nn.ReLU(),
                                   nn.Linear(a,b),nn.ReLU(),nn.Linear(b,num_classes))
    def forward(self,x):
        return self.network(x)

def data(group,feature):
    items=arrays(group,feature)
    X=np.concatenate([x for _,x,_ in items])
    y=np.concatenate([np.full(len(x),LABELS[r["label"]],dtype=np.int64) for r,x,_ in items])
    return torch.from_numpy(X),torch.from_numpy(y)

def train(key,classes):
    feature,a,b=VERSIONS[key]
    torch.manual_seed(42)
    X,y=data("train",feature)
    Xv,yv=data("val",feature)
    loader=DataLoader(TensorDataset(X,y),batch_size=16,shuffle=True,
                      generator=torch.Generator().manual_seed(42))
    model=ActionMLP((a,b),len(classes))
    count=sum(p.numel() for p in model.parameters())
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    loss_fn=nn.CrossEntropyLoss()
    best=None; log=[]
    for epoch in range(1,31):
        model.train()
        loss_sum=0.; hits=0
        for xb,yb in loader:
            opt.zero_grad()
            z=model(xb)
            loss=loss_fn(z,yb)
            loss.backward(); opt.step()
            loss_sum+=float(loss.item())*len(yb)
            hits+=int((z.argmax(1)==yb).sum())
        model.eval()
        with torch.no_grad():
            z=model(Xv)
            vl=float(loss_fn(z,yv))
            va=float((z.argmax(1)==yv).sum().item()/len(yv))
        row=dict(model=key,epoch=epoch,train_loss=loss_sum/len(y),train_acc=hits/len(y),
                 val_loss=vl,val_acc=va)
        if not np.isfinite([vl,row["train_loss"]]).all(): raise ValueError("학습 중 수치 오류")
        log.append(row)
        # Baseline rule: retain the first epoch with maximum validation accuracy.
        if best is None or va>best["val_acc"]:
            best=dict(row,params=count)
            torch.save(model.state_dict(),WEIGHTS/f"{key}.pth")
        if epoch in [1,10,20,30]:
            print(f"{key} {epoch:02d}/30  train loss {row['train_loss']:.4f}  val acc {va:.1%}",flush=True)
    print(f"{key} best epoch {best['epoch']}, val acc {best['val_acc']:.1%}")
    return best,log

def main():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    labels=read(DATA/"labels.json")
    if labels!=LABELS: raise ValueError("라벨 파일을 확인하세요.")
    rows=[]; choices=[]
    for key in VERSIONS:
        best,logs=train(key,labels)
        choices.append(best);rows.extend(logs)
    # No use of test data for checkpoint choice or model ranking.
    winner=max(choices,key=lambda r:(r["val_acc"],-r["val_loss"],-r["params"]))
    training_split=[r for r in read(DATA/"split.json") if r["split"]!="test"]
    save(RESULT/"selection.json",dict(chosen=winner["model"],models=choices,training_split=training_split))
    write_csv(RESULT/"training.csv",rows)
    write_csv(RESULT/"comparison.csv",choices)
    print("검증 결과로 선택한 모델",winner["model"])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(10,3.9),layout="constrained")
    for key,color in zip(VERSIONS,["#24394c","#c76530","#0877b7","#008671"]):
        r=[x for x in rows if x["model"]==key]
        for axis,metric in zip(ax,["train_loss","val_acc"]):
            axis.plot([x["epoch"] for x in r],[x[metric] for x in r],label=key,color=color)
    for axis,title in zip(ax,["Training loss","Validation accuracy (windows)"]):
        axis.set_title(title);axis.set_xlabel("Epoch");axis.grid(alpha=.2);axis.legend(ncol=2)
    ax[1].set_ylim(-.02,1.04)
    fig.savefig(RESULT/"training.png",dpi=160);plt.close(fig)
if __name__=="__main__":main()
