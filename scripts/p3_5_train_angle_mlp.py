from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'dataset_normalized'
OUT = ROOT / 'experiments' / 'exp4_joint_angles'


def angle(a, b, c):
    u, v = a-b, c-b
    denom = np.linalg.norm(u, axis=-1)*np.linalg.norm(v, axis=-1)
    cos = np.divide(np.sum(u*v, axis=-1), denom, out=np.zeros_like(denom), where=denom>1e-6)
    return np.arccos(np.clip(cos, -1, 1))/np.pi


def add_angles(X):
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 3 or X.shape[1:] != (30,99):
        raise ValueError(f'Unexpected shape: {X.shape}')
    p = X.reshape(-1,30,33,3)
    triples = [(23,25,27),(24,26,28),(11,23,25),(12,24,26),(11,13,15),(12,14,16),(23,11,13),(24,12,14)]
    features = [angle(p[:,:,a],p[:,:,b],p[:,:,c]) for a,b,c in triples]
    hips = (p[:,:,23]+p[:,:,24])/2
    shoulders = (p[:,:,11]+p[:,:,12])/2
    vertical = hips + np.array([0,1,0],dtype=np.float32)
    features.append(angle(shoulders,hips,vertical))
    result = np.concatenate([X,np.stack(features,axis=-1)],axis=-1).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError('Non-finite features')
    return result


class ActionMLP(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.network = nn.Sequential(nn.Flatten(),nn.Linear(30*108,128),nn.ReLU(),nn.Dropout(0.3),nn.Linear(128,64),nn.ReLU(),nn.Dropout(0.3),nn.Linear(64,num_classes))
    def forward(self,x):
        return self.network(x)


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    labels = json.loads((DATA/'labels.json').read_text(encoding='utf-8'))
    loaders = {}
    for split in ('train','val'):
        X = add_angles(np.load(DATA/f'X_{split}.npy'))
        y = np.load(DATA/f'y_{split}.npy')
        print(split, X.shape, y.shape)
        loaders[split] = DataLoader(TensorDataset(torch.from_numpy(X),torch.tensor(y,dtype=torch.long)),batch_size=16,shuffle=split=='train')
    model = ActionMLP(len(labels)).to(device)
    optimizer = torch.optim.Adam(model.parameters(),lr=0.001,weight_decay=0.0001)
    criterion = nn.CrossEntropyLoss()
    ckpt, results = OUT/'checkpoints', OUT/'results'
    ckpt.mkdir(parents=True,exist_ok=True)
    results.mkdir(parents=True,exist_ok=True)
    history=[]
    best=-1
    best_epoch=0
    for epoch in range(1,31):
        row={'epoch':epoch}
        for split,loader in loaders.items():
            train = split=='train'
            model.train(train)
            loss_sum=correct=n=0
            with torch.set_grad_enabled(train):
                for x,y in loader:
                    x,y=x.to(device),y.to(device)
                    if train: optimizer.zero_grad()
                    logits=model(x)
                    loss=criterion(logits,y)
                    if train:
                        loss.backward()
                        optimizer.step()
                    loss_sum+=loss.item()*len(y)
                    correct+=(logits.argmax(1)==y).sum().item()
                    n+=len(y)
            row[split+'_loss']=loss_sum/n
            row[split+'_acc']=correct/n
        history.append(row)
        print(f"Epoch {epoch:02d}/30 | Train Loss: {row['train_loss']:.4f} | Train Acc: {row['train_acc']:.3f} | Val Loss: {row['val_loss']:.4f} | Val Acc: {row['val_acc']:.3f}")
        if row['val_acc']>best:
            best=row['val_acc']; best_epoch=epoch
            torch.save(model.state_dict(),ckpt/'best_mlp.pth')
    df=pd.DataFrame(history)
    df.to_csv(results/'training_history.csv',index=False)
    for metric,name in [('acc','accuracy'),('loss','loss')]:
        plt.figure(figsize=(8,5))
        factor=100 if metric=='acc' else 1
        for split in ('train','val'):
            plt.plot(df.epoch,df[f'{split}_{metric}']*factor,label=split)
        plt.title('Experiment 4 - Joint Angle MLP - '+name.title())
        plt.xlabel('Epoch'); plt.ylabel('Accuracy (%)' if metric=='acc' else 'Loss')
        if metric=='acc': plt.ylim(0,105)
        plt.legend(); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(results/f'{name}.png',dpi=200); plt.close()
    print('===== Training Completed =====')
    print(f'Best epoch: {best_epoch}')
    print(f'Best validation accuracy: {best*100:.2f}%')
    print('Model saved:',ckpt/'best_mlp.pth')
    print('No test data used.')

if __name__=='__main__':
    main()
