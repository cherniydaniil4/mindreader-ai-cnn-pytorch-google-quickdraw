"""Train the MindReader CNN on Google QuickDraw (15 classes)."""
import argparse, json, os, urllib.request
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

CLASSES = ['cat','dog','heart','flower','butterfly','star','moon','car','house','tree','apple','fish','umbrella','eyeglasses','ice cream']
BASE = 'https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap'

class MindReaderCNN(nn.Module):
    def __init__(self, classes=15):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1,32,3,padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32,32,3,padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64,64,3,padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64,128,3,padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(128*3*3,256), nn.ReLU(inplace=True), nn.Dropout(.3), nn.Linear(256,classes))
    def forward(self,x): return self.classifier(self.features(x))

def get_data(data_dir, per_class, seed):
    data_dir=Path(data_dir); data_dir.mkdir(parents=True,exist_ok=True); rng=np.random.default_rng(seed); xs=[]; ys=[]
    for idx,label in enumerate(CLASSES):
        filename=label.replace(' ','%20')+'.npy'; path=data_dir/(label.replace(' ','_')+'.npy')
        if not path.exists():
            print('Downloading',label)
            urllib.request.urlretrieve(f'{BASE}/{filename}',path)
        arr=np.load(path,mmap_mode='r'); take=min(per_class,len(arr)); ids=rng.choice(len(arr),size=take,replace=False)
        part=np.asarray(arr[ids],dtype=np.uint8); order=rng.permutation(take); a,b=int(take*.8),int(take*.9)
        for inds,xx,yy in [(order[:a], 'train',idx),(order[a:b], 'val',idx),(order[b:], 'test',idx)]: xs.append((xx,part[inds].copy(),yy))
    result={k:[[],[]] for k in ('train','val','test')}
    for split,x,y in xs: result[split][0].append(x); result[split][1].append(np.full(len(x),y,dtype=np.int64))
    out={}
    for split,(x,y) in result.items():
        xx=np.concatenate(x).reshape(-1,1,28,28).astype(np.float32)/255; yy=np.concatenate(y); perm=rng.permutation(len(yy)); out[split]=(torch.from_numpy(xx[perm]),torch.from_numpy(yy[perm]))
    return out

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data-dir',default='data/quickdraw'); p.add_argument('--output-dir',default='public/models'); p.add_argument('--per-class',type=int,default=15000); p.add_argument('--epochs',type=int,default=12); p.add_argument('--batch-size',type=int,default=512); p.add_argument('--seed',type=int,default=42); args=p.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed); device='cuda' if torch.cuda.is_available() else 'cpu'; print('Device:',device)
    data=get_data(args.data_dir,args.per_class,args.seed); loaders={k:DataLoader(TensorDataset(*v),batch_size=args.batch_size,shuffle=(k=='train'),num_workers=2,pin_memory=device=='cuda') for k,v in data.items()}
    model=MindReaderCNN().to(device); opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4); loss_fn=nn.CrossEntropyLoss(); history=[]; best=0
    for epoch in range(args.epochs):
        model.train(); total=correct=loss_sum=0
        for x,y in loaders['train']:
            x,y=x.to(device),y.to(device); opt.zero_grad(set_to_none=True); logits=model(x); loss=loss_fn(logits,y); loss.backward(); opt.step(); loss_sum+=loss.item()*len(y); correct+=(logits.argmax(1)==y).sum().item(); total+=len(y)
        tr_loss,tr_acc=loss_sum/total,correct/total
        model.eval(); total=correct=loss_sum=0
        with torch.no_grad():
            for x,y in loaders['val']:
                x,y=x.to(device),y.to(device); logits=model(x); loss=loss_fn(logits,y); loss_sum+=loss.item()*len(y); correct+=(logits.argmax(1)==y).sum().item(); total+=len(y)
        va_loss,va_acc=loss_sum/total,correct/total; history.append(dict(epoch=epoch+1,train_loss=tr_loss,train_accuracy=tr_acc,val_loss=va_loss,val_accuracy=va_acc)); print(f"{epoch+1:02d}/{args.epochs}: train acc {tr_acc:.4f}, val acc {va_acc:.4f}, val loss {va_loss:.4f}")
        if va_acc>best: best=va_acc; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state); model.to(device).eval(); total=correct=0
    with torch.no_grad():
        for x,y in loaders['test']:
            logits=model(x.to(device)); correct+=(logits.argmax(1).cpu()==y).sum().item(); total+=len(y)
    test_acc=correct/total; print(f'Test accuracy: {test_acc:.4f} ({correct}/{total})')
    out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True); torch.save({'state_dict':model.cpu().state_dict(),'classes':CLASSES},out/'mindreader.pth')
    model.eval(); torch.onnx.export(model,torch.zeros(1,1,28,28),out/'mindreader.onnx',input_names=['image'],output_names=['logits'],dynamic_axes={'image':{0:'batch'},'logits':{0:'batch'}},opset_version=17)
    metrics={'classes':CLASSES,'per_class_requested':args.per_class,'epochs':len(history),'best_validation_accuracy':best,'test_accuracy':test_acc,'history':history}; (out/'metrics.json').write_text(json.dumps(metrics,indent=2)); print('Saved .pth, .onnx and metrics.json in',out)
if __name__=='__main__': main()
