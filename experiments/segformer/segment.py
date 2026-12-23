"""Standalone Colab training and shared Windows preprocessing. No server imports."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from PIL import Image, ImageOps

BASE = "nvidia/segformer-b0-finetuned-ade-512-512"
REV = "489d5cd81a0b59fab9b7ea758d3548ebe99677da"
WEIGHTS = "6ae39addd01de6b1b8bde2cf677d43a5cd733424b8d186de3f95d1c51fee23f9"
LABELS = ["crack","corrosion","spalling","exposed_reinforcement"]
EDGE = 512


def sha(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def pixels(photo,edge=EDGE):
    image = ImageOps.exif_transpose(photo).convert("RGB")
    image.thumbnail((640,640), Image.Resampling.LANCZOS)
    fit = ImageOps.contain(image,(edge,edge),Image.Resampling.BILINEAR)
    return normalize(fit,edge),fit.size,image.size


def normalize(fit,edge):
    w,h = fit.size
    arr = np.asarray(fit,dtype=np.float32)/255
    x = np.zeros((3,edge,edge),np.float32)
    x[:,:h,:w] = ((arr-[.485,.456,.406])/[.229,.224,.225]).transpose(2,0,1)
    return x


def restore(logits, fit, size, edge=EDGE):
    w,h = fit
    for layer in logits:
        plane = Image.fromarray(layer.astype("f")).resize((edge,edge), Image.Resampling.BILINEAR)
        a = np.asarray(plane.crop((0,0,w,h)).resize(size,Image.Resampling.BILINEAR))
        yield 1/(1+np.exp(-np.clip(a,-60,60)))


def unpack(archive, root, expected, train_count=512):
    if sha(archive)!=expected:
        raise ValueError("Wrong development archive")
    with ZipFile(archive) as z:
        doc = json.loads(z.read("manifest.json"))
        rows = doc["rows"]
        if (doc["classes"]!=LABELS or len(rows)!=train_count+64 or len({r["sha256"] for r in rows})!=len(rows)
                or len({r["key"] for r in rows})!=len(rows)
                or sum(r["split"]=="train" for r in rows)!=train_count or sum(r["split"]=="validation" for r in rows)!=64):
            raise ValueError("Invalid development split")
        root.mkdir(exist_ok=True)
        for r in rows:
            key = r["key"]
            if not key.replace("_","").isalnum():
                raise ValueError("Bad image ID")
            jpg = z.read(key+".jpg")
            if hashlib.sha256(jpg).hexdigest()!=r["sha256"]:
                raise ValueError("Image mismatch")
            (root/(key+".jpg")).write_bytes(jpg)
            (root/(key+".png")).write_bytes(z.read(key+".png"))
    return doc


def sample(root, row, edge=EDGE):
    key = row["key"]
    with Image.open(root/(key+".jpg")) as im:
        x, fit, size = pixels(im,edge)
    with Image.open(root/(key+".png")) as m:
        if m.size!=size or m.mode!="L" or m.getextrema()[1]>15:
            raise ValueError("Bad mask")
        bits = np.asarray(m)
    truth = (bits[None] & (1<<np.arange(4)[:,None,None]))!=0
    return x,fit,truth


class Photos:
    def __init__(self, root, rows):
        self.root,self.rows = root,rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,i):
        r = self.rows[i]
        x,(w,h),truth = sample(self.root,r)
        y = np.zeros_like(x,shape=(4,EDGE,EDGE))
        valid = np.zeros_like(y)
        valid[:,:h,:w] = np.asarray(r["valid"])[:,None,None]
        for j,mask in enumerate(truth):
            y[j,:h,:w] = np.asarray(Image.fromarray(mask).resize((w,h),Image.Resampling.NEAREST))
        if np.random.random()<.5:
            return tuple(a[:,:,::-1].copy() for a in (x,y,valid))
        return x,y,valid


class DetailPhotos(Photos):
    """Keep whole frames half the time. Otherwise sample aligned native-detail views."""
    def __getitem__(self,i):
        from PIL import ImageEnhance
        row = self.rows[i]
        key = row["key"]
        edge = 640
        with Image.open(self.root/(key+".jpg")) as raw:
            im = ImageOps.exif_transpose(raw).convert("RGB")
        with Image.open(self.root/(key+".png")) as raw:
            bits = raw.copy()
        im.thumbnail((960,960),Image.Resampling.LANCZOS)
        if im.size!=bits.size or bits.mode!="L" or bits.getextrema()[1]>15:
            raise ValueError("Training mask mismatch")
        if np.random.rand()<.5 and max(im.size)>edge:
            # Prefer a random positive class, but include random background crops.
            values = np.asarray(bits)
            labels = [j for j in range(4) if (values & (1<<j)).any()]
            if labels and np.random.rand()<.7:
                ys,xs = np.nonzero(values & (1<<int(np.random.choice(labels))))
                idx = np.random.randint(len(xs))
                center = (int(xs[idx]),int(ys[idx]))
            else:
                center = tuple(np.random.randint(n) for n in im.size)
            x,y = [max(0,min(n-edge,c-np.random.randint(edge//4,3*edge//4)))
                   for n,c in zip(im.size,center)]
            box = (x,y,min(im.width,x+edge),min(im.height,y+edge))
            im,bits = im.crop(box),bits.crop(box)
        im.thumbnail((edge,edge),Image.Resampling.LANCZOS)
        bits = bits.resize(im.size,Image.Resampling.NEAREST)
        if np.random.rand()<.5:
            im,bits = ImageOps.mirror(im),ImageOps.mirror(bits)
        im = ImageEnhance.Brightness(im).enhance(np.random.uniform(.85,1.15))
        im = ImageEnhance.Contrast(im).enhance(np.random.uniform(.85,1.15))
        w,h = im.size
        y = np.zeros((4,edge,edge),np.float32)
        valid = np.zeros_like(y)
        valid[:,:h,:w] = np.asarray(row["valid"])[:,None,None]
        for j in range(4):
            y[j,:h,:w] = (np.asarray(bits) & (1<<j))!=0
        return normalize(im,edge),y,valid


def detail_loss(logits,y,valid):
    """Equal Dice weight per positive image/class, focal term includes true negatives."""
    import torch.nn.functional as F
    z = F.interpolate(logits.float(),y.shape[-2:],mode="bilinear",align_corners=False)
    p = z.sigmoid()
    bce = F.binary_cross_entropy_with_logits(z,y,reduction="none")
    focal = bce*(p-y).square()*(1+2*y)*valid
    axes = (2,3)
    target = y*valid
    present = target.sum(axes)>0
    dice = (2*(p*target).sum(axes)+1)/((p*valid+target).sum(axes)+1)
    return focal.sum()/valid.sum().clamp_min(1)+((1-dice)*present).sum()/present.sum().clamp_min(1)


def model(base):
    import torch
    from transformers import SegformerForSemanticSegmentation
    if sha(base/"model.safetensors")!=WEIGHTS:
        raise ValueError("Incorrect pretrained checkpoint")
    net = SegformerForSemanticSegmentation.from_pretrained(
        str(base),local_files_only=True,use_safetensors=True,attn_implementation="eager")
    head = net.decode_head.classifier
    net.decode_head.classifier = torch.nn.Conv2d(head.in_channels,4,1)
    net.config.num_labels = 4
    net.config.id2label = dict(enumerate(LABELS))
    net.config.label2id = {v:k for k,v in enumerate(LABELS)}
    return net


def objective(logits,y,valid,weight):
    import torch.nn.functional as F
    z = F.interpolate(logits.float(),(EDGE,EDGE),mode="bilinear",align_corners=False)
    loss = F.binary_cross_entropy_with_logits(z,y,pos_weight=weight,reduction="none")
    p = z.sigmoid()*valid
    axes = (0,2,3)
    dice = (2*(p*y).sum(axes)+1)/((p+y*valid).sum(axes)+1)
    return (loss*valid).sum()/valid.sum().clamp_min(1) + 1-dice.mean()


def validate(net,root,rows,device,edge=EDGE):
    import torch
    net.eval()
    # Histograms at the frozen 640-edge reference resolution.
    counts = np.zeros((4,2,21),dtype=np.int64)
    with torch.inference_mode():
        for r in rows:
            x,fit,truth = sample(root,r,edge)
            logits = net(torch.from_numpy(x[None]).to(device)).logits[0].cpu().numpy()
            for i,prob in enumerate(restore(logits,fit,truth.shape[:0:-1],edge)):
                if not r["valid"][i]:
                    continue
                if not np.isfinite(prob).all():
                    raise ValueError("Invalid validation scores")
                bins = (prob*20).astype(int)
                for b in (0,1):
                    counts[i,b] += np.bincount(bins[truth[i]==b],minlength=21)
    fp,tp = counts[:,:,::-1].cumsum(-1)[:,:,::-1][:,:,1:20].transpose(1,0,2)
    iou = tp/np.maximum(1,fp+counts[:,1].sum(1)[:,None])
    return dict(macro_iou=float(iou.max(1).mean()), iou=iou.max(1).tolist(),
                thresholds=((iou.argmax(1)+1)/20).tolist())


def export(net,x,path):
    import torch, onnx, onnxruntime as ort
    class Output(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = net.cpu().eval()

        def forward(self,pixels):
            return self.net(pixels).logits

    wrapper = Output().eval()
    batch = torch.from_numpy(x[None])
    with torch.no_grad():
        expected = wrapper(batch).numpy()
        torch.onnx.export(wrapper,(batch,),str(path),opset_version=17,dynamo=False,
                          input_names=["pixels"],output_names=["logits"])
    onnx.checker.check_model(str(path))
    sess = ort.InferenceSession(str(path),providers=["CPUExecutionProvider"])
    got = sess.run(None,{"pixels":x[None]})[0]
    if not np.isfinite(got).all():
        raise ValueError("Nonfinite ONNX result")
    np.testing.assert_allclose(got,expected,atol=5e-4,rtol=1e-3)
    return float(np.max(np.abs(got-expected)))


def train(archive,expected,out,epochs=20,refined=False):
    import torch, transformers, onnxruntime
    from time import perf_counter
    from huggingface_hub import snapshot_download
    if not torch.cuda.is_available():
        raise RuntimeError("Select a free GPU runtime first")
    print(torch.cuda.get_device_name(0))
    torch.manual_seed(42)
    np.random.seed(42)
    out.mkdir(exist_ok=True)
    root = out/"data"
    edge = 640 if refined else EDGE
    doc = unpack(archive,root,expected,1280 if refined else 512)
    base = Path(snapshot_download(BASE, revision=REV,allow_patterns=["config.json","model.safetensors"]))
    net = model(base).cuda()
    train_rows,val = [[r for r in doc["rows"] if r["split"]==s] for s in ("train","validation")]
    dataset = DetailPhotos if refined else Photos
    loader = torch.utils.data.DataLoader(dataset(root,train_rows),batch_size=4,shuffle=True,
                                         num_workers=2,persistent_workers=True,pin_memory=True)
    stats = doc["stats"]["train"]
    weight = torch.tensor([min(20,(stats[k+"_known_pixels"]/stats[k+"_pixels"]-1)**.5)
                           for k in LABELS],device="cuda",dtype=torch.float32)[:,None,None]
    opt = torch.optim.AdamW([dict(params=net.segformer.parameters(),lr=6e-5),
                             dict(params=net.decode_head.parameters(),lr=4e-4)],weight_decay=.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
    scale = torch.amp.GradScaler("cuda")
    best,history = -1,[]
    for epoch in range(1,epochs+1):
        t = perf_counter()
        net.train()
        total = 0
        for batch in loader:
            x,y,v = (a.cuda(non_blocking=True) for a in batch)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.float16):
                logits = net(x).logits
            loss = detail_loss(logits,y,v) if refined else objective(logits,y,v,weight)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            scale.scale(loss).backward()
            scale.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            scale.step(opt)
            scale.update()
            total += loss.item()
        sched.step()
        score = validate(net,root,val,"cuda",edge)
        item = dict(epoch=epoch,train_loss=total/len(loader),seconds=perf_counter()-t,**score)
        history.append(item)
        print(item,flush=True)
        if score["macro_iou"]>best:
            best = score["macro_iou"]
            chosen = item
            torch.save(net.state_dict(),out/"best.pt")
        if epoch-chosen["epoch"]>=5:
            break
    net.load_state_dict(torch.load(out/"best.pt",map_location="cpu",weights_only=True))
    error = export(net,sample(root,val[0],edge)[0],out/"damage.onnx")
    result = dict(model=BASE, revision=REV, classes=LABELS, development=expected,edge=edge,
                  manifest=doc["manifest"],gate=doc["gate"], selected=chosen,history=history,
                  versions=[torch.__version__,transformers.__version__,onnxruntime.__version__],
                  gpu=torch.cuda.get_device_name(0),peak_allocated=torch.cuda.max_memory_allocated(),
                  sha256=sha(out/"damage.onnx"),max_logit_difference=error)
    (out/"selection.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    name = "BridgeInspect-refined.zip" if refined else "BridgeInspect-candidate.zip"
    with ZipFile(out/name,"w") as z:
        for name in ("selection.json","damage.onnx","best.pt"):
            z.write(out/name,name)
    print("Validation only. Candidate for local final evaluation.", chosen)
