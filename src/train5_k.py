"""DDP trainer for the ROGII embedding U-Net (multi-DCU, 11-batch crops)."""
import argparse, math, os, time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

T0 = time.time()
def log(*a):
    if not dist.is_initialized() or dist.get_rank() == 0:
        print(f'[{time.time()-T0:7.0f}s]', *a, flush=True)

class EmbeddingDecoderBlock(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        def conv(channels):
            return nn.Sequential(nn.Conv2d(channels, outputs, 3, padding=1, bias=False),
                                 nn.BatchNorm2d(outputs), nn.ReLU(inplace=True))
        self.conv1 = conv(inputs); self.conv2 = conv(outputs)
    def forward(self, value, skip):
        value = F.interpolate(value, scale_factor=2, mode='nearest')
        if skip is not None:
            value = torch.cat((value, skip), dim=1)
        return self.conv2(self.conv1(value))

class WellEmbeddingNet(nn.Module):
    def __init__(self, width=34):
        super().__init__()
        import torchvision.models as models
        self.register_buffer('mean', torch.tensor([.485, .456, .406]).reshape(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([.229, .224, .225]).reshape(1, 3, 1, 1))
        base = models.resnet34(pretrained=False) if width == 34 else models.resnet18(pretrained=False)
        self.m = nn.Module(); self.m.encoder = base; del self.m.encoder.fc
        self.m.decoder = nn.Module()
        widths = [(768, 256), (384, 128), (192, 64), (128, 32), (32, 16)] if width == 34 else \
                 [(512, 256), (256, 128), (128, 64), (64, 32), (32, 16)]
        self.m.decoder.blocks = nn.ModuleList(EmbeddingDecoderBlock(a, b) for a, b in widths)
        self.m.segmentation_head = nn.Sequential(nn.Conv2d(16, 7, 3, padding=1))
    def forward(self, image):
        e = self.m.encoder
        x = (image.permute(0, 3, 1, 2).float() / 255 - self.mean) / self.std
        a = e.relu(e.bn1(e.conv1(x)))
        b = e.layer1(e.maxpool(a))
        c = e.layer2(b)
        d = e.layer3(c)
        v = e.layer4(d)
        for block, skip in zip(self.m.decoder.blocks, (d, c, b, a, None)):
            v = block(v, skip)
        return self.m.segmentation_head(v)

def seg_loss(logits, y, pos_w):
    logits = logits.float(); valid = (y < 255).float(); t = ((y > 0) & (y < 255)).float()
    bce = (F.binary_cross_entropy_with_logits(logits, t, reduction='none',
           pos_weight=torch.tensor(pos_w, device=y.device)) * valid).sum() / valid.sum().clamp(min=1)
    p = torch.sigmoid(logits) * valid
    dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + (t * valid).sum() + 1)
    return bce + dice

DV, DD, MAXK = 0.5, 1.5, 24
SIGMA = 15.0   # pixel scale of the hard-negative weighting


def emb_loss(emb, y, sigma=SIGMA):
    """Pull each instance together; push instances apart with weight concentrated on
    pairs that sit next to each other on the scan (parallel curves a few pixels apart)."""
    B, E, H, W = emb.shape
    tot = emb.sum() * 0; n = 0
    for b in range(B):
        l = y[b].reshape(-1); m = (l > 0) & (l < 255)
        if m.sum() < 10:
            continue
        coords = torch.nonzero(m.view(H, W))           # (N, 2) row, col
        cy = coords[:, 0].float(); cx = coords[:, 1].float()
        lab = l[m].long(); e = emb[b].reshape(E, -1)[:, m]
        u, inv = torch.unique(lab, return_inverse=True); K = len(u)
        if K > MAXK:
            cnt0 = torch.bincount(inv, minlength=K)
            keep = torch.argsort(cnt0, descending=True)[:MAXK]
            sel = (inv[:, None] == keep[None, :]).any(1)
            if sel.sum() < 10:
                continue
            e = e[:, sel]; inv = inv[sel]; cx = cx[sel]; cy = cy[sel]
            u, inv = torch.unique(inv, return_inverse=True); K = len(u)
        cnt = torch.bincount(inv, minlength=K).float()
        mu = torch.zeros(E, K, device=e.device).index_add_(1, inv, e) / cnt
        d = (e - mu[:, inv]).norm(dim=0)
        pull = (torch.zeros(K, device=e.device).index_add_(0, inv, F.relu(d - DV) ** 2) / cnt).mean()
        push = 0
        if K > 1:
            mx = torch.zeros(K, device=e.device).index_add_(0, inv, cx) / cnt
            my = torch.zeros(K, device=e.device).index_add_(0, inv, cy) / cnt
            xy = torch.stack([mx, my], 1)
            dxy = torch.cdist(xy, xy)
            off = ~torch.eye(K, dtype=torch.bool, device=e.device)
            w = torch.exp(-dxy / sigma)
            dm = torch.cdist(mu.t().contiguous(), mu.t().contiguous())
            pen = F.relu(2 * DD - dm) ** 2
            push = (pen * w)[off].sum() / w[off].sum().clamp(min=1e-6)
        tot = tot + pull + push + 0.001 * mu.norm(dim=0).mean(); n += 1
    return tot / max(n, 1)

def loss_fn(out, y, pos_w):
    out = out.float()
    return seg_loss(out[:, 0], y, pos_w) + emb_loss(out[:, 1:], y)

class Crops(Dataset):
    def __init__(self, X, Y, indices, fade):
        self.X, self.Y, self.indices, self.fade = X, Y, indices, fade
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, i):
        j = self.indices[i]
        x = np.array(self.X[j]); y = np.array(self.Y[j])
        if np.random.random() < 0.5:
            x = x[:, ::-1]; y = y[:, ::-1]
        if np.random.random() < 0.5:
            x = x[::-1]; y = y[::-1]
        k = 0 if np.random.random() < 0.7 else int(np.random.randint(1, 4))
        if k:
            x = np.rot90(x, k); y = np.rot90(y, k)
        xf = x.astype(np.float32)
        if np.random.random() < 0.8:
            xf = xf * np.random.uniform(0.75, 1.25) + np.random.uniform(-25, 25)
        if np.random.random() < 0.5:
            xf = 255.0 * np.power(np.clip(xf, 0, 255) / 255.0, np.random.uniform(0.7, 1.4))
        if np.random.random() < 0.3:
            tint = np.random.uniform(0.95, 1.05, size=3).astype(np.float32)
            xf = xf * tint
        if np.random.random() < 0.25:
            xf = xf + np.random.normal(0, np.random.uniform(2, 10), xf.shape)
        if np.random.random() < 0.15:
            t = torch.from_numpy(xf).permute(2, 0, 1)[None]
            xf = F.avg_pool2d(t, 3, 1, 1)[0].permute(1, 2, 0).numpy()
        if np.random.random() < self.fade:
            # fade ink toward paper: simulate faint / thin traces so recall improves
            a = np.random.uniform(0.45, 0.9)
            xf = 255.0 - (255.0 - xf) * a
        x = np.clip(xf, 0, 255).astype(np.uint8)
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(y))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dirs', required=True)
    ap.add_argument('--init', default='')
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=16)
    ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1.2e-4)
    ap.add_argument('--width', type=int, default=34)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--pos-weight', type=float, default=4.0)
    ap.add_argument('--fade', type=float, default=0.3)
    ap.add_argument('--ema', type=float, default=0.999)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--save-every', type=int, default=1)
    args = ap.parse_args()

    rank, world = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))
    local = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(local)
    if world > 1:
        backend = os.environ.get('ROGII_BACKEND', 'nccl')
        dist.init_process_group(backend, rank=rank, world_size=world)

    dirs = args.dirs.split(',')
    Xs, Ys = [], []
    for d in dirs:
        Xs.append(np.load(os.path.join(d, 'X.npy'), mmap_mode='r'))
        Ys.append(np.load(os.path.join(d, 'Y.npy'), mmap_mode='r'))
    offs = np.cumsum([0] + [len(x) for x in Xs])
    n = int(offs[-1])
    log('crops', n, 'world', world, 'dirs', len(dirs))

    rng = np.random.default_rng(args.seed)
    order = rng.permutation(n)
    if args.limit:
        order = order[:args.limit]
    n = len(order)

    class Virtual(Dataset):
        def __init__(self, index):
            self.index = index
            self._aug = Crops(None, None, None, args.fade)
        def __len__(self):
            return len(self.index)
        def __getitem__(self, i):
            j = self.index[i]
            k = int(np.searchsorted(offs, j, side='right') - 1)
            sub = Crops(Xs[k], Ys[k], [j - offs[k]], args.fade)
            return sub[0]

    # each rank takes a strided shard => identical step counts, no sampler sync
    shard = order[rank::world]
    net = WellEmbeddingNet(args.width).cuda()
    if args.init and os.path.exists(args.init):
        net.load_state_dict(torch.load(args.init, map_location='cpu'))
        log('init from', args.init)
    net = net.to(memory_format=torch.channels_last)
    ema = None
    if args.ema > 0:
        ema = {k: v.detach().clone().float() for k, v in net.state_dict().items()}
    if world > 1:
        net = nn.parallel.DistributedDataParallel(net, device_ids=[local], output_device=local,
                                                  broadcast_buffers=False, find_unused_parameters=False)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler()
    steps = max(1, len(shard) // args.bs)
    total = args.epochs * steps
    log('per-rank crops', len(shard), 'steps/epoch', steps, 'total', total)
    dl = DataLoader(Virtual(shard), batch_size=args.bs, shuffle=True, num_workers=args.workers,
                    drop_last=True, pin_memory=True, persistent_workers=args.workers > 0)
    step = 0
    for ep in range(args.epochs):
        net.train(); tot = 0.0; nb = 0
        for x, y in dl:
            frac = step / max(1, total)
            lr = args.lr * min(1.0, frac / 0.02) * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0)))
            for g in opt.param_groups:
                g['lr'] = lr
            x = x.cuda(non_blocking=True).to(memory_format=torch.channels_last)
            y = y.cuda(non_blocking=True)
            with torch.cuda.amp.autocast():
                out = net(x)
                loss = loss_fn(out, y, args.pos_weight)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            if ema is not None and step > steps * args.epochs * 0.05:
                with torch.no_grad():
                    msd = net.module.state_dict() if world > 1 else net.state_dict()
                    d = args.ema
                    for k, v in msd.items():
                        if v.dtype.is_floating_point:
                            ema[k].mul_(d).add_(v.detach().float(), alpha=1 - d)
                        else:
                            ema[k] = v.detach().clone().float()
            tot += loss.item(); nb += 1; step += 1
            if nb % 50 == 0:
                log('ep', ep, 'step', nb, '/', steps, 'loss', round(tot / nb, 4), 'lr', f'{lr:.2e}')
        if rank == 0 and (ep + 1) % args.save_every == 0:
            msd = net.module.state_dict() if world > 1 else net.state_dict()
            torch.save({k: v.cpu() for k, v in msd.items()}, args.out)
            if ema is not None:
                torch.save({k: v.cpu().to(torch.float32) for k, v in ema.items()},
                           args.out.replace('.pt', '_ema.pt'))
            log('saved', args.out, 'epoch', ep, 'loss', round(tot / max(nb, 1), 4))
    if world > 1:
        dist.barrier(); dist.destroy_process_group()
    log('DONE')

if __name__ == '__main__':
    main()
