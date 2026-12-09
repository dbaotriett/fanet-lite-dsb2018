import argparse
import datetime
import json
import os
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.flop_counter import FlopCounterMode

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=["FANet", "FANet-Lite"])
ap.add_argument("--data", required=True, choices=["raw", "prep"])
ap.add_argument("--data-dir", required=True)
ap.add_argument("--repo", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--batch", type=int, default=8, help="batch trên MỖI GPU")
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--lr-patience", type=int, default=3)
ap.add_argument("--es-patience", type=int, default=6)
ap.add_argument("--num-iter", type=int, default=10)
ap.add_argument("--deadline", type=float, default=0, help="mốc thời gian (time.time()) phải dừng train")
ap.add_argument("--amp", type=int, default=1)
ap.add_argument("--limit", type=int, default=0, help="chỉ dùng N ảnh đầu mỗi tập (để chạy thử)")
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, args.repo)
from model import FANet
from loss import DiceBCELoss
from fanet_lite_model import FANetLite, Runner

DIST = int(os.environ.get("WORLD_SIZE", 1)) > 1
CUDA = torch.cuda.is_available()
if DIST:
    init = os.environ.get("DIST_INIT")
    kw = dict(init_method=init, rank=int(os.environ["RANK"]), world_size=int(os.environ["WORLD_SIZE"])) if init else {}
    dist.init_process_group("nccl" if CUDA else "gloo", timeout=datetime.timedelta(minutes=15), **kw)
    rank, world = dist.get_rank(), dist.get_world_size()
else:
    rank, world = 0, 1
local = int(os.environ.get("LOCAL_RANK", 0))
device = torch.device(f"cuda:{local}") if CUDA else torch.device("cpu")
if CUDA:
    torch.cuda.set_device(device)
AMP = bool(args.amp) and CUDA
torch.manual_seed(args.seed)
np.random.seed(args.seed)
torch.backends.cudnn.benchmark = True
bs = args.batch


def log(*a):
    if rank == 0:
        print(*a, flush=True)


def sync():
    if CUDA:
        torch.cuda.synchronize(device)


def all_sum(values):
    t = torch.tensor(values, dtype=torch.float64, device=device)
    if DIST:
        dist.all_reduce(t)
    return t.tolist()


def load(split, part):
    D = args.data_dir
    X = np.load(os.path.join(D, f"{split}_{args.data}.npy"), mmap_mode="r")
    n = min(len(X), args.limit) if args.limit else len(X)
    if part == "even":
        idx = np.arange(rank, n - n % world, world)
    elif part == "shard":
        idx = np.arange(rank, n, world)
    else:
        idx = np.arange(n)
    gname = os.path.join(D, f"{split}_gt_{args.data}.npy")
    gt = np.load(gname if os.path.exists(gname) else os.path.join(D, f"{split}_gt.npy"), mmap_mode="r")
    gt = np.unpackbits(gt[idx], axis=-1) * 255 if gt.shape[-1] != X.shape[2] else np.ascontiguousarray(gt[idx])
    fb = np.unpackbits(np.load(os.path.join(D, f"{split}_otsu_{args.data}.npy"))[idx], axis=-1)
    to = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)
    return to(X[idx]), to(gt), to(fb), idx


def to_input(xb):
    if args.data == "raw":
        x = xb.permute(0, 3, 1, 2)
    else:
        x = xb.unsqueeze(1).expand(-1, 3, -1, -1)
    return x.contiguous().float().div_(255)


t_load = time.time()
TR_X, TR_Y, TR_FB0, _ = load("train", "even")
VA_X, VA_Y, VA_FB0, _ = load("valid", "shard")
log(f"[{args.tag}] {world} tiến trình · mỗi GPU: {TR_X.shape[0]} ảnh train, {VA_X.shape[0]} ảnh validation · "
    f"nạp dữ liệu {time.time() - t_load:.0f}s")

net = (FANet() if args.model == "FANet" else FANetLite()).to(device)
runner = Runner(net, AMP)
params = sum(p.numel() for p in net.parameters())
flops = 0
if rank == 0:
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        net.eval()([torch.rand(1, 3, 256, 256, device=device), (torch.rand(1, 1, 256, 256, device=device) > 0.5).float()])
    flops = fc.get_total_flops()
    net.train()
if DIST:
    model = DDP(runner, device_ids=[local] if CUDA else None, find_unused_parameters=(args.model == "FANet"),
                gradient_as_bucket_view=True)
else:
    model = runner
log(f"[{args.tag}] {args.model}: {params / 1e6:.2f}M tham số · {flops / 2e9:.2f} GMac/ảnh · batch {bs}/GPU × {world} GPU = {bs * world}")

optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, "min", patience=args.lr_patience)
scaler = torch.amp.GradScaler("cuda", enabled=AMP)
loss_fn = DiceBCELoss()
ckpt = os.path.join(args.out, f"{args.tag}.pth")


def train_epoch(X, GT, FB):
    model.train()
    new_fb = torch.empty_like(FB)
    tot = torch.zeros((), device=device)
    for s in range(0, X.shape[0], bs):
        x = to_input(X[s:s + bs])
        y = GT[s:s + bs].unsqueeze(1).float().div_(255)
        m = FB[s:s + bs].unsqueeze(1).float()
        out = model(x, m)
        loss = loss_fn(out.float(), y)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        new_fb[s:s + bs] = (out.detach() > 0).squeeze(1).to(torch.uint8)
        tot += loss.detach() * x.shape[0]
    return tot.item(), X.shape[0], new_fb


@torch.no_grad()
def eval_epoch(X, GT, FB):
    runner.eval()
    new_fb = torch.empty_like(FB)
    tot, dsum, inter, total = 0.0, 0.0, 0.0, 0.0
    for s in range(0, X.shape[0], bs * 2):
        x = to_input(X[s:s + bs * 2])
        y = GT[s:s + bs * 2].unsqueeze(1).float().div_(255)
        m = FB[s:s + bs * 2].unsqueeze(1).float()
        out = runner(x, m)
        tot += loss_fn(out.float(), y).item() * x.shape[0]
        p = (out > 0).squeeze(1)
        new_fb[s:s + bs * 2] = p.to(torch.uint8)
        g = GT[s:s + bs * 2] > 127
        i_ = (p & g).flatten(1).sum(1).float()
        t_ = p.flatten(1).sum(1).float() + g.flatten(1).sum(1).float()
        dsum += ((2 * i_ + 1e-15) / (t_ + 1e-15)).sum().item()
        inter += i_.sum().item()
        total += t_.sum().item()
    return tot, X.shape[0], new_fb, dsum, inter, total


fb_tr, fb_va = TR_FB0.clone(), VA_FB0.clone()
best, best_epoch, bad = float("inf"), 0, 0
H = {k: [] for k in ["train_loss", "valid_loss", "valid_dice", "valid_dice_pooled", "lr", "sec", "train_sec", "img_per_sec", "improved"]}
stop_reason = "đủ số epoch"
t_train = time.time()
for epoch in range(1, args.epochs + 1):
    sync()
    t0 = time.time()
    tl_sum, tl_n, new_tr = train_epoch(TR_X, TR_Y, fb_tr)
    sync()
    t_tr = time.time() - t0
    vl_sum, vl_n, new_va, dsum, inter, total = eval_epoch(VA_X, VA_Y, fb_va)
    sync()
    sec = time.time() - t0
    tl_sum, tl_n, vl_sum, vl_n, dsum, inter, total = all_sum([tl_sum, tl_n, vl_sum, vl_n, dsum, inter, total])
    tl, vl = tl_sum / tl_n, vl_sum / vl_n
    if not (np.isfinite(tl) and np.isfinite(vl)):
        raise RuntimeError(f"loss không hợp lệ ở epoch {epoch}")
    lr_now = optimizer.param_groups[0]["lr"]
    scheduler.step(vl)
    improved = vl < best
    if improved:
        best, best_epoch, bad = vl, epoch, 0
        fb_tr, fb_va = new_tr, new_va
        if rank == 0:
            torch.save(net.state_dict(), ckpt)
    else:
        bad += 1
    for k, v in [("train_loss", tl), ("valid_loss", vl), ("valid_dice", dsum / vl_n), ("valid_dice_pooled", 2 * inter / max(total, 1)),
                 ("lr", lr_now), ("sec", sec), ("train_sec", t_tr), ("img_per_sec", tl_n / t_tr), ("improved", improved)]:
        H[k].append(v)
    log(f"[{args.tag}] Epoch {epoch:02} | {sec / 60:5.2f} phút ({tl_n / t_tr:5.0f} ảnh/s) | lr {lr_now:.0e} | train loss {tl:.4f} | "
        f"val loss {vl:.4f} | val Dice từng ảnh {dsum / vl_n:.4f} · gộp {2 * inter / max(total, 1):.4f}"
        + (" | lưu checkpoint + cập nhật mask" if improved else f" | không cải thiện {bad}/{args.es_patience}"))
    stop = 0
    if bad >= args.es_patience:
        stop, stop_reason = 1, f"dừng sớm: val loss không giảm {bad} epoch liên tiếp"
    elif args.deadline and time.time() + sec * 1.2 + 300 > args.deadline:
        stop, stop_reason = 1, "dừng vì sắp hết thời gian của phiên Kaggle"
    flag = torch.tensor([stop], device=device)
    if DIST:
        dist.broadcast(flag, 0)
    if flag.item():
        if rank != 0:
            stop_reason = "theo GPU 0"
        break
train_min = (time.time() - t_train) / 60
log(f"[{args.tag}] {stop_reason} · epoch tốt nhất {best_epoch} · tổng thời gian train {train_min:.1f} phút")

if DIST:
    dist.barrier()
    dist.destroy_process_group()
if rank != 0:
    sys.exit(0)

del TR_X, TR_Y, fb_tr, new_tr
if CUDA:
    torch.cuda.empty_cache()
TE_X, TE_Y, TE_FB, _ = load("test", "all")
net.load_state_dict(torch.load(ckpt, map_location=device))
runner.eval()
g = (TE_Y > 127).flatten(1)
fb = TE_FB.clone()
iters, keep = [], {}
with torch.no_grad():
    for it in range(1, args.num_iter + 1):
        preds, probs, t_inf = [], [], 0.0
        for s in range(0, TE_X.shape[0], 16):
            x = to_input(TE_X[s:s + 16])
            m = fb[s:s + 16].unsqueeze(1).float()
            sync()
            t0 = time.time()
            out = runner(x, m)
            sync()
            t_inf += time.time() - t0
            preds.append((out > 0).squeeze(1).to(torch.uint8))
            probs.append((torch.sigmoid(out.float()) * 255).round().squeeze(1).to(torch.uint8))
        fb = torch.cat(preds)
        p = fb.bool().flatten(1)
        tp, fp = (p & g).sum(1), (p & ~g).sum(1)
        fn, tn = (~p & g).sum(1), (~p & ~g).sum(1)
        conf = torch.stack([tp, fp, fn, tn], 1).cpu().numpy().astype(int)
        e = 1e-15
        tp_, fp_, fn_ = conf[:, 0], conf[:, 1], conf[:, 2]
        iters.append(dict(iteration=it, ms_per_image=t_inf / TE_X.shape[0] * 1000,
                          dice=float(np.mean((2 * tp_ + e) / (2 * tp_ + fp_ + fn_ + e))),
                          pooled_dice=float(2 * tp_.sum() / (2 * tp_.sum() + fp_.sum() + fn_.sum())),
                          confusion=conf.tolist()))
        if it in (1, args.num_iter):
            keep[it] = (fb.cpu().numpy(), torch.cat(probs).cpu().numpy())
        log(f"[{args.tag}] test vòng {it:2d}: Dice từng ảnh {iters[-1]['dice']:.4f} · gộp {iters[-1]['pooled_dice']:.4f}")

np.savez_compressed(os.path.join(args.out, f"{args.tag}_preds.npz"),
                    pred_first=np.packbits(keep[1][0].astype(bool), axis=-1), prob_first=keep[1][1],
                    pred_last=np.packbits(keep[args.num_iter][0].astype(bool), axis=-1), prob_last=keep[args.num_iter][1])
res = dict(tag=args.tag, model=args.model, data=args.data, world=world, batch_per_gpu=bs, lr=args.lr, amp=AMP,
           params=params, gmac=flops / 2e9, epochs_run=len(H["sec"]), best_epoch=best_epoch, stop_reason=stop_reason,
           train_min=train_min, history=H, test=iters)
with open(os.path.join(args.out, f"{args.tag}.json"), "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False)
log(f"[{args.tag}] xong · lưu {args.tag}.json và {args.tag}_preds.npz")
