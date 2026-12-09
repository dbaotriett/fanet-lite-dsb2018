import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch

GOC = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(GOC, "results", "tien_xu_ly", "data")
CKPT = os.path.join(GOC, "results", "fanet_lite_tien_xu_ly", "runs", "lite_prep.pth")
sys.path.insert(0, os.path.join(GOC, "src"))
from fanet_lite_model import FANetLite, Runner

SIZE = 256
CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def to_gray(img):
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def otsu(gray):
    _, th = cv2.threshold(cv2.GaussianBlur(gray, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return th > 127


def is_color(img):
    if img.ndim == 2:
        return False
    i16 = img.astype(np.int16)
    return float(np.abs(i16[..., 0] - i16[..., 1]).mean() + np.abs(i16[..., 1] - i16[..., 2]).mean()) >= 1.0


def needs_invert(img):
    return is_color(img) or otsu(to_gray(img)).mean() > 0.5


def stretch(gray, lo=1, hi=99.8):
    a, b = np.percentile(gray, (lo, hi))
    return np.clip((gray.astype(np.float32) - a) * 255.0 / max(b - a, 1.0), 0, 255).astype(np.uint8)


def preprocess(img):
    inv = needs_invert(img)
    g = to_gray(cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA))
    if inv:
        g = 255 - g
    return CLAHE.apply(stretch(g)), inv


def load_model():
    net = FANetLite()
    net.load_state_dict(torch.load(CKPT, map_location="cpu"))
    return Runner(net, False).eval()


@torch.no_grad()
def predict(run, prep, m, n_iter=1):
    x = torch.from_numpy(np.array(prep)).float().div(255)[None, None].expand(-1, 3, -1, -1).contiguous()
    mask = torch.from_numpy(m.astype(np.float32))[None, None]
    for _ in range(max(n_iter, 1)):
        mask = (run(x, mask) > 0).float()
    return mask[0, 0].numpy() > 0


def dice(p, g):
    return 2 * (p & g).sum() / max(p.sum() + g.sum(), 1)


def dem_nhan(mask):
    n, _ = cv2.connectedComponents(mask.astype(np.uint8))
    return n - 1


NHOM = {"huynhquang": "Huỳnh quang (nền tối)", "nhuom": "Nhuộm màu (nền sáng)",
        "brightfield": "Brightfield xám (nền sáng)", "daydac": "Ảnh màu nền tối"}


def main():
    ap = argparse.ArgumentParser(description="Demo FANet-Lite")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--index", type=int, help="số thứ tự ảnh trong tập kiểm tra (0–133)")
    g.add_argument("--random", action="store_true", help="chọn ngẫu nhiên 1 ảnh kiểm tra")
    g.add_argument("--type", choices=list(NHOM), help="chọn ngẫu nhiên 1 ảnh kiểm tra của nhóm này")
    g.add_argument("--image", help="đường dẫn ảnh bất kỳ")
    ap.add_argument("--iter", type=int, default=1, help="số vòng phản hồi (mặc định 1)")
    ap.add_argument("--save", help="lưu hình ra file thay vì mở cửa sổ")
    a = ap.parse_args()

    gt, ten = None, ""
    if a.image:
        img = cv2.imread(a.image, cv2.IMREAD_COLOR)
        if img is None:
            sys.exit(f"Không đọc được ảnh: {a.image}")
        show = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        prep, inv = preprocess(img)
        ten = f"{os.path.basename(a.image)} · {img.shape[1]}×{img.shape[0]} · {'có' if inv else 'không'} đảo màu"
    else:
        types = json.load(open(os.path.join(DATA, "meta.json"), encoding="utf-8"))["splits"]["test"]["types"]
        rng = np.random.default_rng()
        if a.type:
            k = int(rng.choice([i for i, t in enumerate(types) if t == NHOM[a.type]]))
        elif a.index is not None:
            k = a.index
        else:
            k = int(rng.integers(len(types)))
        show = np.load(os.path.join(DATA, "test_raw.npy"), mmap_mode="r")[k]
        prep = np.load(os.path.join(DATA, "test_prep.npy"), mmap_mode="r")[k]
        gt = np.load(os.path.join(DATA, "test_gt.npy"), mmap_mode="r")[k] > 127
        ten = f"ảnh kiểm tra số {k} · {types[k]}"

    m = otsu(prep)
    run = load_model()
    t0 = time.time()
    pred = predict(run, prep, m, a.iter)
    ms = (time.time() - t0) * 1000

    print(ten)
    print(f"FANet-Lite: {dem_nhan(pred)} nhân, {ms:.0f} ms trên CPU ({a.iter} vòng)")
    if gt is not None:
        print(f"Dice: Otsu {dice(m, gt):.3f} · FANet-Lite {dice(pred, gt):.3f} · nhãn có {dem_nhan(gt)} vùng nhân")

    import matplotlib
    if a.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rgb = cv2.cvtColor(np.ascontiguousarray(show), cv2.COLOR_BGR2RGB)
    over = rgb.copy()
    cs, _ = cv2.findContours(pred.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(over, cs, -1, (0, 255, 0), 1)
    panels = [(rgb, "① Ảnh vào"), (prep, "② Sau tiền xử lý"),
              (m, "③ Mask gợi ý Otsu" + (f" · Dice {dice(m, gt):.2f}" if gt is not None else "")),
              (pred, "④ FANet-Lite" + (f" · Dice {dice(pred, gt):.2f}" if gt is not None else "")),
              (over, f"⑤ Viền nhân · {dem_nhan(pred)} nhân")]
    if gt is not None:
        panels.append((gt, "Nhãn (để so sánh)"))
    fig, ax = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.8))
    for axi, (im, t) in zip(ax, panels):
        axi.imshow(im, cmap="gray")
        axi.set_title(t, fontsize=11)
        axi.axis("off")
    fig.suptitle(ten, fontsize=12)
    plt.tight_layout()
    if a.save:
        plt.savefig(a.save, dpi=120)
        print("Đã lưu", a.save)
    else:
        plt.show()


if __name__ == "__main__":
    main()
