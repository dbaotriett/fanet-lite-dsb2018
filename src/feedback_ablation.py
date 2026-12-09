import os, sys, time, json
import numpy as np, torch
GOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(GOC, "src"))
from fanet_lite_model import FANetLite, Runner
D = os.path.join(GOC, "results", "tien_xu_ly", "data")
R = os.path.join(GOC, "results", "fanet_lite_tien_xu_ly", "runs")
torch.set_num_threads(8)
X = torch.from_numpy(np.load(f"{D}/test_prep.npy")).float().div(255).unsqueeze(1).expand(-1, 3, -1, -1).contiguous()
G = torch.from_numpy(np.load(f"{D}/test_gt.npy") > 127)
O_prep = torch.from_numpy(np.unpackbits(np.load(f"{D}/test_otsu_prep.npy"), axis=-1)).bool()
O_raw = torch.from_numpy(np.unpackbits(np.load(f"{D}/test_otsu_raw.npy"), axis=-1)).bool() if __import__("os").path.exists(f"{D}/test_otsu_raw.npy") else None
types = np.array(json.load(open(f"{D}/meta.json", encoding="utf-8"))["splits"]["test"]["types"])
net = FANetLite(); net.load_state_dict(torch.load(f"{R}/lite_prep.pth", map_location="cpu")); net.eval()
run = Runner(net, False)

def dice(p, g):
    p, g = p.flatten(1), g.flatten(1)
    i = (p & g).sum(1).float(); t = p.sum(1).float() + g.sum(1).float()
    return ((2 * i + 1e-15) / (t + 1e-15)).numpy()

@torch.no_grad()
def predict(m):
    out = []
    for s in range(0, len(X), 16):
        out.append(run(X[s:s+16], m[s:s+16].unsqueeze(1).float()).squeeze(1) > 0)
    return torch.cat(out)

starts = {"Otsu sau tiền xử lý (như khi train)": O_prep, "Mask rỗng (toàn 0)": torch.zeros_like(G),
          "Mask đầy (toàn 1)": torch.ones_like(G), "Ground truth (gợi ý hoàn hảo)": G.clone(),
          "Mask ngẫu nhiên 50%": torch.rand(G.shape, generator=torch.Generator().manual_seed(0)) > 0.5}
if O_raw is not None: starts["Otsu ảnh gốc (gợi ý kém)"] = O_raw
res = {}
for name, m0 in starts.items():
    m, ds = m0, [float(dice(m0, G).mean())]
    for it in range(5):
        m = predict(m); d = dice(m, G); ds.append(float(d.mean()))
        if it == 0: d1 = d
    res[name] = ds
    print(f"{name:<36} Dice của gợi ý {ds[0]:.4f} | vòng 1..5: " + " ".join(f"{v:.4f}" for v in ds[1:]))
    print("      theo loại (vòng 1): " + " · ".join(f"{t.split(' (')[0]} {d1[types == t].mean():.3f}" for t in sorted(set(types))))
json.dump(res, open(os.path.join(GOC, "results", "fanet_lite_tien_xu_ly", "feedback_ablation.json"), "w", encoding="utf-8"), ensure_ascii=False)
