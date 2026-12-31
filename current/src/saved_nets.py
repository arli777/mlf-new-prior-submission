"""g(x) = log p(x | y) + const of a network saved by train_bag.py, train_cnn.py or finetune.py (used by predict.py and teacher_views.py)."""
import ast
import torch
import torch.nn.functional as F
from nets import ResNet18, SmallResNet, plain_net


def network_logits(run, images):
    """g(x) of one saved network, with the test-time views it was selected with."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(f"{run}/model.pt", map_location="cpu", weights_only=False)
    x = ((torch.tensor(images, dtype=torch.float32) / 255 - ck["mean"]) / ck["std"]).unsqueeze(1)
    if "states" in ck:  # a train_bag.py run: the mean of its networks, original view only
        total = 0
        for st in ck["states"]:
            net = plain_net(ck["arch"], ck["width"]).to(dev)
            net.load_state_dict({k: v.float() if v.dtype.is_floating_point else v for k, v in st.items()})
            net.eval()
            with torch.no_grad():
                total = total + torch.cat([F.log_softmax(net(x[i:i + 4096].to(dev)), 1).cpu() for i in range(0, len(x), 4096)])
        return (total / len(ck["states"])).numpy()
    a = ast.literal_eval(open(f"{run}/args.json").read())
    tuned = "base" in a  # a finetune.py run: its architecture is described by its base
    b = ast.literal_eval(open(f"{a['base']}/args.json").read()) if tuned else a
    if a.get("pos_head") or b.get("orient_heads"):
        raise SystemExit(f"{run}: head type not supported here")
    coord = bool(b.get("coord"))
    model = (SmallResNet(b.get("width", 64)) if b.get("arch", "small") == "small"
             else ResNet18(8, 3 if coord else 1, width=b.get("width", 64)))
    model.load_state_dict(ck["state_dict"])
    model = model.to(dev).to(memory_format=torch.channels_last).eval()
    views = ck.get("views") or [(k, fl) for k in range(4) for fl in (False, True)]  # invariant base: 8 rotations/mirrors
    xy = torch.stack(torch.meshgrid(torch.linspace(-1, 1, 28), torch.linspace(-1, 1, 28), indexing="ij"))[None].to(dev)
    out = []
    with torch.no_grad():
        for i in range(0, len(x), 2048):
            xb = x[i:i + 2048].to(dev)
            if coord:
                xb = torch.cat([xb, xy.expand(len(xb), -1, -1, -1)], 1)
            acc = 0
            # finetune.py predicted in half precision, train_cnn.py in full precision
            with torch.autocast(dev.type, dtype=torch.float16, enabled=tuned and dev.type == "cuda"):
                for k, fl in views:
                    v = torch.rot90(xb, k, (2, 3))
                    acc = acc + F.log_softmax(model(torch.flip(v, (3,)) if fl else v).float(), 1)
            out.append((acc / len(views)).float().cpu())
    return torch.cat(out).numpy()
