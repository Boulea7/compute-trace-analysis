"""ResNet training on CIFAR-10 images; DDP when started by torchrun."""

import common
import torch
import torchvision
from torch import nn

p = common.parser()
p.add_argument("--arch", default="resnet18")
p.add_argument("--size", type=int, default=64)
args = p.parse_args()
rank, world, device = common.ddp()

torch.manual_seed(0)
data = torchvision.datasets.CIFAR10(args.data, train=True, download=False)
n = args.batch * args.steps * world
images = torch.from_numpy(data.data[:n]).permute(0, 3, 1, 2).float().div(255)
labels = torch.tensor(data.targets[:n])
model = getattr(torchvision.models, args.arch)(num_classes=10).to(device)
if world > 1:
    model = nn.parallel.DistributedDataParallel(
        model, device_ids=[device.index] if device.type == "cuda" else None
    )
opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)


def one_step(i):
    lo = (i * world + rank) * args.batch
    x = images[lo : lo + args.batch].to(device)
    x = nn.functional.interpolate(x, size=args.size, mode="bilinear")
    y = labels[lo : lo + args.batch].to(device)
    opt.zero_grad()
    loss = nn.functional.cross_entropy(model(x), y)
    loss.backward()
    opt.step()


common.run_steps(args, one_step)
common.finish(args)
