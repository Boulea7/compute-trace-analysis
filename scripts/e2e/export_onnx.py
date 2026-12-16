"""Exports ResNet-50 (random weights, static batch 8) to ONNX for trtexec.

usage: python export_onnx.py <out.onnx> [--fp16]
"""

import sys

import torch
import torchvision

model = torchvision.models.resnet50().eval()
example = torch.randn(8, 3, 224, 224)
if "--fp16" in sys.argv[2:]:
    model, example = model.half().cuda(), example.half().cuda()
torch.onnx.export(
    model,
    example,
    sys.argv[1],
    input_names=["x"],
    output_names=["y"],
    opset_version=17,
    dynamo=False,
)
