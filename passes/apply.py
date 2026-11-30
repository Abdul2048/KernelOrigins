"""Rewrite Add and MatMul to com.kernelorigins."""

import argparse

import onnx

from replace_add import replace_add
from replace_matmul import replace_matmul

parser = argparse.ArgumentParser()
parser.add_argument("input_model")
parser.add_argument("output_model")
args = parser.parse_args()

model = onnx.load(args.input_model)
n_add = replace_add(model)
n_matmul = replace_matmul(model)
onnx.save(model, args.output_model)
print("replaced", n_add, "Add,", n_matmul, "MatMul")
