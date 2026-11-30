"""Point every Add node at our custom domain."""

import argparse

import onnx

from domain import DOMAIN, ensure_domain


def replace_add(model):
    ensure_domain(model)
    count = 0
    for node in model.graph.node:
        if node.op_type == "Add":
            node.domain = DOMAIN
            count += 1
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input_model")
    parser.add_argument("output_model")
    args = parser.parse_args()

    model = onnx.load(args.input_model)
    n = replace_add(model)
    onnx.save(model, args.output_model)
    print("replaced", n, "Add nodes")
