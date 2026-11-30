import onnx

DOMAIN = "com.kernelorigins"


def ensure_domain(model):
    for opset in model.opset_import:
        if opset.domain == DOMAIN:
            return
    model.opset_import.append(onnx.helper.make_opsetid(DOMAIN, 1))
