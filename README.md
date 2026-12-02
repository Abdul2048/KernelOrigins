# KernelOrigins

Write simple CPU kernels, swap them into an ONNX model, and run bert-tiny.

- Each kernel is one C++ file (`Add`, `MatMul`)
- Each rewrite is one short Python script
- Domain name: `com.kernelorigins`

## Folders

```text
kernels/   C++ ops + register.cc
passes/    Python scripts that change node.domain
example/   bert-tiny model + run scripts
```

## Build the DLL

```text
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
```

Headers live in `third_party/onnxruntime/include` (ONNX Runtime 1.25).

## Download the model

ONNX weights are not in the repo.

```text
python example/download_models.py
```

That writes `example/models/bert_tiny_static.onnx` (batch 1, sequence 128).

## Rewrite and run

```text
python passes/apply.py example/models/bert_tiny_static.onnx example/models/bert_tiny_custom.onnx
python example/run_custom.py
```

`run_custom.py` prints the max difference vs the original model. Around `1e-3` or less is OK.

## Kernel tests

```text
python tests/test_add.py
python tests/test_matmul.py
```

Each test builds a tiny 1-node ONNX graph, runs our DLL, and compares to NumPy.
