// Simple float32 Add (CPU) with NumPy-style broadcasting.
// bert-tiny needs:
//   - same shape (residuals)
//   - 1D bias on the last dim
//   - scalar
//   - mask broadcast like (1,1,128,128) + (1,1,1,128)

#define ORT_API_MANUAL_INIT
#include "onnxruntime_cxx_api.h"
#undef ORT_API_MANUAL_INIT
#include "onnxruntime_lite_custom_op.h"

#include "ops.h"

#include <algorithm>
#include <vector>

// Align shapes from the right. Missing dims act like size 1.
static std::vector<int64_t> BroadcastShape(const std::vector<int64_t>& a,
                                           const std::vector<int64_t>& b) {
  size_t rank = std::max(a.size(), b.size());
  std::vector<int64_t> out(rank);
  for (size_t i = 0; i < rank; ++i) {
    int64_t da = (i + a.size() < rank) ? 1 : a[i - (rank - a.size())];
    int64_t db = (i + b.size() < rank) ? 1 : b[i - (rank - b.size())];
    if (da != db && da != 1 && db != 1) {
      ORT_CXX_API_THROW("Add: cannot broadcast shapes", ORT_INVALID_ARGUMENT);
    }
    out[i] = std::max(da, db);
  }
  return out;
}

// Convert a flat output index to an index into a broadcast input.
static int64_t BroadcastIndex(int64_t flat,
                              const std::vector<int64_t>& in_shape,
                              const std::vector<int64_t>& out_shape) {
  if (in_shape.empty()) {
    return 0;  // scalar
  }

  // strides for the input tensor
  std::vector<int64_t> stride(in_shape.size());
  int64_t s = 1;
  for (int i = (int)in_shape.size() - 1; i >= 0; --i) {
    stride[i] = s;
    s *= in_shape[i];
  }

  int64_t in_flat = 0;
  int64_t rest = flat;
  for (int axis = (int)out_shape.size() - 1; axis >= 0; --axis) {
    int64_t coord = rest % out_shape[axis];
    rest /= out_shape[axis];

    int in_axis = axis - ((int)out_shape.size() - (int)in_shape.size());
    if (in_axis < 0) {
      continue;
    }
    if (in_shape[in_axis] != 1) {
      in_flat += coord * stride[in_axis];
    }
  }
  return in_flat;
}

void KernelAdd(const Ort::Custom::Tensor<float>& a,
               const Ort::Custom::Tensor<float>& b,
               Ort::Custom::Tensor<float>& c) {
  const auto& a_shape = a.Shape();
  const auto& b_shape = b.Shape();
  auto out_shape = BroadcastShape(a_shape, b_shape);

  float* out = c.Allocate(out_shape);
  const float* a_data = a.Data();
  const float* b_data = b.Data();
  int64_t n = c.NumberOfElement();

  // Fast path: no broadcasting needed.
  if (a_shape == out_shape && b_shape == out_shape) {
    for (int64_t i = 0; i < n; ++i) {
      out[i] = a_data[i] + b_data[i];
    }
    return;
  }

  for (int64_t i = 0; i < n; ++i) {
    out[i] = a_data[BroadcastIndex(i, a_shape, out_shape)] +
             b_data[BroadcastIndex(i, b_shape, out_shape)];
  }
}

void RegisterAdd(Ort::CustomOpDomain& domain) {
  static const std::unique_ptr<Ort::Custom::OrtLiteCustomOp> op{
      Ort::Custom::CreateLiteCustomOp("Add", "CPUExecutionProvider", KernelAdd)};
  domain.Add(op.get());
}
