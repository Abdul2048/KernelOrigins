// Simple float32 MatMul (CPU).
// Only the two shapes used by bert-tiny:
//   (batch, M, K) @ (K, N)             -> (batch, M, N)
//   (batch, heads, M, K) @ same batch  -> (batch, heads, M, N)

#define ORT_API_MANUAL_INIT
#include "onnxruntime_cxx_api.h"
#undef ORT_API_MANUAL_INIT
#include "onnxruntime_lite_custom_op.h"

#include "ops.h"

// Plain triple-loop matrix multiply: C = A @ B
static void MatMul2D(const float* a, const float* b, float* c,
                     int64_t m, int64_t k, int64_t n) {
  for (int64_t i = 0; i < m; ++i) {
    for (int64_t j = 0; j < n; ++j) {
      float sum = 0.0f;
      for (int64_t t = 0; t < k; ++t) {
        sum += a[i * k + t] * b[t * n + j];
      }
      c[i * n + j] = sum;
    }
  }
}

void KernelMatMul(const Ort::Custom::Tensor<float>& a,
                  const Ort::Custom::Tensor<float>& b,
                  Ort::Custom::Tensor<float>& c) {
  const auto& a_shape = a.Shape();
  const auto& b_shape = b.Shape();
  const float* a_data = a.Data();
  const float* b_data = b.Data();

  // Linear layer: (batch, M, K) @ (K, N)
  if (a_shape.size() == 3 && b_shape.size() == 2) {
    int64_t batch = a_shape[0];
    int64_t m = a_shape[1];
    int64_t k = a_shape[2];
    int64_t n = b_shape[1];

    float* out = c.Allocate({batch, m, n});
    for (int64_t bi = 0; bi < batch; ++bi) {
      MatMul2D(a_data + bi * m * k, b_data, out + bi * m * n, m, k, n);
    }
    return;
  }

  // Attention: (batch, heads, M, K) @ (batch, heads, K, N)
  if (a_shape.size() == 4 && b_shape.size() == 4) {
    int64_t batch = a_shape[0];
    int64_t heads = a_shape[1];
    int64_t m = a_shape[2];
    int64_t k = a_shape[3];
    int64_t n = b_shape[3];

    float* out = c.Allocate({batch, heads, m, n});
    int64_t num_mats = batch * heads;
    for (int64_t i = 0; i < num_mats; ++i) {
      MatMul2D(a_data + i * m * k, b_data + i * k * n, out + i * m * n, m, k, n);
    }
    return;
  }

  ORT_CXX_API_THROW("MatMul: unsupported shapes", ORT_INVALID_ARGUMENT);
}

void RegisterMatMul(Ort::CustomOpDomain& domain) {
  static const std::unique_ptr<Ort::Custom::OrtLiteCustomOp> op{
      Ort::Custom::CreateLiteCustomOp("MatMul", "CPUExecutionProvider", KernelMatMul)};
  domain.Add(op.get());
}
