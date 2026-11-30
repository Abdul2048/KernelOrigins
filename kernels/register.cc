// ONNX Runtime loads this DLL and calls RegisterCustomOps.

#define ORT_API_MANUAL_INIT
#include "onnxruntime_cxx_api.h"
#undef ORT_API_MANUAL_INIT

#include "ops.h"

#include <vector>

// Domains must stay alive for the whole process.
static std::vector<Ort::CustomOpDomain> g_domains;

extern "C" {

#ifdef _WIN32
__declspec(dllexport)
#endif
OrtStatus* ORT_API_CALL RegisterCustomOps(OrtSessionOptions* options, const OrtApiBase* api_base) {
  Ort::InitApi(api_base->GetApi(ORT_API_VERSION));

  Ort::CustomOpDomain domain{"com.kernelorigins"};
  RegisterAdd(domain);
  RegisterMatMul(domain);

  Ort::UnownedSessionOptions{options}.Add(domain);
  g_domains.push_back(std::move(domain));
  return nullptr;
}

}  // extern "C"
