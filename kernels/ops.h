#pragma once

namespace Ort {
struct CustomOpDomain;
}

void RegisterAdd(Ort::CustomOpDomain& domain);
void RegisterMatMul(Ort::CustomOpDomain& domain);
