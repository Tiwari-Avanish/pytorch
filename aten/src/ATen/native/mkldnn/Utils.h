#pragma once

#include <ATen/Config.h>
#include <ATen/core/List.h>
#include <ATen/core/Tensor.h>
#include <c10/util/ArrayRef.h>
#include <c10/util/strides.h>
#include <unordered_map>
#if !defined(__s390x__) && !defined(__powerpc__)
#include <cpuinfo.h>
#endif
#if defined(__powerpc64__) || defined(__PPC64__)
#include <sys/auxv.h>
#endif
#include <vector>

#if AT_MKLDNN_ENABLED()
#include <ideep/tensor.hpp>
#endif // AT_MKLDNN_ENABLED()

namespace at { namespace native {

std::tuple<Tensor, Tensor, Tensor> mkldnn_layer_norm_last_index_weight_bias_f32(
    const Tensor& input,
    IntArrayRef normalized_shape, const Tensor& weight, const Tensor& bias,
    double eps, bool inplace = false);

std::vector<int64_t> pool_output_sizes(
    IntArrayRef input_size,
    IntArrayRef kernel_size,
    IntArrayRef stride,
    IntArrayRef padding_l,
    IntArrayRef padding_r,
    IntArrayRef dilation,
    bool ceil_mode);

void check_mkldnn_binary_fusion_inputs(
    const Tensor& input,
    const Tensor& other,
    const Tensor& weight,
    const Tensor& bias);

inline std::vector<int64_t> padding_r(
    IntArrayRef padding, IntArrayRef output_padding)
{
  // ConvTranspose padding adjustment
  //
  // PyTorch uses padding/output_padding:
  //   osize = (isize - 1) * stride - 2 * padding + dilation * (kernel_size - 1) + output_padding + 1
  //
  // MKLDNN uses padding_l/padding_r:
  //   osize = (isize - 1) * stride - padding_l - padding_r + dilation * (kernel_size - 1) + 1
  //
  // So: padding_l = padding, padding_r = padding - output_padding
  //
  auto dim = padding.size();
  std::vector<int64_t> pad_r(dim);
  for (const auto d : c10::irange(dim)) {
    pad_r[d] = padding[d] - output_padding[d];
  }
  return pad_r;
}

// Make sure input has default contiguous strides if it's contiguous tensors for better performance.
// For example, for tensor of size = [1, 1280], stride = [0, 1], we'll convert it to size = [1, 1280], stride = [1280, 1]
// before calling oneDNN for better performance.
inline Tensor may_convert_to_default_contiguous_strides(const Tensor& input) {
  auto input_size = input.sizes().vec();
  auto input_stride = input.strides().vec();
  auto input_default_contiguous_strides = c10::contiguous_strides(input_size);
  if (input.is_contiguous() && input_stride != c10::IntArrayRef(input_default_contiguous_strides)) {
     return input.as_strided(input_size, input_default_contiguous_strides);
  }
  return input;
}

#if AT_MKLDNN_ENABLED()

using AttrFunction = std::function<ideep::attr_t(
    torch::List<std::optional<at::Scalar>>,
    std::optional<std::string_view>)>;

const std::unordered_map<std::string_view, AttrFunction>& fusion_unary_attr_map();

const std::unordered_map<std::string_view, ideep::algorithm>& fusion_unary_alg_map();

const std::unordered_map<std::string_view, ideep::algorithm>& fusion_binary_alg_map();

#endif // AT_MKLDNN_ENABLED()
}

#if defined(__aarch64__)
inline bool mkldnn_bf16_device_check_arm() {
  return cpuinfo_initialize() && cpuinfo_has_arm_bf16();
}

inline bool mkldnn_fp16_device_check_arm() {
  return cpuinfo_initialize() && cpuinfo_has_arm_neon_fp16();
}

inline bool is_arm_neoverse() {
  return (cpuinfo_initialize() && cpuinfo_get_uarchs_count() == 1 &&
          (cpuinfo_get_uarch(0)->uarch == cpuinfo_uarch_neoverse_v1 ||
           cpuinfo_get_uarch(0)->uarch == cpuinfo_uarch_neoverse_v2 ||
           cpuinfo_get_uarch(0)->uarch == cpuinfo_uarch_neoverse_n1 ||
           cpuinfo_get_uarch(0)->uarch == cpuinfo_uarch_neoverse_n2));
}
#else
constexpr bool mkldnn_bf16_device_check_arm() {
  return false;
}

inline bool mkldnn_fp16_device_check_arm() {
  return false;
}

constexpr bool is_arm_neoverse() {
  return false;
}
#endif

#if AT_MKLDNN_ENABLED()
inline bool mkldnn_bf16_device_check() {
#if defined(__x86_64__) || (defined(_M_X64) && !defined(_M_ARM64EC))
  // Use ideep to check bf16 on X64 as cpuinfo has no avx_ne_convert check.
  return ideep::has_bf16_type_support();
#elif defined(__powerpc64__) || defined(__PPC64__)
  // POWER10+ has native BF16 via the MMA outer-product unit (xvbf16ger2pp).
  //
  // WHY NOT ideep::has_bf16_type_support()?
  //   That function checks dnnl::get_effective_cpu_isa() against x86 ISA
  //   levels (avx2_vnni_2, avx512_core, ...).  On PPC64, get_effective_cpu_isa()
  //   returns dnnl_cpu_isa_default (no x86 enum entries exist), so the check
  //   always returns false — even on POWER10 with full MMA support.
  //
  // CORRECT CHECK: _ARCH_PWR10 is defined by GCC/Clang when compiled with
  //   -mcpu=power10 or -mcpu=power11 (cumulative macros; _ARCH_PWR10 is set
  //   for any target >= POWER10).  This is the same macro used by oneDNN's
  //   own ppc64::detect_compile_time_isa() in cpu_isa_traits.cpp.
  //   __MMA__ is kept as fallback for compilers that set the feature macro
  //   but not the architecture macro (GCC < 11).
#if defined(_ARCH_PWR10) || defined(__MMA__)
  return true;
#else
 // ATen translation units are not always built with -mcpu=power10 (the
  // compile line for these files carries no -mcpu), so the macros above can
  // be undefined even on a POWER10 host.  oneDNN itself is built with
  // -mcpu=native and does use MMA, so ask the kernel at run time instead.
  // AT_HWCAP2 bits (Linux asm/cputable.h): ARCH_3_1 = POWER10 ISA, MMA.
  static const bool has_power10_mma = [] {
#ifndef PPC_FEATURE2_ARCH_3_1
#define PPC_FEATURE2_ARCH_3_1 0x00040000
#endif
#ifndef PPC_FEATURE2_MMA
#define PPC_FEATURE2_MMA 0x00020000
#endif
    const unsigned long hwcap2 = getauxval(AT_HWCAP2);
    return (hwcap2 & PPC_FEATURE2_ARCH_3_1) && (hwcap2 & PPC_FEATURE2_MMA);
  }();
  return has_power10_mma;

#endif
#else
  return mkldnn_bf16_device_check_arm();
#endif
}

inline bool mkldnn_fp16_device_check() {
#if defined(__x86_64__) || (defined(_M_X64) && !defined(_M_ARM64EC))
  return ideep::has_fp16_type_support();
#else
  return mkldnn_fp16_device_check_arm();
#endif
}

#else
inline bool mkldnn_bf16_device_check() {
  return false;
}
inline bool mkldnn_fp16_device_check() {
  return false;
}
#endif

inline void mkldnn_check_low_precision(ScalarType input_t, std::string name) {
  if (input_t == ScalarType::BFloat16) {
    TORCH_CHECK(
        mkldnn_bf16_device_check(),
        name,
        ": bf16 path needs avx_ne_convert or avx512bw+avx512vl+avx512dq (x86),"
        " arm_bf16 (AArch64), or MMA / _ARCH_PWR10 (POWER10+)");
  } else if (input_t == ScalarType::Half) {
    TORCH_CHECK(
        mkldnn_fp16_device_check(),
        name,
        ": fp16 path needs avx_ne_convert or avx512_fp16 (x86),"
        " or arm_neon_fp16 (AArch64)");
  }
}

}
