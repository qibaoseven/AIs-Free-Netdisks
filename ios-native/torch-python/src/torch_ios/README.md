# torch_ios — iOS 上从 Python 调用 LibTorch-Lite + Metal

PyTorch 2.8 的 iOS 构建（CMake `IOS=true` → `INTERN_BUILD_MOBILE=ON`）会**强制关闭 `BUILD_PYTHON`**，官方 `torch` Python 包也依赖 macOS/Linux 桌面特性与 `torch.backends.mps`，不能直接在 iOS 上使用。这里提供一个原生 CPython 3.15 扩展 `_torch_ios.cpython-315-iphoneos.so`，静态链入本项目的 PyTorch v2.8.0 LibTorch-Lite + Metal/MPSCNN 后端，从 Python 直接驱动 TorchScript Lite 模型。

## 安装位置

`dist/python/lib/python3.15/site-packages/torch_ios/`

- `__init__.py`
- `_torch_ios.cpython-315-iphoneos.so`（arm64 iOS 17+，68 MB，内含 libtorch_cpu/libc10/libtorch 与 Metal 内核对象）
- 运行时 Frameworks 依赖：`Metal`, `MetalPerformanceShaders`, `MetalPerformanceShadersGraph`, `Accelerate`, `Foundation`, `UIKit`, `CoreFoundation`, `QuartzCore`, `@rpath/Python.framework/Python`

## 使用

```python
import numpy as np
import torch_ios

# 默认 device="metal"：调用时把 numpy 输入搬到 Metal，输出搬回 CPU 变成 numpy
m = torch_ios.load("/path/model.ptl", device="metal")
y = m(np.random.rand(1, 3, 224, 224).astype(np.float32))
print(y.shape, y.dtype)

# 其他用法
m2 = torch_ios.load("model_cpu.ptl", device="cpu")
y = m2(x)
y = m2.run_method("forward", x)      # 指定导出方法
params = m2.named_parameters()       # {name: numpy.ndarray}
```

输入支持 numpy 数组及其它 C-contiguous buffer（float32/float64/float16/int8/uint8/int16/int32/int64/bool 等）、Python int/float/bool/str/list/tuple/dict；输出是 numpy 数组 / list / tuple / dict / Python 标量。

## 模型准备（在 PC/Mac 上）

Metal 后端需要先用 PyTorch 的 mobile optimizer 做 Metal 重写（linear/conv 等变成 `metal_prepack` 算子）：

```python
import torch
from torch.utils.mobile_optimizer import optimize_for_mobile

class M(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.relu()

scripted = torch.jit.script(M().eval())
opt = optimize_for_mobile(scripted, backend="metal")
opt._save_for_lite_interpreter("model.ptl")
```

`torch_ios.load` 始终在 CPU 上加载常量/权重，`device="metal"` 只控制每次 `forward` 时把输入（以及中间结果）搬到 Metal；输出在转换回 numpy 前自动 `.cpu()`。非 Metal 优化的模型也可用 `device="cpu"` 运行，或对受支持的算子用 `device="metal"`。

## 已验证

- **Linux 宿主测试**：用同一份 `_torch_ios.cpp` 对宿主 PyTorch 2.16 编译成 CPython 3.12 扩展，加载 `_save_for_lite_interpreter` 保存的 TorchScript Lite 模型，numpy 输入 → 推理 → numpy 输出与 PyTorch 参考结果 `allclose=True`；`run_method`、`named_parameters` 通过。
- **iOS 产物校验**：`LC_BUILD_VERSION platform ios, sdk 26.5, minos 17.0`，导出 `PyInit__torch_ios`，依赖仅系统框架 + `@rpath/Python.framework/Python`。
- **未验证**：iOS 真机/模拟器上的 Metal 推理（Linux 无法运行 iOS Mach-O）。`.so` 需随 App 签名；若用静态链接 CPython 模块方式集成，需要把本扩展重编为 builtin/static module。
