# Run the vLLM 0.32 operator comparisons on MetaX C550

This procedure targets the Ubuntu 24.04 generic image
`vllm0.32.0-generic-13.3:2.3.0-0.5.0.dev0_g814b6d3.d20261117`
(image ID prefix `dd99b5000247`). It replaces CUDA wheels in the active Python
environment. Start a dedicated container for these comparisons.

## Provide the system runtime

Expose the C550 DRM devices and `/dev/mxcd` to the container, mount the matching
host driver at `/opt/mxdriver`, and provide the complete MACA SDK 3.9.1.6
at `/opt/maca`. The SDK supplies MPI (`libmpi.so.40`), the compiler and
`libmxomp.so`. Install the Ubuntu image codecs inside the container:

```sh
apt-get update
apt-get install -y libjpeg-turbo8 libpng16-16t64
```

Activate the image environment and set the following variables in each shell
used for installation or testing, from the FlagGems-vllm checkout:

```sh
source /flagos/bin/activate
source tools/metax/c550_env.sh
```

The environment script removes the image's compiler directories from
`PYTHONPATH` so imports select the installed MetaX Triton.
The autoload setting avoids loading the generic image's CUDA FlagCX extension.
When rebuilding the vllm-metax plugin from source, point `CUDA_HOME` and
`CUDA_PATH` at the MACA cu-bridge CUDA directory containing `bin/nvcc`
(the validation environment used `/root/cu-bridge/CUDA_DIR`).

## Install and verify

Run the installer against the image's original `vllm==0.32.0+flagos` package.
Pass a FlagGems checkout containing `flagos-ai/FlagGems#10654`. The installer
checks the installed vLLM version before and after resolving the extras.

```sh
bash tools/metax/install_c550_benchmark_deps.sh /path/to/FlagGems
python - <<'PY'
import torch
import triton
import torchaudio
import torchvision
from vllm.models.glm5next.common.attention import _fused_indexer_weight_scale

print(torch.cuda.get_device_name(), torch.ones(1, device="cuda").item())
PY
```

The image already provides compatible xgrammar, Starlette and huggingface-hub
for its Transformers 5.19.0 and Tokenizers 0.23.3. The MetaX benchmark extra
installs the native reference providers including DeepGEMM, mctlassEx, FlashMLA
and FlashAttention.

### TileLang compatibility

The image pins `tilelang==0.1.12+flagos` and vllm-metax pins
`tilelang==0.1.12+maca`. These requirements are mutually exclusive. The
installer explicitly retains the image build for this benchmark run.
`uv pip check` will still report the plugin's conflicting pin. Workloads
that rely on MetaX-specific TileLang kernels require separate validation.

## Coverage

With the matched runtime, 11 of the 16 representative operator cases passed.
W4A16 Marlin and the dense and sparse W8A8 MLA tests skipped on backend guards.
The regular FlashMLA interface is present in the FlagOS wheel, but its native
extension links against NVIDIA's `libcuda.so.1`. In a separate dense-decode
probe the MetaX flash_mla reference ran; the candidate then requested
184 KiB of shared memory against the C550 limit of 64 KiB. W8A16 Marlin reached an NVIDIA-only dispatch
and failed. The einsum case here is the INT8 implementation from PR #857;
the separate FP8 einsum test requires Hopper.

The default GDN and MM cases ran without the optional PLA extensions or Triton
TLE. Testing the alternative PLA reference requires a matching native build
providing `pla.decode._C` and `pla.prefill.flashqla._C`. DeepEP additionally
needs the RDMA library `libmlx5.so.1` when testing its communication path.
