import torch, time
import vllm, vllm._rocm_C
from vllm.model_executor.kernels.linear.scaled_mm.gfx906_fp8 import (
    _device_lut, _fp8_emu_mm_block_w8a16_impl)
lut=_device_lut(torch.float8_e4m3fn, torch.device("cuda"))
def bench(fn,it=100,w=20):
    for _ in range(w): fn()
    torch.cuda.synchronize()
    s=torch.cuda.Event(True);e=torch.cuda.Event(True);s.record()
    for _ in range(it): fn()
    e.record();torch.cuda.synchronize();return s.elapsed_time(e)/it
bn=bk=128
for label,N,K in (("gate_up",8704,5120),("qkv",2048,5120),("down",1280,4352),("o_proj",1280,1536)):
    nkb=K//bk
    w=torch.randint(0,126,(N,K),device="cuda",dtype=torch.uint8).view(torch.float8_e4m3fn)
    ws=(torch.rand(N//bn,nkb,device="cuda")*0.02+1e-3).float()
    a=(torch.randn(32,K,device="cuda")*0.5).to(torch.float16)
    # 4 x MS8 back-to-back (what SPLIT_MAX_M=32 would launch)
    def split4():
        parts=[torch.ops._rocm_C.fp8_emu_gemm_block_w8a16(
            a[s:s+8], w, ws, lut, None, torch.float16, 256, 0, bn, bk) for s in range(0,32,8)]
        return torch.cat(parts, dim=0)
    def tiled():
        return torch.ops._rocm_C.fp8_emu_gemm_block_w8a16(a, w, ws, lut, None, torch.float16, 256, 0, bn, bk)
    ms_split=bench(split4); ms_tiled=bench(tiled)
    print(f'{label:9s} N={N:<5d} K={K:<5d} M=32  split4xMS8 {ms_split:.4f} ms  tiled {ms_tiled:.4f} ms  split/tiled {ms_tiled/ms_split:.3f}x')
