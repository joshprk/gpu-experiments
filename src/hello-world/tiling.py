import torch as t
from torch.profiler import ProfilerActivity
import triton
import triton.language as tl


@triton.jit
def matmul_tiled(
    a_ptr: t.Tensor,
    b_ptr: t.Tensor,
    c_ptr: t.Tensor,
) -> None:
    pass

@triton.jit
def matmul_naive(
    a_ptr: t.Tensor,
    b_ptr: t.Tensor,
    c_ptr: t.Tensor,
    M: int,
    N: int,
    K: int,
    stride_am: int,
    stride_ak: int,
    stride_bk: int,
    stride_bn: int,
    stride_cm: int,
    stride_cn: int,
) -> None:
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    acc = 0.0

    a_ptr_k = a_ptr + pid_m * stride_am + K * stride_ak
    b_ptr_k = b_ptr + pid_n * stride_bn + K * stride_bk

    a_val = tl.load(a_ptr_k)
    b_val = tl.load(b_ptr_k)

    acc += a_val * b_val

    c_ptr_ij = c_ptr + pid_m * stride_cm + pid_n * stride_cn

    tl.store(c_ptr_ij, acc)


if __name__ == "__main__":
    device = t.device("cuda" if t.cuda.is_available() else "cpu")

    SHAPE = (1024, 1024)
    A = t.rand(SHAPE).to(device)
    B = t.rand(SHAPE).to(device)
    C = t.empty(SHAPE).to(device)

    M, K = A.shape
    _, N = B.shape

    stride_am, stride_ak = A.stride()
    stride_bk, stride_bn = B.stride()
    stride_cm, stride_cn = C.stride()

    with t.profiler.profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
        with_stack=True,
    ) as prof:
        with t.profiler.record_function("torch.matmul"):
            _ = t.matmul(A, B, out=C)

        prof.step()

        with t.profiler.record_function("matmul_naive"):
            matmul_naive[(M, N)](
                A,
                B,
                C,
                M,
                N,
                K,
                stride_am,
                stride_ak,
                stride_bk,
                stride_bn,
                stride_cm,
                stride_cn,
            )

        prof.step()

    # prof.export_chrome_trace("trace.json")
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=20))
