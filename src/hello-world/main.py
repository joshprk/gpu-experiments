from typing import Literal
import torch as t
import triton
import triton.testing
from torch import Tensor
from triton import language as tl


@triton.jit
def square_kernel(
    output_ptr: tl.tensor,
    input_ptr: tl.tensor,
    input_stride: int,
    output_stride: int,
    n_cols: int,
    BLOCK_SIZE: tl.constexpr,
) -> None:
    row_idx = tl.program_id(0)
    row_start_ptr = input_ptr + row_idx * input_stride
    col_offsets = tl.arange(0, BLOCK_SIZE)
    input_ptrs = row_start_ptr + col_offsets
    row = tl.load(input_ptrs, mask=col_offsets < n_cols, other=-float("inf"))
    output = row * row
    output_row_start_ptr = output_ptr + row_idx * output_stride
    output_ptrs = output_row_start_ptr + col_offsets
    tl.store(output_ptrs, output, mask=col_offsets < n_cols)


def square(x: Tensor) -> Tensor:
    n_rows, n_cols = x.shape
    block_size = triton.next_power_of_2(n_cols)
    num_warps = 4

    if block_size >= 2048:
        n_warps = 8
    elif block_size >= 4096:
        num_warps = 16

    y = t.empty_like(x)

    square_kernel[(n_rows, )](
        y,
        x,
        x.stride(0),
        y.stride(0),
        n_cols,
        num_warps=num_warps,
        BLOCK_SIZE=block_size,
    )

    return y


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["n"],
        x_vals=[128 * i for i in range(2, 100)],
        line_arg="provider",
        line_vals=["triton"],
        line_names=["Triton"],
        styles=[("blue", "-")],
        ylabel="GB/s",
        plot_name="square() performance",
        args={"m": 4096},
    )
)
def benchmark(m: int, n: int, provider: Literal["triton"] = "triton"):
    x = t.randn(m, n, device="cuda", dtype=t.float32)
    quantiles = [0.5, 0.2, 0.8]

    ms, min_ms, max_ms = triton.testing.do_bench(lambda: square(x), quantiles=quantiles)
    gbps = lambda ms: 2 * x.nelement() * x.element_size() * 1e-9 / (ms * 1e-3)

    return gbps(ms), gbps(min_ms), gbps(max_ms)


def main() -> None:
    benchmark.run(show_plots=True, print_data=True, save_path=".")


if __name__ == "__main__":
    main()
