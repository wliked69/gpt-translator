"""Batched FP32 solves for the 64-token Qwen3.5 DeltaNet chunks on ROCm."""

from contextlib import contextmanager

import torch
from torch.autograd.function import once_differentiable
from torch.overrides import TorchFunctionMode


def _unit_lower_inverse(matrix):
    # Start with the unit diagonal. For adjacent blocks A and D and lower-left
    # block B, the joined inverse has lower-left block -inv(D) @ B @ inv(A).
    inverse = torch.ones_like(matrix[..., :, :1]).unsqueeze(-1)
    for width in (1, 2, 4, 8, 16, 32):
        block_size = width * 2
        blocks = matrix.unflatten(-2, (-1, block_size)).unflatten(-1, (-1, block_size))
        lower_left = blocks[..., width:, :, :width].diagonal(dim1=-4, dim2=-2).movedim(-1, -3)
        left, right = inverse[..., ::2, :, :], inverse[..., 1::2, :, :]
        lower = -(right @ lower_left) @ left
        top = torch.cat((left, torch.zeros_like(left)), dim=-1)
        bottom = torch.cat((lower, right), dim=-1)
        inverse = torch.cat((top, bottom), dim=-2)
    return inverse.squeeze(-3)


class _UnitLowerSolve(torch.autograd.Function):
    @staticmethod
    def forward(ctx, matrix, rhs):
        inverse = _unit_lower_inverse(matrix)
        solution = inverse @ rhs
        ctx.save_for_backward(inverse, solution)
        return solution

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        inverse, solution = ctx.saved_tensors
        grad_rhs = inverse.transpose(-1, -2) @ grad
        # Differentiate A @ X = B. The diagonal of A is fixed at one.
        grad_matrix = (-(grad_rhs @ solution.transpose(-1, -2))).tril(-1)
        return grad_matrix, grad_rhs


class RocmDeltaSolve(TorchFunctionMode):
    """Keep the Transformers DeltaNet recurrence and replace its ROCm solve."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.linalg.solve_triangular and len(args) == 2:
            matrix, rhs = args
            if (kwargs == {"upper": False, "unitriangular": True} and matrix.is_cuda
                    and matrix.dtype == torch.float32 and matrix.shape[-2:] == (64, 64)):
                return _UnitLowerSolve.apply(matrix, rhs)
        return func(*args, **kwargs)


@contextmanager
def use_rocm_delta_solve():
    from transformers.models.qwen3_5 import modeling_qwen3_5

    original = modeling_qwen3_5.torch_chunk_gated_delta_rule

    def chunk_rule(*args, **kwargs):
        # Activation checkpoint replay in the autograd worker also enters this scope.
        with RocmDeltaSolve():
            return original(*args, **kwargs)

    modeling_qwen3_5.torch_chunk_gated_delta_rule = chunk_rule
    try:
        yield
    finally:
        modeling_qwen3_5.torch_chunk_gated_delta_rule = original
