"""Minimal data-parallel helpers for CPU-side memory and GPU-side actors."""

from __future__ import annotations

import os


class DistributedContext:
    def __init__(self, device):
        import torch
        import torch.distributed as dist

        self.torch = torch
        self.dist = dist
        self.world_size = int(os.environ.get('WORLD_SIZE', '1'))
        self.rank = int(os.environ.get('RANK', '0'))
        self.local_rank = int(os.environ.get('LOCAL_RANK', '0'))
        self.device = torch.device(device)
        self.enabled = self.world_size > 1
        self.cpu_group = None
        if self.enabled:
            init_method = os.environ.get('SLOT_PPO_INIT_METHOD', 'env://')
            if self.device.type == 'cuda':
                torch.cuda.set_device(self.local_rank)
                dist.init_process_group('nccl', init_method=init_method,
                                        rank=self.rank, world_size=self.world_size)
            else:
                dist.init_process_group('gloo', init_method=init_method,
                                        rank=self.rank, world_size=self.world_size)
            self.cpu_group = dist.new_group(backend='gloo')

    @property
    def main(self):
        return self.rank == 0

    def barrier(self):
        if self.enabled:
            self.dist.barrier()

    def all_reduce_grads(self, parameters):
        if not self.enabled:
            return
        params = [parameter for parameter in parameters if parameter.grad is not None]
        grads = [parameter.grad for parameter in params]
        flat = self.torch._utils._flatten_dense_tensors(grads)
        self.dist.all_reduce(flat, op=self.dist.ReduceOp.SUM)
        flat.div_(self.world_size)
        for parameter, synced in zip(params, self.torch._utils._unflatten_dense_tensors(flat, grads)):
            parameter.grad.copy_(synced)

    def average_params(self, module):
        if not self.enabled:
            return
        tensors = [tensor.data for tensor in module.parameters()]
        flat = self.torch._utils._flatten_dense_tensors(tensors)
        self.dist.all_reduce(flat, op=self.dist.ReduceOp.SUM, group=self.cpu_group)
        flat.div_(self.world_size)
        for tensor, synced in zip(tensors, self.torch._utils._unflatten_dense_tensors(flat, tensors)):
            tensor.copy_(synced)

    def gather(self, value):
        if not self.enabled:
            return [value]
        bucket = [None] * self.world_size
        self.dist.all_gather_object(bucket, value, group=self.cpu_group)
        return bucket

    def close(self):
        if self.enabled:
            self.dist.destroy_process_group()
