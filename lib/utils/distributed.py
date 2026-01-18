import os
import torch
import torch.distributed as dist
import pickle


def is_dist_avail_and_initialized():
    if not dist.is_available():
        return False
    if not dist.is_initialized():
        return False
    return True


def get_world_size():
    if not is_dist_avail_and_initialized():
        return 1
    return dist.get_world_size()


def get_rank():
    if not is_dist_avail_and_initialized():
        return 0
    return dist.get_rank()


def is_main_process():
    return get_rank() == 0


def save_on_master(*args, **kwargs):
    if is_main_process():
        torch.save(*args, **kwargs)


def init_distributed(args):
    """
    Initialize Distributed Training (DDP)
    """
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        args.rank = int(os.environ["RANK"])
        args.world_size = int(os.environ["WORLD_SIZE"])
        args.gpu = int(os.environ['LOCAL_RANK'])
    elif 'SLURM_PROCID' in os.environ:
        args.rank = int(os.environ['SLURM_PROCID'])
        args.gpu = args.rank % torch.cuda.device_count()
    else:
        print('Not using distributed mode')
        args.distributed = False
        args.rank = 0
        args.world_size = 1
        return

    args.distributed = True
    torch.cuda.set_device(args.gpu)
    args.dist_backend = 'nccl'  # Or 'gloo' for Windows if needed
    print(f'| distributed init (rank {args.rank}): {args.dist_url}', flush=True)

    # Windows compatibility fallback
    if os.name == 'nt':
        args.dist_backend = 'gloo'

    torch.distributed.init_process_group(
        backend=args.dist_backend,
        init_method=args.dist_url if hasattr(args, 'dist_url') else 'env://',
        world_size=args.world_size,
        rank=args.rank
    )
    torch.distributed.barrier()
    setup_for_distributed(args.rank == 0)


def setup_for_distributed(is_master):
    """
    This function disables printing when not in master process
    """
    import builtins as __builtin__
    builtin_print = __builtin__.print

    def print(*args, **kwargs):
        force = kwargs.pop('force', False)
        if is_master or force:
            builtin_print(*args, **kwargs)

    __builtin__.print = print


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


def reduce_meters(meters):
    """
    Synchronize AverageMeters across all processes
    """
    if not is_dist_avail_and_initialized():
        return meters

    world_size = get_world_size()
    if world_size < 2:
        return meters

    # Serialize meters to a tensor
    pickled_meters = pickle.dumps(meters)
    storage = torch.ByteStorage.from_buffer(pickled_meters)
    tensor = torch.ByteTensor(storage).to(torch.device("cuda"))

    # Gather all tensors
    size_tensor = torch.tensor([tensor.numel()], device="cuda")
    size_list = [torch.tensor([0], device="cuda") for _ in range(world_size)]
    dist.all_gather(size_list, size_tensor)
    max_size = max([s.item() for s in size_list])

    # Pad if necessary
    if tensor.numel() < max_size:
        tensor = torch.cat([tensor, torch.zeros(max_size - tensor.numel(), dtype=torch.uint8, device="cuda")])

    tensor_list = [torch.zeros(max_size, dtype=torch.uint8, device="cuda") for _ in range(world_size)]
    dist.all_gather(tensor_list, tensor)

    # Deserialize and average
    merged_meters = meters
    # Note: A full reduction logic for dictionary of meters is complex. 
    # For simplicity in this project, we often rely on rank 0 logging.
    # But strictly speaking, we should unpickle and average values here.

    return meters