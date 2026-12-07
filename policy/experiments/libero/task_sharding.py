def shard_tasks_by_gpu(tasks, num_gpus, servers_per_gpu, workers_per_server):
    """Balance GPUs first, then servers and worker slots within each GPU."""
    if min(num_gpus, servers_per_gpu, workers_per_server) <= 0:
        raise ValueError("GPU, server and worker counts must be positive.")
    slots_per_gpu = servers_per_gpu * workers_per_server
    shards = [[] for _ in range(num_gpus * slots_per_gpu)]
    for index, task in enumerate(tasks):
        gpu = index % num_gpus
        local_slot = (index // num_gpus) % slots_per_gpu
        server = local_slot % servers_per_gpu
        worker = local_slot // servers_per_gpu
        slot = (gpu * servers_per_gpu + server) * workers_per_server + worker
        shards[slot].append(task)
    return shards
