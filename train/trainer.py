from contextlib import nullcontext

import torch
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import ConcatDataset, DataLoader, DistributedSampler

from data import CaptionDataset


def train(model, config, args, rank, world_size, checkpoint):
    dataset = ConcatDataset(
        [CaptionDataset(args.data / name, "train", args.pad_length) for name in config["datasets"]]
    )
    sampler = DistributedSampler(
        dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=config["seed"]
    )
    loader = DataLoader(dataset, batch_size=config["batch_size"], sampler=sampler, pin_memory=True)
    network = (
        DistributedDataParallel(model, device_ids=[args.local_rank], find_unused_parameters=True)
        if world_size > 1
        else model
    )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    start_epoch = 0
    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        checkpoint.clear()
    network.train()
    for epoch in range(start_epoch, config["epochs"]):
        sampler.set_epoch(epoch)
        for step, batch in enumerate(loader):
            optimizer.zero_grad(set_to_none=True)
            with network.no_sync() if world_size > 1 else nullcontext():
                generation = network(batch, "generation") * config["generation_weight"]
                generation.backward()
            captioning = network(batch, "captioning") * config["captioning_weight"]
            captioning.backward()
            loss = (generation + captioning).detach()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}, step {step}")
            optimizer.step()
            if rank == 0 and step % 50 == 0:
                print(
                    f"Epoch {epoch + 1}/{config['epochs']} step {step}/{len(loader)} "
                    f"loss={loss.item():.5f}",
                    flush=True,
                )
        if rank == 0:
            temporary = args.output / "checkpoint.tmp"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                },
                temporary,
            )
            temporary.replace(args.output / "checkpoint_last.pth")
        if world_size > 1:
            torch.distributed.barrier()
