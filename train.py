import argparse
import os
import time
from pathlib import Path

import random
import numpy as np
import torch
import torch.backends.cudnn as cudnn
from torch import cuda, optim
from torch.utils.data import DataLoader, Subset
from prefetch_generator import BackgroundGenerator
from models import FIXED_WIDTH_MODELS, MODEL_NAMES, build_model
from utilis.fp16_scaler import FP16ParamGradScaler
from utilis.loss import DeepSupervisionLoss, DiceBCELoss
from utilis.metrics import dice_score
from utilis.reporting import (
    append_experiment_metrics,
    epoch_row,
    initialize_experiment_metrics,
    peak_gpu_memory_mib,
    plot_training_history,
)
from utilis.checkpoint import (
    capture_rng_state,
    load_checkpoint,
    restore_rng_state,
    save_checkpoint,
    serializable_args,
)
from eval import LOSS_COMPONENTS, PROGRESS_INTERVAL, evaluate
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
from profiling.performance_logger import PerformanceLogger

cudnn.benchmark = True

from data.data_loading import BasicDataset
from data.registry import DATASET_NAMES, input_channels
from data.splits import get_split_indices
from data.transforms import (
    DoubleCompose,
    DoubleRandomCrop,
    DoubleElasticTransform,
    DoubleHorizontalFlip,
    DoubleToFloat,
    PairTransformDataset,
    DoubleVerticalFlip,
)

DATASETS_DIR = Path(__file__).resolve().parent / "datasets"
class BackgroundPrefetchDataLoader(DataLoader):
    """DataLoader with background batch prefetching."""
    def __iter__(self):
        return BackgroundGenerator(super().__iter__(),max_prefetch=2,)

def parse_args():
    parser = argparse.ArgumentParser(description="Prepare segmentation data for U-Net training.")
    parser.add_argument("--dataset",required=True,choices=DATASET_NAMES,help="Dataset name inside ./datasets/",)
    parser.add_argument("--model",choices=MODEL_NAMES,default="modern",help="U-Net architecture to train.",)
    parser.add_argument("--base-channels",type=int,default=64,help="Base channel count for the selected U-Net (default: 64).",)
    parser.add_argument("--batch-size", "-b", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=10, metavar='N',help='number of epochs to train (default: 10)')
    parser.add_argument("--num-workers", "-j", type=int, default=min(4, os.cpu_count() or 1),help="DataLoader worker processes (default: min(4, CPU count)).",)
    parser.add_argument("--validation","-v",type=float,default=10.0,help="Percentage of samples reserved for validation (0-100).",)
    parser.add_argument("--precision",type=lambda value: value.upper(),choices=["FP32", "FP16", "BF16"],default="FP32",help="Requested training precision; AMP will be used in the training loop.",)
    parser.add_argument("--cast",type=lambda value: value.upper(),choices=["FP16", "BF16"],default=None,help=("Train with the whole model (weights, gradients, Adam state, BatchNorm buffers) and its inputs in this dtype, ""without FP32 master weights or autocast. Experiment to compare against AMP (--precision); ""small weight updates can be lost to rounding. FP16 also uses dynamic loss scaling ""(utilis/fp16_scaler.py) against gradient underflow; BF16 has FP32's exponent range and does not need it."),)
    parser.add_argument("--tf32",type=str.lower,choices=["on", "off"],default="off",help=("Allow TF32 (10-bit mantissa inputs) in FP32 convolutions and matmuls on Ampere+ GPUs. ""Default off: FP32 training is true FP32. PyTorch's own default turns TF32 on for cuDNN convolutions."),)
    parser.add_argument("--crop",nargs="+",type=int,default=[512],metavar="N",help="Crop size: --crop N or --crop H W.",)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument('--lr', type=float, default=0.0001, metavar='LR',help='learning rate (default: 0.0001)')
    parser.add_argument('--momentum', type=float, default=0.5, metavar='M',help='SGD momentum (default: 0.5)')
    parser.add_argument("--output",type=Path,default=Path("checkpoints"),help="Directory for saved model checkpoints.",)
    parser.add_argument("--experiment-name", "--experiment_name", help="Optional name for a per-epoch CSV in <output>/performance/.")
    parser.add_argument("--split",type=int,choices=range(5),default=None,help=("Optional predefined split index (0-4). ""If omitted, use the existing seeded random split."),)
    parser.add_argument("--pretrained",type=Path,default=None,metavar="NPZ",help="--model transunet only: ImageNet-21k weights R50+ViT-B_16.npz from Google's ViT release (see models/transunet.py).",)
    parser.add_argument("--deep-supervision",action="store_true",help=("--model nested only: UNet++ with four output heads (X01..X04) and one BCE + Dice loss per head, ""averaged (paper Sec. 3.2). Validation and inference use the average of the heads (accurate mode)."),)
    parser.add_argument("--resume",type=Path,default=None,metavar="CHECKPOINT",help=("Resume training from a checkpoint, normally <output>/last_<experiment-name>.pth ""(or last_unet_<dataset>.pth without --experiment-name). ""--epochs is the total number of epochs, including those already trained."),)

    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.base_channels < 1:
        parser.error("--base-channels must be positive")
    if args.pretrained is not None and args.model != "transunet":
        parser.error("--pretrained only applies to --model transunet.")
    if args.deep_supervision and args.model != "nested":
        parser.error("--deep-supervision only applies to --model nested.")
    if args.model in FIXED_WIDTH_MODELS and args.base_channels != 64:
        parser.error("--base-channels does not apply to --model transunet (its width is fixed by ResNet-50 and ViT-B).")
    if args.num_workers < 0:
        parser.error("--num-workers cannot be negative")
    if not 0 <= args.validation < 100:
        parser.error("--validation must be in [0, 100)")
    if len(args.crop) not in (1, 2) or any(size <= 0 for size in args.crop):
        parser.error("--crop requires one or two positive integers")
    if args.cast is not None and args.precision != "FP32":
        parser.error("--cast (whole model in BF16) and --precision (AMP) are separate experiments; use only one.")
    if args.cast is not None and not torch.cuda.is_available():
        parser.error("--cast training needs a CUDA GPU.")

    # Convert one crop dimension into a square (H, W) tuple.
    args.crop_size = (
        (args.crop[0], args.crop[0])
        if len(args.crop) == 1
        else tuple(args.crop)
    )
    return args

def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    # 1. Define the image and mask directories and create the base dataset.
    dataset_path = DATASETS_DIR / f"data_{args.dataset}"
    images_dir = dataset_path / "imgs"
    masks_dir = dataset_path / "masks"
    # Load images as uint8; DoubleToFloat converts them after cropping.
    base_dataset = BasicDataset(images_dir, masks_dir,image_dtype=np.uint8,mask_dtype=np.uint8,)

    # 2. Select the random split or a predefined split.
    n_total = len(base_dataset)

    train_indices, val_indices = get_split_indices(
        base_dataset=base_dataset,
        dataset_name=args.dataset,
        split_index=args.split,
        validation=args.validation,
        seed=args.seed,
    )

    # Setting seeds
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

    # 3. Define augmentations for training only; validation remains unaugmented.
    train_transform = DoubleCompose([
        DoubleRandomCrop(args.crop_size),
        DoubleToFloat(),
        DoubleElasticTransform(alpha=250, sigma=10, p=0.5, randinit=True),
        DoubleHorizontalFlip(p=0.5),
        DoubleVerticalFlip(p=0.5),
    ])

    # 4. Wrap BasicDataset so each sample receives the appropriate transforms.
    train_full = PairTransformDataset(base_dataset, transform=train_transform)
    val_full = PairTransformDataset(base_dataset, transform=DoubleToFloat())
    train_dataset = Subset(train_full, train_indices)
    val_dataset = Subset(val_full, val_indices)

    # 5. Configure DataLoaders to provide batches to the future training loop.
    pin_memory = torch.cuda.is_available()
    loader_options = {
        "num_workers": args.num_workers,
        "pin_memory": pin_memory,
    }
    if args.num_workers > 0:
        loader_options["persistent_workers"] = True
        loader_options["prefetch_factor"] = 2

    train_loader = BackgroundPrefetchDataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        **loader_options,
    )

    val_loader = BackgroundPrefetchDataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        **loader_options,
    )

    # Report the configuration
    print(f"\nDataset: {args.dataset} ({n_total} paired samples)")
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Batch size: {args.batch_size}")
    print(f"Crop size: {args.crop_size}")
    # Label used in names and logs: "BF16-cast" (whole model) vs "BF16" (AMP).
    precision_label = f"{args.cast}-cast" if args.cast else args.precision
    print(f"Requested precision: {precision_label}"+ (f" (whole model in {args.cast}, no FP32 master weights)" if args.cast else ""))
    print(f"TF32: {args.tf32}")
    print(f"DataLoader workers: {args.num_workers}; pin_memory={pin_memory}")
    print(f"Training batches per epoch: {len(train_loader)}")
    print(f"Validation batches per epoch: {len(val_loader)}\n")

    # 6. Select the training device.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # TF32 only changes FP32 convolutions and matmuls (AMP/--cast FP16 and BF16
    # kernels are not affected). Set both flags here, so the run does not depend
    # on PyTorch's defaults (cuDNN convolutions: on, matmuls: off).
    torch.backends.cudnn.allow_tf32 = args.tf32 == "on"
    torch.backends.cuda.matmul.allow_tf32 = args.tf32 == "on"

    # Initialize performance logger
    performance_logger = PerformanceLogger(
        output_dir=args.output / "performance",
        device=device,
        experiment_name=(
            f"{args.dataset}_"
            f"{precision_label}_"
            f"{args.split if args.split is not None else f'seed{args.seed}'}"
        ),
        synchronize_cuda=True,
        synchronize_batches=False,
        save_csv=False,
    )
    experiment_csv = (
        args.output / "performance" / f"{args.experiment_name}.csv"
        if args.experiment_name
        else None
    )

    # Named experiments keep their own weights; unnamed test runs share
    # (and overwrite) the per-dataset checkpoints.
    if args.experiment_name:
        best_checkpoint_path = args.output / f"best_{args.experiment_name}.pth"
        last_checkpoint_path = args.output / f"last_{args.experiment_name}.pth"
    else:
        best_checkpoint_path = args.output / f"best_unet_{args.dataset}_new.pth"
        last_checkpoint_path = args.output / f"last_unet_{args.dataset}.pth"

    # Select the number of input channels for the chosen dataset.
    n_input_channels = input_channels(args.dataset)


    # Create the selected architecture with one output channel (models/__init__.py).
    model = build_model(args.model, n_input_channels, args.base_channels, args.deep_supervision)
    if args.pretrained is not None:
        model.load_pretrained_npz(args.pretrained)
        print(f"Loaded pretrained ImageNet-21k weights from {args.pretrained}")
    model = model.to(device)

    # Whole-model FP16/BF16: every parameter and buffer is converted once, so
    # gradients and the Adam state (created like the parameters) follow.
    if args.cast is not None:
        model = model.to(dtype={"FP16": torch.float16, "BF16": torch.bfloat16}[args.cast])
    model_dtype = next(model.parameters()).dtype

    weights_mib = sum(
        tensor.numel() * tensor.element_size()
        for tensor in list(model.parameters()) + list(model.buffers())
    ) / (1024 ** 2)

    # Count model parameters.
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print(f"Model: {model.__class__.__name__}")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Parameters (millions): {total_params / 1e6:.2f}M\n")

    # Configure automatic mixed precision (AMP).
    use_amp = device.type == "cuda" and args.precision in ("FP16", "BF16")

    amp_dtype = {"FP16": torch.float16,"BF16": torch.bfloat16,}.get(args.precision)

    # GradScaler is used for FP16 training on CUDA: AMP FP16 (FP32 parameters)
    # or --cast FP16 (FP16 parameters, which the stock GradScaler rejects).
    if args.cast == "FP16":
        scaler = FP16ParamGradScaler("cuda")
    else:
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and args.precision == "FP16"),)

    # 8. Define Dice + BCE and the optimizer.
    criterion = DiceBCELoss()
    # With --deep-supervision every UNet++ head gets its own loss during
    # training; validation (evaluate) scores the averaged output with criterion.
    train_criterion = DeepSupervisionLoss(criterion) if args.deep_supervision else criterion
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    sched = None
    # sched = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # 9. Train and validate the model.
    start_epoch = 1
    best_val_loss = float("inf")
    history = {
        "train_loss": [],
        "train_dice": [],
        "val_loss": [],
        "val_dice": [],
    }
    args.output.mkdir(parents=True, exist_ok=True)

    # Restore the full training state to continue an interrupted run.
    if args.resume is not None:
        if not args.resume.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {args.resume}")
        checkpoint = load_checkpoint(args.resume, device)
        if "rng_state" not in checkpoint:
            raise ValueError(
                f"{args.resume} does not contain the training state needed to resume."
            )
        if checkpoint["dataset"] != args.dataset:
            raise ValueError(
                f"Checkpoint was trained on {checkpoint['dataset']}, "
                f"not {args.dataset}."
            )
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
        if sched is not None and checkpoint["scheduler_state_dict"] is not None:
            sched.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        best_val_loss = checkpoint["best_val_loss"]
        history = checkpoint["history"]
        # Restore RNGs last: model creation above consumed random numbers.
        restore_rng_state(checkpoint["rng_state"])
        print(
            f"Resumed from {args.resume} (epoch {checkpoint['epoch']}, "
            f"best validation loss {best_val_loss:.4f})"
        )
        if start_epoch > args.epochs:
            print(
                f"Checkpoint already completed {checkpoint['epoch']} epochs; "
                f"increase --epochs to train further."
            )

    # TensorBoard logging
    log_dir = args.output / "tensorboard" / args.dataset
    writer = SummaryWriter(log_dir=str(log_dir))

    # When resuming, keep appending to the existing experiment CSV.
    if experiment_csv is not None and args.resume is None:
        initialize_experiment_metrics(experiment_csv)

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        performance_logger.start_epoch(epoch, phase="train")
        epoch_start_time = time.perf_counter()
        # Accumulate on the device and read back once per epoch: calling
        # .item() every batch forces the CPU to wait for the GPU.
        train_loss_sum = torch.zeros((), device=device)
        train_component_sums = {
            name: torch.zeros((), device=device)
            for name in LOSS_COMPONENTS
        }
        train_dice_sum = torch.zeros((), device=device)
        train_samples_seen = 0

        with tqdm(total=len(train_dataset), desc=f"Epoch {epoch}/{args.epochs}",
                  unit="img", dynamic_ncols=True) as pbar:
            for batch_idx, batch in enumerate(train_loader):
                performance_logger.start_batch(batch_idx)
                images = batch["image"].to(device, non_blocking=pin_memory)
                images = images.to(model_dtype)  # no-op unless --cast
                masks = batch["mask"].to(device, non_blocking=pin_memory)
                optimizer.zero_grad(set_to_none=True)

                # Forward pass with optional automatic mixed precision.
                with torch.autocast(
                    device_type=device.type,
                    dtype=amp_dtype if use_amp else torch.float32,
                    enabled=use_amp,
                ):
                    if args.deep_supervision:
                        # One output per head; the training Dice uses their
                        # average, the output the model gives at inference.
                        head_logits = model(images, return_all=True)
                        logits = torch.stack(head_logits).mean(dim=0)
                        prediction = [head.float() for head in head_logits]
                    else:
                        logits = model(images)
                        prediction = logits.float()

                # Calculate the loss in FP32 for numerical stability.
                if experiment_csv is not None:
                    loss, loss_components = train_criterion(
                        prediction,
                        masks.float(),
                        return_components=True,
                    )
                else:
                    loss = train_criterion(prediction, masks.float())

                # Backward pass and optimizer step.
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                actual_batch_size = images.size(0)
                batch_dice = dice_score(logits, masks, as_tensor=True)
                train_loss_sum += loss.detach() * actual_batch_size
                if experiment_csv is not None:
                    for name in LOSS_COMPONENTS:
                        train_component_sums[name] += (
                            loss_components[name] * actual_batch_size
                        )
                train_dice_sum += batch_dice * actual_batch_size
                train_samples_seen += actual_batch_size
                pbar.update(actual_batch_size)
                # Refreshing the postfix synchronizes with the GPU, so do it
                # only every few batches.
                if batch_idx % PROGRESS_INTERVAL == 0:
                    pbar.set_postfix(
                        loss=f"{loss.item():.4f}",
                        dice=f"{batch_dice.item():.4f}",
                    )
                performance_logger.end_batch(images=actual_batch_size)

        train_performance = performance_logger.end_epoch()
        samples_seen = max(train_samples_seen, 1)
        avg_train_loss = train_loss_sum.item() / samples_seen
        avg_train_dice = train_dice_sum.item() / samples_seen

        # 10. Validate with its own progress bar.
        model.eval()
        # Evaluate the model on the validation dataset.
        val_metrics = evaluate(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            epoch=epoch,
            total_epochs=args.epochs,
            pin_memory=pin_memory,
            use_tta=False,
            writer=writer,
            return_loss_components=experiment_csv is not None,
            collect_inference_timing=experiment_csv is not None,
            inference_warmup_batches=3,
        )

        avg_val_loss = val_metrics["loss"]
        avg_val_dice = val_metrics["dice"]
        epoch_time_sec = time.perf_counter() - epoch_start_time
        peak_gpu_allocated_mib, peak_gpu_reserved_mib = peak_gpu_memory_mib(device)

        history["train_loss"].append(avg_train_loss)
        history["train_dice"].append(avg_train_dice)
        history["val_loss"].append(avg_val_loss)
        history["val_dice"].append(avg_val_dice)

        if experiment_csv is not None:
            train_summary = {
                "loss": avg_train_loss,
                "dice": avg_train_dice,
                **{name: total.item() / samples_seen for name, total in train_component_sums.items()},
            }
            performance = {
                "epoch_time_sec": epoch_time_sec,
                "train_images_per_sec": train_performance["images_per_second"],
                "weights_mib": weights_mib,
                "peak_gpu_allocated_mib": peak_gpu_allocated_mib,
                "peak_gpu_reserved_mib": peak_gpu_reserved_mib,
            }
            append_experiment_metrics(
                experiment_csv,
                epoch_row(epoch, args.model, total_params, train_summary, val_metrics, performance),
            )

        print(f"Epoch {epoch}/{args.epochs} complete | "
              f"Train Loss: {avg_train_loss:.4f} | "
              f"Train Dice: {avg_train_dice:.4f} | "
              f"Validation Loss: {avg_val_loss:.4f} | "
              f"Validation Dice: {avg_val_dice:.4f}\n")

        if sched is not None:
            sched.step()

        is_best = avg_val_loss < best_val_loss
        if is_best:
            best_val_loss = avg_val_loss

        # Full training state, so either file can be used with --resume.
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "scheduler_state_dict": sched.state_dict() if sched is not None else None,
            "rng_state": capture_rng_state(),
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
            "best_val_loss": best_val_loss,
            "history": history,
            "dataset": args.dataset,
            "input_channels": n_input_channels,
            "args": serializable_args(args),
        }

        # Overwrite the latest snapshot every epoch to allow resuming.
        save_checkpoint(checkpoint, last_checkpoint_path, epoch)

        # Keep the checkpoint with the lowest validation loss.
        if is_best:
            saved_checkpoint_path = save_checkpoint(checkpoint, best_checkpoint_path, epoch)
            print(f"Best checkpoint saved: {saved_checkpoint_path}")

    print(f"Best validation loss: {best_val_loss:.4f}")
    writer.close()

    plot_training_history(history,save_path=experiment_csv.with_suffix(".png") if experiment_csv is not None else None,)

if __name__ == "__main__":
    main()
