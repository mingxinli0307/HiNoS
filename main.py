import argparse
import os

from train import LaplaTrainer
from utils import resolve_path, set_random_seed


def build_parser():
    cur_dir = os.path.dirname(os.path.abspath(__file__))

    parser = argparse.ArgumentParser(description="HiNoS training on temporal graphs.")

    parser.add_argument("-d", "--dataset", default="school")
    parser.add_argument("--directed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--num_negative_samples", type=int, default=5)
    parser.add_argument("--history_length", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--epoch", type=int, default=100)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--neg_table_size", type=int, default=int(1e6))

    parser.add_argument("--data_root", default=os.path.join(cur_dir, "dataset"))
    parser.add_argument("--emb_root", default=os.path.join(cur_dir, "emb"))
    parser.add_argument("--pretrain_emb_dir", default=os.path.join(cur_dir, "pretrain"))
    parser.add_argument("--cache_dir", default=os.path.join(cur_dir, "cache"))

    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--T", type=int, default=8)

    parser.add_argument("--lambda_rec", type=float, default=1.0)
    parser.add_argument("--lambda_ncut", type=float, default=0.5)
    parser.add_argument("--lambda_orth", type=float, default=100.0)
    parser.add_argument("--cluster_hidden_dim", type=int, default=64)

    parser.add_argument("--eta", type=float, default=0.5)
    parser.add_argument("--early_stop_patience", type=int, default=3)
    parser.add_argument("--save_embeddings", type=int, default=1)
    return parser


def get_args():
    return build_parser().parse_args()


def print_config(args) -> None:
    print("\n========== HiNoS Run ==========")
    print(f"dataset={args.dataset}, device={args.device}, directed={bool(args.directed)}")
    print(f"alpha={args.alpha}, T={args.T}, eta={args.eta}")
    print("community_graph=wncut, ncut_scope=full")
    print(f"lambda_rec={args.lambda_rec}, lambda_ncut={args.lambda_ncut}, lambda_orth={args.lambda_orth}")
    print(f"cache_dir={args.cache_dir}")
    print("================================\n")


def main(args):
    cur_dir = os.path.dirname(os.path.abspath(__file__))

    args.data_root = resolve_path(cur_dir, args.data_root)
    args.emb_root = resolve_path(cur_dir, args.emb_root)
    args.pretrain_emb_dir = resolve_path(cur_dir, args.pretrain_emb_dir)
    args.cache_dir = resolve_path(cur_dir, args.cache_dir)

    set_random_seed(args.seed)
    print_config(args)

    trainer = LaplaTrainer(args)
    best_epoch, best_fac, best_metrics = trainer.train()

    if best_metrics is None:
        print("No valid evaluation result.")
        return

    print("\n" + "=" * 50)
    print("Final Results:")
    print(f"Best Epoch: {best_epoch:03d}")
    print(f"Best kx   : {best_fac:.1f}")
    print(f"Best F1   : {best_metrics.get('F1', 0.0):.4f}")
    print(f"Best NMI  : {best_metrics.get('NMI', 0.0):.4f}")
    print(f"Best JAC  : {best_metrics.get('JAC', 0.0):.4f}")
    print(f"Best TD   : {best_metrics.get('TD', 0.0):.4f}")
    print(f"Best TC   : {best_metrics.get('TC', 1.0):.4f}")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    main(get_args())
