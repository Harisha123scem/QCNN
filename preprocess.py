"""CLI for preprocessing raw images into quantum feature maps.
"""
import argparse
import os
import numpy as np

import data
import quantum
import utils


def main():
    parser = argparse.ArgumentParser(description="Preprocess dataset with quantum convolution")
    parser.add_argument("--raw-dir", required=True, help="Path to raw dataset root (contains Train/ and Test/)")
    parser.add_argument("--out-dir", required=True, help="Output directory for preprocessed files")
    parser.add_argument("--n-qubits", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--random-circuit", action='store_true', help="Use fixed RandomLayers instead of trainable PQC")
    parser.add_argument("--device", default="default.qubit")
    args = parser.parse_args()

    utils.ensure_dir(args.out_dir)

    print("Loading train images...")
    train_images, train_labels, train_names = data.load_train_frames(os.path.join(args.raw_dir, "Train"))
    if len(train_images) == 0:
        raise RuntimeError(f"No training images found in {os.path.join(args.raw_dir, 'Train')}")
    print(f"Loaded {len(train_images)} train images")

    # Try to load explicit validation folder; if missing, split from train
    val_images, val_labels, val_names = data.load_test_frames(os.path.join(args.raw_dir, "Val"))
    if len(val_images) == 0:
        # create a split from train
        from sklearn.model_selection import train_test_split

        train_images, val_images, train_labels, val_labels, train_names, val_names = train_test_split(
            train_images, train_labels, train_names, test_size=0.20, random_state=42, stratify=train_labels
        )
        print(f"Created validation split: {len(val_images)} samples")

    print("Loading test images...")
    test_images, test_labels, test_names = data.load_test_frames(os.path.join(args.raw_dir, "Test"))
    print(f"Loaded {len(test_images)} test images")

    print("Building PQC...")
    mode = "random" if getattr(args, "random_circuit", False) else "trainable"
    pqc = quantum.make_pqc(n_qubits=args.n_qubits, n_layers=args.n_layers, device_name=args.device, mode=mode)
    # initialize trainable weights same shape as StronglyEntanglingLayers expects
    init_weights = None
    if mode == "trainable":
        init_weights = np.random.uniform(low=0.0, high=2 * np.pi, size=(args.n_layers, args.n_qubits, 3))
    else:
        init_weights = getattr(pqc, "rand_params", None)

    print("Quantum preprocessing train images (this may be slow)...")
    q_train = quantum.quantum_preprocess(train_images, pqc, init_weights)
    np.save(os.path.join(args.out_dir, "q_train_images.npy"), q_train)
    # also save raw train images and labels for compatibility
    np.save(os.path.join(args.out_dir, "train_images.npy"), train_images)
    np.save(os.path.join(args.out_dir, "train_labels.npy"), train_labels)
    data.save_frame_csv(train_names, train_labels, os.path.join(args.out_dir, "train_frame_names.csv"))

    if len(val_images) > 0:
        q_val = quantum.quantum_preprocess(val_images, pqc, init_weights)
        np.save(os.path.join(args.out_dir, "q_val_images.npy"), q_val)
        np.save(os.path.join(args.out_dir, "val_images.npy"), val_images)
        np.save(os.path.join(args.out_dir, "val_labels.npy"), val_labels)
        data.save_frame_csv(val_names, val_labels, os.path.join(args.out_dir, "val_frame_names.csv"))

    if len(test_images) > 0:
        q_test = quantum.quantum_preprocess(test_images, pqc, init_weights)
        np.save(os.path.join(args.out_dir, "q_test_images.npy"), q_test)
        np.save(os.path.join(args.out_dir, "test_images.npy"), test_images)
        np.save(os.path.join(args.out_dir, "test_labels.npy"), test_labels)
        data.save_frame_csv(test_names, test_labels, os.path.join(args.out_dir, "test_frame_names.csv"))

    # Save init weights used for preprocessing
    np.save(os.path.join(args.out_dir, "pqc_init_weights.npy"), init_weights)

    print("Preprocessing complete. Files saved to", args.out_dir)


if __name__ == "__main__":
    main()
