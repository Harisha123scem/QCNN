"""CLI for training models on preprocessed quantum features."""
import argparse
import os

import numpy as np
import tensorflow as tf

import model as model_lib
import quantum


def main():
    parser = argparse.ArgumentParser(description="Train a model on preprocessed QCNN features")
    parser.add_argument("--data-dir", required=True, help="Directory with q_train_images.npy and train_frame_names.csv")
    parser.add_argument("--model-out", required=True, help="Path to save trained model (.keras) or folder")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--use-tfdata", action='store_true', help="Use tf.data pipeline with on-the-fly quanv preprocessing")
    parser.add_argument("--pqc-mode", choices=["trainable", "random"], default="trainable")
    parser.add_argument("--n-qubits", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--device", default="default.qubit")
    args = parser.parse_args()

    # Prefer quantum-processed features if available, else fall back to raw images
    if os.path.exists(os.path.join(args.data_dir, "q_train_images.npy")):
        q_train = np.load(os.path.join(args.data_dir, "q_train_images.npy"))
        X = q_train
    elif os.path.exists(os.path.join(args.data_dir, "train_images.npy")):
        X = np.load(os.path.join(args.data_dir, "train_images.npy"))
    else:
        raise FileNotFoundError("No training data found in data-dir")

    # Load labels from CSV if present, else fallback to labels.npy
    y = None
    csv_path = os.path.join(args.data_dir, "train_frame_names.csv")
    if os.path.exists(csv_path):
        import pandas as pd
        df = pd.read_csv(csv_path)
        if 'label' in df.columns:
            y = df['label'].values
        else:
            # try to find label-like column
            for col in df.columns:
                if col.lower() in ('label', 'labels', 'y'):
                    y = df[col].values
                    break
    if y is None:
        labels_path = os.path.join(args.data_dir, "train_labels.npy")
        if os.path.exists(labels_path):
            y = np.load(labels_path)
        else:
            raise FileNotFoundError("No labels found for training data")

    input_shape = X.shape[1:]
    # Choose model by input shape to mirror original notebook logic
    if input_shape == (28, 28, 1):
        model = model_lib.create_simple_model(input_shape, num_classes=2)
    else:
        model = model_lib.create_conv_model(input_shape, num_classes=2)

    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    callbacks = [tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)]

    # Load validation data if present
    val = None
    if os.path.exists(os.path.join(args.data_dir, "q_val_images.npy")):
        q_val = np.load(os.path.join(args.data_dir, "q_val_images.npy"))
        if os.path.exists(os.path.join(args.data_dir, "val_frame_names.csv")):
            import pandas as pd
            vdf = pd.read_csv(os.path.join(args.data_dir, "val_frame_names.csv"))
            y_val = vdf['label'].values
        else:
            y_val = np.load(os.path.join(args.data_dir, "val_labels.npy"))
        val = (q_val, y_val)
    elif os.path.exists(os.path.join(args.data_dir, "val_images.npy")):
        vimgs = np.load(os.path.join(args.data_dir, "val_images.npy"))
        y_val = np.load(os.path.join(args.data_dir, "val_labels.npy"))
        val = (vimgs, y_val)

    # If requested, use tf.data pipeline with on-the-fly quantum preprocessing (mirrors original notebook)
    if args.use_tfdata and os.path.exists(os.path.join(args.data_dir, "train_images.npy")):
        print("Using tf.data pipeline with on-the-fly quantum preprocessing")
        X_raw = np.load(os.path.join(args.data_dir, "train_images.npy"))
        y_raw = np.load(os.path.join(args.data_dir, "train_labels.npy"))

        # build pqc
        pqc = quantum.make_pqc(n_qubits=args.n_qubits, n_layers=args.n_layers, device_name=args.device, mode=args.pqc_mode)
        if args.pqc_mode == "trainable":
            init_weights = np.random.uniform(low=0.0, high=2 * np.pi, size=(args.n_layers, args.n_qubits, 3))
        else:
            init_weights = getattr(pqc, "rand_params", None)

        # augmentation pipeline (mild) as in notebook
        data_augmentation = tf.keras.Sequential([
            tf.keras.layers.RandomTranslation(0.07, 0.07),
            tf.keras.layers.RandomBrightness(0.1)
        ])

        def augment_fn(image, label):
            image = data_augmentation(image, training=True)
            image = tf.clip_by_value(image, 0.0, 1.0)
            return image, label

        def apply_quanv_batch(batch_images):
            batch_images_np = batch_images.numpy()
            q_images = quantum.quantum_preprocess(batch_images_np, pqc, init_weights)
            return q_images

        out_h = X_raw.shape[1] // 2
        out_w = X_raw.shape[2] // 2
        if init_weights is not None:
            n_qubits = init_weights.shape[1]
        elif hasattr(pqc, 'rand_params'):
            n_qubits = pqc.rand_params.shape[1]
        else:
            n_qubits = 4

        def quanv_wrapper(images, labels):
            q_images = tf.py_function(func=apply_quanv_batch, inp=[images], Tout=tf.float32)
            q_images.set_shape([None, out_h, out_w, n_qubits])
            return q_images, labels

        train_ds = tf.data.Dataset.from_tensor_slices((X_raw, y_raw))
        train_ds = train_ds.shuffle(1000).map(augment_fn).batch(args.batch_size)
        train_ds = train_ds.map(quanv_wrapper).prefetch(tf.data.AUTOTUNE)

        val_ds = None
        if os.path.exists(os.path.join(args.data_dir, "val_images.npy")):
            vimgs = np.load(os.path.join(args.data_dir, "val_images.npy"))
            vy = np.load(os.path.join(args.data_dir, "val_labels.npy"))
            val_ds = tf.data.Dataset.from_tensor_slices((vimgs, vy)).batch(args.batch_size)
            val_ds = val_ds.map(lambda im, lab: (tf.py_function(func=apply_quanv_batch, inp=[im], Tout=tf.float32), lab)).prefetch(tf.data.AUTOTUNE)

        model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)
    else:
        model.fit(X, y, validation_data=val, batch_size=args.batch_size, epochs=args.epochs, callbacks=callbacks)

    os.makedirs(os.path.dirname(args.model_out) or '.', exist_ok=True)
    model.save(args.model_out)
    print("Model saved to", args.model_out)


if __name__ == "__main__":
    main()
