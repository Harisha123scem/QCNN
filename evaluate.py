"""Evaluation utilities and CLI for QCNN outputs."""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained model on quantum features")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out-csv", required=False)
    parser.add_argument("--threshold", type=float, default=0.5, help="Threshold for sigmoid outputs (default 0.5)")
    args = parser.parse_args()

    import tensorflow as tf

    # load test features preferring quantum-processed images
    if os.path.exists(os.path.join(args.data_dir, "q_test_images.npy")):
        q_test = np.load(os.path.join(args.data_dir, "q_test_images.npy"))
    elif os.path.exists(os.path.join(args.data_dir, "test_images.npy")):
        q_test = np.load(os.path.join(args.data_dir, "test_images.npy"))
    else:
        raise FileNotFoundError("No test images found in data-dir")

    if os.path.exists(os.path.join(args.data_dir, "test_frame_names.csv")):
        df = pd.read_csv(os.path.join(args.data_dir, "test_frame_names.csv"))
        y_true = df['label'].values
    elif os.path.exists(os.path.join(args.data_dir, "test_labels.npy")):
        y_true = np.load(os.path.join(args.data_dir, "test_labels.npy"))
    else:
        raise FileNotFoundError("No test labels found in data-dir")

    model = tf.keras.models.load_model(args.model)
    preds = model.predict(q_test)
    if preds.ndim == 2 and preds.shape[1] == 2:
        y_pred = preds.argmax(axis=1)
        proba = preds[:, 1]
    else:
        # assume sigmoid single output
        proba = preds.ravel()
        y_pred = (proba > args.threshold).astype(int)

    if args.out_csv:
        out_df = pd.DataFrame({
            'frame_name': df['frame_name'],
            'true_label': y_true,
            'pred_label': y_pred,
            'pred_proba': proba
        })
        out_df.to_csv(args.out_csv, index=False)
        print("Saved predictions to", args.out_csv)

    cm = confusion_matrix(y_true, y_pred)
    print("Classification Report:\n", classification_report(y_true, y_pred))

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    fig_path = os.path.join(os.path.dirname(args.out_csv) if args.out_csv else args.data_dir, 'confusion_matrix.png')
    fig.savefig(fig_path)
    print('Saved confusion matrix to', fig_path)


if __name__ == '__main__':
    main()
