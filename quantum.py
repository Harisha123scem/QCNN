"""Quantum preprocessing utilities using PennyLane.

Provides a simple PQC and a `quanv` feature extractor that processes 2x2 patches.
"""
import numpy as np
import pennylane as qml


def make_pqc(n_qubits: int = 4, n_layers: int = 3, device_name: str = "default.qubit", mode: str = "trainable"):
    """Create a PQC qnode.

    mode: 'trainable' uses StronglyEntanglingLayers with weights argument.
    mode: 'random' uses RandomLayers with internal random params (no weights arg).
    """
    dev = qml.device(device_name, wires=n_qubits)

    if mode == "random":
        # prepare random params per layer
        rand_params = np.random.uniform(high=2 * np.pi, size=(n_layers, n_qubits, 2))

        @qml.qnode(dev)
        def random_qnode(inputs):
            for i in range(n_qubits):
                qml.RY(inputs[i] * np.pi, wires=i)
            # RandomLayers expects weights shape (n_layers, n_wires, n_weights_per_wire)
            qml.templates.RandomLayers(weights=rand_params, wires=list(range(n_qubits)))
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        # attach rand_params for reference
        random_qnode.rand_params = rand_params
        return random_qnode

    # default: trainable
    @qml.qnode(dev)
    def pqc(inputs, weights):
        for i in range(n_qubits):
            qml.RY(inputs[i] * np.pi, wires=i)
        qml.templates.StronglyEntanglingLayers(weights, wires=list(range(n_qubits)))
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    return pqc


def quantum_preprocess(images: np.ndarray, pqc, weights: np.ndarray) -> np.ndarray:
    """Apply quantum convolution to an array of images.

    images: (N, 28, 28, 1) grayscale images
    returns: (N, 14, 14, n_qubits)
    """
    N = images.shape[0]
    out_h = images.shape[1] // 2
    out_w = images.shape[2] // 2

    # Try to infer n_qubits by running a sample call
    try:
        if hasattr(pqc, "rand_params"):
            sample = pqc([0.0] * (images.shape[1]))  # may raise
        else:
            # weights should be provided for trainable pqc
            sample = pqc([0.0] * (weights.shape[1]), weights)
        n_qubits = len(sample)
    except Exception:
        # fallback
        n_qubits = weights.shape[1] if weights is not None and weights.ndim == 3 else 4

    out = np.zeros((N, out_h, out_w, n_qubits), dtype=np.float32)

    for idx in range(N):
        img = images[idx]
        if img.ndim == 3 and img.shape[-1] == 1:
            img = img[:, :, 0]
        for j in range(0, img.shape[0], 2):
            for k in range(0, img.shape[1], 2):
                patch = img[j:j+2, k:k+2].flatten()
                if patch.shape[0] < 4:
                    patch = np.pad(patch, (0, 4 - patch.shape[0]), mode='constant')
                # call pqc depending on its signature
                if hasattr(pqc, "rand_params"):
                    qres = pqc(patch.tolist())
                else:
                    qres = pqc(patch.tolist(), weights)
                out[idx, j // 2, k // 2, :] = np.array(qres, dtype=np.float32)

    return out
