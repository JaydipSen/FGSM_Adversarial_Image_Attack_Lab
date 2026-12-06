"""
Adversarial Image Attack Lab: FGSM with ImageNet-1K
Streamlit adaptation of the supplied Colab notebook.

Model: Torchvision ImageNet-1K pretrained ResNet-50
Attack: Untargeted, white-box, one-step FGSM
Pixel convention: attack in [0, 1], normalize only inside the model.
"""

from __future__ import annotations

import io
import time
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision.models import ResNet50_Weights, resnet50

st.set_page_config(
    page_title="Adversarial Image Attack Lab — FGSM",
    page_icon="🛡️",
    layout="wide",
)

SEED = 42
EPSILONS = [0.0, 1 / 255, 2 / 255, 4 / 255, 8 / 255, 12 / 255, 16 / 255]
EPSILON_LABELS = {
    "0/255": 0.0,
    "1/255": 1 / 255,
    "2/255": 2 / 255,
    "4/255": 4 / 255,
    "8/255": 8 / 255,
    "12/255": 12 / 255,
    "16/255": 16 / 255,
}

torch.manual_seed(SEED)
np.random.seed(SEED)
# Community Cloud is CPU-based for this app. Keep CPU thread use modest.
try:
    torch.set_num_threads(min(4, torch.get_num_threads()))
except RuntimeError:
    pass

DEVICE = torch.device("cpu")
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)


@st.cache_resource(show_spinner="Downloading/loading ImageNet ResNet-50 weights…")
def load_model():
    """Load the official Torchvision ImageNet-1K ResNet-50 model once per app process."""
    weights = ResNet50_Weights.DEFAULT
    net = resnet50(weights=weights).to(DEVICE).eval()
    return net, weights, weights.meta["categories"]


def normalize_for_model(pixel_tensor: torch.Tensor) -> torch.Tensor:
    return (pixel_tensor - MEAN) / STD


def prepare_image(pil_image: Image.Image, weights: ResNet50_Weights) -> torch.Tensor:
    """Apply the exact transform bundled with the selected pretrained weights.

    Torchvision's transform returns normalized values. Reverse that normalization
    so FGSM epsilon is defined in the original [0, 1] pixel domain, as in the notebook.
    """
    image = ImageOps.exif_transpose(pil_image).convert("RGB")
    normalized = weights.transforms()(image).unsqueeze(0).to(DEVICE)
    return (normalized * STD + MEAN).clamp(0.0, 1.0)


@torch.no_grad()
def predict(model, pixel_tensor: torch.Tensor):
    logits = model(normalize_for_model(pixel_tensor))
    probabilities = F.softmax(logits, dim=1)
    values, indices = probabilities.topk(5, dim=1)
    return logits, probabilities, values[0].cpu(), indices[0].cpu()


def fgsm_attack(model, image: torch.Tensor, epsilon: float, attack_label: int) -> Tuple[torch.Tensor, float]:
    """Untargeted FGSM; model weights are not updated."""
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError("epsilon must be between 0 and 1")

    x = image.detach().clone().to(DEVICE).requires_grad_(True)
    model.zero_grad(set_to_none=True)
    logits = model(normalize_for_model(x))
    label = torch.tensor([attack_label], dtype=torch.long, device=DEVICE)
    loss = F.cross_entropy(logits, label)
    gradient = torch.autograd.grad(loss, x)[0]
    adversarial = torch.clamp(x + epsilon * gradient.sign(), 0.0, 1.0).detach()
    return adversarial, float(loss.detach().cpu())


def distortion(clean_image: torch.Tensor, adversarial_image: torch.Tensor) -> dict:
    delta = (adversarial_image - clean_image).detach()
    mse = float((delta * delta).mean().cpu())
    return {
        "L_inf": float(delta.abs().max().cpu()),
        "L2": float(torch.linalg.vector_norm(delta).cpu()),
        "MSE": mse,
        "PSNR_dB": float("inf") if mse == 0 else 10 * np.log10(1.0 / mse),
        "Mean_abs_change": float(delta.abs().mean().cpu()),
    }


def image_array(tensor: torch.Tensor) -> np.ndarray:
    return tensor[0].detach().cpu().permute(1, 2, 0).numpy().clip(0, 1)


def make_attack_figure(clean: torch.Tensor, adversarial: torch.Tensor, epsilon: float):
    clean_np = image_array(clean)
    adv_np = image_array(adversarial)
    amplified_delta = np.clip(0.5 + 8.0 * (adv_np - clean_np), 0, 1)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].imshow(clean_np)
    axes[0].set_title("Clean processed image")
    axes[1].imshow(adv_np)
    axes[1].set_title(f"Adversarial image (ε={epsilon * 255:.1f}/255)")
    axes[2].imshow(amplified_delta)
    axes[2].set_title("Amplified perturbation (×8)")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    return fig


def make_sweep_figure(clean: torch.Tensor, adversarial_images: Dict[float, torch.Tensor], epsilons: List[float], class_names):
    clean_np = image_array(clean)
    fig, axes = plt.subplots(len(epsilons), 3, figsize=(12, max(3.0, 2.8 * len(epsilons))))
    if len(epsilons) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, eps in enumerate(epsilons):
        adv_np = image_array(adversarial_images[eps])
        diff = np.clip(0.5 + 8.0 * (adv_np - clean_np), 0, 1)
        axes[row, 0].imshow(clean_np)
        axes[row, 0].set_title("Clean image" if row == 0 else "")
        axes[row, 1].imshow(adv_np)
        axes[row, 1].set_title(f"ε={eps * 255:.1f}/255")
        axes[row, 2].imshow(diff)
        axes[row, 2].set_title("Amplified perturbation ×8" if row == 0 else "")
        for ax in axes[row]:
            ax.axis("off")
    fig.tight_layout()
    return fig


def make_analysis_figure(results_df: pd.DataFrame, clean_class_prob: list, adv_top_prob: list):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    x = results_df["Epsilon (8-bit scale)"].to_numpy()
    axes[0].plot(x, np.asarray(clean_class_prob), marker="o", label="Probability of clean top-1 class")
    axes[0].plot(x, np.asarray(adv_top_prob), marker="s", label="Adversarial top-1 probability")
    axes[0].set(xlabel="Epsilon (8-bit scale)", ylabel="Softmax probability (%)",
                title="Prediction confidence versus epsilon")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(x, results_df["L_inf"].to_numpy() * 255, marker="o", label="Measured L∞ × 255")
    axes[1].set(xlabel="Epsilon (8-bit scale)", ylabel="Measured L∞ × 255",
                title="Perturbation bound")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    return fig


def make_csv(results_df: pd.DataFrame) -> bytes:
    return results_df.to_csv(index=False).encode("utf-8")


def make_png(tensor: torch.Tensor) -> bytes:
    arr = (image_array(tensor) * 255).round().astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(arr).save(buffer, format="PNG")
    return buffer.getvalue()


st.title("Adversarial Image Attack Lab: FGSM with ImageNet-1K")
st.markdown(
    "An interactive educational demonstration of an **untargeted, white-box, "
    "one-step Fast Gradient Sign Method (FGSM)** attack against Torchvision's "
    "ImageNet-1K pretrained ResNet-50."
)

with st.expander("About this experiment and its interpretation", expanded=False):
    st.markdown(
        """
        - The model is ResNet-50 with Torchvision's official ImageNet-1K pretrained weights.
        - Images are resized and center-cropped using the transform associated with those weights.
        - FGSM is applied to pixel tensors in the **[0, 1] domain**; ImageNet normalization is applied only inside the model.
        - If no ground-truth label is supplied, the clean top-1 prediction is used as a pseudo-label.
        - Therefore, a changed prediction means a change relative to the model's clean prediction; it is **not** a ground-truth attack-success rate.
        - The perturbation image is amplified for display. The classifier receives the clipped adversarial image, not the amplified visualization.
        """
    )

with st.sidebar:
    st.header("Experiment settings")
    epsilon_label = st.select_slider(
        "FGSM epsilon",
        options=list(EPSILON_LABELS.keys()),
        value="8/255",
        help="Maximum per-channel perturbation in the [0, 1] pixel domain.",
    )
    run_sweep = st.checkbox(
        "Run complete epsilon sweep",
        value=False,
        help="Evaluates 0, 1, 2, 4, 8, 12 and 16 / 255. This takes longer on CPU.",
    )
    st.caption("Execution device: CPU (Streamlit Community Cloud trial configuration).")
    st.caption("First launch downloads pretrained ResNet-50 weights.")

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
if uploaded_file is None:
    st.info("Upload a JPG or PNG image to begin. The app processes one image per run.")
    st.stop()

try:
    pil_image = Image.open(uploaded_file)
    pil_image.verify()
    uploaded_file.seek(0)
    pil_image = Image.open(uploaded_file)
    pil_image = ImageOps.exif_transpose(pil_image).convert("RGB")
except Exception as exc:
    st.error(f"The uploaded file could not be read as an image: {exc}")
    st.stop()

st.subheader("Uploaded image")
st.image(pil_image, caption=f"Original upload: {pil_image.width} × {pil_image.height}", width=360)

run_button = st.button("Run FGSM experiment", type="primary")
if not run_button:
    st.caption("Choose an epsilon and optionally enable the full sweep, then run the experiment.")
    st.stop()

try:
    start_time = time.time()
    model, weights, class_names = load_model()
    clean = prepare_image(pil_image, weights)

    with st.spinner("Running clean inference and FGSM attack on CPU…"):
        clean_logits, clean_probs, clean_values, clean_indices = predict(model, clean)
        clean_label = int(clean_logits.argmax(dim=1).item())
        selected_epsilon = EPSILON_LABELS[epsilon_label]

        epsilons = EPSILONS if run_sweep else [selected_epsilon]
        adversarial_images = {}
        rows = []
        clean_class_prob = []
        adversarial_top_prob = []

        for eps in epsilons:
            if eps == 0.0:
                adversarial = clean.detach().clone()
                attack_loss = float(F.cross_entropy(
                    clean_logits,
                    torch.tensor([clean_label], dtype=torch.long, device=DEVICE)
                ).detach().cpu())
            else:
                adversarial, attack_loss = fgsm_attack(model, clean, eps, clean_label)

            adv_logits, adv_probs, adv_values, adv_indices = predict(model, adversarial)
            adv_label = int(adv_logits.argmax(dim=1).item())
            metrics = distortion(clean, adversarial)
            adversarial_images[eps] = adversarial
            rows.append({
                "Epsilon": eps,
                "Epsilon (8-bit scale)": eps * 255,
                "Adversarial top-1": class_names[adv_label],
                "Top-1 confidence (%)": float(adv_probs[0, adv_label].cpu()) * 100,
                "Prediction changed": adv_label != clean_label,
                "Attack loss": attack_loss,
                **metrics,
            })
            clean_class_prob.append(float(adv_probs[0, clean_label].cpu()) * 100)
            adversarial_top_prob.append(float(adv_probs.max().cpu()) * 100)

        results_df = pd.DataFrame(rows)
        elapsed = time.time() - start_time

    st.success(f"Experiment completed in {elapsed:.1f} seconds on CPU.")

    left, right = st.columns(2)
    with left:
        st.metric("Clean top-1 prediction", class_names[clean_label])
        st.metric("Clean top-1 confidence", f"{float(clean_probs[0, clean_label].cpu()) * 100:.2f}%")
    with right:
        selected_adv = adversarial_images[selected_epsilon]
        selected_logits, selected_probs, selected_values, selected_indices = predict(model, selected_adv)
        selected_label = int(selected_logits.argmax(dim=1).item())
        st.metric("Selected-epsilon prediction", class_names[selected_label],
                  delta="Changed" if selected_label != clean_label else "Unchanged")
        st.metric("Selected-epsilon confidence", f"{float(selected_probs[0, selected_label].cpu()) * 100:.2f}%")

    st.subheader("Clean top-5 predictions")
    clean_top5 = pd.DataFrame({
        "Rank": range(1, 6),
        "ImageNet class": [class_names[int(i)] for i in clean_indices],
        "Probability (%)": [round(float(v) * 100, 3) for v in clean_values],
    })
    st.dataframe(clean_top5, use_container_width=True, hide_index=True)

    st.subheader("Clean image, adversarial image and perturbation")
    if run_sweep:
        fig = make_sweep_figure(clean, adversarial_images, epsilons, class_names)
    else:
        fig = make_attack_figure(clean, selected_adv, selected_epsilon)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.subheader("Top-5 comparison at selected epsilon")
    comparison = pd.DataFrame({
        "Rank": range(1, 6),
        "Clean class": [class_names[int(i)] for i in clean_indices],
        "Clean probability (%)": [round(float(v) * 100, 3) for v in clean_values],
        "Adversarial class": [class_names[int(i)] for i in selected_indices],
        "Adversarial probability (%)": [round(float(v) * 100, 3) for v in selected_values],
    })
    st.dataframe(comparison, use_container_width=True, hide_index=True)

    if run_sweep:
        st.subheader("Epsilon sweep results")
        display_df = results_df.copy()
        st.dataframe(display_df.round(6), use_container_width=True, hide_index=True)

        st.subheader("Confidence and perturbation analysis")
        fig2 = make_analysis_figure(results_df, clean_class_prob, adversarial_top_prob)
        st.pyplot(fig2, use_container_width=True)
        plt.close(fig2)

        nonzero = results_df[results_df["Epsilon"] > 0]
        change_rate = float(nonzero["Prediction changed"].mean() * 100) if len(nonzero) else 0.0
        st.metric("Prediction-change frequency across tested non-zero epsilons", f"{change_rate:.1f}%")
        st.caption("This is a per-image epsilon sweep, not a dataset-level attack success rate.")

    st.subheader("Download experiment outputs")
    selected_png = make_png(selected_adv)
    selected_csv = make_csv(results_df)
    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "Download adversarial image (PNG)",
            data=selected_png,
            file_name="fgsm_adversarial_image.png",
            mime="image/png",
        )
    with c2:
        st.download_button(
            "Download results (CSV)",
            data=selected_csv,
            file_name="fgsm_experiment_results.csv",
            mime="text/csv",
        )

    st.subheader("Interpretation and limitations")
    st.markdown(
        """
        1. This is an untargeted, white-box, one-step attack on one pretrained classifier.
        2. The clean top-1 prediction is the attack pseudo-label when ground truth is unavailable.
        3. A prediction change is not evidence of a human-imperceptible change or a dataset-level vulnerability.
        4. The metrics are computed on the processed 224 × 224 tensor, after resize and center crop.
        5. Softmax confidence is not a calibrated probability that the prediction is correct.
        6. Epsilon is defined in [0, 1] pixel coordinates. Do not interpret it as an epsilon on normalized input tensors.
        """
    )

except Exception as exc:
    st.exception(exc)
    st.error(
        "The experiment did not complete. If this is a first deployment, check the app logs "
        "for dependency installation or pretrained-weight download errors."
    )
