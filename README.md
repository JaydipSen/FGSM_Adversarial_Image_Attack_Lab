# Adversarial Image Attack Lab — FGSM (ImageNet-1K)

A Streamlit adaptation of the supplied Google Colab notebook. It demonstrates an untargeted, white-box, one-step Fast Gradient Sign Method (FGSM) attack against Torchvision's ImageNet-1K pretrained ResNet-50.

## Features

- Upload a JPG, JPEG, or PNG image.
- Apply Torchvision's official ResNet-50 inference preprocessing (resize and center crop to 224 × 224).
- Display the clean ImageNet top-5 predictions.
- Generate an FGSM adversarial image at a selectable epsilon.
- Optionally run the complete epsilon sweep: `0, 1, 2, 4, 8, 12, 16 / 255`.
- Compare clean and adversarial top-5 predictions.
- Visualize the clean image, adversarial image, and amplified perturbation.
- Report L-infinity, L2, MSE, PSNR, mean absolute change, attack loss, confidence, and prediction-change status.
- Download the selected adversarial image as PNG and experiment results as CSV.

## Important implementation conventions

The attack is applied to image tensors in the `[0, 1]` pixel domain. ImageNet mean/std normalization is applied only immediately before model inference. This preserves the notebook's epsilon convention: for example, `8/255` represents a maximum per-channel change of eight 8-bit intensity levels before clipping.

For an uploaded image with no ground-truth label, the clean top-1 model prediction is used as the attack pseudo-label. Consequently, a changed top-1 prediction means that the model's prediction changed relative to its clean prediction. It is **not** a ground-truth attack success rate.

The app uses CPU execution for Streamlit Community Cloud compatibility. The first run downloads the official pretrained ResNet-50 weights. Subsequent reruns reuse the model through Streamlit's resource cache.

## Repository layout

```text
fgsm-streamlit/
├── app.py
├── requirements.txt
└── README.md
```

## Run locally

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
```

Activate the environment:

**Windows**
```bash
.venv\Scripts\activate
```

**macOS/Linux**
```bash
source .venv/bin/activate
```

Install dependencies and launch:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`).

## Deploy on Streamlit Community Cloud

1. Create a new GitHub repository, for example `fgsm-streamlit`.
2. Upload `app.py`, `requirements.txt`, and `README.md` to the repository root.
3. Open [Streamlit Community Cloud](https://share.streamlit.io/) and sign in with GitHub.
4. Choose **Create app** and select the repository, branch, and `app.py` as the main file.
5. Deploy the app.
6. Wait for dependency installation and the first pretrained-weight download to finish.
7. Open the deployed app, upload a small JPG/PNG image, and run the single-epsilon test first.
8. After confirming the first run works, optionally test the full epsilon sweep.

## Resource and deployment notes

- This version explicitly selects CPU (`DEVICE = torch.device("cpu")`); it does not require a T4 GPU.
- ResNet-50 is a substantial model. Cold starts and inference can take time on a shared CPU service.
- The full seven-point sweep requires multiple gradient computations and forward passes. Start with one epsilon when validating the deployment.
- The app caches the model in memory using `st.cache_resource`. The app process may need to reload it after a restart.
- The first deployment needs network access to download official Torchvision pretrained weights. If the download fails, inspect Streamlit's app logs.
- Community Cloud resource quotas can change. Successful installation does not guarantee every image size or workload will fit the current memory/time limits.
- The app accepts one image per run and processes it at the model's 224 × 224 input resolution.

## Troubleshooting

**Dependency installation fails**
- Review the Streamlit app logs.
- Confirm that the repository contains `requirements.txt` at its root.
- If PyTorch/Torchvision wheel resolution fails, use a compatible Python runtime and compatible PyTorch/Torchvision versions.

**The first launch appears slow**
- The app downloads pretrained weights on first model load. Allow time for the download and check logs before retrying.

**The app exceeds resource limits or runs slowly**
- Test a single epsilon rather than the full sweep.
- Avoid repeated browser refreshes while the model is loading.
- If CPU/RAM constraints remain, use a smaller architecture or a GPU-enabled hosting service.

**An image cannot be opened**
- Use a valid JPG, JPEG, or PNG image. Very large images may require additional memory before preprocessing.

## Scientific scope and limitations

This is an educational, single-image demonstration of an untargeted, white-box, one-step FGSM attack on one pretrained classifier. It is not a dataset-level benchmark, does not establish clean accuracy or adversarial accuracy on ImageNet, and does not use ground-truth labels for arbitrary uploaded images. Softmax scores are model outputs, not calibrated correctness probabilities. The displayed perturbation is amplified for visibility and is not the perturbation magnitude used as classifier input.

## References

1. Goodfellow, I. J., Shlens, J., and Szegedy, C. (2015). *Explaining and Harnessing Adversarial Examples*. International Conference on Learning Representations (ICLR).
2. [PyTorch FGSM tutorial](https://docs.pytorch.org/tutorials/beginner/fgsm_tutorial.html)
3. [Torchvision ResNet-50 documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html)
4. [Torchvision pretrained models](https://docs.pytorch.org/vision/stable/models.html)
5. [Streamlit Community Cloud deployment documentation](https://docs.streamlit.io/deploy/streamlit-community-cloud)
