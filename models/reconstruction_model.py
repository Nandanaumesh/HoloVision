import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from PIL import Image
import numpy as np


# =========================================================
# CONFIG
# =========================================================

IMAGE_SIZE = 224
STAGES = 9
FEATURE_CHANNELS = 32

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "fista_net_fold_1.pt"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_model = None


# =========================================================
# LEARNED PROPAGATION
# =========================================================

class LearnedPropagation(nn.Module):

    def __init__(self, image_size=IMAGE_SIZE):
        super().__init__()

        self.transfer_real = nn.Parameter(
            torch.zeros(image_size, image_size)
        )

        self.transfer_imag = nn.Parameter(
            torch.zeros(image_size, image_size)
        )

    def _transfer(self):
        return torch.complex(
            self.transfer_real,
            self.transfer_imag
        )

    def forward(self, x):

        H = self._transfer().to(x.device)

        X = torch.fft.fft2(x)

        propagated = torch.fft.ifft2(
            X * H
        ).real

        return propagated

    def adjoint(self, x):

        # Complex conjugate of H
        H = torch.complex(
            self.transfer_real,
            -self.transfer_imag
        ).to(x.device)

        X = torch.fft.fft2(x)

        propagated = torch.fft.ifft2(
            X * H
        ).real

        return propagated


# =========================================================
# TRANSFORM NETWORK
# =========================================================

class TransformNet(nn.Module):

    def __init__(
        self,
        in_channels,
        hidden_channels,
        out_channels
    ):

        super().__init__()

        self.layers = nn.Sequential(

            nn.Conv2d(
                in_channels,
                hidden_channels,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(inplace=False),

            nn.Conv2d(
                hidden_channels,
                hidden_channels,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(inplace=False),

            nn.Conv2d(
                hidden_channels,
                out_channels,
                kernel_size=3,
                padding=1
            )
        )

    def forward(self, x):

        return self.layers(x)


# =========================================================
# FISTA-NET
# =========================================================

class FISTANet(nn.Module):

    def __init__(
        self,
        stages=STAGES,
        feature_channels=FEATURE_CHANNELS,
        image_size=IMAGE_SIZE
    ):

        super().__init__()

        self.stages = stages

        # -------------------------------------------------
        # Learnable FISTA parameters
        # -------------------------------------------------

        self.mu_raw = nn.Parameter(
            torch.zeros(stages)
        )

        self.theta_raw = nn.Parameter(
            torch.zeros(stages)
        )

        self.rho_raw = nn.Parameter(
            torch.zeros(stages)
        )

        # -------------------------------------------------
        # Holographic propagation operator
        # -------------------------------------------------

        self.operator = LearnedPropagation(
            image_size
        )

        # -------------------------------------------------
        # Initial reconstruction
        # -------------------------------------------------

        self.initializer = nn.Sequential(

            nn.Conv2d(
                1,
                feature_channels,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(inplace=False),

            nn.Conv2d(
                feature_channels,
                1,
                kernel_size=3,
                padding=1
            )
        )

        # -------------------------------------------------
        # Learned gradient networks
        # -------------------------------------------------

        self.learned_gradient = nn.ModuleList([

            nn.Sequential(

                nn.Conv2d(
                    1,
                    feature_channels,
                    kernel_size=3,
                    padding=1
                ),

                nn.ReLU(inplace=False),

                nn.Conv2d(
                    feature_channels,
                    1,
                    kernel_size=3,
                    padding=1
                )
            )

            for _ in range(stages)
        ])

        # -------------------------------------------------
        # Proximal operator
        # -------------------------------------------------

        self.proximal = nn.Module()

        self.proximal.analysis = TransformNet(
            1,
            feature_channels,
            feature_channels
        )

        self.proximal.synthesis = TransformNet(
            feature_channels,
            feature_channels,
            1
        )

    # =====================================================
    # FISTA UTILITIES
    # =====================================================

    @staticmethod
    def positive(x):

        return F.softplus(x) + 1e-6

    @staticmethod
    def soft_threshold(x, theta):

        theta = torch.abs(theta)

        return torch.sign(x) * F.relu(
            torch.abs(x) - theta
        )

    @staticmethod
    def normalize(x):

        x_min = x.amin(
            dim=(2, 3),
            keepdim=True
        )

        x_max = x.amax(
            dim=(2, 3),
            keepdim=True
        )

        return (
            x - x_min
        ) / (
            x_max - x_min + 1e-8
        )

    # =====================================================
    # FORWARD
    # =====================================================

    def forward(self, y):

        # Normalize holographic input
        y = self.normalize(y)

        y_original = y.clone()

        # Initial estimate
        x = self.initializer(y)

        previous = x.clone()

        # -------------------------------------------------
        # FISTA iterations
        # -------------------------------------------------

        for k in range(self.stages):

            # Forward propagation
            propagated = self.operator(x)

            # Data fidelity residual
            residual = propagated - y_original

            # Physical gradient
            gradient_physical = self.operator.adjoint(
                residual
            )

            # Learned gradient
            gradient = self.learned_gradient[k](
                gradient_physical
            )

            # Step size
            mu = self.positive(
                self.mu_raw[k]
            )

            update = x - mu * gradient

            # -------------------------------------------------
            # Proximal operator
            # -------------------------------------------------

            z = self.proximal.analysis(
                update
            )

            theta = torch.abs(
                self.theta_raw[k]
            )

            z = self.soft_threshold(
                z,
                theta
            )

            proximal = self.proximal.synthesis(
                z
            )

            # -------------------------------------------------
            # FISTA acceleration
            # -------------------------------------------------

            rho = torch.tanh(
                self.rho_raw[k]
            )

            current = (
                proximal
                + rho * (proximal - previous)
            )

            previous = proximal

            x = current

        return x


# =========================================================
# LOAD MODEL
# =========================================================

def get_model():

    global _model

    if _model is None:

        if not MODEL_PATH.exists():

            raise FileNotFoundError(
                f"FISTA-Net checkpoint not found:\n"
                f"{MODEL_PATH}"
            )

        print(
            "Loading FISTA-Net reconstruction model..."
        )

        checkpoint = torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=False
        )

        _model = FISTANet().to(DEVICE)

        # IMPORTANT:
        # strict=True ensures the architecture exactly
        # matches the checkpoint.

        _model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True
        )

        _model.eval()

        print(
            f"FISTA-Net loaded successfully "
            f"(epoch {checkpoint.get('epoch', '?')})"
        )

    return _model


# =========================================================
# IMAGE RECONSTRUCTION
# =========================================================

@torch.no_grad()
def reconstruct_image(image):

    model = get_model()

    # -----------------------------------------------------
    # Convert input to grayscale
    # -----------------------------------------------------

    if isinstance(image, Image.Image):

        pil_image = image.convert("L")

    elif isinstance(image, np.ndarray):

        if image.ndim == 3:
            image = image[..., 0]

        pil_image = Image.fromarray(
            image.astype(np.uint8)
        ).convert("L")

    else:

        raise TypeError(
            "Unsupported image type for reconstruction."
        )

    # Keep original dimensions
    original_size = pil_image.size

    # -----------------------------------------------------
    # Resize to training/inference size
    # -----------------------------------------------------

    resized = pil_image.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.BICUBIC
    )

    # -----------------------------------------------------
    # Convert to tensor
    # -----------------------------------------------------

    image_array = np.asarray(
        resized,
        dtype=np.float32
    ) / 255.0

    tensor = torch.from_numpy(
        image_array
    ).unsqueeze(0).unsqueeze(0)

    tensor = tensor.to(DEVICE)

    # -----------------------------------------------------
    # Reconstruction
    # -----------------------------------------------------

    output = model(tensor)

    # Raw output is mostly negative: rescale to 0-1 for display
    output = (output - output.min()) / (output.max() - output.min() + 1e-8)

    output_np = (
        output[0, 0]
        .cpu()
        .numpy()
    )

    # -----------------------------------------------------
    # Convert back to PIL
    # -----------------------------------------------------

    reconstructed = Image.fromarray(
        (
            output_np * 255
        ).clip(
            0,
            255
        ).astype(
            np.uint8
        )
    )

    # Restore original image dimensions
    reconstructed = reconstructed.resize(
        original_size,
        Image.BICUBIC
    )

    # -----------------------------------------------------
    # UI metrics
    # -----------------------------------------------------

    metrics = {

        "Model": "FISTA-Net",

        "Stages": STAGES,

        "Input Size":
            f"{original_size[0]} × "
            f"{original_size[1]}",

        "Inference Size":
            f"{IMAGE_SIZE} × "
            f"{IMAGE_SIZE}",

        "Device":
            str(DEVICE)
    }

    return reconstructed, metrics