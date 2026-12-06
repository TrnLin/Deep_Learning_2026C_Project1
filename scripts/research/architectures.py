"""Research architecture library for 32x32 centred log-Fourier magnitude spectra.

Every builder obeys the p1.models contract:
- Input:  (None, 32, 32) float32 in [0, 1]
- Output: (None, 9) float32 softmax probabilities in CLASSES order
- 100% built-in Keras layers only (loads with plain keras.models.load_model, no custom objects).

Architecture families implemented here:
1. DualDomain / Physics-Informed Spectral-Spatial Networks:
   - dual_logac_cnn: Spectrum + multi-scale softsign-compressed Autocorrelation, Patterson & Cepstrum
                     (exact 2D Real-Even IFFT via frozen C^T F C - S^T F S) + Polar Coords.
   - ffc_specnet:    Fast Fourier Convolution / Global Spectral-Spatial Mixing ResNet (Chi et al., NeurIPS 2020)
                     alternating between frequency space and spatial space inside the network.
   - fourier_mellin: Dual-branch Cartesian Spectrum + Log-Polar (log r, theta in [0, pi)) Equivariant CNN.
2. Coordinate- & Periodicity-Aware Modern CNNs:
   - spec_resnet_ca: Toroidal (circular-padded) Pre-Act / SE + Coordinate-Attention ResNet with Polar CoordConv,
                     anti-aliased downsampling, Swish activation, and position-preserving head.
   - spec_convnext:  Multi-scale Large-Kernel + Directional Strip-Conv (1x7 + 7x1) ConvNeXt-style spectral CNN.
   - cnn_modern:     Upgraded cnn_base (circular padding, polar coords, Swish, SE, 2 convs in stage 3, bottleneck head).
3. Hybrid Conv + Frequency-Token Transformer:
   - freq_former:    2 conv stages (32->16->8) + Pre-LN Multi-Head Self-Attention over 64 frequency tokens
                     with fixed 2D polar/sinusoidal positional encodings (explicit non-local harmonic coupling!).
"""
import math

import keras
import numpy as np
from keras import layers


# ==============================================================================
# Physics-Informed Zero-Trainable-Param Built-in Keras Primitives
# ==============================================================================

def _dft_matrices(n=32, centered=True):
    """Exact real-even 2D DFT/IFFT cosine & sine factor matrices (n, n):
    For real point-symmetric F, fftshift(Re(IFFT2(ifftshift(F)))) = C^T F C - S^T F S.
    """
    u = np.arange(n)[:, None]
    k = np.arange(n)[None, :]
    if centered:
        freq = (u - n // 2) % n
        pos = (k - n // 2) % n
    else:
        freq, pos = u, k
    angle = 2.0 * np.pi * (freq * pos) / n
    c = (np.cos(angle) / n).astype(np.float32)
    s = (np.sin(angle) / n).astype(np.float32)
    return c, s


def apply_real_even_ifft2d(x_2d, name_prefix="ifft"):
    """Exact 2D Real-Even IFFT on (B, 32, 32) using 100% built-in Keras layers (0 trainable params)."""
    c, s = _dft_matrices(32, centered=True)
    c1 = layers.Dense(32, use_bias=False, trainable=False, kernel_initializer=keras.initializers.Constant(c), name=f"{name_prefix}_c1")
    c2 = layers.Dense(32, use_bias=False, trainable=False, kernel_initializer=keras.initializers.Constant(c), name=f"{name_prefix}_c2")
    s1 = layers.Dense(32, use_bias=False, trainable=False, kernel_initializer=keras.initializers.Constant(s), name=f"{name_prefix}_s1")
    s2 = layers.Dense(32, use_bias=False, trainable=False, kernel_initializer=keras.initializers.Constant(s), name=f"{name_prefix}_s2")
    cc = layers.Permute((2, 1))(c2(layers.Permute((2, 1))(c1(x_2d))))
    ss = layers.Permute((2, 1))(s2(layers.Permute((2, 1))(s1(x_2d))))
    return layers.Subtract(name=f"{name_prefix}_out")([cc, ss])


def polar_coord_map(n=32):
    """5 point-symmetry-respecting frequency coordinate channels (n, n, 5):
    [r/r_max, cos(2*theta), sin(2*theta), cos(4*theta), sin(4*theta)].
    Point symmetry (theta -> theta + pi) leaves 2*theta and 4*theta invariant!
    """
    rr, cc = np.indices((n, n), dtype=np.float32) - (n // 2)
    r = np.hypot(rr, cc)
    r_norm = r / np.maximum(r.max(), 1e-6)
    theta = np.arctan2(rr, cc)
    # Zero out angular channels cleanly at DC (r == 0)
    nonzero = (r > 0).astype(np.float32)
    feats = np.stack([
        r_norm,
        np.cos(2.0 * theta) * nonzero,
        np.sin(2.0 * theta) * nonzero,
        np.cos(4.0 * theta) * nonzero,
        np.sin(4.0 * theta) * nonzero,
    ], axis=-1).astype(np.float32)
    return feats


def attach_const_spatial(x_4d, const_map, name="const_coords"):
    """Broadcast a fixed (H, W, C) constant spatial tensor to (B, H, W, C) using built-in layers only (0 trainable params)."""
    h, w, c = const_map.shape
    flat = const_map.reshape(-1).astype(np.float32)
    # Produce a (B, 1) anchor, multiply by frozen zero kernel + frozen constant bias -> exact (B, H*W*C)
    anchor = layers.GlobalAveragePooling2D()(layers.Cropping2D(((0, h - 1), (0, w - 1)))(x_4d))
    anchor = layers.Dense(1, use_bias=False, trainable=False, kernel_initializer="zeros", name=f"{name}_zero")(anchor)
    emitted = layers.Dense(
        h * w * c,
        use_bias=True,
        trainable=False,
        kernel_initializer="zeros",
        bias_initializer=keras.initializers.Constant(flat),
        name=f"{name}_emit",
    )(anchor)
    return layers.Reshape((h, w, c), name=f"{name}_reshape")(emitted)


def circular_pad2d(x, pad=1):
    """Exact toroidal (periodic) 2D padding using built-in Cropping2D + Concatenate (0 params!).
    Matches the exact periodicity of the 2D Discrete Fourier Transform!
    """
    h, w = x.shape[1], x.shape[2]
    top = layers.Cropping2D(((h - pad, 0), (0, 0)))(x)
    bot = layers.Cropping2D(((0, h - pad), (0, 0)))(x)
    x = layers.Concatenate(axis=1)([top, x, bot])
    left = layers.Cropping2D(((0, 0), (w - pad, 0)))(x)
    right = layers.Cropping2D(((0, 0), (0, w - pad)))(x)
    return layers.Concatenate(axis=2)([left, x, right])


def circ_conv_block(x, filters, kernel_size=3, strides=1, act="swish", circular=True):
    pad = kernel_size // 2
    if circular and pad > 0:
        x = circular_pad2d(x, pad=pad)
        padding = "valid"
    else:
        padding = "same"
    x = layers.Conv2D(filters, kernel_size, strides=strides, padding=padding, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    return layers.Activation(act)(x) if act else x


def se_block(x, ratio=8):
    ch = x.shape[-1]
    s = layers.GlobalAveragePooling2D()(x)
    s = layers.Dense(max(ch // ratio, 8), activation="swish")(s)
    s = layers.Dense(ch, activation="sigmoid")(s)
    s = layers.Reshape((1, 1, ch))(s)
    return layers.Multiply()([x, s])


def coord_attention(x, ratio=8):
    """Coordinate Attention (Hou et al., CVPR 2021) — built-in Keras layers only.
    Preserves directional horizontal/vertical frequency structure rather than collapsing to a single scalar.
    """
    h, w, ch = x.shape[1], x.shape[2], x.shape[-1]
    mid = max(ch // ratio, 8)
    # Pool along W -> (B, H, 1, C) and along H -> (B, 1, W, C)
    xh = layers.AveragePooling2D((1, w))(x)  # (B, H, 1, C)
    xw = layers.Permute((2, 1, 3))(layers.AveragePooling2D((h, 1))(x))  # (B, W, 1, C)
    cat = layers.Concatenate(axis=1)([xh, xw])  # (B, H+W, 1, C)
    y = layers.Conv2D(mid, 1, use_bias=False)(cat)
    y = layers.BatchNormalization()(y)
    y = layers.Activation("swish")(y)
    yh = layers.Cropping2D(((0, w), (0, 0)))(y)  # (B, H, 1, mid)
    yw = layers.Permute((2, 1, 3))(layers.Cropping2D(((h, 0), (0, 0)))(y))  # (B, 1, W, mid)
    ah = layers.Conv2D(ch, 1, activation="sigmoid")(yh)
    aw = layers.Conv2D(ch, 1, activation="sigmoid")(yw)
    return layers.Multiply()([x, ah, aw])


def build_physics_channels(inp, log_range=4.6):
    """Compute multi-scale physics spatial maps from spectrum inp (B, 32, 32) using built-in layers only:
      - Cepstrum: IFFT2(x) (exact, invariant to unknown log_range M!)
      - Multi-scale Softsign-Compressed Patterson: softsign(k * IFFT2(expm1(M*x)))
      - Multi-scale Softsign-Compressed Autocorrelation: softsign(k * IFFT2(expm1(M*x)^2))
    Softsign(k * A) compresses the huge 100x origin spike at (16, 16) to 1.0 while keeping fine off-center
    stroke-pair correlations in the linear regime!
    """
    cep = apply_real_even_ifft2d(inp, "cep")
    # Normalized magnitude: (exp(M*x) - 1) / exp(M) in [0, 1]
    scale = math.exp(-log_range)
    mag = layers.Rescaling(scale, offset=-scale)(
        layers.Activation("exponential")(layers.Rescaling(log_range)(inp))
    )
    pat = apply_real_even_ifft2d(mag, "pat")
    ac = apply_real_even_ifft2d(layers.Multiply()([mag, mag]), "ac")

    # Multi-scale softsign compression (eliminates origin-spike domination!)
    maps = [
        layers.Activation("softsign")(layers.Rescaling(15.0)(cep)),
        layers.Activation("softsign")(layers.Rescaling(120.0)(cep)),
        layers.Activation("softsign")(layers.Rescaling(25.0)(pat)),
        layers.Activation("softsign")(layers.Rescaling(250.0)(pat)),
        layers.Activation("softsign")(layers.Rescaling(60.0)(ac)),
        layers.Activation("softsign")(layers.Rescaling(600.0)(ac)),
    ]
    return layers.Concatenate(axis=-1)([layers.Reshape((32, 32, 1))(m) for m in maps])


def _log_polar_matrix(n_r=16, n_theta=32, size=32):
    """Bilinear resampling matrix (size*size -> n_r*n_theta) mapping Cartesian spectrum to (log r, theta in [0, pi)).
    Exploits exact point symmetry: theta in [0, pi) covers the full non-redundant spectrum!
    """
    r_vals = np.geomspace(1.0, 16.0, n_r)
    t_vals = np.linspace(0.0, np.pi, n_theta, endpoint=False)
    W = np.zeros((size * size, n_r * n_theta), dtype=np.float32)
    col_idx = 0
    for r in r_vals:
        for th in t_vals:
            rr = 16.0 + r * np.sin(th)
            cc = 16.0 + r * np.cos(th)
            r0, c0 = int(np.floor(rr)), int(np.floor(cc))
            fr, fc = rr - r0, cc - c0
            for dr, wr in ((0, 1.0 - fr), (1, fr)):
                for dc, wc in ((0, 1.0 - fc), (1, fc)):
                    ri, ci = (r0 + dr) % size, (c0 + dc) % size
                    W[ri * size + ci, col_idx] += wr * wc
            col_idx += 1
    return W


# ==============================================================================
# Family 1: Physics-Informed Dual-Domain & Spectral-Spatial Mixing Networks
# ==============================================================================

def build_dual_logac_cnn(width=24, dropout=0.3, use_polar=True, circular=True):
    """Dual-branch Spectrum + Multi-Scale Softsign-Autocorrelation/Patterson/Cepstrum CNN."""
    inp = keras.Input((32, 32), name="spectrum")
    spec = layers.Reshape((32, 32, 1))(inp)
    phys = build_physics_channels(inp)  # (B, 32, 32, 6)
    coords = attach_const_spatial(spec, polar_coord_map(32), "polar") if use_polar else None

    s_in = layers.Concatenate()([spec, coords]) if use_polar else spec
    p_in = layers.Concatenate()([phys, coords]) if use_polar else phys

    def res_stage(t, filters, blocks=2, pool=True, circ=True):
        t = circ_conv_block(t, filters, 3, circular=circ)
        for _ in range(blocks - 1):
            sc = t
            y = circ_conv_block(t, filters, 3, circular=circ)
            y = circ_conv_block(y, filters, 3, act=None, circular=circ)
            y = se_block(y)
            t = layers.Activation("swish")(layers.Add()([sc, y]))
        if pool:
            t = layers.MaxPooling2D(2)(t)
        return t

    # Stage 1 (32 -> 16)
    sa = res_stage(s_in, width, blocks=2, pool=True, circ=circular)
    sb = res_stage(p_in, width, blocks=2, pool=True, circ=False)
    # Cross-domain gating fusion at 16x16!
    fused16 = layers.Concatenate()([sa, sb])
    gate_a = layers.Conv2D(width, 1, activation="sigmoid")(fused16)
    gate_b = layers.Conv2D(width, 1, activation="sigmoid")(fused16)
    sa = layers.Add()([sa, layers.Multiply()([sb, gate_a])])
    sb = layers.Add()([sb, layers.Multiply()([sa, gate_b])])

    # Stage 2 (16 -> 8)
    sa = res_stage(sa, width * 2, blocks=2, pool=True, circ=circular)
    sb = res_stage(sb, width * 2, blocks=2, pool=True, circ=False)

    # Fuse at 8x8 -> Stage 3 (8 -> 4)
    x = layers.Concatenate()([sa, sb])
    x = circ_conv_block(x, width * 4, 3, circular=False)
    x = coord_attention(x)
    x = layers.MaxPooling2D(2)(x)  # 4x4
    x = layers.Dropout(dropout)(layers.Flatten()(x))
    out = layers.Dense(9, activation="softmax")(x)
    return keras.Model(inp, out, name=f"dual_logac_w{width}")


def build_ffc_specnet(width=32, dropout=0.3):
    """Fast Fourier Convolution / Global Spectral-Spatial Mixing Network.
    Uses exact fixed 2D cosine/sine DFT matrices to switch channels between spectral and spatial domains
    at 16x16 and 8x8 resolutions, providing full-image global receptive field at tiny MAC cost.
    """
    inp = keras.Input((32, 32), name="spectrum")
    spec = layers.Reshape((32, 32, 1))(inp)
    phys = build_physics_channels(inp)
    coords = attach_const_spatial(spec, polar_coord_map(32), "polar")
    x = layers.Concatenate()([spec, phys, coords])  # 12 channels

    def global_spectral_mix(t, name_prefix):
        """Apply separable 2D cosine transform along H,W, 1x1 channel mix in dual domain, inverse cosine."""
        h = t.shape[1]
        c = t.shape[-1]
        u = np.arange(h)[:, None]
        k = np.arange(h)[None, :]
        # Orthonormal DCT-II matrix: exact, real, symmetric-friendly, unitary (D^T D = I)!
        D = np.cos(np.pi * (u + 0.5) * k / h) * np.sqrt(2.0 / h)
        D[:, 0] /= np.sqrt(2.0)
        D = D.astype(np.float32)
        DT = D.T.copy()

        # Split channels: half local 3x3 conv, half global DCT-domain mixing (FFC principle!)
        half = c // 2
        # Channel projections act as clean soft local/global split without slicing Lambda
        g = layers.Conv2D(half, 1, use_bias=False)(t)
        g = layers.BatchNormalization()(g)
        # Forward 2D DCT: (B, H, W, half) -> permute to (B, half, H, W) -> Dense(H, D) on W -> permute -> Dense(H, D) on H
        g = layers.Permute((3, 1, 2))(g)  # (B, half, H, W)
        g = layers.Dense(h, use_bias=False, trainable=False, kernel_initializer=keras.initializers.Constant(D), name=f"{name_prefix}_dct_w")(g)
        g = layers.Permute((1, 3, 2))(g)  # (B, half, W, H)
        g = layers.Dense(h, use_bias=False, trainable=False, kernel_initializer=keras.initializers.Constant(D), name=f"{name_prefix}_dct_h")(g)
        g = layers.Permute((3, 2, 1))(g)  # (B, H, W, half) in dual domain!
        # Dual-domain non-linear channel mixing (each point in dual domain affects EVERY pixel!)
        g = layers.Conv2D(half, 1, use_bias=False)(g)
        g = layers.BatchNormalization()(g)
        g = layers.Activation("swish")(g)
        g = layers.Conv2D(half, 1, use_bias=False)(g)
        # Inverse 2D DCT (D^T)
        g = layers.Permute((3, 1, 2))(g)
        g = layers.Dense(h, use_bias=False, trainable=False, kernel_initializer=keras.initializers.Constant(DT), name=f"{name_prefix}_idct_w")(g)
        g = layers.Permute((1, 3, 2))(g)
        g = layers.Dense(h, use_bias=False, trainable=False, kernel_initializer=keras.initializers.Constant(DT), name=f"{name_prefix}_idct_h")(g)
        g = layers.Permute((3, 2, 1))(g)  # back to (B, H, W, half)

        loc = layers.Conv2D(half, 3, padding="same", use_bias=False)(t)
        loc = layers.BatchNormalization()(loc)
        loc = layers.Activation("swish")(loc)
        out = layers.Concatenate()([loc, g])
        out = layers.Conv2D(c, 1, use_bias=False)(out)
        out = layers.BatchNormalization()(out)
        return layers.Activation("swish")(layers.Add()([t, out]))

    # Stage 1: 32x32
    x = circ_conv_block(x, width, 3, circular=True)
    x = circ_conv_block(x, width, 3, circular=True)
    x = layers.MaxPooling2D(2)(x)  # 16x16

    # Stage 2: 16x16 with FFC Global Mixing
    x = circ_conv_block(x, width * 2, 3, circular=False)
    x = global_spectral_mix(x, "ffc16_1")
    x = global_spectral_mix(x, "ffc16_2")
    x = layers.MaxPooling2D(2)(x)  # 8x8

    # Stage 3: 8x8 with FFC Global Mixing
    x = circ_conv_block(x, width * 4, 3, circular=False)
    x = global_spectral_mix(x, "ffc8_1")
    x = global_spectral_mix(x, "ffc8_2")
    x = layers.MaxPooling2D(2)(x)  # 4x4

    x = layers.Dropout(dropout)(layers.Flatten()(x))
    out = layers.Dense(9, activation="softmax")(x)
    return keras.Model(inp, out, name=f"ffc_specnet_w{width}")


def build_fourier_mellin_net(width=24, dropout=0.3):
    """Dual-branch Cartesian Spectrum + Log-Polar (Fourier-Mellin) CNN.
    In (log r, theta) space, digit rotation = horizontal shift, digit scaling = vertical shift!
    """
    inp = keras.Input((32, 32), name="spectrum")
    spec = layers.Reshape((32, 32, 1))(inp)
    coords = attach_const_spatial(spec, polar_coord_map(32), "polar")

    # Fixed Log-Polar resampling (16 radial x 32 angular in [0, pi))
    W_lp = _log_polar_matrix(16, 32, 32)
    lp = layers.Dense(
        16 * 32,
        use_bias=False,
        trainable=False,
        kernel_initializer=keras.initializers.Constant(W_lp),
        name="log_polar_resample",
    )(layers.Flatten()(inp))
    lp = layers.Reshape((16, 32, 1))(lp)

    # Branch A: Cartesian (32 -> 16 -> 8 -> 4)
    a = circ_conv_block(layers.Concatenate()([spec, coords]), width, 3, circular=True)
    a = circ_conv_block(a, width, 3, circular=True)
    a = layers.MaxPooling2D(2)(a)
    a = circ_conv_block(a, width * 2, 3, circular=False)
    a = circ_conv_block(a, width * 2, 3, circular=False)
    a = se_block(a)
    a = layers.MaxPooling2D(2)(a)
    a = circ_conv_block(a, width * 4, 3, circular=False)
    a = layers.MaxPooling2D(2)(a)

    # Branch B: Log-Polar (16x32 -> 8x16 -> 4x8 -> 2x4), periodic along theta (width)!
    def pad_theta(t, p=1):
        w = t.shape[2]
        return layers.Concatenate(axis=2)([
            layers.Cropping2D(((0, 0), (w - p, 0)))(t),
            t,
            layers.Cropping2D(((0, 0), (0, w - p)))(t),
        ])

    def lp_conv(t, f):
        t = pad_theta(t, 1)
        t = layers.ZeroPadding2D(((1, 1), (0, 0)))(t)
        t = layers.Conv2D(f, 3, padding="valid", use_bias=False)(t)
        t = layers.BatchNormalization()(t)
        return layers.Activation("swish")(t)

    b = lp_conv(lp, width)
    b = lp_conv(b, width)
    b = layers.MaxPooling2D(2)(b)  # 8x16
    b = lp_conv(b, width * 2)
    b = lp_conv(b, width * 2)
    b = se_block(b)
    b = layers.MaxPooling2D(2)(b)  # 4x8
    b = lp_conv(b, width * 4)
    b = layers.MaxPooling2D(2)(b)  # 2x4

    feat = layers.Dropout(dropout)(layers.Concatenate()([layers.Flatten()(a), layers.Flatten()(b)]))
    out = layers.Dense(9, activation="softmax")(feat)
    return keras.Model(inp, out, name=f"fourier_mellin_w{width}")


# ==============================================================================
# Family 2: Coordinate- & Periodicity-Aware Modern CNNs
# ==============================================================================

def build_spec_resnet_ca(width=32, blocks=(2, 2, 2), dropout=0.3, use_polar=True, use_physics=False):
    """Toroidal Circular-Padded SE + Coordinate-Attention ResNet with Polar CoordConv and Flatten head."""
    inp = keras.Input((32, 32), name="spectrum")
    spec = layers.Reshape((32, 32, 1))(inp)
    parts = [spec]
    if use_physics:
        parts.append(build_physics_channels(inp))
    if use_polar:
        parts.append(attach_const_spatial(spec, polar_coord_map(32), "polar"))
    x = layers.Concatenate()(parts) if len(parts) > 1 else spec

    x = circ_conv_block(x, width, 3, circular=True)

    def res_ca_block(t, filters, downsample=False, circular=False):
        sc = t
        if downsample:
            # Anti-aliased residual shortcut (AvgPool2D + 1x1 conv)
            sc = layers.AveragePooling2D(2)(sc)
            sc = layers.Conv2D(filters, 1, use_bias=False)(sc)
            sc = layers.BatchNormalization()(sc)
            y = circ_conv_block(t, filters, 3, strides=2, circular=circular)
        else:
            if t.shape[-1] != filters:
                sc = layers.Conv2D(filters, 1, use_bias=False)(sc)
                sc = layers.BatchNormalization()(sc)
            y = circ_conv_block(t, filters, 3, circular=circular)
        y = circ_conv_block(y, filters, 3, act=None, circular=circular)
        y = coord_attention(y)
        return layers.Activation("swish")(layers.Add()([sc, y]))

    for stage, n_blk in enumerate(blocks):
        f = width * (2 ** stage)
        for b in range(n_blk):
            x = res_ca_block(x, f, downsample=(stage > 0 and b == 0), circular=(stage == 0))

    # 8x8 -> 4x4 with anti-aliased pool, compact 1x1 channel compression if needed
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(dropout)(layers.Flatten()(x))
    out = layers.Dense(9, activation="softmax")(x)
    tag = "phys_" if use_physics else ""
    return keras.Model(inp, out, name=f"spec_resnet_ca_{tag}w{width}")


def build_cnn_modern(width=32, dropout=0.3, use_polar=True, use_physics=False):
    """Lean, ultra-fast upgraded cnn_base: circular pad stage 1, polar coords, Swish, SE, (2,2,2) convs."""
    inp = keras.Input((32, 32), name="spectrum")
    spec = layers.Reshape((32, 32, 1))(inp)
    parts = [spec]
    if use_physics:
        parts.append(build_physics_channels(inp))
    if use_polar:
        parts.append(attach_const_spatial(spec, polar_coord_map(32), "polar"))
    x = layers.Concatenate()(parts) if len(parts) > 1 else spec

    for stage, n_convs in enumerate((2, 2, 2)):
        f = width * (2 ** stage)
        for _ in range(n_convs):
            x = circ_conv_block(x, f, 3, circular=(stage == 0))
        x = se_block(x)
        x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(dropout)(layers.Flatten()(x))
    out = layers.Dense(9, activation="softmax")(x)
    tag = "phys_" if use_physics else ""
    return keras.Model(inp, out, name=f"cnn_modern_{tag}w{width}")


def build_strip_convnext(width=32, dropout=0.3, use_polar=True):
    """Multi-scale Directional Strip-Conv (1x7 + 7x1) + 5x5 Depthwise ConvNeXt-style Spectral Network.
    Strip convolutions directly align with the elongated radial spectral ridges produced by digit strokes!
    """
    inp = keras.Input((32, 32), name="spectrum")
    spec = layers.Reshape((32, 32, 1))(inp)
    x = layers.Concatenate()([spec, attach_const_spatial(spec, polar_coord_map(32), "polar")]) if use_polar else spec

    x = circ_conv_block(x, width, 3, circular=True)
    x = circ_conv_block(x, width, 3, circular=True)

    def strip_block(t, dim, k=5):
        sc = t
        # Multi-branch depthwise: square kxk + horizontal 1x(k+2) + vertical (k+2)x1
        d1 = layers.DepthwiseConv2D(k, padding="same", use_bias=False)(t)
        d2 = layers.DepthwiseConv2D((1, k + 2), padding="same", use_bias=False)(t)
        d3 = layers.DepthwiseConv2D((k + 2, 1), padding="same", use_bias=False)(t)
        y = layers.Add()([d1, d2, d3])
        y = layers.BatchNormalization()(y)
        # Inverted bottleneck 1x1 FFN
        y = layers.Conv2D(dim * 2, 1, use_bias=False)(y)
        y = layers.BatchNormalization()(y)
        y = layers.Activation("gelu")(y)
        y = layers.Conv2D(dim, 1, use_bias=False)(y)
        y = layers.BatchNormalization()(y)
        y = se_block(y)
        return layers.Add()([sc, y])

    # 32 -> 16 -> 8 -> 4
    x = strip_block(x, width, k=5)
    x = layers.MaxPooling2D(2)(x)  # 16x16
    x = circ_conv_block(x, width * 2, 3, circular=False)
    x = strip_block(x, width * 2, k=5)
    x = strip_block(x, width * 2, k=5)
    x = layers.MaxPooling2D(2)(x)  # 8x8
    x = circ_conv_block(x, width * 4, 3, circular=False)
    x = strip_block(x, width * 4, k=3)
    x = layers.MaxPooling2D(2)(x)  # 4x4

    x = layers.Dropout(dropout)(layers.Flatten()(x))
    out = layers.Dense(9, activation="softmax")(x)
    return keras.Model(inp, out, name=f"strip_convnext_w{width}")


# ==============================================================================
# Family 3: Hybrid Conv + Frequency-Token Transformer (FreqFormer / CoAtNet-Mini)
# ==============================================================================

def _sinusoidal_2d_pos(h=8, w=8, d=96):
    """Fixed 2D sinusoidal + polar positional encoding for (h*w, d) frequency tokens (0 trainable params)."""
    assert d % 4 == 0
    yy, xx = np.indices((h, w), dtype=np.float32) - (h / 2.0 - 0.5)
    yy, xx = yy.reshape(-1, 1), xx.reshape(-1, 1)
    dim_q = d // 4
    freqs = np.exp(np.linspace(0, -math.log(20.0), dim_q)).reshape(1, -1)
    pe = np.concatenate([
        np.sin(yy * freqs), np.cos(yy * freqs),
        np.sin(xx * freqs), np.cos(xx * freqs),
    ], axis=-1).astype(np.float32)
    return pe.reshape(h, w, d) * 0.2


def build_freq_former(width=32, d_model=96, n_heads=4, n_layers=2, dropout=0.25, use_physics=True):
    """Hybrid Conv + Multi-Head Self-Attention over 8x8 = 64 frequency-region tokens.
    Explicitly captures non-local harmonic coupling (u,v) <-> (2u,2v) <-> (-v,u) across the entire spectrum!
    """
    inp = keras.Input((32, 32), name="spectrum")
    spec = layers.Reshape((32, 32, 1))(inp)
    parts = [spec, attach_const_spatial(spec, polar_coord_map(32), "polar")]
    if use_physics:
        parts.append(build_physics_channels(inp))
    x = layers.Concatenate()(parts)

    # Local Conv Stem (32 -> 16 -> 8): extracts local fringe gradients & orientation
    x = circ_conv_block(x, width, 3, circular=True)
    x = circ_conv_block(x, width, 3, circular=True)
    x = layers.MaxPooling2D(2)(x)  # 16x16

    x = circ_conv_block(x, width * 2, 3, circular=False)
    sc = x
    y = circ_conv_block(x, width * 2, 3, circular=False)
    y = circ_conv_block(y, width * 2, 3, act=None, circular=False)
    x = layers.Activation("swish")(layers.Add()([sc, se_block(y)]))
    x = layers.MaxPooling2D(2)(x)  # 8x8

    # Project to d_model & add fixed 2D positional encoding + Conditional PEG (3x3 DWConv)
    x = layers.Conv2D(d_model, 1, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Add()([x, attach_const_spatial(x, _sinusoidal_2d_pos(8, 8, d_model), "pos8")])
    x = layers.Add()([x, layers.DepthwiseConv2D(3, padding="same")(x)])  # Conditional PEG

    # Reshape to 64 frequency tokens: (B, 64, d_model)
    tokens = layers.Reshape((64, d_model))(x)
    key_dim = d_model // n_heads
    for i in range(n_layers):
        # Pre-LN MHSA
        h = layers.LayerNormalization(epsilon=1e-5)(tokens)
        attn = layers.MultiHeadAttention(num_heads=n_heads, key_dim=key_dim, dropout=0.1, name=f"mhsa_{i}")(h, h)
        tokens = layers.Add()([tokens, layers.Dropout(0.1)(attn)])
        # Pre-LN FFN
        h = layers.LayerNormalization(epsilon=1e-5)(tokens)
        ffn = layers.Dense(d_model * 2, activation="gelu")(h)
        ffn = layers.Dropout(0.1)(ffn)
        ffn = layers.Dense(d_model)(ffn)
        tokens = layers.Add()([tokens, layers.Dropout(0.1)(ffn)])

    tokens = layers.LayerNormalization(epsilon=1e-5)(tokens)
    # Reshape back to 8x8, downsample to 4x4 (position-preserving!) + GAP concatenation
    grid = layers.Reshape((8, 8, d_model))(tokens)
    grid4 = layers.AveragePooling2D(2)(grid)
    feat = layers.Concatenate()([
        layers.Flatten()(layers.Conv2D(d_model // 2, 1, activation="swish")(grid4)),
        layers.GlobalAveragePooling2D()(grid),
    ])
    feat = layers.Dropout(dropout)(feat)
    out = layers.Dense(9, activation="softmax")(feat)
    tag = "phys_" if use_physics else ""
    return keras.Model(inp, out, name=f"freq_former_{tag}w{width}_d{d_model}_l{n_layers}")


def build_cnn_base_phys(width=32, dropout=0.3, use_polar=False, act="relu"):
    """Exact cnn_base layout + Physics Channels (Cepstrum + Multi-Scale Softsign Patterson & Autocorrelation).
    Only +1,728 trainable params over cnn_base (159,337 at w=32, 45,113 at w=16)! Ultra-fast on CPU!
    """
    inp = keras.Input((32, 32), name="spectrum")
    spec = layers.Reshape((32, 32, 1))(inp)
    phys = build_physics_channels(inp)
    parts = [spec, phys]
    if use_polar:
        parts.append(attach_const_spatial(spec, polar_coord_map(32), "polar"))
    x = layers.Concatenate()(parts)
    for stage, n_convs in enumerate((2, 2, 1)):
        f = width * (2 ** stage)
        for _ in range(n_convs):
            x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation(act)(x)
        x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(dropout)(layers.Flatten()(x))
    out = layers.Dense(9, activation="softmax")(x)
    tag = "_polar" if use_polar else ""
    return keras.Model(inp, out, name=f"cnn_base_phys{tag}_{act}_w{width}")


def apply_real_even_ifft2d_multi(channels_list, name_prefix="ifft_multi"):
    """Exact 2D Real-Even IFFT on a list of K tensors of shape (B, 32, 32) in ONE vectorized call!
    Only 4,096 non-trainable floats total (0 trainable params) and 100% built-in Keras layers!
    Returns list of K tensors of shape (B, 32, 32).
    """
    c, s = _dft_matrices(32, centered=True)
    k = len(channels_list)
    # Stack into (B, K, 32, 32)
    stacked = layers.Concatenate(axis=1)([layers.Reshape((1, 32, 32))(t) for t in channels_list])
    c1 = layers.Dense(32, use_bias=False, trainable=False, kernel_initializer=keras.initializers.Constant(c), name=f"{name_prefix}_c1")
    c2 = layers.Dense(32, use_bias=False, trainable=False, kernel_initializer=keras.initializers.Constant(c), name=f"{name_prefix}_c2")
    s1 = layers.Dense(32, use_bias=False, trainable=False, kernel_initializer=keras.initializers.Constant(s), name=f"{name_prefix}_s1")
    s2 = layers.Dense(32, use_bias=False, trainable=False, kernel_initializer=keras.initializers.Constant(s), name=f"{name_prefix}_s2")
    # Dense operates on the last axis (axis=3), Permute((1, 3, 2)) swaps axes 2 and 3!
    cc = layers.Permute((1, 3, 2))(c2(layers.Permute((1, 3, 2))(c1(stacked))))
    ss = layers.Permute((1, 3, 2))(s2(layers.Permute((1, 3, 2))(s1(stacked))))
    out = layers.Subtract(name=f"{name_prefix}_out")([cc, ss])  # (B, K, 32, 32)
    # Convert to (B, 32, 32, K)
    return layers.Permute((2, 3, 1), name=f"{name_prefix}_nhwc")(out)


def build_physics_channels_v2(inp):
    """Vectorized Multi-M Physics Channels (0 trainable params, 4k non-trainable floats, 100% built-in Keras):
    Computes exact 2D Real-Even IFFT in ONE batched matmul of:
      - Cepstrum IFFT2(x)
      - Patterson IFFT2(expm1(M*x)) and Autocorrelation IFFT2(expm1(M*x)^2) at M in {4.0, 4.6, 5.2}
    Then applies two softsign compression scales to every spatial map -> 14 spatial channels!
    """
    inputs_list = [inp]
    for m_val in (4.0, 4.6, 5.2):
        sc = math.exp(-m_val)
        mag = layers.Rescaling(sc, offset=-sc)(
            layers.Activation("exponential")(layers.Rescaling(m_val)(inp))
        )
        inputs_list.append(mag)
        inputs_list.append(layers.Multiply()([mag, mag]))
    # (B, 32, 32, 7) exact spatial maps: [cep, pat40, ac40, pat46, ac46, pat52, ac52]
    spatial = apply_real_even_ifft2d_multi(inputs_list, "v2_ifft")
    # Per-channel scale vector for coarse & fine softsign compression (via Depthwise/1x1 frozen Conv2D!)
    coarse_scales = np.array([15.0, 40.0, 80.0, 40.0, 80.0, 40.0, 80.0], dtype=np.float32).reshape(1, 1, 7, 1)
    fine_scales = np.array([120.0, 300.0, 600.0, 300.0, 600.0, 300.0, 600.0], dtype=np.float32).reshape(1, 1, 7, 1)
    c_scaled = layers.DepthwiseConv2D(1, use_bias=False, trainable=False, depthwise_initializer=keras.initializers.Constant(coarse_scales), name="v2_scale_coarse")(spatial)
    f_scaled = layers.DepthwiseConv2D(1, use_bias=False, trainable=False, depthwise_initializer=keras.initializers.Constant(fine_scales), name="v2_scale_fine")(spatial)
    return layers.Concatenate(axis=-1)([
        layers.Activation("softsign")(c_scaled),
        layers.Activation("softsign")(f_scaled),
    ])


def build_cnn_base_physv2(width=32, dropout=0.3, convs_per_stage=(2, 2, 2), act="swish", use_se=False):
    """Multi-M Physics-Informed Spectral-Spatial CNN — fast, compact, 100% built-in Keras layers."""
    inp = keras.Input((32, 32), name="spectrum")
    spec = layers.Reshape((32, 32, 1))(inp)
    phys = build_physics_channels_v2(inp)  # 14 spatial channels!
    x = layers.Concatenate()([spec, phys])
    for stage, n_convs in enumerate(convs_per_stage):
        f = width * (2 ** stage)
        for _ in range(n_convs):
            x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation(act)(x)
        if use_se:
            x = se_block(x)
        x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(dropout)(layers.Flatten()(x))
    out = layers.Dense(9, activation="softmax")(x)
    return keras.Model(inp, out, name=f"cnn_physv2_{act}_w{width}")


def build_dc_sym_phys(width=32, dropout=0.3, convs_per_stage=(2, 2, 2), use_se=True, use_polar=False):
    """DC-Aligned 33->17->9->5 Symmetric Physics-Informed CNN (100% built-in Keras layers!).
    Wraps row 0 -> row 32 and col 0 -> col 32 (exact DFT periodicity!) so DC sits at the exact
    geometric center pixel (16,16) -> (8,8) -> (4,4) -> (2,2) at EVERY resolution!
    Uses stride-2 3x3 valid convolutions for downsampling, preserving exact point symmetry about DC.
    """
    inp = keras.Input((32, 32), name="spectrum")
    spec = layers.Reshape((32, 32, 1))(inp)
    phys = build_physics_channels(inp)
    parts = [spec, phys]
    if use_polar:
        parts.append(attach_const_spatial(spec, polar_coord_map(32), "polar"))
    x = layers.Concatenate()(parts)

    # Periodic wrap 32x32 -> 33x33 so (16, 16) is exact center!
    row0 = layers.Cropping2D(((0, 31), (0, 0)))(x)
    x = layers.Concatenate(axis=1)([x, row0])
    col0 = layers.Cropping2D(((0, 0), (0, 31)))(x)
    x = layers.Concatenate(axis=2)([x, col0])  # (B, 33, 33, C)

    for stage, n_convs in enumerate(convs_per_stage):
        f = width * (2 ** stage)
        for _ in range(n_convs):
            x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation("swish")(x)
        if use_se:
            x = se_block(x)
        # Symmetric stride-2 downsampling: 33 -> 17 -> 9 -> 5 (keeps center pixel exact!)
        x = layers.Conv2D(f, 3, strides=2, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("swish")(x)

    # 5x5 grid with DC at (2, 2); compact 1x1 channel projection keeps params & head lean!
    x = layers.Conv2D(width * 3, 1, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("swish")(x)
    x = layers.Dropout(dropout)(layers.Flatten()(x))
    out = layers.Dense(9, activation="softmax")(x)
    return keras.Model(inp, out, name=f"dc_sym_phys_w{width}")


def build_modern_freq_hybrid(width=32, d_model=96, n_heads=4, n_layers=2, dropout=0.3):
    """Best of our #1 (cnn_modern_phys) and #2 (freq_former) pure feed-forward architectures!
    - Physics Channels (Cepstrum + Softsign Patterson + Softsign AC) + Polar Coords
    - Circular-padded Stage 1 (32->16) + SE Conv Stage 2 (16->8)
    - Parallel Stage 3 at 8x8: Conv-SE branch (local) + 2-layer MHSA Transformer branch (global harmonic coupling!)
    - 100% built-in Keras layers!
    """
    inp = keras.Input((32, 32), name="spectrum")
    spec = layers.Reshape((32, 32, 1))(inp)
    phys = build_physics_channels(inp)
    coords = attach_const_spatial(spec, polar_coord_map(32), "polar")
    x = layers.Concatenate()([spec, phys, coords])

    # Stage 1 (32 -> 16)
    x = circ_conv_block(x, width, 3, circular=True)
    x = circ_conv_block(x, width, 3, circular=True)
    x = se_block(x)
    x = layers.MaxPooling2D(2)(x)

    # Stage 2 (16 -> 8)
    x = circ_conv_block(x, width * 2, 3, circular=False)
    x = circ_conv_block(x, width * 2, 3, circular=False)
    x = se_block(x)
    x = layers.MaxPooling2D(2)(x)

    # Branch A (Local Conv-SE at 8->4)
    a = circ_conv_block(x, width * 4, 3, circular=False)
    a = circ_conv_block(a, width * 4, 3, circular=False)
    a = se_block(a)
    a = layers.MaxPooling2D(2)(a)  # 4x4

    # Branch B (Global Frequency-Token MHSA over 64 tokens at 8x8!)
    t = layers.Conv2D(d_model, 1, use_bias=False)(x)
    t = layers.BatchNormalization()(t)
    t = layers.Add()([t, attach_const_spatial(t, _sinusoidal_2d_pos(8, 8, d_model), "hyb_pos8")])
    tokens = layers.Reshape((64, d_model))(t)
    key_dim = d_model // n_heads
    for i in range(n_layers):
        h = layers.LayerNormalization(epsilon=1e-5)(tokens)
        attn = layers.MultiHeadAttention(num_heads=n_heads, key_dim=key_dim, dropout=0.1, name=f"hyb_mhsa_{i}")(h, h)
        tokens = layers.Add()([tokens, layers.Dropout(0.1)(attn)])
        h = layers.LayerNormalization(epsilon=1e-5)(tokens)
        ffn = layers.Dense(d_model * 2, activation="gelu")(h)
        ffn = layers.Dropout(0.1)(ffn)
        ffn = layers.Dense(d_model)(ffn)
        tokens = layers.Add()([tokens, layers.Dropout(0.1)(ffn)])
    tokens = layers.LayerNormalization(epsilon=1e-5)(tokens)
    b_grid = layers.Reshape((8, 8, d_model))(tokens)
    b4 = layers.AveragePooling2D(2)(b_grid)  # 4x4
    b4 = layers.Conv2D(d_model // 2, 1, activation="swish")(b4)

    feat = layers.Concatenate()([
        layers.Flatten()(a),
        layers.Flatten()(b4),
        layers.GlobalAveragePooling2D()(b_grid),
    ])
    feat = layers.Dropout(dropout)(feat)
    out = layers.Dense(9, activation="softmax")(feat)
    return keras.Model(inp, out, name=f"modern_freq_hybrid_w{width}_d{d_model}")


def build_cnn_phys_polar_se(width=32, convs_per_stage=(2, 2, 1), dropout=0.3, act="swish", use_se=True):
    """Fast, 100% built-in Keras Physics + Polar CoordConv + SE CNN (no circular_pad2d copy overhead!).
    - convs=(2,2,1), w=32 -> ~163k params, ~650ms CPU (matched to current final model!)
    - convs=(2,2,2), w=32 -> ~314k params, ~950ms CPU (faster version of cnn_modern_phys_w32!)
    """
    inp = keras.Input((32, 32), name="spectrum")
    spec = layers.Reshape((32, 32, 1))(inp)
    phys = build_physics_channels(inp)
    coords = attach_const_spatial(spec, polar_coord_map(32), "polar")
    x = layers.Concatenate()([spec, phys, coords])
    for stage, n_convs in enumerate(convs_per_stage):
        f = width * (2 ** stage)
        for _ in range(n_convs):
            x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation(act)(x)
        if use_se:
            x = se_block(x)
        x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(dropout)(layers.Flatten()(x))
    out = layers.Dense(9, activation="softmax")(x)
    depth = "".join(map(str, convs_per_stage))
    return keras.Model(inp, out, name=f"cnn_phys_polar_se_d{depth}_w{width}")


from p1.models.cnn import cnn_base as _p1_cnn_base

ARCHITECTURES = {
    "cnn_base_w32": lambda: _p1_cnn_base(width=32),
    "cnn_base_phys_w32": lambda: build_cnn_base_phys(width=32, use_polar=False, act="relu"),
    "cnn_base_phys_swish_w32": lambda: build_cnn_base_phys(width=32, use_polar=False, act="swish"),
    "cnn_base_phys_w16": lambda: build_cnn_base_phys(width=16, use_polar=False, act="relu"),
    "cnn_phys_polar_se_163k": lambda: build_cnn_phys_polar_se(width=32, convs_per_stage=(2, 2, 1), act="swish", use_se=True),
    "cnn_phys_polar_fast_w28": lambda: build_cnn_phys_polar_se(width=28, convs_per_stage=(2, 2, 2), act="swish", use_se=True),
    "cnn_phys_polar_fast_w32": lambda: build_cnn_phys_polar_se(width=32, convs_per_stage=(2, 2, 2), act="swish", use_se=True),
    "cnn_physv2_w32": lambda: build_cnn_base_physv2(width=32, convs_per_stage=(2, 2, 1), act="swish"),
    "cnn_physv2_deep_w32": lambda: build_cnn_base_physv2(width=32, convs_per_stage=(2, 2, 2), act="swish", use_se=True),
    "cnn_modern_w24": lambda: build_cnn_modern(width=24, use_polar=True, use_physics=False),
    "cnn_modern_phys_w24": lambda: build_cnn_modern(width=24, use_polar=True, use_physics=True),
    "cnn_modern_phys_nopolar_w32": lambda: build_cnn_modern(width=32, use_polar=False, use_physics=True),
    "cnn_modern_w32": lambda: build_cnn_modern(width=32, use_polar=True, use_physics=False),
    "cnn_modern_phys_w32": lambda: build_cnn_modern(width=32, use_polar=True, use_physics=True),
    "dc_sym_phys_w24": lambda: build_dc_sym_phys(width=24, convs_per_stage=(2, 2, 2), use_se=True, use_polar=False),
    "dc_sym_phys_w32": lambda: build_dc_sym_phys(width=32, convs_per_stage=(2, 2, 2), use_se=True, use_polar=False),
    "dc_sym_phys_polar_w32": lambda: build_dc_sym_phys(width=32, convs_per_stage=(2, 2, 2), use_se=True, use_polar=True),
    "modern_freq_hybrid_w24": lambda: build_modern_freq_hybrid(width=24, d_model=80, n_heads=4, n_layers=2),
    "modern_freq_hybrid_w32": lambda: build_modern_freq_hybrid(width=32, d_model=96, n_heads=4, n_layers=2),
    "dual_logac_w20": lambda: build_dual_logac_cnn(width=20),
    "dual_logac_w24": lambda: build_dual_logac_cnn(width=24),
    "ffc_specnet_w24": lambda: build_ffc_specnet(width=24),
    "ffc_specnet_w32": lambda: build_ffc_specnet(width=32),
    "fourier_mellin_w24": lambda: build_fourier_mellin_net(width=24),
    "spec_resnet_ca_w16": lambda: build_spec_resnet_ca(width=16, blocks=(2, 2, 2), use_physics=False),
    "spec_resnet_ca_w24": lambda: build_spec_resnet_ca(width=24, blocks=(2, 2, 2), use_physics=False),
    "spec_resnet_ca_phys_w24": lambda: build_spec_resnet_ca(width=24, blocks=(2, 2, 2), use_physics=True),
    "spec_resnet_ca_w32": lambda: build_spec_resnet_ca(width=32, blocks=(2, 2, 2), use_physics=False),
    "strip_convnext_w24": lambda: build_strip_convnext(width=24),
    "strip_convnext_w32": lambda: build_strip_convnext(width=32),
    "freq_former_w20_d80": lambda: build_freq_former(width=20, d_model=80, n_heads=4, n_layers=2, use_physics=True),
    "freq_former_w24_d96": lambda: build_freq_former(width=24, d_model=96, n_heads=4, n_layers=2, use_physics=True),
    "freq_former_w32_d96": lambda: build_freq_former(width=32, d_model=96, n_heads=4, n_layers=2, use_physics=True),
    "freq_former_nophys_w32": lambda: build_freq_former(width=32, d_model=96, n_heads=4, n_layers=2, use_physics=False),
}


if __name__ == "__main__":
    import os
    import tempfile
    from pathlib import Path
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    from p1.measure import count_macs, count_params

    rng = np.random.default_rng(0)
    x_dummy = rng.random((4, 32, 32), dtype=np.float32)
    print(f"{'Name':26s} | {'Trainable':>10s} | {'NonTrain':>9s} | {'MACs (M)':>9s} | Reload diff")
    print("-" * 78)
    with tempfile.TemporaryDirectory() as tmp:
        for name, fn in ARCHITECTURES.items():
            keras.backend.clear_session()
            m = fn()
            p = count_params(m)
            macs = count_macs(m) / 1e6
            y1 = m.predict(x_dummy, verbose=0)
            path = Path(tmp) / f"{name}.keras"
            m.save(path)
            m2 = keras.models.load_model(path, compile=False)
            y2 = m2.predict(x_dummy, verbose=0)
            diff = float(np.abs(y1 - y2).max())
            assert y1.shape == (4, 9) and diff < 1e-6, f"Failed {name}: {diff}"
            print(f"{name:26s} | {p['params_trainable']:10,d} | {p['params_non_trainable']:9,d} | {macs:9.2f} | {diff:.2e}")
