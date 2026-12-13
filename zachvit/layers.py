"""PyTorch layers and heads from the NeurReps 2026 notebooks."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# ==============================
# Keras-like layers for verified ZACH-ViT port
# ==============================
class KerasGlorotLinear(nn.Module):
    """Linear layer with Keras Dense-like Glorot uniform initialization and bias zeros."""
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features)) if bias else None
        self.reset_parameters()

    def reset_parameters(self):
        fan_in, fan_out = self.weight.shape[1], self.weight.shape[0]
        limit = math.sqrt(6.0 / (fan_in + fan_out))
        nn.init.uniform_(self.weight, -limit, limit)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)


class KerasLayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(normalized_shape))
        self.beta = nn.Parameter(torch.zeros(normalized_shape))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
        return (x - mean) / torch.sqrt(var + self.eps) * self.gamma + self.beta


class KerasLikeMHA(nn.Module):
    """Keras MultiHeadAttention-like parameterization.

    Kernels correspond to Keras shapes:
    q/k/v: (input_dim, num_heads, key_dim), bias: (num_heads, key_dim)
    output: (num_heads, key_dim, output_dim), bias: (output_dim,)
    """
    def __init__(self, input_dim, num_heads, key_dim, output_dim=None, dropout=0.1):
        super().__init__()
        self.input_dim = input_dim
        self.num_heads = num_heads
        self.key_dim = key_dim
        self.inner_dim = num_heads * key_dim
        self.output_dim = output_dim if output_dim is not None else input_dim
        self.dropout_p = dropout
        self.q_kernel = nn.Parameter(torch.empty(input_dim, num_heads, key_dim))
        self.k_kernel = nn.Parameter(torch.empty(input_dim, num_heads, key_dim))
        self.v_kernel = nn.Parameter(torch.empty(input_dim, num_heads, key_dim))
        self.q_bias = nn.Parameter(torch.zeros(num_heads, key_dim))
        self.k_bias = nn.Parameter(torch.zeros(num_heads, key_dim))
        self.v_bias = nn.Parameter(torch.zeros(num_heads, key_dim))
        self.out_kernel = nn.Parameter(torch.empty(num_heads, key_dim, self.output_dim))
        self.out_bias = nn.Parameter(torch.zeros(self.output_dim))
        self.dropout = nn.Dropout(dropout)
        self.reset_parameters()

    def _glorot_(self, tensor, fan_in, fan_out):
        limit = math.sqrt(6.0 / (fan_in + fan_out))
        nn.init.uniform_(tensor, -limit, limit)

    def reset_parameters(self):
        # Keras EinsumDense uses Glorot-like initialization over effective fan-in/fan-out.
        self._glorot_(self.q_kernel, self.input_dim, self.inner_dim)
        self._glorot_(self.k_kernel, self.input_dim, self.inner_dim)
        self._glorot_(self.v_kernel, self.input_dim, self.inner_dim)
        self._glorot_(self.out_kernel, self.inner_dim, self.output_dim)
        nn.init.zeros_(self.q_bias); nn.init.zeros_(self.k_bias); nn.init.zeros_(self.v_bias); nn.init.zeros_(self.out_bias)

    def forward(self, x):
        # x: B,N,D
        q = torch.einsum("bnd,dhk->bnhk", x, self.q_kernel) + self.q_bias
        k = torch.einsum("bnd,dhk->bnhk", x, self.k_kernel) + self.k_bias
        v = torch.einsum("bnd,dhk->bnhk", x, self.v_kernel) + self.v_bias
        # B,H,N,K
        q = q.permute(0, 2, 1, 3)
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)
        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(self.key_dim))
        attn = torch.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        context = torch.matmul(attn, v)  # B,H,N,K
        context = context.permute(0, 2, 1, 3)  # B,N,H,K
        out = torch.einsum("bnhk,hko->bno", context, self.out_kernel) + self.out_bias
        return out


class ZACHViTBlock(nn.Module):
    def __init__(self, input_dim, units, num_heads=8, dropout=0.1):
        super().__init__()
        key_dim = max(1, units // num_heads)
        self.ln1 = KerasLayerNorm(input_dim, eps=1e-6)
        self.mha = KerasLikeMHA(input_dim=input_dim, num_heads=num_heads, key_dim=key_dim, output_dim=input_dim, dropout=dropout)
        self.drop1 = nn.Dropout(dropout)
        self.ln2 = KerasLayerNorm(input_dim, eps=1e-6)
        self.ff = KerasGlorotLinear(input_dim, units)
        self.drop2 = nn.Dropout(dropout)
        self.resproj2 = KerasGlorotLinear(input_dim, units) if input_dim != units else None
        self.output_dim = units

    def forward(self, x):
        y = self.ln1(x)
        y = self.mha(y)
        y = self.drop1(y)
        x = x + y
        y = self.ln2(x)
        y = F.relu(self.ff(y))
        y = self.drop2(y)
        x_res = self.resproj2(x) if self.resproj2 is not None else x
        x = x_res + y
        return x


# ==============================
# ZACH-ViT and hZACH-ViT models
# ==============================
class ZACHViTTorch(nn.Module):
    def __init__(self, input_shape=(224,224,3), patch_size=16, num_heads=8,
                 transformer_units=(128,64), mlp_head_units=(128,64), num_classes=2,
                 output_probs=False):
        super().__init__()
        h, w, c = input_shape
        if patch_size < 1 or h % patch_size or w % patch_size:
            raise ValueError("Both image dimensions must be divisible by a positive patch size.")
        if num_classes < 2:
            raise ValueError("num_classes must be at least two.")
        self.input_shape = input_shape
        self.patch_size = patch_size
        self.num_classes = num_classes
        self.output_units = 1 if num_classes == 2 else num_classes
        self.output_probs = output_probs
        patch_dims = patch_size * patch_size * c
        self.patch_dense = KerasGlorotLinear(patch_dims, transformer_units[0])
        blocks = []
        dim = transformer_units[0]
        for units in transformer_units:
            block = ZACHViTBlock(dim, units, num_heads=num_heads, dropout=0.1)
            blocks.append(block)
            dim = units
        self.blocks = nn.ModuleList(blocks)
        mlp = []
        rep_dim = dim
        for u in mlp_head_units:
            mlp.append(KerasGlorotLinear(rep_dim, u))
            mlp.append(nn.ReLU())
            mlp.append(nn.Dropout(0.1))
            rep_dim = u
        self.mlp = nn.Sequential(*mlp)
        self.out = KerasGlorotLinear(rep_dim, self.output_units)

    def extract_patches(self, x):
        # x: B,C,H,W -> B,N,patch_dims. Keep the channel-first patch order used during training.
        p = self.patch_size
        patches = F.unfold(x, kernel_size=p, stride=p)  # B, C*p*p, N
        patches = patches.transpose(1, 2).contiguous()  # B,N,C*p*p
        return patches

    def features(self, x):
        x = self.extract_patches(x)
        x = F.relu(self.patch_dense(x))
        for block in self.blocks:
            x = block(x)
        rep = x.mean(dim=1)
        rep = self.mlp(rep)
        return rep

    def forward(self, x):
        rep = self.features(x)
        logits = self.out(rep)
        if self.output_probs:
            if self.num_classes == 2:
                return torch.sigmoid(logits)
            return torch.softmax(logits, dim=1)
        return logits


# -------- Geometry utilities: Poincare, Klein, and Spherical manifolds --------
def artanh(x, eps=1e-7):
    x = torch.clamp(x, -1 + eps, 1 - eps)
    return 0.5 * (torch.log1p(x) - torch.log1p(-x))


def expmap0(u, c=1.0, eps=1e-7):
    """Exponential-style map used in the original hZACH-ViT implementation.

    It maps Euclidean vectors into the Poincare ball with radius 1/sqrt(c).
    We keep this unchanged so that Poincare and Klein variants differ only in
    the coordinate model/distance used by the prototype head.
    """
    sqrt_c = torch.sqrt(c) if torch.is_tensor(c) else math.sqrt(float(c))
    norm_u = torch.clamp(torch.norm(u, dim=-1, keepdim=True), min=eps)
    gamma = torch.tanh(sqrt_c * norm_u) * u / (sqrt_c * norm_u)
    max_norm = (1.0 - eps) / sqrt_c
    norm_gamma = torch.norm(gamma, dim=-1, keepdim=True).clamp_min(eps)
    gamma = torch.where(norm_gamma > max_norm, gamma / norm_gamma * max_norm, gamma)
    return gamma


def poincare_to_klein(x, c=1.0, eps=1e-7):
    """Convert Poincare-ball coordinates to Klein-ball coordinates.

    For curvature c>0 and ball radius 1/sqrt(c):
        k = 2x / (1 + c||x||^2)
    """
    c = float(c) if not torch.is_tensor(c) else c
    x2 = torch.sum(x * x, dim=-1, keepdim=True)
    denom = torch.clamp(1.0 + c * x2, min=eps)
    k = 2.0 * x / denom
    sqrt_c = torch.sqrt(c) if torch.is_tensor(c) else math.sqrt(float(c))
    max_norm = (1.0 - eps) / sqrt_c
    norm_k = torch.norm(k, dim=-1, keepdim=True).clamp_min(eps)
    k = torch.where(norm_k > max_norm, k / norm_k * max_norm, k)
    return k


def poincare_distance(x, y, c=1.0, eps=1e-7):
    """Geodesic distance in the Poincare ball."""
    sqrt_c = torch.sqrt(c) if torch.is_tensor(c) else math.sqrt(float(c))
    x2 = torch.sum(x * x, dim=-1)
    y2 = torch.sum(y * y, dim=-1)
    diff2 = torch.sum((x - y) ** 2, dim=-1)
    denom = torch.clamp((1 - c * x2) * (1 - c * y2), min=eps)
    z = 1 + 2 * c * diff2 / denom
    z = torch.clamp(z, min=1 + eps)
    return torch.acosh(z) / sqrt_c


def klein_distance(x, y, c=1.0, eps=1e-7):
    """Geodesic distance in the Klein ball.

    Klein and Poincare are coordinate models of the same hyperbolic space, but
    the coordinate parameterization and numerical behavior differ. For curvature
    c>0 and radius 1/sqrt(c):
        d(x,y) = arcosh((1 - c<x,y>) / sqrt((1-c||x||^2)(1-c||y||^2))) / sqrt(c)
    """
    sqrt_c = torch.sqrt(c) if torch.is_tensor(c) else math.sqrt(float(c))
    xy = torch.sum(x * y, dim=-1)
    x2 = torch.sum(x * x, dim=-1)
    y2 = torch.sum(y * y, dim=-1)
    denom = torch.sqrt(torch.clamp((1 - c * x2) * (1 - c * y2), min=eps))
    z = (1 - c * xy) / torch.clamp(denom, min=eps)
    z = torch.clamp(z, min=1 + eps)
    return torch.acosh(z) / sqrt_c

def sphere_project(u, c=1.0, eps=1e-7):
    """Project Euclidean vectors to a sphere with radius R = 1/sqrt(c).

    This gives a positive-curvature latent prototype model. It is deliberately
    simple and stable: the backbone representation and prototypes are normalized
    to lie on S_R.
    """
    sqrt_c = torch.sqrt(c) if torch.is_tensor(c) else math.sqrt(float(c))
    radius = 1.0 / sqrt_c
    norm = torch.norm(u, dim=-1, keepdim=True).clamp_min(eps)
    return radius * u / norm


def spherical_distance(x, y, c=1.0, eps=1e-7):
    """Geodesic distance on a sphere with positive curvature c.

    If ||x|| = ||y|| = R = 1/sqrt(c), then:
        d(x,y) = R * arccos(<x,y> / R^2) = arccos(c<x,y>) / sqrt(c).
    """
    sqrt_c = torch.sqrt(c) if torch.is_tensor(c) else math.sqrt(float(c))
    cos_theta = c * torch.sum(x * y, dim=-1)
    cos_theta = torch.clamp(cos_theta, -1.0 + eps, 1.0 - eps)
    return torch.acos(cos_theta) / sqrt_c



class GeometricPrototypeHead(nn.Module):
    def __init__(self, in_dim, num_classes, c=1.0, geometry="poincare", learnable_curvature=False):
        super().__init__()
        if not math.isfinite(c) or c <= 0:
            raise ValueError("Curvature magnitude must be finite and positive.")
        geometry = str(geometry).lower()
        if geometry not in {"poincare", "klein", "spherical"}:
            raise ValueError("geometry must be 'poincare', 'klein', or 'spherical'")
        self.geometry = geometry
        self.num_classes = num_classes
        self.out_units = 1 if num_classes == 2 else num_classes
        self.in_dim = in_dim
        if learnable_curvature:
            self.log_c = nn.Parameter(torch.tensor(math.log(c), dtype=torch.float32))
        else:
            self.register_buffer("fixed_c", torch.tensor(float(c), dtype=torch.float32))
            self.log_c = None
        n_proto = 2 if num_classes == 2 else num_classes
        self.proto_euclid = nn.Parameter(torch.empty(n_proto, in_dim))
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.reset_parameters()

    @property
    def c(self):
        if self.log_c is not None:
            return torch.clamp(torch.exp(self.log_c), 1e-3, 10.0)
        return self.fixed_c

    def reset_parameters(self):
        limit = math.sqrt(6.0 / (self.in_dim + self.proto_euclid.shape[0]))
        nn.init.uniform_(self.proto_euclid, -limit, limit)

    def _map_points(self, rep, proto):
        c_val = float(self.c.detach().cpu()) if not self.c.requires_grad else self.c
        if self.geometry == "spherical":
            z_s = sphere_project(rep, c=c_val)
            p_s = sphere_project(proto, c=c_val)
            return z_s, p_s, c_val

        # Hyperbolic variants: first map to Poincare coordinates using the
        # established hZACH-ViT map. Klein then converts the same hyperbolic
        # points to Klein coordinates.
        z_p = expmap0(rep, c=c_val)
        p_p = expmap0(proto, c=c_val)
        if self.geometry == "poincare":
            return z_p, p_p, c_val
        z_k = poincare_to_klein(z_p, c=c_val)
        p_k = poincare_to_klein(p_p, c=c_val)
        return z_k, p_k, c_val

    def forward(self, rep):
        z, p, c_val = self._map_points(rep, self.proto_euclid)
        dists = []
        for k in range(p.shape[0]):
            pk = p[k].unsqueeze(0).expand_as(z)
            if self.geometry == "poincare":
                d = poincare_distance(z, pk, c=c_val)
            elif self.geometry == "klein":
                d = klein_distance(z, pk, c=c_val)
            elif self.geometry == "spherical":
                d = spherical_distance(z, pk, c=c_val)
            else:
                raise ValueError(f"Unsupported geometry: {self.geometry}")
            dists.append(d)
        dists = torch.stack(dists, dim=1)
        logits_multi = -torch.clamp(self.scale, min=1e-3) * dists
        if self.num_classes == 2:
            # logit for class 1 vs class 0. Positive means closer to class 1.
            return (logits_multi[:, 1] - logits_multi[:, 0]).unsqueeze(1)
        return logits_multi



class EuclideanPrototypeHead(nn.Module):
    def __init__(self, in_dim, num_classes):
        super().__init__()
        self.num_classes = num_classes
        self.in_dim = in_dim
        n_proto = 2 if num_classes == 2 else num_classes
        self.proto_euclid = nn.Parameter(torch.empty(n_proto, in_dim))
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.reset_parameters()

    def reset_parameters(self):
        limit = math.sqrt(6.0 / (self.in_dim + self.proto_euclid.shape[0]))
        nn.init.uniform_(self.proto_euclid, -limit, limit)

    def forward(self, rep):
        dists = torch.cdist(rep, self.proto_euclid, p=2)
        logits_multi = -torch.clamp(self.scale, min=1e-3) * dists
        if self.num_classes == 2:
            return (logits_multi[:, 1] - logits_multi[:, 0]).unsqueeze(1)
        return logits_multi
