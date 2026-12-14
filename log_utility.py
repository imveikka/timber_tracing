import numpy as np
import npx
from itertools import batched
from multiprocess import Pool
import h5py

import scipy as sc
import scipy.sparse as sp
from scipy.spatial import KDTree
from scipy.interpolate import make_smoothing_spline
import scipy.fft as fft
from scipy.ndimage import map_coordinates

from time import perf_counter


def load_pointcloud(h5f, name, scale=1, return_layers=False):

    """
    Parameters
    ----------
    h5f : h5py.File
        h5py File object.
    name : str
        Name/key of the log in the h5 file.
    scale : int (default=1)
        Data is divided by `scale`, allows to represent
        points in other units.
    return_layers : bool (default=False)
        If `True`, returns cross-section label for each
        data points.

    Returns
    -------
    layers : ndarray of shape (n,) or None
        Layer labels.
    points: ndarray of shape (n, 3)
        xyz-pointcloud data.
    """

    points = np.asarray(h5f[name]["points"])
    layers = np.array([])
    if return_layers:
        _, layers = npx.unique(points[:, -1], tol=1e-3, return_inverse=True)
    return layers, points / scale


def cut_auto(layers, points, gap=2):

    """
    Trims the edges of the pointcloud which unlikely contains any points
    from the log surface. The cutting points are determined by the
    differences of the cross-section densities of adjacent layers. In addition
    the filtered range is further padded by `gap`.

    Parameters
    ----------
    layers : ndarray of shape (n,)
        Cross-section labels.
    points : ndarray of shape (n, 3)
        xyz-pointcloud data.
    gap : int (default=2)
        Addional padding from the found edges.

    Returns
    -------
    layers : ndarray of shape (m,)
        Labels of the filtered points.
    points : ndarray of shape (m, 3)
        Filtered pointcloud.
    """

    labels = np.unique(layers)
    by_layer = [(layers[label == layers], points[label == layers]) for label in labels]
    layers, points = zip(*by_layer)
    densities = [len(p) for p in points]
    changes = np.diff(densities)
    a, b = changes.argmax() + gap + 1, changes.argmin() + 1 - gap
    layers = np.concatenate(layers[a: b])
    points = np.concatenate(points[a: b])
    return layers, points


def cut(layers, points, cut=15):
    """
    Trims the edges of the pointcloud by removing `cut` layers from both ends.
    """
    out_layers, out_points = [], []
    layers_unique = np.unique(layers)
    for l in layers_unique[cut: -cut]:
        mask = layers == l
        out_layers.append(layers[mask])
        out_points.append(points[mask])
    out_layers, out_points = map(np.concatenate, (out_layers, out_points))
    return out_layers, out_points


def mad_segmentation(points, layers, radius_layer=0, alpha=1.5):
    labels = np.unique(layers)
    points = [points[layers == label] for label in labels]
    out_points, out_layers = [], []
    for i, label in enumerate(labels):
        target = points[i]
        a = max(i - radius_layer, 0)
        b = min(i + radius_layer + 1, len(points))
        window = np.concatenate(points[a: b])[:, :2]
        median = np.median(window, 0)
        dists = np.linalg.norm(median - target[:, :2], axis=1)
        mad = np.median(dists)
        mask_mad = dists <= alpha*mad
        out_points.append(target[mask_mad])
        out_layers.append(np.full((mask_mad.sum(),), label))
    out_points, out_layers = map(np.concatenate, (out_points, out_layers))
    return out_points, out_layers


def fit_rlts(
    points,
    fit_func,
    res_func,
    sample_size=4,
    trimming_size=0.5,
    iter_outlier_ratio=0.5,
    iter_prob=0.99,
    iterations=None,
    weighted=False,
    seed=24
):
    """
    Robust Least Trimmed Squares (RLTS) fitting algorithm.

    Parameters
    ----------
    points : ndarray of shape (n, d)
        Input data points to fit.
    fit_func : callable
        Function that takes a sample of points and returns fitted parameters.
    res_func : callable
        Function that takes all points and fitted parameters, and returns residuals.
    sample_size : int (default=4)
        Number of points to sample for each iteration.
    trimming_size : float or int (default=0.5)
        If float, fraction of points to keep as inliers. If int, number of points to keep.
    iter_outlier_ratio : float (default=0.5)
        Estimated fraction of outliers in the data.
    iter_prob : float (default=0.99)
        Desired probability of finding a good sample.
    iterations : int or None (default=None)
        Number of iterations to run. If None, it will be calculated based on `iter_outlier_ratio` and `iter_prob`.
    weighted : bool (default=False)
        If True, use Weighted Least Squares (WLS) instead of Least Trimmed Squares (LTS).
    seed : int or None (default=24)
        Random seed for reproducibility.
    
    Returns
    -------
    param : ndarray
        Fitted parameters corresponding to the best model found.
    inliers : ndarray of shape (m,)
        Indices of the inlier points corresponding to the best model.
    """
    N = len(points)
    if trimming_size < 1:
        trimming_size = int(N * trimming_size)
    if iterations is None:
        iterations=int(np.log(1 - iter_prob) / \
                       np.log(1 - (1 - iter_outlier_ratio)**sample_size))
    if seed is not None:
        np.random.seed(seed)
    permutations = np.stack([np.random.choice(N, sample_size, replace=False) 
                             for _ in range(iterations)])
    sample_set = points[permutations]
    param_set = fit_func(sample_set)
    residuals = res_func(points, param_set)
    costs, indices = get_wls(residuals) if weighted else get_lts(residuals, trimming_size)
    best = costs.argmin()
    param = param_set[best]
    inliers = indices[best]
    return param, inliers


def get_lts(residuals, trimming_size):
    res_squared = residuals**2
    indices = np.argsort(res_squared)[..., :trimming_size]
    costs = res_squared[np.arange(len(res_squared))[:, None], indices].sum(-1)
    return costs, indices


def get_wls(residuals):
    median_res = np.median(np.abs(residuals), -1, keepdims=True)
    e_star = residuals / (6 * median_res)
    weights = np.where(np.abs(e_star) < 1, (1 - e_star**2)**2, 0)
    indices, costs = [], []
    for res, w in zip(residuals, weights):
        ix = np.where(w > 0)[0]
        cost = (w * res**2).sum()
        indices.append(ix)
        costs.append(cost)
    return np.asarray(costs), indices


def fit_circle(points, eps=1e-12):
    shift = points.mean(0)
    x, y = (points - shift).T
    z = x**2 + y**2
    features = np.c_[z, x, y, np.ones_like(z)]
    M = features.T @ features / len(points)
    s = np.mean(features, axis=0)
    N = np.array([
        [8*s[0], 4*s[1], 4*s[2], 2],
        [4*s[1], 1,      0,      0],
        [4*s[2], 0,      1,      0],
        [2,      0,      0,      0]
    ])
    values, vectors = sc.linalg.eig(M, N)
    values = values.real
    vectors = vectors.real
    values_valid = np.where(values > eps, values, np.inf)
    if not np.isfinite(values_valid).any():
        raise RuntimeError("No positive eigenvalue found")
    idx = values_valid.argmin()
    A, B, C, D = vectors[:, idx]
    param = np.array([
        -B / (2*A) + shift[0],
        -C / (2*A) + shift[1],
        np.sqrt(B*B + C*C - 4*A*D) / (2*abs(A))
    ])
    return param


def get_circle_points(param, npts=100, tmin=0, tmax=2*np.pi):
    a, b, r = param
    t = np.linspace(tmin, tmax, npts + 1)[:-1]
    x = a + r * np.cos(t)
    y = b + r * np.sin(t)
    return x, y


def fit_func_circle(sample_set):
    param_set = filter(lambda x: x is not None, map(fit_circle, sample_set))
    return np.stack(list(param_set))


def res_func_circle(points, param_set):
    x, y = points.T
    a, b, r = param_set.T
    residuals = np.sqrt((x - a[:, None])**2 + (y - b[:, None])**2) - r[:, None]
    return residuals


def _fit_layer(param):
    section, rlts_params, size_circle = param
    if rlts_params is None:
        param = fit_circle(section[:, :2])
    else:
        param, _ = fit_rlts(section[:, :2], fit_func_circle, res_func_circle, **rlts_params)
    x, y = get_circle_points(param, size_circle)
    z = np.full((len(x),), section[0, 2])
    return np.c_[x, y, z]


def snake_init_circle(points, layers, shape=(1000, 359), rlts_params=None, workers=1):
    """
    Initialize a snake mesh by fitting circles to cross-sections of a point cloud.

    Parameters
    ----------
    points : ndarray of shape (n, 3)
        Input point cloud data.
    layers : ndarray of shape (n,)
        Cross-section labels for each point in the point cloud.
    shape : tuple of int (default=(1000, 359))
        Desired shape of the output mesh (number of layers, number of points per layer).
    rlts_params : dict or None (default=None)
        Parameter dict for the Robust Least Trimmed Squares (RLTS) fitting algorithm.
        If None, standard circle fitting is used.
    workers : int (default=1)
        Number of parallel workers to use for fitting circles to layers.
    
    Returns
    -------
    mesh : ndarray of shape (n, m, 3)
        Initialized snake mesh with fitted circles for each layer.
    """
    n, m = shape
    labels = np.unique(layers)
    param_by_layer = [(points[label == layers], rlts_params, m)
                      for label in labels]

    with Pool(workers) as p:
        circles = p.map(_fit_layer, param_by_layer)
    # circles = list(map(_fit_layer, param_by_layer))
    mesh = np.stack(circles)
    return resize_mesh(mesh, shape)


def resize_mesh(points, shape):

    n, m, _ = points.shape
    l, k = shape

    y = np.linspace(0, n - 1, l)
    x = np.linspace(0, m - 1, k)
    yy, xx = np.meshgrid(y, x, indexing="ij")

    out = np.empty((l, k, 3), dtype=points.dtype)

    for c in range(3):
        out[..., c] = map_coordinates(
            points[..., c],
            [yy, xx],
            order=1,
            mode="nearest",
        )

    return out


def build_laplacian(h, w, dh_inv=1.0, dw_inv=1.0):
    Dh = sp.diags((-dh_inv, dh_inv), (0, 1),
                  shape=(h-1, h))
    Dw = sp.diags((-dw_inv, dw_inv, dw_inv), (0, 1, -w+1),
                  shape=(w, w)) # width is circular
    Ih = sp.eye(h)
    Iw = sp.eye(w)
    Lh = Dh.T @ Dh
    Lw = Dw.T @ Dw
    L = sp.kron(Lh, Iw) + sp.kron(Ih, Lw)
    return L


def build_point_energy_term(snakes, kdtree, k=16, sigma=10, workers=-1):
    # Gaussian energy
    dists, idx = kdtree.query(snakes, k=k, workers=workers)
    points = kdtree.data[idx]
    np.square(dists, out=dists)
    scale = 1 / (2 * sigma**2)
    dists *= -scale
    np.exp(dists, out=dists)
    dists /= (1e-12 + dists.sum(1, keepdims=True))
    B = np.einsum("nk,nkc->nc", dists, points, optimize=True)
    return B


def solve_snake_3d(snake, data, beta=1.0, gamma=1.0, n_iters=5, k=16, sigma=10, workers=-1):
    """
    Solves a 3D snake optimization problem using a combination of Laplacian smoothing and point energy terms.

    Parameters
    ----------
    snake : ndarray of shape (h, w, 3)
        Initial snake mesh to be optimized.
    data : ndarray of shape (n, 3)
        Point cloud data to which the snake is fitted.
    beta : float (default=1.0)
        Weight for the first-order Laplacian term.
    gamma : float (default=1.0)
        Weight for the second-order Laplacian term.
    n_iters : int (default=5)
        Number of iterations for the optimization process.
    k : int (default=16)
        Number of nearest neighbors to consider for the point energy term.
    sigma : float (default=10)
        Standard deviation for the Gaussian weighting in the point energy term.
    workers : int (default=-1)
        Number of parallel workers to use for nearest neighbor queries. If -1, uses all available cores.

    Returns
    -------
    out : ndarray of shape (h, w, 3)
        Optimized snake mesh after fitting to the point cloud data.
    """
    shape = snake.shape[:-1]
    out = snake.copy().reshape((-1, 3))
    kdtree = KDTree(data)
    L = build_laplacian(*shape)
    L2 = L @ L
    A = sp.eye(L.shape[0]) + beta * L + gamma * L2
    for _ in range(n_iters):
        B = build_point_energy_term(out, kdtree, k=k, sigma=sigma, workers=workers)
        out[:, 0], _ = sp.linalg.cg(A, B[:, 0], x0=out[:, 0])
        out[:, 1], _ = sp.linalg.cg(A, B[:, 1], x0=out[:, 1])
    return out.reshape((*shape, 3))


def orient(hull):
    rings = hull[..., :2]
    rings = np.concatenate((rings, rings[:, 0][:, None]), 1)
    x, y = rings.T
    areas = (x[:-1]*y[1:] - x[1:]*y[:-1]).sum(0) * 0.5
    A = np.c_[np.arange(len(areas)), np.ones_like(areas)]
    b = np.linalg.inv(A.T @ A) @ (A.T @ areas)
    if b[0] > 0:
        hull = hull[::-1]
        hull[..., -1] = hull[..., -1].max() - hull[..., -1]
    return hull


def to_nguyen(points, pith_spline, n_segments=100, batch_size=10000):
    """
    Converts 3D points to cylindrical coordinates based on a pith spline using
    method from Nguyen et al. (2015).
    """
    endpoints = pith_spline.t[[pith_spline.k, -pith_spline.k-1]]
    z_grid = np.linspace(*endpoints, n_segments+1)

    origins = np.c_[pith_spline(z_grid), z_grid]
    W = np.diff(origins, axis=0)
    dW = np.linalg.norm(W, axis=1, keepdims=True)

    W /= dW
    U = []
    V = [(0, 1, 0)]

    for w in W:
        v_prev = V[-1]
        n = np.cross(w, v_prev)
        n /= np.linalg.norm(n)
        v_new = np.cross(n, w)
        u_new = np.cross(v_new, w)
        U.append(u_new)
        V.append(v_new)

    V = V[1:]
    U, V = map(np.stack, (U, V))

    planes = W[1:] + W[:-1]
    shifts = origins[1:-1]

    segments = []
    for sample in batched(points, batch_size):
        sample = np.stack(sample)
        prod = np.sum(planes[None, :] * (sample[:, None] - shifts[None, :]), -1)
        segment = (prod > 0).sum(1)
        segments.append(segment)
    segments = np.concatenate(segments)

    shifted = points - origins[segments]
    dists = dW.cumsum() - dW[0]
    x = (shifted * U[segments]).sum(1)
    y = (shifted * V[segments]).sum(1)
    z = (shifted * W[segments]).sum(1) + dists[segments]
    radius = np.hypot(x, y)
    theta = np.atan2(y, x)

    return np.c_[theta, z, radius]


def to_cylidrical(points, pith_spline):
    x, y, z = points.T
    x0, y0 = pith_spline(z).T
    radius = np.hypot(x - x0, y - y0)
    theta = np.atan2(y - y0, x - x0)
    return np.c_[theta, z, radius]


def create_heightmap(resolution, data, lam=1.0, pad=1.0):
    """
    Bilinear interpolation fit with smoothness regularization.
    * points: (n, 3) array of [angle, length, radius]
    * resolution = [n_length, n_angle]
    * dimensions: 
        0 = length
        1 = angle
    """
    angle, length, radius = data.T

    l0, l1 = length.min() - pad, length.max() + pad
    n_length, n_angle = resolution
    dl_inv = (n_length - 1) / (l1 - l0)
    da_inv = n_angle / (2 * np.pi)

    data = np.c_[
        (angle + np.pi) * da_inv,
        (length - l0) * dl_inv 
    ]
    A = build_bilinear_operator(data, resolution)
    L = build_laplacian(n_length, n_angle, dl_inv, da_inv / radius.mean())
    lhs = A.T @ A + lam * L
    rhs = A.T @ radius
    f, ret = sp.linalg.cg(lhs, rhs)
    if ret != 0:
        print("CG did not converge:", ret)
    return f, [l0, l1]


def build_bilinear_operator(points, resolution):
    """
    Build bilinear interpolation matrix.
    * points: (n, 3) array of [angle, length, radius]
    * resolution = [n_length, n_angle]
    * dimensions: 
        0 = length
        1 = angle
    """
    N = len(points)
    n_length, n_angle = resolution

    x = points[:, 0]
    y = points[:, 1]

    j = np.floor(x).astype(np.int32)
    i = np.floor(y).astype(np.int32)

    tx = x - j
    ty = y - i

    w00, w10, w01, w11 = (1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty

    j1 = (j + 1) % n_angle

    i1 = i + 1

    idx00 = i  * n_angle + j
    idx10 = i  * n_angle + j1
    idx01 = i1 * n_angle + j
    idx11 = i1 * n_angle + j1

    # stack stencil entries
    cols = np.stack([idx00, idx10, idx01, idx11], axis=1).ravel()
    vals = np.stack([w00, w10, w01, w11], axis=1).ravel()
    rows = np.repeat(np.arange(N), 4, axis=0)
    mask = np.repeat((y >= 0) * (y < (n_length - 1)), 4, axis=0)

    A = sp.coo_matrix(
        (vals[mask], (rows[mask], cols[mask])),
        shape=(N, n_angle * n_length)
    )

    return A.tocsr()


def build_laplacian(h, w, dh_inv=1.0, dw_inv=1.0):
    """
    * dimensions: 
        0 = length
        1 = angle (periodic)
    """
    Dh = sp.diags((-dh_inv, dh_inv), (0, 1),
                  shape=(h-1, h))
    Dw = sp.diags((-dw_inv, dw_inv, dw_inv), (0, 1, -w+1),
                  shape=(w, w)) # width is circular
    Ih = sp.eye(h)
    Iw = sp.eye(w)
    Lh = Dh.T @ Dh
    Lw = Dw.T @ Dw
    L = sp.kron(Lh, Iw) + sp.kron(Ih, Lw)
    return L


def laplace_gaussian(img, sigma, axes=(), scale=False, workers=-1):
    """
    * dimensions: 
        0 = length
        1 = angle (periodic)
    """

    h, w = img.shape
    Ip = np.concatenate([img[::-1], img], axis=0)

    shape = Ip.shape
    odd_shape = tuple(make_odd(s) for s in shape)

    kernel = laplacian_kernel_2d(sigma, odd_shape, axes, scale)
    kernel = kernel[:shape[0], :shape[1]]
    kernel = fft.ifftshift(kernel)

    response = fft.ifft2(fft.fft2(Ip) * fft.fft2(kernel)).real
    return response[h:]


def normalize(data, bounds=[-1, 1], axis=None):
    a, b = bounds
    l = b - a
    data_min = data.min(axis=axis)
    data_max = data.max(axis=axis)
    scaled = (data - data_min) / (data_max - data_min + 1e-12)
    return scaled * l + a


def make_odd(n):
    return n + 1 - n % 2


def gaussian_kernel_2d(sigma, shape, axes=()):
    """
    Centered 2D Gaussian kernel
    dimensions: 
        0 = y
        1 = x
    """
    h, w = shape
    sy, sx = sigma
    y = np.arange(-(h // 2), h // 2 + 1)
    x = np.arange(-(w // 2), w // 2 + 1)
    xx, yy = np.meshgrid(x, y)
    terms = (xx**2 / sx**2, yy**2 / sy**2)
    if not axes:
        axes = (0, 1)
    k = np.exp(-0.5*sum(terms[i] for i in axes))
    return k


def gaussian_second_diff_2d(sigma, shape, scale=False):
    """
    2nd order derivatives of 2D Gaussian along both axes.
    dims: 
        0: y
        1: x
    """
    sy, sx = sigma
    k = gaussian_kernel_2d(sigma, shape)
    h, w = shape
    y = np.arange(-(h // 2), h // 2 + 1)
    x = np.arange(-(w // 2), w // 2 + 1)
    ddy = (y[:, None]**2 - sy**2) / sy**4 * k
    ddx = (x[None, :]**2 - sx**2) / sx**4 * k
    if scale:
        ddx *= sx**2
        ddy *= sy**2
    return ddy, ddx


def laplacian_kernel_2d(sigma, shape, axes=(), scale=False):
    """
    2D Laplacian kernel
    dims: 
        0: y
        1: x
    """
    kernels = gaussian_second_diff_2d(sigma, shape, scale)
    if not axes:
        axes=(0, 1)
    kernel = sum(kernels[i] for i in axes)
    return kernel


def process_knotmap(resolution, data, lam=1.0, pad=1.0,
                r_bump=0.2, r_knot=0.15, scale=False):

    """
    Creates a knotmap from cylindrical data.
    
    Parameters
    ----------
    resolution : tuple of int
        Resolution of the output knotmap (n_length, n_angle).
    data : ndarray of shape (n, 3)
        Cylindrical data points (angle, length, radius).
    lam : float (default=1.0)
        Regularization parameter for the heightmap creation.
    pad : float (default=1.0)
        Padding added to the length range when creating the heightmap.
    r_bump : float (default=0.2)
        Radius for the bump smoothing kernel.
    r_knot : float (default=0.15)
        Radius for the knot smoothing kernel.
    scale : bool (default=False)
        If True, scales the Laplacian kernels by their respective sigma values.

    Returns
    -------
    dict
        A dictionary containing the following keys:
        - "resolution": The resolution of the knotmap.
        - "height": The heightmap coefficients.
        - "bumps": The bump map after applying the Laplacian of Gaussian.
        - "knots": The knot map after applying the Laplacian of Gaussian to the bumps.
        - "bounds": The length bounds used for the heightmap creation.
    """
    coeff, bounds = create_heightmap(resolution, data, lam, pad)
    img = coeff.reshape(resolution)

    h, w = resolution
    dl_inv = (h - 1) / (bounds[1] - bounds[0])
    da_inv = w / (2*np.pi)
    sigma = np.array([dl_inv, da_inv / coeff.mean()])

    bumps = laplace_gaussian(-img, r_bump * sigma, axes=(0,), scale=False)
    bumps = np.maximum(bumps, 0)
    knots = laplace_gaussian(-bumps, r_knot * sigma, axes=(0, 1), scale=scale)
    knots = np.maximum(knots, 0)

    return {
        "resolution": resolution,
        "height": coeff,
        "bumps": bumps.ravel(),
        "knots": knots.ravel(),
        "bounds": bounds,
    }


def fit_points(system, data, type="knotmap"):
    """
    Fits (n, 2) angle-length points to "heightmap" or "knotmap".
    * dimensions: 
        0 = length
        1 = angle
    """
    data = indexify(system, data)
    if data is None:
        return None
    A = build_bilinear_operator(data, system["resolution"])
    return A @ system[type]


def indexify(system, data):
    angle, length = data.T
    h, w = system["resolution"] 
    l0, l1 = system["bounds"]
    dl_inv = (h - 1) / (l1 - l0)
    da_inv = (w - 1) / (2 * np.pi)
    data = np.c_[(angle + np.pi) * da_inv, (length - l0) * dl_inv]
    return data
