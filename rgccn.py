from scipy.fft import rfftn, irfftn, fftshift


def rgccn_cc(f, g, s=None, axes=None, workers=None):
    """
    f: array_like (..., D) (real)
    g: array_like (..., D) (real)
    s: sequence of ints, optional
    axes: sequence of ints, optiona
    workers: int, optional

    returns: array of shape s (real)
    """
    s, axes = _check_dims(s, axes, f.shape)
    F, G = _transform(f, g, s, axes, workers)
    cross = (F.conj() * G).sum(axis=-1)
    return _transform_inv(cross, s, axes, workers)


def rgccn_phat(f, g, s=None, axes=None, workers=None, eps=1e-12):
    """
    f: array_like (..., D) (real)
    g: array_like (..., D) (real)
    s: sequence of ints, optional
    axes: sequence of ints, optional
    workers: int, optional
    eps: tolerance for near-zero divisions

    returns: array of shape s (real)
    """
    s, axes = _check_dims(s, axes, f.shape)
    F, G = _transform(f, g, s, axes, workers)
    cross = (F.conj() * G).sum(axis=-1)
    denom = (cross.real**2 + cross.imag**2 + eps) ** (-0.5)
    cross *= denom
    return _transform_inv(cross, s, axes, workers)


def rgccn_scot(f, g, s=None, axes=None, workers=None, eps=1e-12):
    """
    f: array_like (..., D) (real)
    g: array_like (..., D) (real)
    s: sequence of ints, optional
    axes: sequence of ints, optional
    workers: int, optional
    eps: tolerance for near-zero divisions

    returns: array of shape s (real)
    """
    s, axes = _check_dims(s, axes, f.shape)
    F, G = _transform(f, g, s, axes, workers)
    cross = (F.conj() * G).sum(axis=-1)
    F_power = (F.real**2 + F.imag**2).sum(axis=-1)
    G_power = (G.real**2 + G.imag**2).sum(axis=-1)
    denom = (F_power * G_power + eps) ** (-0.5)
    cross *= denom
    return _transform_inv(cross, s, axes, workers)
    

def _check_dims(s, axes, shape_all):
    if s is None: s = shape_all[:-1] 
    if axes is None: axes = tuple(range(len(s)))
    return s, axes


def _transform(f, g, s, axes, workers):
    F = rfftn(f, s=s, axes=axes, workers=workers)
    G = rfftn(g, s=s, axes=axes, workers=workers)
    return F, G


def _transform_inv(cross, s, axes, workers):
    corr = irfftn(cross, s=s, axes=axes, workers=workers)
    corr = fftshift(corr, axes=axes)
    return corr