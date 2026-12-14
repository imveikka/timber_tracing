import re
import h5py
from collections import defaultdict, namedtuple
from itertools import product, pairwise, batched, combinations, chain

import numpy as np
from PIL import Image
import cv2 as cv

import scipy.sparse as sp
from scipy.ndimage import binary_opening, gaussian_filter
from scipy.spatial import KDTree

import torch
import torch.nn as nn
import torchvision.transforms.v2 as v2


Board = namedtuple(
    "Board",
    [
        "dims",     # dict
        "sides",    # tuple of two images
    ]
)


Log = namedtuple(
    "Log",
    [
        "boards",   # latter side connects to the first side of the next pair
    ]
)


def load_patterns(files, dimensions, ordering, n_boards=None):

    """
    Parameters
    ----------
    files : list of strings
        Board image file paths as a list.
    dimensions : dataframe
        Dataframe of physical dimensions for each board 
    ordering : ndarray
        Ordering matrix to determine adjacent boards
        for each sawing pattern.
    n_boards : int or None
        Filters out sawing patterns with specific number of
        main yield boards. `None` ignores the filtering.


    Returns
    -------
    patterns: dict of patterns for each log
        Each key assigns to an ordered list of Board objects.


    Limitations
    -----------
    * assumes each file to have format board logXXX_boardY_[lower/upper]
    * pattern XXX is a digit from 1 to N 
      (formatted as %03d, e.g. 001, 002, 003, ...)
    * Y is a digit from 1 to 3, known that one log has 3 
      main yield boards at most
    * lower/upper indicates a side, later corrected by ordering array
    """

    pattern = re.compile(r"(log\d{3})_board([1-3])_(lower|upper)")
    all_logs = defaultdict(lambda: defaultdict(dict))

    for f in files:
        if m := pattern.search(f):
            log_id, board_id, side = m.groups()
            all_logs[log_id][board_id][side] = f

    valid_logs = {}

    for log_id, boards in all_logs.items():
        lid = int(log_id[3:]) - 1
        if all({"lower", "upper"} <= board.keys() 
               for board in boards.values()) and len(boards) > 1:
            if n_boards is not None:
                if len(boards) != n_boards:
                    continue
            sides = [(bid, board[side])
                     for bid, board in sorted(boards.items(),
                                              key=lambda x: int(x[0]))
                     for side in ("lower", "upper")]
            sides = [sides[i] for i in ordering[lid][:len(sides)]-1]
            valid_logs[log_id] = Log([])
            for (bid1, side1), (_, side2) in batched(sides, 2):
                with Image.open(side1) as f:
                    img1 = f.copy()
                with Image.open(side2) as f:
                    img2 = f.copy()
                valid_logs[log_id].boards.append(
                    Board(
                        dimensions.loc[lid + 1, int(bid1)].to_dict(),
                        (img1, img2)
                    )
                )

    return {name: valid_logs[name] for name in sorted(valid_logs.keys())}


def get_imgs(log_dict):
    """
    Extract images from a log dictionary and create 
    a connection list for each board side.

    Parameters
    ----------
    log_dict : dict
        A dictionary containing log data, where each key is a log ID and
        each value is a Log object containing board information.

    Returns
    -------
    imgs : list
        A list of images extracted from the log dictionary.
    connections : list of lists
        A list of lists representing the connections between board sides.
    ids : list
        A list of log IDs corresponding to each image in the imgs list.
    """
    n = 0
    imgs = []
    connections = []
    ids = []
    for id, data in log_dict.items():
        boards = data.boards
        sides = []
        sides = [side for board in boards for side in board.sides]
        connections.append([])
        for _ in range(len(sides) - 1):
            connections[-1].append(n+1)
            connections.append([n])
            n += 1
        n += 1
        imgs.extend(sides)
        ids.extend([id,] * len(sides))
    return imgs, connections, ids


def knot_growth(r, param):
    """
    Knot growth function based on a modified Weibull distribution.

    Parameters
    ----------
    r : array-like
        Radial distances at which to evaluate the knot growth function.
    param : tuple
        Parameters of the knot growth function, containing:
        - r_max : float
            Maximum radial distance for knot growth.
        - a : float
            Scaling factor for the growth function.
        - b : float
            Shape parameter for the Weibull distribution.
        - c : float
            Offset parameter for the growth function.
    """
    r_max, a, b, c = param
    scale = (a - r_max * c)
    denom = np.maximum(r_max - r, 1e-12)
    return scale * (1 - np.exp(-b * r / denom)) + c * r


def project_knot(img, dim, elev, r_surf, growth_param):
    """
    Project knot locations from a binary image onto a cylindrical surface.

    Parameters
    ----------
    img : array-like
        Binary image representing knot locations.
    dim : dict
        Dictionary containing the dimensions of the board, with keys "Length" and "Width".
    elev : float
        Elevation of the board surface in the cylindrical coordinate system.
    r_surf : float
        Radial distance of the cylindrical surface.
    growth_param : tuple
        Parameters for the knot growth function. See `knot_growth` for details.
    
    Returns
    -------
    coords : array-like
        Array of projected knot coordinates in cylindrical coordinates (angle, length).
    """
    shape = img.shape
    length = dim["Length"]
    width = dim["Width"]
    img = binary_opening(img)
    i, j = np.where(img > 0)
    x = (i / shape[0] - 0.5) * width
    y = elev
    z = (j / shape[1] - 0.5) * length
    r = np.hypot(y, x)
    a = np.atan2(y, x)
    z_surf = knot_growth(r_surf, growth_param)
    l = z + (z_surf - knot_growth(r, growth_param))
    return np.c_[a, l]


def get_knotmap(resolution, log, gap,
                r_knot, r_diff, growth_param):
    """
    Generate a knot map for a given log based on its board images and dimensions.

    Parameters
    ----------
    resolution : tuple
        Resolution of the output knot map as (height, width).
    log : Log
        Log object containing board information.
    gap : float
        Gap between adjacent boards in the log.
    r_knot : float
        Radius of the knot influence area for Gaussian filtering.
    r_diff : float
        Radial distance threshold for determining knot influence in the knot map.
    growth_param : tuple
        Parameters for the knot growth function. See `knot_growth` for details.
    
    Returns
    -------
    dict
        Dictionary containing the following keys:
        - "resolution": Resolution of the knot map.
        - "knots": Flattened array of the knot map after Gaussian filtering.
        - "bounds": Bounds of the knot map in the length dimension.
    """
            
    pairs = [board.sides for board in log.boards]
    dims = [board.dims for board in log.boards]
    length = max(dim["Length"] for dim in dims)
    width = max(dim["Width"] for dim in dims)
    thickness = sum(dim["Thickness"] for dim in dims) + (len(dims) - 1) * gap
    r_surf = np.hypot(width, thickness) / 2 + gap

    coords = []
    elev = thickness / 2
    for (img1, img2), dim in zip(pairs, dims):
        img1 = np.asarray(img1.convert("L")) / 255
        img2 = np.asarray(img2.convert("L"))[::-1] / 255
        coords.append(project_knot(img1, dim, elev, r_surf, growth_param))
        elev -= dim["Thickness"]
        coords.append(project_knot(img2, dim, elev, r_surf, growth_param))
        elev -= gap

    coords = np.concatenate([coords[0], coords[-1]], 0)
    # coords = np.concatenate(coords, 0)

    bounds = [-length/2, length/2]
    data = coords[coords[:, 1] <= bounds[1]]

    coeff = create_knotmap(resolution, bounds,
                           data, r_surf, r_diff)
    h, w = resolution
    dl_inv = (h - 1) / (bounds[1] - bounds[0])
    da_inv = (w - 1) / (2*np.pi)
    sigma = r_knot * np.array([dl_inv, da_inv / r_surf])
    img = coeff.reshape(resolution)
    filtered = gaussian_filter(img, sigma, mode=("reflect", "wrap"))
    filtered = normalize(filtered, [0, 1])
    return {
        "resolution": resolution,
        "knots": filtered.ravel(),
        "bounds": bounds,
    }


def create_knotmap(resolution, bounds, data, r_surf, r_diff):
    """
    * resolution = [n_length, n_angle]
    * dimensions: 
        0 = length
        1 = angle
    """
    angle, length = data.T

    l0, l1 = bounds
    n_length, n_angle = resolution
    dl_inv = (n_length - 1) / (l1 - l0)
    da_inv = (n_angle - 1) / (2*np.pi)

    data = np.c_[
        (angle + np.pi) * da_inv,
        (length - l0) * dl_inv 
    ]

    tree = KDTree(data)

    i = np.arange(n_length)
    j = np.arange(n_angle)
    grid_points = np.stack(np.meshgrid(j, i), -1).reshape((-1, 2))

    l_diff = r_diff * dl_inv
    a_diff = r_diff / r_surf * da_inv
    th = np.hypot(l_diff, a_diff)
    dd, _ = tree.query(grid_points, k=1)
    
    f = np.where(dd < th, 1.0, 0.0)

    return f


def normalize(data, bounds=[-1, 1], axis=None):
    a, b = bounds
    l = b - a
    data_min = data.min(axis=axis)
    data_max = data.max(axis=axis)
    scaled = (data - data_min) / (data_max - data_min + 1e-12)
    return scaled * l + a


def process_board_images(imgs, size=(17, 513), device="cpu", batch_size=1):
    """
    Process a list of board images by applying a series of transformations,
    resizing them to a specified size, and returning a tensor of the processed images.
    """
    transforms = v2.Compose([
        v2.RGB(),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Resize(size=size, interpolation=v2.InterpolationMode.BILINEAR,
                  max_size=None, antialias=True)
    ])
    Z = []
    for batch in batched(imgs, n=batch_size):
        X = [transforms(img) for img in batch]
        Z.append(torch.stack(X, 0))
    return torch.cat(Z).permute(0, 2, 3, 1).to(device=device)

