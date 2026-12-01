"""
Implementation adapted from https://github.com/zaman13/Poisson-solver-2D
"""

import statistics

import h5py
import numpy as np
import pylab as py
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from .calc_utils import curl_numerical, div_numerical


def my_contourf(
    *args: np.ndarray, title: str, cmap: str = "inferno", vmax: float | None = None
) -> None:
    cnt = (
        py.contourf(*args, levels=41, cmap=cmap)
        if vmax is None
        else py.contourf(*args, levels=100, cmap=cmap, vmin=-vmax, vmax=vmax)
    )
    for c in cnt.collections:
        c.set_edgecolor("face")
    cbar = py.colorbar()
    py.xlabel(r"$x$", fontsize=26)
    py.ylabel(r"$y$", fontsize=26)
    cbar.set_label(title, fontsize=26)
    py.xlim([args[0][0], args[0][-1]])
    py.ylim([args[1][0], args[1][-1]])


def my_scatter(x, y, clr_idx, ttl="", msize=2) -> None:
    clr_set = [
        "#eaeee0",
        "#e6194B",
        "#3cb44b",
        "#ffe119",
        "#4363d8",
        "#f58231",
        "#42d4f4",
        "#f032e6",
        "#fabed4",
        "#469990",
        "#dcbeff",
        "#9A6324",
        "#fffac8",
        "#800000",
        "#aaffc3",
        "#000075",
        "#a9a9a9",
        "#ffffff",
        "#000000",
    ]
    py.plot(x, y, ".", markersize=msize, color=clr_set[clr_idx])
    py.xlabel(r"$x$", fontsize=26)
    py.ylabel(r"$y$", fontsize=26)
    py.title(ttl)


def diff_mat_1D(Nx) -> tuple[sp.lil_matrix, sp.lil_matrix]:
    # First derivative (2*dx division is required)
    D_1d = sp.diags([-1, 1], [-1, 1], shape=(Nx, Nx))
    D_1d = sp.lil_matrix(D_1d)
    # 2nd order forward difference
    D_1d[0, [0, 1, 2]] = [-3, 4, -1]
    # 2nd order backward difference
    D_1d[Nx - 1, [Nx - 3, Nx - 2, Nx - 1]] = [1, -4, 3]

    # Second derivative (division by dx^2 required)
    D2_1d = sp.diags([1, -2, 1], [-1, 0, 1], shape=(Nx, Nx))
    D2_1d = sp.lil_matrix(D2_1d)
    # 2nd order forward difference
    D2_1d[0, [0, 1, 2, 3]] = [2, -5, 4, -1]
    # 2nd order backward difference
    D2_1d[Nx - 1, [Nx - 4, Nx - 3, Nx - 2, Nx - 1]] = [-1, 4, -5, 2]

    return D_1d, D2_1d


def diff_mat_2D(
    Nx, Ny
) -> tuple[sp.csr_matrix, sp.csr_matrix, sp.csr_matrix, sp.csr_matrix]:
    # 1D differentiation matrices
    Dx_1d, D2x_1d = diff_mat_1D(Nx)
    Dy_1d, D2y_1d = diff_mat_1D(Ny)

    # Sparse identity matrices
    Ix = sp.eye(Nx)
    Iy = sp.eye(Ny)

    # 2D matrix operators from 1D operators using kronecker product
    # First partial derivatives
    Dx_2d = sp.kron(Iy, Dx_1d)
    Dy_2d = sp.kron(Dy_1d, Ix)

    # Second partial derivatives
    D2x_2d = sp.kron(Iy, D2x_1d)
    D2y_2d = sp.kron(D2y_1d, Ix)

    # Return compressed Sparse Row format of the sparse matrices
    return Dx_2d.tocsr(), Dy_2d.tocsr(), D2x_2d.tocsr(), D2y_2d.tocsr()


def solve_poisson2D_msp(
    field: np.ndarray,
    bnd_dirichlet: bool = False,
    plot: bool = False,
    plot_err: bool = False,
    vmax: float = 0.25,
    lim: list[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    _, Nx, Ny = field.shape
    # Source is zero if no magnetic material in measurement area
    source = np.zeros(shape=(Ny, Nx)).ravel()
    if lim is None:
        lim = [0, 255]
    x = np.linspace(lim[0], lim[1], Nx)
    y = np.linspace(lim[0], lim[1], Ny)
    X, Y = np.meshgrid(x, y)
    Xu = X.ravel()
    Yu = Y.ravel()
    dx = x[1] - x[0]
    dy = y[1] - y[0]

    # Dirichlet/Neumann boundary conditions at outerwalls
    # Type: 0 = Dirichlet, 1 = Neumann x derivative, 2 = Neumann y derivative
    bnd_ind, bnd_val, bnd_type = [], [], []

    # Finding outer boundary regions
    ind_L = np.squeeze(np.where(Xu == x[0]))
    ind_R = np.squeeze(np.where(Xu == x[-1]))
    ind_B = np.squeeze(np.where(Yu == y[0]))
    ind_T = np.squeeze(np.where(Yu == y[-1]))

    for i, idx in enumerate([ind_L, ind_R, ind_B, ind_T]):
        bnd_ind.append(idx)
        bnd_val.append((-1) * field[i // 2].ravel()[idx])
        bnd_type.append(i // 2 + 1)

    if bnd_dirichlet:
        bnd_ind.append(0)
        bnd_type.append(0)
        bnd_val.append(0)

    if plot:
        py.close("all")
        py.figure(figsize=(9, 7))
        my_contourf(x, y, field[0], title=r"$H_x\,(x,y)$", cmap="bwr", vmax=vmax)
        py.figure(figsize=(9, 7))
        my_contourf(x, y, field[1], title=r"$H_y\,(x,y)$", cmap="bwr", vmax=vmax)
        py.figure(figsize=(9, 7))
        my_contourf(x, y, source.reshape(Ny, Nx), title=r"$f\,(x,y)$", cmap="bwr")

        py.figure(figsize=(9, 7))
        my_scatter(X, Y, 0, msize=4)
        for m in range(len(bnd_val)):
            my_scatter(Xu[bnd_ind[m]], Yu[bnd_ind[m]], len(bnd_val) - m, msize=4)

    Dx_2d, Dy_2d, D2x_2d, D2y_2d = diff_mat_2D(Nx, Ny)
    Dx_2d = Dx_2d / (2 * dx)
    Dy_2d = Dy_2d / (2 * dy)
    I_sp = sp.eye(Nx * Ny).tocsr()

    # System matrix without boundary conditions
    L_sys = D2x_2d / dx**2 + D2y_2d / dy**2

    # Selectively replace the rows of the system matrix
    # that correspond to boundary value points
    for m in range(len(bnd_val)):
        source[bnd_ind[m]] = bnd_val[m]

        if bnd_type[m] == 0:
            L_sys[bnd_ind[m], :] = I_sp[bnd_ind[m], :]
        if bnd_type[m] == 1:
            L_sys[bnd_ind[m], :] = Dx_2d[bnd_ind[m], :]
        if bnd_type[m] == 2:
            L_sys[bnd_ind[m], :] = Dy_2d[bnd_ind[m], :]

    # Solving
    u = spsolve(L_sys, source).reshape(Ny, Nx)

    # Recovered magnetic field
    vx = -(np.gradient(u, axis=1, edge_order=2).ravel()).reshape(Ny, Nx)
    vy = -(np.gradient(u, axis=0, edge_order=2).ravel()).reshape(Ny, Nx)

    rec_field = np.stack([vx, vy], axis=0)

    if plot:
        py.figure(figsize=(9, 7))
        my_contourf(x, y, u, title=r"$u\,(x,y)$")
        py.figure(figsize=(9, 7))
        my_contourf(x, y, vx, title=r"$Recon\,-H_x\,(x,y)$", cmap="bwr", vmax=vmax)
        py.figure(figsize=(9, 7))
        my_contourf(x, y, vy, title=r"$Recon\,-H_y\,(x,y)$", cmap="bwr", vmax=vmax)

    if plot_err:
        py.figure(figsize=(9, 7))
        my_contourf(x, y, np.abs(vx - field[0]), title=r"$MAE\,-\,H_x\,(x,y)$")
        py.title(f"Max error: {np.abs(vx - field[0]).max():.2E}")
        py.figure(figsize=(9, 7))
        my_contourf(x, y, np.abs(vy - field[1]), title=r"$MAE\,-\,H_y\,(x,y)$")
        py.title(f"Max error: {np.abs(vx - field[0]).max():.2E}")

    return u, rec_field


def valid_boundary_2D(field, threshold=1e-4) -> tuple[bool, float, float]:
    div_f = div_numerical(field[:2])
    curl_f = curl_numerical(field[:2])

    # Calculate integral form of Gauss's law for magnetism
    x = np.linspace(0, 1, field.shape[1])
    y = np.linspace(0, 1, field.shape[2])
    X, Y = np.meshgrid(x, y)

    # Finding outer boundary regions
    ind_L = np.squeeze(np.where(X.ravel() == x[0]))
    ind_R = np.squeeze(np.where(X.ravel() == x[-1]))
    ind_B = np.squeeze(np.where(Y.ravel() == y[0]))
    ind_T = np.squeeze(np.where(Y.ravel() == y[-1]))

    div_flat = div_f.ravel()
    curl_flat = curl_f.ravel()

    int_div_bnd, int_curl_bnd = [], []
    for i in range(ind_L.shape[0]):
        # Notice: x-/y-direction of magnetic field are interchanged
        # Line integral for divergence
        int_div_bnd.append((-1) * div_flat[ind_L[i]])
        int_div_bnd.append(div_flat[ind_R[i]])
        int_div_bnd.append((-1) * div_flat[ind_B[i]])
        int_div_bnd.append(div_flat[ind_T[i]])

        # Line integral for curl
        int_curl_bnd.append((-1) * curl_flat[ind_L[i]])
        int_curl_bnd.append(curl_flat[ind_R[i]])
        int_curl_bnd.append(curl_flat[ind_B[i]])
        int_curl_bnd.append((-1) * curl_flat[ind_T[i]])

    line_div = np.mean(np.abs(int_div_bnd))
    line_curl = np.mean(np.abs(int_curl_bnd))

    valid = bool(abs(line_div) < threshold and abs(line_curl) < threshold)

    return valid, line_div, line_curl


if __name__ == "__main__":
    db_3D = h5py.File("data/magfield_64_3D.h5", mode="r")
    db_2D = h5py.File("data/magfield_64.h5", mode="r")

    (
        res_div_3D,
        res_curl_3D,
        res_div_2D,
        res_curl_2D,
        res_div_2D_bnd,
        res_curl_2D_bnd,
    ) = [], [], [], [], [], []

    for i in range(15):
        _, div_3D, curl_3D = valid_boundary_2D(db_3D["field"][i][:2, :, :, 1])
        res_div_3D.append(abs(div_3D))
        res_curl_3D.append(abs(curl_3D))

        _, div_2D, curl_2D = valid_boundary_2D(db_2D["field"][i][:2])
        res_div_2D_bnd.append(abs(div_2D))
        res_curl_2D_bnd.append(abs(curl_2D))

        div_f = div_numerical(db_2D["field"][i][:2])
        curl_f = curl_numerical(db_2D["field"][i][:2])
        res_div_2D.append(abs(div_f.sum()))
        res_curl_2D.append(abs(curl_f.sum()))

    print("================ 3D Fields ================")
    print(
        f"Mean: {statistics.fmean(res_div_3D):e}, ",
        f"Std: {statistics.stdev(res_div_3D):e}",
    )
    print(
        f"Mean: {statistics.fmean(res_curl_3D):e}, ",
        f"Std: {statistics.stdev(res_curl_3D):e}",
    )

    print("\n================ 2D Fields ================")
    print(
        f"Mean: {statistics.fmean(res_div_2D):e}, ",
        f"Std: {statistics.stdev(res_div_2D):e}",
    )
    print(
        f"Mean: {statistics.fmean(res_curl_2D):e}, ",
        f"Std: {statistics.stdev(res_curl_2D):e}",
    )

    print("\n=========== 2D Fields Boundary Check ===============")
    print(
        f"Mean: {statistics.fmean(res_div_2D_bnd):e}, ",
        f"Std: {statistics.stdev(res_div_2D_bnd):e}",
    )
    print(
        f"Mean: {statistics.fmean(res_curl_2D_bnd):e}, "
        f"Std: {statistics.stdev(res_curl_2D_bnd):e}"
    )

    db_3D.close()
    db_2D.close()
