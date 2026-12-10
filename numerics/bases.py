"""Deterministic measurement bases for the TER/TSR/TNR sweeps.

WHY THIS MODULE EXISTS
----------------------
`numpy.linalg.eigh` returns eigenvectors that are fixed only up to a phase
(and, inside a degenerate eigenspace, up to an arbitrary unitary).  The
rho-adapted scheme of the manuscript uses the eigenbasis Z of rho *and its
Fourier partner* F = Z @ Fd.  The projectors of Z are phase independent, but
the Fourier partner is not: multiplying column a of Z by exp(i phi_a) changes
the F projectors.  Hence an unconstrained eigh call makes TNR depend on the
LAPACK build (measured on 60 random (rho, channel) at d=3: median relative
TNR difference between two legal conventions 17 %, maximum 139 %).

CONVENTION (deliberate, part of the definition of the scheme)
--------------------------------------------------------------
1. eigenvalues sorted in DESCENDING order;
2. inside every cluster of eigenvalues closer than `degen_tol` the basis is
   obtained by Gram-Schmidt of the projected computational vectors
   P e_0, P e_1, ... (P = projector onto the cluster eigenspace), taken in
   that order and skipping vectors of norm < `gs_tol`;
3. every column is multiplied by a phase such that its first component of
   modulus > `tol` is real and positive.

Steps 2 and 3 are functions of the Hermitian matrix only (through P), never
of what eigh happened to emit, so the result is reproducible across LAPACK
builds.  For d = 2 and d = 3 every permutation of Z_d is affine
(j -> +-j + s), so the SET of Fourier projectors is independent of the column
order; for d >= 4 the order matters and step 1 is part of the convention.
"""
import numpy as np


def fourier(d):
    """Fourier matrix Fd[j, k] = omega^{jk} / sqrt(d); symmetric."""
    j = np.arange(d)
    return np.exp(2j * np.pi * np.outer(j, j) / d) / np.sqrt(d)


def _gram_schmidt_projected(P, m, gs_tol):
    """Orthonormal basis (columns) of range(P) (dimension m) built from the
    projected computational vectors P e_k in order k = 0, 1, ..."""
    d = P.shape[0]
    vecs = []
    for k in range(d):
        v = P[:, k].copy()
        for _ in range(2):                       # two passes: numerically stable
            for u in vecs:
                v = v - u * (u.conj() @ v)
        n = np.linalg.norm(v)
        if n > gs_tol:
            vecs.append(v / n)
        if len(vecs) == m:
            break
    if len(vecs) != m:
        raise RuntimeError("Gram-Schmidt failed to span the eigenspace")
    return np.array(vecs).T


def canonical_eigenbasis(H, tol=1e-12, degen_tol=1e-9, gs_tol=1e-7,
                         eigh=np.linalg.eigh):
    """Return (w, U): eigenvalues descending and a deterministic orthonormal
    eigenbasis (columns of U) obeying the module convention.

    `eigh` is injectable so that the regression test can feed a legal but
    differently phased / rotated / ordered eigendecomposition and check that
    the output is unchanged."""
    H = np.asarray(H, dtype=complex)
    H = (H + H.conj().T) / 2
    w, U = eigh(H)
    order = np.argsort(w)                          # ascending, like LAPACK
    w = w[order]; U = U[:, order]
    w = w[::-1].copy()
    U = U[:, ::-1].copy()
    d = len(w)
    i = 0
    while i < d:
        j = i + 1
        while j < d and abs(w[j - 1] - w[j]) < degen_tol:
            j += 1
        if j - i > 1:                             # degenerate cluster
            P = U[:, i:j] @ U[:, i:j].conj().T    # projector, eigh independent
            U[:, i:j] = _gram_schmidt_projected(P, j - i, gs_tol)
        i = j
    for a in range(d):                            # phase fixing
        col = U[:, a]
        idx = int(np.argmax(np.abs(col) > tol))
        ph = col[idx] / abs(col[idx])
        U[:, a] = col / ph
    return w, U


def projectors(B):
    """Rank-1 projectors of the columns of B."""
    return [np.outer(B[:, a], B[:, a].conj()) for a in range(B.shape[1])]


def mub_pair(U, Fd):
    """[Z, F] projector lists: the basis U and its Fourier partner U @ Fd."""
    return [projectors(U), projectors(U @ Fd)]


def adapted_settings(rho, d, Fd, **kw):
    """Alice's rho-adapted pair: canonical eigenbasis of rho + Fourier MUB."""
    _, U = canonical_eigenbasis(rho, **kw)
    return mub_pair(U, Fd)


def theta_settings(Theta, d, Fd, **kw):
    """Bob's output-adapted pair (def:output_adapted): canonical eigenbasis
    of Theta = E(rho - I/d) + its Fourier MUB as the canonical companion."""
    _, W = canonical_eigenbasis(Theta, **kw)
    return mub_pair(W, Fd)


def adapted_settings_raw(rho, d, Fd):
    """Legacy implementation: raw eigh output, ascending,
    no phase fixing.  Kept only for regression tests and comparisons."""
    _, U = np.linalg.eigh((rho + rho.conj().T) / 2)
    return mub_pair(U, Fd)


def trace_norm(X):
    H = (X + X.conj().T) / 2
    return float(np.sum(np.abs(np.linalg.eigvalsh(H))))
