"""Direct-space structure solution against the powder profile, with rigid moieties."""

from __future__ import annotations

import copy
from pathlib import Path
from itertools import product

import gemmi
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import qmc

from . import _native
from .crystal import Crystal, Site, Variable, StructurePlan
from .fit import FixedPlan
from .pattern import background, profiles
from .scattering import array_module, host


class Fragment:
    """Cartesian fragment, oriented torsions (one-based bond numbers), independent solvent atoms."""

    def __init__(self, elements, xyz, *, bonds=(), torsions=(), solvent=(), name="fragment"):
        self.name = name
        self.elements = tuple(elements) + tuple(solvent)
        self.n = n = len(elements)
        self.solvent = len(solvent)
        self.torsions = tuple(tuple(p) for p in torsions)
        self.width = 6 + len(torsions) + 3 * self.solvent
        xyz = np.array(xyz, dtype=float)
        if xyz.shape != (n, 3) or n < 2 or not np.isfinite(xyz).all():
            raise ValueError("need a finite Cartesian fragment")
        xyz -= xyz.mean(axis=0)
        if not bonds:
            r = np.array([gemmi.Element(s).covalent_r for s in elements])
            self.connect = cdist(xyz, xyz) < 1.2 * (r[:, None] + r)
            np.fill_diagonal(self.connect, False)
        else:
            self.connect = np.zeros((n, n), bool)
            for i, j in bonds:
                if not (1 <= i <= n and 1 <= j <= n and i != j):
                    raise ValueError("specify 1-based bonded pairs")
                self.connect[i - 1, j - 1] = self.connect[j - 1, i - 1] = True
        axes = []
        mask = np.zeros((len(torsions), len(self.elements)), np.int32)
        children = []
        for t, (i, j) in enumerate(torsions):
            i, j = i - 1, j - 1
            if not (0 <= i < n and 0 <= j < n and self.connect[i, j]):
                raise ValueError("a torsion must use a bonded 1-based atom pair")
            graph = self.connect.copy()
            graph[i, j] = graph[j, i] = False
            nodes = {j}
            stack = [j]
            while stack:
                h = stack.pop()
                for b in np.flatnonzero(graph[h]):
                    if b not in nodes:
                        stack.append(b)
                        nodes.add(b)
            if i in nodes or len(nodes) < 2 or any(nodes < sub for sub in children):
                raise ValueError("use a non-ring, nonterminal torsion, from leaves to base")
            children.append(nodes)
            mask[t, list(nodes)] = 1
            axis = xyz[j] - xyz[i]
            if np.linalg.norm(axis) < 1e-6:
                raise ValueError("degenerate torsion")
            axes.append(np.r_[xyz[i], axis / np.linalg.norm(axis)])
        self.arrays = (np.pad(xyz, ((0, self.solvent), (0, 0))), np.array(axes, float).reshape(-1, 6), mask)

    @classmethod
    def read(cls, path, **options):
        lines = Path(path).read_text().splitlines()
        rows = [s.split() for s in lines[2:] if s.strip()]
        if len(rows) != int(lines[0]) or any(len(row) < 4 for row in rows):
            raise ValueError("expected an XYZ file with a comment line")
        return cls([row[0] for row in rows], [row[1:4] for row in rows], name=Path(path).stem, **options)

    def sample(self, count, seed=238, *, turns=None):
        """Scrambled Sobol translations and Haar-distributed proper rotations."""
        if not 1 <= count <= 2**25 or int(count) != count:
            raise ValueError("bad number of poses")
        u = (
            qmc.Sobol(self.width, scramble=True, seed=seed)
            .random_base2(int(np.ceil(np.log2(count))))[:count]
            .copy()
        )
        u[:, [3, 5]] *= 2 * np.pi
        u[:, 4] = np.arccos(1.0 - 2 * u[:, 4])
        nt = len(self.torsions)
        if nt:
            angles = np.full(nt, 180.0) if turns is None else np.asarray(turns, float)
            if angles.shape != (nt,) or np.any(angles <= 0) or np.any(angles > 180):
                raise ValueError("torsional range must be a positive half-width in degrees")
            u[:, 6 : 6 + nt] = (u[:, 6 : 6 + nt] - 0.5) * np.deg2rad(2 * angles)
        return u

    def coordinates(self, cell, poses):
        v = np.asarray(poses, float)
        if v.ndim != 2 or v.shape[1] != self.width:
            raise ValueError("invalid pose array")
        return _native.orient(*self.arrays, np.array(gemmi.UnitCell(*cell).frac.mat), v, self.solvent)

    def crystal(self, cell, group, pose, *, uiso=0.04):
        xyz = self.coordinates(cell, np.asarray(pose)[None])[0]
        sites = tuple(
            Site(atom + str(i + 1), atom, tuple(row), uiso=uiso * (1.5 if atom == "H" else 1.0))
            for i, (atom, row) in enumerate(zip(self.elements, xyz))
        )
        c = Crystal(tuple(cell), group, sites, self.name)
        if np.any(c.multiplicity != len(c.operations)):
            raise ValueError("molecular model expects general positions")
        return c

    def contacts(self, c, *, cutoff=3.6):
        """Minimum intermolecular heavy-atom separations including all lattice images."""
        if tuple(s.element for s in c.sites) != self.elements:
            raise ValueError("fragment and crystal must share the same sites")
        xyz = c.atoms[:, :3]
        ids = np.flatnonzero([s.element != "H" for s in c.sites])
        unit = np.array(c.unit.orth.mat)
        cart = xyz[ids] @ unit.T
        groups = np.maximum(0, ids - self.n + 1)
        unique = {}
        for op in c.sg.operations():
            rt = np.array(op.float_seitz())
            other = xyz[ids] @ rt[:3, :3].T + rt[:3, 3]
            bounds = cutoff * np.sqrt(np.diag(c.metric))
            starts = np.ceil(xyz[ids].min(0) - other.max(0) - bounds).astype(int)
            ends = np.floor(xyz[ids].max(0) - other.min(0) + bounds).astype(int)
            for shift in product(*(range(a, b + 1) for a, b in zip(starts, ends))):
                d = cdist(cart, (other + shift) @ unit.T)
                if not any(shift) and op.triplet() == "x,y,z":
                    d[groups[:, None] == groups] = np.inf
                for i, j in zip(*np.where(d < cutoff)):
                    a, b = c.sites[ids[i]], c.sites[ids[j]]
                    key = tuple(sorted((a.label, b.label)))
                    if key not in unique or d[i, j] < unique[key]["distance_A"]:
                        unique[key] = dict(
                            first=a.label,
                            second=b.label,
                            operation=op.triplet(),
                            translation=list(shift),
                            distance_A=float(d[i, j]),
                        )
        return sorted(unique.values(), key=lambda row: row["distance_A"])


class PoseSearch:
    """Projected profile likelihood. The candidate molecule is never split into atom-wise variables in the search."""

    def __init__(
        self, pattern, cell, group, fragment, instrument, *, uiso=0.04, terms=6, extra=None, backend="cpu"
    ):
        if instrument.wavelength2 is not None:
            raise ValueError("use a monochromatic search bank")
        self.fragment = fragment
        self.cell, self.group = tuple(cell), group
        self.instrument = instrument
        self.uiso = uiso
        self.backend = backend
        self.xp = xp = array_module(backend)
        c = fragment.crystal(cell, group, fragment.sample(1)[0], uiso=uiso)
        variables = [Variable(s.label + "." + u, -30.0, 30.0) for s in c.sites for u in "xyz"]
        h, m = instrument.reflections(c, pattern.x)
        s = StructurePlan(
            c,
            h,
            variables,
            radiation=instrument.radiation,
            backend=backend,
            wavelength=instrument.wavelength if instrument.anomalous else None,
        )
        pos, sig, gam, a = instrument.peaks(c, h, m)
        p = profiles(
            pattern.x,
            pos,
            sig,
            gam,
            instrument.shl,
            full=instrument.full_tails,
            order=0 if instrument.axial_rule == "gsas" else 16,
        )
        bg = background(pattern.x, terms)
        if extra is not None:
            bg = np.vstack((bg, extra))
        self.plan = FixedPlan(pattern, s, p, a, bg)
        self.device = None
        if backend == "cuda":
            from .cuda import CudaPose

            self.device = copy.copy(self.plan.score_gpu)
            self.device.engine = CudaPose(s.engine, fragment, c)
            self.device.ready = xp.cuda.get_current_stream().record()

    def scores(self, candidates, top=None):
        v = np.ascontiguousarray(candidates, float)
        if v.ndim != 2 or v.shape[1] != self.fragment.width or not len(v) or not np.isfinite(v).all():
            raise ValueError("invalid pose matrix")
        if top is not None and not 1 <= top <= len(v):
            raise ValueError("bad number of returned structures")
        if self.device:
            return self.device.run(v, top)
        out = np.empty(len(v))
        batch = max(1, min(8192, (16 << 20) // (8 * 3 * len(self.fragment.elements))))
        for i in range(0, len(v), batch):
            p = v[i : i + batch]
            coords = self.fragment.coordinates(self.cell, p)
            out[i : i + len(p)] = self.plan.scores(coords.reshape(len(p), -1))
        if top is None:
            return out
        ix = np.argsort(out, kind="stable")[:top]
        return ix, out[ix]

    def optimize(self, starts, *, free=None, iterations=30, tol=1e-8):
        """Simultaneous local LM on poses. Central differences are in molecular pose space.
        Only the tiny projected normal matrices are solved on the host.
        """
        if not self.plan.compressed:
            raise ValueError("select the low-angle region for pose optimization")
        base = np.array(starts, float, copy=True)
        if (
            base.ndim != 2
            or base.shape[1] != self.fragment.width
            or not len(base)
            or not np.isfinite(base).all()
            or not 0 < iterations <= 10000
            or not 0 < tol < 1
        ):
            raise ValueError("invalid local pose search")
        if free is None:
            # Fix translation precisely along polar axes, including the c
            # origin of Pna21. A singular coordinate gives arbitrary steps.
            rotations = np.array([a.float_seitz() for a in gemmi.SpaceGroup(self.group).operations()])[
                :, :3, :3
            ]
            polar = np.all(abs(rotations - np.eye(3)) < 1e-12, axis=(0, 1))
            free = [i for i in range(self.fragment.width) if i >= 3 or not polar[i]]
        cols = np.asarray(free, int)
        if (
            cols.ndim != 1
            or not len(cols)
            or len(set(cols)) != len(cols)
            or min(cols) < 0
            or max(cols) >= base.shape[1]
        ):
            raise ValueError("invalid free pose columns")
        k = len(cols)
        xp = self.xp
        stride = 2 * k + 1
        eps = 2.0e-6
        v = base.copy()
        n = len(v)
        status = np.zeros(n, bool)
        lam = np.full(n, 0.01)
        last = np.full(n, np.inf)
        delta = np.zeros((stride, base.shape[1]))
        delta[np.arange(k) + 1, cols] = eps
        delta[np.arange(k) + k + 1, cols] = -eps
        if self.device:
            E = self.device.engine
            G, b = self.device.gram, self.device.cross
            limit = max(1, E.tile_size() // stride)
            deviations = xp.asarray(delta)
        else:
            G, b = self.plan.G, self.plan.cross
            limit = 128
        normal = np.zeros((n, k + 1, k + 2))
        for iteration in range(iterations):
            active = np.flatnonzero(~status)
            if not len(active):
                break
            for ii in range(0, len(active), limit):
                ix = active[ii : ii + limit]
                if self.device:
                    p = (xp.asarray(v[ix])[:, None] + deviations).reshape(-1, v.shape[1])
                    f = E.device_batch(p)
                else:
                    p = (v[ix, None] + delta).reshape(-1, v.shape[1])
                    xyz = self.fragment.coordinates(self.cell, p)
                    f = self.plan.factors.batch(xyz.reshape(len(p), -1))
                f = f.reshape(len(ix), stride, -1)
                rows = xp.concatenate((f[:, :1], (f[:, 1 : 1 + k] - f[:, 1 + k :]) / (2 * eps)), axis=1)
                gf = (rows @ G) @ rows.transpose(0, 2, 1)
                normal[ix] = host(xp.concatenate((gf, (rows @ b)[:, :, None]), axis=2))
            mat = normal[active]
            den = np.maximum(mat[:, 0, 0], 1.0e-20)
            scale = np.maximum(0.0, mat[:, 0, -1] / den)
            cost = self.plan.yy - scale * mat[:, 0, -1]
            ok = cost < last[active]
            good, bad = active[ok], active[~ok]
            status[good] = (last[good] - cost[ok]) < tol * np.maximum(1.0, cost[ok])
            last[good] = cost[ok]
            base[good] = v[good]
            lam[good] = np.maximum(1.0e-10, lam[good] * 0.45)
            lam[bad] *= 5.0
            if iteration == 0:
                H = np.zeros((n, k, k))
                grad = np.zeros((n, k))
            s = scale[ok, None]
            m = mat[ok]
            u = m[:, 1:, 0]
            r = s * u - m[:, 1:, -1]
            grad[good] = s * r
            H[good] = (
                s[:, :, None] ** 2 * (m[:, 1:, 1:-1] - u[:, :, None] * u[:, None] / den[ok, None, None])
                + r[:, :, None] * r[:, None] / den[ok, None, None]
            )
            status[active] |= lam[active] > 1.0e10
            work = np.flatnonzero(~status)
            if not len(work):
                break
            d = np.sqrt(np.maximum(np.diagonal(H[work], axis1=1, axis2=2), 1.0e-20))
            h = H[work] / d[:, :, None] / d[:, None, :] + np.eye(k) * lam[work, None, None]
            step = np.linalg.solve(h, (-grad[work] / d)[:, :, None])[:, :, 0] / d
            limit_step = np.where((cols < 3) | (cols >= 6 + len(self.fragment.torsions)), 0.06, 0.4)
            step /= np.maximum(1.0, np.max(abs(step) / limit_step, axis=1))[:, None]
            v[np.ix_(work, cols)] = base[np.ix_(work, cols)] + step
        return base, 100 * np.sqrt(np.maximum(0.0, last) / self.plan.norm)

    def search(self, *, count=65536, keep=64, seed=238, turns=None, free=None, iterations=35):
        poses = self.fragment.sample(count, seed=seed, turns=turns)
        best, start_scores = self.scores(poses, top=keep)
        local, scores = self.optimize(poses[best], free=free, iterations=iterations)
        order = np.argsort(scores, kind="stable")
        return local[order], scores[order], start_scores[order]
