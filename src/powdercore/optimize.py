"""Small normal-equation solver shared by direct- and reciprocal-space fits."""

import numpy as np


def bounded_lm(evaluate, start, lower, upper, norm, iterations, tol):
    if not (
        0 < tol < 1
        and 0 < iterations <= 100000
        and norm > 0
        and np.isfinite(start).all()
        and np.all(start >= lower)
        and np.all(start <= upper)
    ):
        raise ValueError("invalid start, norm, tolerance or evaluation budget")
    v = start.copy()
    current = evaluate(v)
    nfev = 1
    damping = 1.0e-3
    ok = False
    msg = "maximum evaluations reached"
    last = current
    while nfev < iterations and len(start) > 0:
        g, H = current["g"], current["H"]
        active = ((v <= lower) & (g > 0)) | ((v >= upper) & (g < 0))
        active |= current.get("fixed", False)
        free = ~active
        if not np.any(free):
            ok = True
            msg = "bounded stationary point"
            break
        diag = np.sqrt(np.maximum(np.diag(H)[free], 0.0))
        if np.any(diag == 0):
            raise ValueError("unidentified nonlinear parameter")
        grad = g[free] / diag
        if np.max(abs(grad)) < tol * np.sqrt(norm):
            ok = True
            msg = "projected gradient converged"
            break
        A = H[np.ix_(free, free)] / diag[:, None] / diag
        try:
            step = np.linalg.solve(A + damping * np.eye(len(grad)), -grad) / diag
        except np.linalg.LinAlgError:
            damping *= 10.0
            nfev += 1
            continue
        trial = v.copy()
        trial[free] = np.clip(trial[free] + step, lower[free], upper[free])
        relative = np.max(abs(trial - v) / (upper - lower))
        if relative < tol and damping < 1.0e3:
            ok = True
            msg = "parameter step converged"
            break
        nfev += 1
        try:
            last = evaluate(trial)
        except ValueError:
            damping *= 10.0
            last = None
            if damping > 1.0e10:
                msg = "no admissible trial"
                break
            continue
        actual = current["cost"] - last["cost"]
        change = trial - v
        predicted = -change @ (2 * g + H @ change)
        if actual > 0:
            prev = current["cost"]
            v, current = trial, last
            damping = max(1e-12, damping * (0.25 if actual > 0.75 * predicted else 1.0))
            if actual < tol * max(1.0, prev):
                ok = True
                msg = "objective converged"
                break
        else:
            damping *= 8.0
            if damping > 1.0e9:
                msg = "no improving step"
                break
    if len(start) == 0:
        ok = True
        msg = "linear solution"
    return v, current, ok, msg, nfev, last is current
