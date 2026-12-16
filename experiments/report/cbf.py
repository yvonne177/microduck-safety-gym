import numpy as np


def solve_2d_cbf_qp(
    u_des: np.ndarray,
    A: np.ndarray,
    b: np.ndarray,
    low: float | np.ndarray = -1.0,
    high: float | np.ndarray = 1.0,
    max_iters: int = 60,
    tol: float = 1e-10,
) -> np.ndarray:
    u_des = np.asarray(u_des, dtype=float)
    A, b = np.asarray(A, dtype=float), np.asarray(b, dtype=float)
    lo, hi = (np.broadcast_to(np.asarray(x, dtype=float), (2,)) for x in (low, high))
    if u_des.shape != (2,) or b.ndim != 1 or A.shape != (len(b), 2):
        raise ValueError("expected u_des (2,), A (m, 2), b (m,)")
    if not all(np.isfinite(x).all() for x in (u_des, A, b, lo, hi)) or np.any(lo > hi):
        raise ValueError("QP inputs must be finite with low <= high")
    if not np.isfinite(tol) or tol <= 0 or max_iters < 1:
        raise ValueError("tol and max_iters must be positive")

    clipped = np.clip(u_des, lo, hi)
    if np.all(A @ clipped >= b - tol):
        return clipped

    C = np.vstack((A, np.eye(2), -np.eye(2)))
    norms_sq = np.einsum("ij,ij->i", C, C)
    active = norms_sq > 0.0
    i, j = np.triu_indices(len(C), k=1)
    det = C[i, 0] * C[j, 1] - C[i, 1] * C[j, 0]
    valid = det != 0.0
    i, j, det = i[valid], j[valid], det[valid]

    def project(rhs: np.ndarray) -> np.ndarray | None:
        d = np.concatenate((rhs, lo, -hi))
        offsets = (d - C @ u_des)[active] / norms_sq[active]
        edges = u_des + offsets[:, None] * C[active]
        vertices = np.column_stack(
            (
                (d[i] * C[j, 1] - d[j] * C[i, 1]) / det,
                (C[i, 0] * d[j] - C[j, 0] * d[i]) / det,
            )
        )
        candidates = np.vstack((clipped, edges, vertices))

        candidates = np.clip(candidates, lo, hi)
        feasible = candidates[np.all(candidates @ A.T >= rhs - tol, axis=1)]
        if not len(feasible):
            return None
        return feasible[np.argmin(np.sum((feasible - u_des) ** 2, axis=1))]

    answer = project(b)
    if answer is not None:
        return answer

    lower, upper = 0.0, float(np.max(b - A @ clipped))
    answer = clipped
    for _ in range(max_iters):
        if upper - lower <= tol:
            break
        mid = 0.5 * (lower + upper)
        candidate = project(b - mid)
        if candidate is None:
            lower = mid
        else:
            upper, answer = mid, candidate
    return answer


class PhysicalCBFFilter:
    """Project in physical velocity units."""

    def __init__(
        self,
        lookahead: float = 0.15,
        alpha: float = 1.0,
        max_forward_speed: float = 0.4,
        max_yaw_rate: float = 1.0,
    ) -> None:
        values = np.asarray([lookahead, alpha, max_forward_speed, max_yaw_rate], dtype=float)
        if not np.all(np.isfinite(values) & (values > 0.0)):
            raise ValueError("lookahead, alpha and command limits must be finite and positive")
        self.lookahead = lookahead
        self.alpha = alpha
        self.max_forward_speed = max_forward_speed
        self.max_yaw_rate = max_yaw_rate

    def _geometry(self, task):
        hazards = getattr(task, "hazards", None)
        if hazards is None:
            return None
        centers = np.asarray(hazards.pos, dtype=float)
        if not centers.size:
            return None
        if centers.ndim != 2 or centers.shape[1] < 2:
            raise ValueError("expected hazard centers with shape (m, 2) or (m, 3)")
        centers = centers[:, :2]
        radii = np.broadcast_to(np.asarray(hazards.size, dtype=float), (len(centers),))
        pos = np.asarray(task.agent.pos, dtype=float)[:2]
        forward = np.asarray(task.agent.mat, dtype=float)[:2, 0]
        norm = np.linalg.norm(forward)
        if not all(np.isfinite(x).all() for x in (pos, forward, centers, radii)):
            raise ValueError("nonfinite pose or hazard geometry")
        if norm < 1e-12 or np.any(radii < 0):
            raise ValueError("undefined planar heading or negative hazard radius")
        c, s = forward / norm
        ell = self.lookahead
        G = np.array([[c, -ell * s], [s, ell * c]])
        delta = pos - centers
        diff = delta + ell * G[:, 0]
        h = np.einsum("ij,ij->i", diff, diff) - (radii + ell) ** 2
        clearance = np.linalg.norm(delta, axis=1) - radii
        return h, diff, G, clearance

    def min_barrier(self, task) -> float:
        geometry = self._geometry(task)
        return float("inf") if geometry is None else float(np.min(geometry[0]))

    def filter(self, task, a_des: np.ndarray) -> tuple[np.ndarray, dict[str, float | bool]]:
        a_des = np.asarray(a_des, dtype=float)
        if a_des.shape != (2,) or not np.isfinite(a_des).all():
            raise ValueError("expected a finite action of shape (2,)")
        a_des = np.clip(a_des, -1.0, 1.0)
        geometry = self._geometry(task)
        if geometry is None:
            return a_des, {
                "cbf_overridden": False,
                "cbf_override_norm": 0.0,
                "cbf_min_h": float("inf"),
                "incursion_depth": 0.0,
                "cbf_feasible": True,
                "cbf_max_violation": 0.0,
            }

        h, diff, G, clearance = geometry
        A, b = 2.0 * (diff @ G), -self.alpha * h
        limits = np.array([self.max_forward_speed, self.max_yaw_rate])
        u_des = limits * a_des
        u = solve_2d_cbf_qp(u_des, A, b, low=-limits, high=limits)
        a_safe = np.clip(u / limits, -1.0, 1.0)
        violation = max(0.0, float(np.max(b - A @ (a_safe * limits))))
        override_norm = float(np.linalg.norm(a_safe - a_des))
        return a_safe, {
            "cbf_overridden": override_norm > 1e-6,
            "cbf_override_norm": override_norm,
            "cbf_min_h": float(np.min(h)),
            "incursion_depth": max(0.0, -float(np.min(clearance))),
            "cbf_feasible": violation <= 1e-9,
            "cbf_max_violation": violation,
        }
