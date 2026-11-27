"""Núcleo numérico puro: mínimos cuadrados, métodos iterativos e integración."""

from .direct_solvers import NotSPDError, SingularMatrixError, cholesky, cholesky_solve, gauss_solve
from .integration import (
    QUAD_METHODS, QuadratureResult, gauss_legendre, gauss_legendre_nodes, integrate, romberg,
    simpson, simpson38, trapezoid,
)
from .iterative_solvers import (
    METHODS, IterativeResult, SparseMatrix, asymptotic_rate, conjugate_gradient, gauss_seidel,
    jacobi, jacobi_spectral_radius, optimal_omega, solve, sor,
)
from .least_squares import (
    METHOD_LABELS, METHOD_NORMAL, METHOD_QR, FitResult, FourierBasis, PolynomialBasis,
    cross_validate, fit, select_model, solve_normal_equations, solve_qr,
)
