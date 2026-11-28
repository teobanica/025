"""Fifth-order extension and a multiplicity bound at H_5.

Run OPENBLAS_NUM_THREADS=2 python order10_jets.py with NumPy and SymPy.
The first calculation is in Q[w]/(1+w+w^2+w^3+w^4). The second uses F_101.
"""
from math import comb, lcm
import numpy as np
from sympy import Matrix
from sympy.polys.matrices import DomainMatrix

from mixed_jets import independent_minor, inverse, monomials
from order14_linear import kernel


def multiply(left, right, matrix_product=False):
    operation = np.matmul if matrix_product else np.multiply
    coefficients = [0] * 7
    for j in range(4):
        for k in range(4):
            coefficients[j+k] = coefficients[j+k] + operation(left[j], right[k])
    for k in range(6, 3, -1):
        for j in range(1, 5):
            coefficients[k-j] = coefficients[k-j] - coefficients[k]
    return np.stack(coefficients[:4])


class Graph:
    def __init__(self):
        i, j = np.indices((10, 10))
        difference = (np.array([2, -2])[j//5] - np.array([1, -1])[i//5]) % 5
        exponent = (-(j-i)**2 * np.array([0, 4, 2, 3, 1])[difference]) % 5
        signs = np.where(np.isin(difference, [1, 4]), 1, -1)
        signs *= np.where((i//5 == 1) & (j//5 == 1), -1, 1)
        self.a, self.b = np.where(~np.eye(10, dtype=bool))
        self.weight = (exponent[self.a]-exponent[self.b]) % 5
        self.sign = signs[self.a] * signs[self.b]
        columns = []
        for unit in np.eye(81, dtype=int):
            vector = np.zeros((4, 81), dtype=int)
            vector[0] = unit
            columns.append(self.equations(self.differences(vector)))
        self.jacobian = np.stack(columns, axis=-1).astype(object)
        self.reduced_jacobian = self.reduce(self.jacobian)
        self.rows, self.pivots = independent_minor(self.reduced_jacobian, 101)
        self.free = np.setdiff1d(np.arange(81), self.pivots)
        n = len(self.pivots)
        assert n == 73

        # Replace each cyclotomic entry by its rational multiplication matrix.
        minor = self.jacobian[:, self.rows, :][:, :, self.pivots]
        blocks = multiply(minor[:, :, :, None], np.eye(4, dtype=object)[:, None, None, :])
        rational = blocks.transpose(1, 0, 2, 3).reshape(4*n, 4*n)
        inverted = DomainMatrix.from_Matrix(Matrix(rational.tolist())).to_field().inv().to_Matrix()[:, ::4]
        self.denominator = lcm(*(int(entry.q) for entry in inverted))
        assert self.denominator == 1000
        integers = [int(entry*self.denominator) for entry in inverted]
        self.numerator = np.array(integers, dtype=object).reshape(n, 4, n).transpose(1, 0, 2)
        check = multiply(minor, self.numerator, True)
        assert np.array_equal(check[0], self.denominator*np.eye(n, dtype=int))
        assert not np.any(check[1:])
        self.reduced_inverse = inverse(self.reduced_jacobian[np.ix_(self.rows, self.pivots)], 101)
        self.reduced_weights = np.array([pow(95, k, 101) for k in range(5)])[self.weight]*self.sign % 101

    @staticmethod
    def reduce(array):
        return np.asarray(sum(pow(95, k, 101)*array[k] for k in range(4)) % 101, dtype=np.int64)

    def differences(self, vector):
        entries = np.zeros(vector.shape[:-1]+(10, 10), dtype=vector.dtype)
        entries[..., 1:, 1:] = vector.reshape(vector.shape[:-1]+(9, 9))
        return entries[..., self.a, :] - entries[..., self.b, :]

    def equations(self, ratios):
        total = np.zeros((5, 90), dtype=ratios.dtype)
        rows = np.arange(90)
        for j in range(10):
            for k in range(4):
                total[(self.weight[:, j]+k) % 5, rows] += ratios[k, :, j]*self.sign[:, j]
        return total[:4]-total[4]

    def jets(self, direction, degree):
        # Store the numerators with common denominator n! D^(2n-1) in degree n.
        direction = np.asarray(direction, dtype=object)
        logs, exps = [], []
        for n in range(1, degree+1):
            vector = np.zeros((4, 81), dtype=object)
            known = np.zeros((4, 90, 10), dtype=object)
            if n == 1:
                vector[0, self.free] = self.denominator*direction
                rhs = self.jacobian[:, :, self.free] @ direction
            else:
                for k in range(1, n):
                    known += comb(n-1, k-1)*multiply(logs[k-1], exps[n-k-1])
                rhs = self.equations(known)
            vector[:, self.pivots] = -multiply(self.numerator, rhs[:, self.rows], True)
            logs.append(self.differences(vector))
            exps.append(logs[-1]+self.denominator*known)
            yield self.equations(exps[-1])

    def reduced_multiplicative(self, direction):
        entries, ratios, values = [], [], []
        for n in range(1, 8):
            known = np.zeros_like(self.reduced_weights)
            for k in range(1, n):
                known -= entries[k-1][self.b]*ratios[n-k-1]
            known %= 101
            vector = np.zeros(81, dtype=np.int64)
            if n == 1:
                vector[self.free] = direction
            rhs = -(known*self.reduced_weights).sum(axis=1)-self.reduced_jacobian@vector
            vector[self.pivots] = self.reduced_inverse @ (rhs[self.rows] % 101) % 101
            x = np.zeros((10, 10), dtype=np.int64)
            x[1:, 1:] = vector.reshape(9, 9)
            entries.append(x)
            ratios.append((known+x[self.a]-x[self.b]) % 101)
            values.append((ratios[-1]*self.reduced_weights).sum(axis=1) % 101)
        return values


def product_matrix(forms, degree, extra):
    source = monomials(degree, 5)
    target = {b: i for i, b in enumerate(monomials(degree+extra, 5))}
    multipliers = monomials(extra, 5)
    matrix = np.zeros((len(multipliers)*len(forms), len(target)), dtype=np.uint16)
    for i, a in enumerate(multipliers):
        cols = [target[tuple(j+k for j, k in zip(a, b))] for b in source]
        matrix[i*len(forms):(i+1)*len(forms), cols] = forms
    return matrix


def section_bound(graph):
    bottom = np.array([[1, 2, 3, 4, 2], [2, 3, 4, 1, 7],
                       [3, 4, 1, 2, 17], [4, 1, 2, 3, 31]])
    section = np.vstack([np.column_stack([np.eye(4, dtype=int), np.zeros(4, dtype=int)]), bottom])
    samples = {}
    for alpha in monomials(7, 5):
        direction = section@np.array([1, *alpha[1:]]) % 101
        samples[alpha[1:]] = graph.reduced_multiplicative(direction)
        assert not any(x.any() for x in samples[alpha[1:]][:5])
    forms = {}
    for degree in (6, 7):
        source = monomials(degree, 5)
        evaluations, values = [], []
        for alpha in source:
            point = [1, *alpha[1:]]
            values.append(samples[alpha[1:]][degree-1])
            evaluations.append([int(np.prod([pow(x, i, 101) for x, i in zip(point, beta)])) % 101
                                for beta in source])
        forms[degree] = (inverse(np.array(evaluations), 101) @ np.array(values) % 101).T
    selected, _ = independent_minor(forms[6], 101)
    assert len(selected) == 8
    sextics, septics = forms[6][selected], forms[7][selected]
    products = product_matrix(sextics, 6, 6)
    relations = kernel(products.T, 101)
    assert products.shape == (1680, 1820) and relations.shape[1] == 211
    dual = kernel(product_matrix(sextics, 6, 7), 101)
    assert dual.shape == (2380, 351)
    corrections = product_matrix(septics, 7, 6)
    projected = relations.T @ (corrections @ dual % 101) % 101
    assert len(independent_minor(projected, 101)[1]) == 20
    print("Degree 12 quotient dimension 351; 20 further initial relations in degree 13.")
    print("Upper bound for four-dimensional components: 331.")


if __name__ == "__main__":
    graph = Graph()
    for alpha in monomials(5, 8):
        assert all(not value.any() for value in graph.jets((1, *alpha[1:]), 5))
    assert list(graph.jets(range(1, 9), 6))[-1].any()
    print("All 792 exact tests passed; first nonzero obstruction in degree 6.", flush=True)
    section_bound(graph)
