from fractions import Fraction as Q


def identity(size):
    return [[Q(row == col) for col in range(size)] for row in range(size)]


def combine(left, right, scale=1):
    return [[entry + scale * other for entry, other in zip(row, other_row)]
            for row, other_row in zip(left, right)]


def multiply(left, right):
    return [[sum(entry * other for entry, other in zip(row, col))
             for col in zip(*right)] for row in left]


def determinant(matrix):
    work = [row[:] for row in matrix]
    result = Q(1)
    for col in range(len(work)):
        pivot = next((row for row in range(col, len(work)) if work[row][col]), None)
        if pivot is None:
            return Q(0)
        if pivot != col:
            work[col], work[pivot] = work[pivot], work[col]
            result = -result
        diagonal = work[col][col]
        result *= diagonal
        for row in range(col + 1, len(work)):
            factor = work[row][col] / diagonal
            for index in range(col, len(work)):
                work[row][index] -= factor * work[col][index]
    return result


def scaled(matrix, scale):
    return [[scale * entry for entry in row] for row in matrix]


def operators(middle_endpoint, a, b, step):
    size = middle_endpoint + 1
    unit = identity(size)
    last = size - 1
    denoiser = [[(1 - a) / size + a * (col == (0 if row in (0, last) else last))
                 for col in range(size)] for row in range(size)]
    projection = [[Q(1, last) if row < last and col < last else Q(row == col == last)
                   for col in range(size)] for row in range(size)]
    data = combine(scaled(unit, b), projection, 1 - b)
    inverse = combine(scaled(unit, 1 / (1 + b * step)), projection,
                      1 / (1 + step) - 1 / (1 + b * step))
    assert multiply(combine(unit, data, step), inverse) == unit
    assert all(sum(row) == 1 and min(row) > 0 for row in denoiser)
    assert denoiser[0][-1] != denoiser[-1][0]
    assert all(sum(row) == 1 for row in data)
    proximal = multiply(denoiser, combine(unit, data, -step))
    admm = combine(combine(unit, denoiser, -1),
                   multiply(inverse, combine(scaled(denoiser, 2), unit, -1)))
    return proximal, admm


def verify_case(middle_endpoint, a, b, step):
    size = middle_endpoint + 1
    proximal, admm = operators(middle_endpoint, a, b, step)
    alpha = a * Q(middle_endpoint - 1, middle_endpoint)
    gamma = alpha * (1 - b)
    s = step / (1 + step)
    u = b * step / (1 + b * step)
    v = s - u
    unit = identity(size)
    for point in range(-2, size - 1):
        assert determinant(combine(scaled(unit, point), proximal, -1)) == (
            point ** (size - 2) * (point - 1 + step) * (point - gamma * step))
        assert determinant(combine(scaled(unit, point), admm, -1)) == (
            (point - u) ** (size - 3) * (point - 1 + s)
            * (point * point - (u + s + 2 * alpha * v) * point + u * s + alpha * v))
    at_one = determinant(combine(unit, admm, -1))
    assert ((at_one > 0) - (at_one < 0)) == ((gamma * step < 1) - (gamma * step > 1))


def verify_posing_examples():
    unit = identity(2)
    denoiser = [[Q(3, 10), Q(7, 10)], [Q(3, 5), Q(2, 5)]]
    for step in map(Q, range(3)):
        for data, expected in (
            ([[Q(3), Q(0)], [Q(0), Q(1, 2)]],
             (step * (43 - 9 * step) / 20, (28 + 193 * step + 69 * step**2) / 20,
              (13 + 11 * step + 15 * step**2) / 10)),
            ([[Q(2, 5), Q(-1, 10)], [Q(-1, 10), Q(1, 5)]],
             (step * (250 - 21 * step) / 1000, (1400 + 2010 * step + 161 * step**2) / 1000,
              (130 + 7 * step + 7 * step**2) / 100)),
        ):
            bhessian = scaled(data, step)
            denom = determinant(combine(unit, bhessian))
            assert (determinant(combine(combine(unit, denoiser, -1), multiply(bhessian, denoiser))),
                    determinant(combine(combine(unit, denoiser),
                                        multiply(bhessian, combine(scaled(unit, 2), denoiser, -1)))),
                    denom - determinant(combine(denoiser, multiply(bhessian, combine(unit, denoiser, -1))))) == expected
        denoiser_one = [[Q(0), Q(1)], [Q(1, 2), Q(1, 2)]]
        blur_row = [[Q(12, 25), Q(13, 25)]]
        data_one = multiply(list(zip(*blur_row)), blur_row)
        proximal = multiply(denoiser_one, combine(unit, data_one, -step))
        assert proximal[0][0] + proximal[1][1] == Q(1, 2) - 637 * step / 1250
        assert determinant(proximal) == -Q(1, 2) + 313 * step / 1250


if __name__ == '__main__':
    cases = 0
    for middle_endpoint in range(3, 8):
        for a in (Q(1, 2), Q(3, 4), Q(9, 10)):
            for b in (Q(0), Q(1, 10), Q(1, 2)):
                crossing = 1 / (a * Q(middle_endpoint - 1, middle_endpoint) * (1 - b))
                for step in sorted({Q(1, 2), Q(9, 5), Q(19, 10), Q(2), Q(7, 3), crossing}):
                    verify_case(middle_endpoint, a, b, step)
                    cases += 1
    proximal, admm = operators(3, Q(9, 10), Q(0), Q(9, 5))
    witness = [[Q(value)] for value in (28, -19, -19, 28)]
    assert multiply(proximal, witness) == scaled(witness, Q(27, 25))
    assert determinant(combine(identity(4), admm, -1)) == Q(-9, 490)
    _, admm_definite = operators(3, Q(9, 10), Q(1, 10), Q(19, 10))
    assert determinant(combine(identity(4), admm_definite, -1)) < 0
    verify_posing_examples()
    print(f'Both characteristic polynomials agree at {cases} rational parameter tuples.')
    print('The rational P eigenpair and the two negative determinants det(I - R) agree.')
    print('The polynomial coefficients for Examples 1.1 and 1.2 agree.')
