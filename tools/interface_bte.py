"""One-dimensional linearized phonon BTE and Fourier-response fitting (SI units)."""
import numpy as np


def layer(C, v, L3, L4, length, cells, lambda4=1.):
    if any(np.iscomplexobj(x) for x in (C, v, L3, L4, length, lambda4)):
        raise ValueError('layer parameters must be real')
    C, v, L3, L4 = (np.asarray(x, dtype=float) for x in (C, v, L3, L4))
    if C.ndim != 1:
        raise ValueError('invalid layer')
    n = len(C)
    if (not n or v.shape != (n,) or L3.shape != (n, n) or L4.shape != (n, n)
            or not all(np.all(np.isfinite(x)) for x in (C, v, L3, L4)) or np.any(C <= 0)
            or np.any(v == 0) or not np.any(v > 0) or not np.any(v < 0)
            or not np.isfinite(length) or length <= 0 or not isinstance(cells, int) or cells < 1
            or not np.isfinite(lambda4) or not 0 <= lambda4 <= 1):
        raise ValueError('invalid layer')
    root = np.sqrt(C)
    if abs(np.dot(C, v)) > 1e-10*np.sum(C*abs(v)):
        raise ValueError('equilibrium directional flux must balance')
    for matrix in (L3, L4):
        scale = max(np.linalg.norm(matrix, ord=2), 1.)
        if (not np.allclose(matrix, matrix.T, rtol=1e-10, atol=1e-10*scale)
                or np.linalg.eigvalsh(matrix).min() < -1e-10*scale
                or np.linalg.norm(matrix @ root) > 1e-10*scale*np.linalg.norm(root)):
            raise ValueError('collision matrices must be symmetric PSD and preserve sqrt(C)')
    return dict(C=C, v=v, collision=(root[:, None]*(L3 + lambda4*L4))/root[None, :],
                length=float(length), cells=cells)


def interface(left, right, scattering):
    # Columns: left positive, right negative; rows: left negative, right positive.
    a, b = left['v'], right['v']
    incoming = np.r_[np.flatnonzero(a > 0), len(a)+np.flatnonzero(b < 0)]
    outgoing = np.r_[np.flatnonzero(a < 0), len(a)+np.flatnonzero(b > 0)]
    if np.iscomplexobj(scattering):
        raise ValueError('interface scattering must be real')
    S = np.asarray(scattering, dtype=float)
    equilibrium = np.r_[left['C']*abs(a), right['C']*abs(b)]
    if (S.shape != (len(outgoing), len(incoming)) or not np.all(np.isfinite(S))
            or np.any(S < 0) or not np.allclose(S.sum(axis=0), 1., atol=1e-10, rtol=1e-10)
            or not np.allclose(S @ equilibrium[incoming], equilibrium[outgoing], atol=1e-12, rtol=1e-10)):
        raise ValueError('interface must conserve flux and preserve equilibrium')
    return S


def solve_blocks(diag, lower, upper, rhs):
    transformed_upper, transformed_rhs = [], []
    for i in range(len(diag)):
        diagonal = diag[i] if i == 0 else diag[i] - lower[i-1] @ transformed_upper[-1]
        right = rhs[i] if i == 0 else rhs[i] - lower[i-1] @ transformed_rhs[-1]
        if i < len(upper):
            solved = np.linalg.solve(diagonal, np.column_stack((upper[i], right)))
            transformed_upper.append(solved[:, :-1])
            transformed_rhs.append(solved[:, -1])
        else:
            transformed_rhs.append(np.linalg.solve(diagonal, right))
    solution = [None]*len(diag)
    solution[-1] = transformed_rhs[-1]
    for i in range(len(diag)-2, -1, -1):
        solution[i] = transformed_rhs[i] - transformed_upper[i] @ solution[i+1]
    return solution


def forward(layers, maps, omega=0., top_temperature=1., bottom_temperature=0.):
    """Return cell modal energies and boundary heat fluxes for fixed reservoir temperatures."""
    if not layers or len(maps) != len(layers)-1 or np.iscomplexobj(omega) or not np.isfinite(omega) or omega < 0:
        raise ValueError('invalid layers, maps or angular frequency')
    if not np.isfinite(top_temperature) or not np.isfinite(bottom_temperature):
        raise ValueError('invalid reservoir temperature')
    maps = [interface(a, b, s) for a, b, s in zip(layers, layers[1:], maps)]
    cells = [(index, item) for index, item in enumerate(layers) for _ in range(item['cells'])]
    # Incoming face values are linear functions of outgoing face values.
    same = [np.zeros((len(cell['C']), len(cell['C'])), complex) for _, cell in cells]
    lower_map = []
    upper_map = []
    external = [np.zeros(len(cell['C']), complex) for _, cell in cells]
    for i, ((ia, a), (ib, b)) in enumerate(zip(cells, cells[1:])):
        lower_map.append(np.zeros((len(b['C']), len(a['C'])), complex))
        upper_map.append(np.zeros((len(a['C']), len(b['C'])), complex))
        if ia == ib:
            for j, velocity in enumerate(a['v']):
                if velocity > 0:
                    lower_map[-1][j, j] = 1
                else:
                    upper_map[-1][j, j] = 1
        else:
            S = maps[ia]
            incoming = [(0, j) for j in np.flatnonzero(a['v'] > 0)] + [(1, j) for j in np.flatnonzero(b['v'] < 0)]
            outgoing = [(0, j) for j in np.flatnonzero(a['v'] < 0)] + [(1, j) for j in np.flatnonzero(b['v'] > 0)]
            for row, (side, j) in enumerate(outgoing):
                target = a if side == 0 else b
                for col, (source, h) in enumerate(incoming):
                    source_layer = a if source == 0 else b
                    value = S[row, col]*abs(source_layer['v'][h]/target['v'][j])
                    (same[i] if side == source == 0 else same[i+1] if side == source == 1 else
                     upper_map[-1] if side == 0 else lower_map[-1])[j, h] += value
    first, last = cells[0][1], cells[-1][1]
    pos, neg = first['v'] > 0, last['v'] < 0
    external[0][pos] = first['C'][pos]*top_temperature
    external[-1][neg] = last['C'][neg]*bottom_temperature
    diag, lower, upper, rhs = [], [], [], []
    for i, (_, cell) in enumerate(cells):
        D = np.diag(abs(cell['v'])/(cell['length']/cell['cells']))
        A = cell['collision'] + 1j*omega*np.eye(len(cell['C']))
        plus = D + A/2
        B = D - A/2
        diag.append(plus - B @ same[i])
        rhs.append(B @ external[i])
        if i:
            lower.append(-B @ lower_map[i-1])
        if i < len(cells)-1:
            upper.append(-B @ upper_map[i])
    outgoing = solve_blocks(diag, lower, upper, rhs)
    incoming = []
    for i, x in enumerate(outgoing):
        value = same[i] @ x + external[i]
        if i:
            value += lower_map[i-1] @ outgoing[i-1]
        if i < len(outgoing)-1:
            value += upper_map[i] @ outgoing[i+1]
        incoming.append(value)
    energy = [(x+y)/2 for x, y in zip(outgoing, incoming)]
    if not all(np.all(np.isfinite(e)) for e in energy):
        raise ValueError('non-finite BTE solution')
    top_flux = np.sum(first['v'][pos]*first['C'][pos]*top_temperature) + np.dot(first['v'][~pos], outgoing[0][~pos])
    bottom_flux = np.dot(last['v'][~neg], outgoing[-1][~neg]) + np.sum(last['v'][neg]*last['C'][neg]*bottom_temperature)
    if not np.isfinite(top_flux) or not np.isfinite(bottom_flux):
        raise ValueError('non-finite boundary flux')
    return energy, top_flux, bottom_flux


def dc_resistance(layers, maps):
    """Return total resistance and sum of bulk diffusive resistances (m2 K/W)."""
    _, top, bottom = forward(layers, maps)
    if abs(top.imag) > 1e-8*max(abs(top.real), 1.) or not np.isclose(top, bottom, rtol=1e-8, atol=1e-12):
        raise ValueError('DC flux is not conserved')
    bulk = 0.
    for item in layers:
        root = np.sqrt(item['C'])
        L = item['collision']/root[:, None]*root[None, :]
        drive = root*item['v']
        eigenvalues, basis = np.linalg.eigh(L)
        tolerance = max(np.max(abs(eigenvalues)), 1.)*1e-10
        projection = basis.T @ drive
        if np.any(abs(projection[eigenvalues <= tolerance]) > 1e-8*max(np.linalg.norm(drive), 1.)):
            k = np.inf
        else:
            k = np.sum(projection[eigenvalues > tolerance]**2/eigenvalues[eigenvalues > tolerance])
        if k <= 0:
            raise ValueError('bulk conductivity is zero')
        bulk += item['length']/k
    flux_scale = np.sum(layers[0]['C']*abs(layers[0]['v']))
    if abs(top.real) <= 1e-12*flux_scale:
        return np.inf, bulk
    if top.real < 0:
        raise ValueError('nonpositive DC flux')
    return 1/top.real, bulk


def harmonic_sum(frequencies, weights, response_function):
    """Sum explicitly supplied complex pump/probe harmonic weights."""
    frequencies = np.asarray(frequencies, float)
    weights = np.asarray(weights, complex)
    if (frequencies.ndim != 1 or not len(frequencies) or weights.shape != frequencies.shape
            or not np.all(np.isfinite(frequencies)) or np.any(frequencies < 0) or not np.all(np.isfinite(weights))):
        raise ValueError('invalid harmonic weights or frequencies')
    return sum(weight*response_function(w) for w, weight in zip(frequencies, weights))


def surface_response(admittance, omega, heat_capacity, G):
    if (not np.isfinite(admittance) or not np.isfinite(omega) or omega < 0
            or not np.isfinite(heat_capacity) or heat_capacity < 0
            or (G is not None and (not np.isfinite(G) or G < 0))):
        raise ValueError('invalid surface response parameters')
    effective = admittance if G is None else 0. if G == 0 else admittance/(1 + admittance/G)
    total = effective + 1j*omega*heat_capacity
    return complex(np.inf, 0.) if total == 0 else 1/total


def response(layers, maps, omega, heat_capacity, G=None):
    """Surface temperature per unit incident flux; G is a series contact conductance."""
    _, admittance, _ = forward(layers, maps, omega)
    return surface_response(admittance, omega, heat_capacity, G)


def fourier_response(layers, omega, heat_capacity=0., G=None):
    """Layers are (thickness m, conductivity W/m/K, volumetric heat capacity J/m3/K)."""
    if not layers or not np.isfinite(omega) or omega < 0:
        raise ValueError('invalid Fourier parameters')
    impedance = 0j
    for length, k, capacity in reversed(layers):
        if not all(np.isfinite(x) and x > 0 for x in (length, k, capacity)):
            raise ValueError('invalid Fourier layer')
        if omega == 0:
            impedance += length/k
        else:
            gamma = np.sqrt(1j*omega*capacity/k)
            t = np.tanh(gamma*length)
            impedance = (impedance + t/(k*gamma))/(1 + impedance*k*gamma*t)
    return surface_response(1/impedance, omega, heat_capacity, G)


def fit_conductivity(frequencies, observed, layers, target, bounds, heat_capacity=0., G=None, weights=None):
    frequencies = np.asarray(frequencies, float)
    observed = np.asarray(observed, complex)
    weights = np.ones_like(frequencies) if weights is None else np.asarray(weights, float)
    lo, hi = bounds
    if (frequencies.ndim != 1 or not len(frequencies) or observed.shape != frequencies.shape or weights.shape != frequencies.shape
            or not np.all(np.isfinite(frequencies)) or np.any(frequencies <= 0) or not np.all(np.isfinite(observed))
            or not np.all(np.isfinite(weights)) or np.any(weights < 0) or not np.any(weights > 0)
            or not np.isfinite(lo) or not np.isfinite(hi) or lo <= 0 or hi <= lo
            or not isinstance(target, int) or not 0 <= target < len(layers)):
        raise ValueError('invalid fit inputs')
    layers = list(layers)
    length, _, capacity = layers[target]
    def objective(logk):
        trial = layers.copy()
        trial[target] = (length, np.exp(logk), capacity)
        predicted = np.array([fourier_response(trial, w, heat_capacity, G) for w in frequencies])
        if not np.all(np.isfinite(predicted)):
            raise ValueError('non-finite fit response')
        return np.sum(weights*abs(predicted-observed)**2)
    a, b = np.log(lo), np.log(hi)
    ratio = (np.sqrt(5.)-1)/2
    x, y = b-ratio*(b-a), a+ratio*(b-a)
    fx, fy = objective(x), objective(y)
    for _ in range(100):
        if fx < fy:
            b, y, fy = y, x, fx
            x = b-ratio*(b-a); fx = objective(x)
        else:
            a, x, fx = x, y, fy
            y = a+ratio*(b-a); fy = objective(y)
    result = np.exp((a+b)/2)
    return result, objective(np.log(result))
