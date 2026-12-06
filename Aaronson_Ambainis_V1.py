# Aaronson-Ambainis_conjecture 



from __future__ import annotations

import heapq
import itertools
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit
from scipy.optimize import minimize



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4732_k97.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4732_k97_loto_2988.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4732_k97_loto_plus_1744.csv"),
)



N = 39
K = 7
MAX_RUN = 4
LAGS = (1, 2, 4)

REGULARIZATIONS = (0.03, 0.1)
MAX_DEPTH = 2
SHORTLIST = 5
MIN_BRANCH = 30
MIN_VALID_BRANCH = 6
MIN_PERIOD = 12
MIN_GAIN = 1e-4

GRAD_TOL = 2e-6
NEXT_TOL = 1e-12
DETAILS = False

POPCOUNT = np.array([0, 1, 1, 2, 1, 2, 2, 3], dtype=np.int64)


def say(*args):
    print(*args, flush=True)


def load_csv(path):
    rows = []
    with path.open("r", encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, 1):
            text = line.strip()
            if not text:
                continue
            parts = re.split(r"[,;\s]+", text)
            try:
                row = [int(value) for value in parts]
            except ValueError as exc:
                raise ValueError(
                    f"{path.name}: red {line_number} nije sedam celih brojeva."
                ) from exc

            if len(row) != K or len(set(row)) != K:
                raise ValueError(
                    f"{path.name}: neispravna sedmorka u redu {line_number}."
                )
            if min(row) < 1 or max(row) > N:
                raise ValueError(
                    f"{path.name}: broj izvan 1–39 u redu {line_number}."
                )
            rows.append(sorted(value - 1 for value in row))

    if len(rows) < 300:
        raise ValueError(f"{path.name}: potrebno je najmanje 300 kola.")

    return np.asarray(rows, dtype=np.int64)


def binary_draws(draws):
    result = np.zeros((len(draws), N), dtype=np.int8)
    result[np.arange(len(draws))[:, None], draws] = 1
    return result


def draw_masks(draws):
    return np.array(
        [sum(1 << int(value) for value in row) for row in draws],
        dtype=np.int64,
    )


@njit
def entropy(counts):
    total = np.sum(counts)
    result = 0.0
    for count in counts:
        if count > 0:
            probability = count / total
            result -= probability * math.log(probability)
    return result


@njit
def learn_groups(binary):
    n, width = binary.shape
    marginal_entropy = np.zeros(width)

    for a in range(width):
        count = np.sum(binary[:, a])
        marginal_entropy[a] = entropy(
            np.array([n - count, count], dtype=np.float64)
        )

    score = np.full((width, width, width), -np.inf)
    for a in range(width - 2):
        for b in range(a + 1, width - 1):
            for c in range(b + 1, width):
                counts = np.zeros(8)
                for row in range(n):
                    pattern = (
                        binary[row, a]
                        + 2 * binary[row, b]
                        + 4 * binary[row, c]
                    )
                    counts[pattern] += 1.0
                score[a, b, c] = (
                    marginal_entropy[a]
                    + marginal_entropy[b]
                    + marginal_entropy[c]
                    - entropy(counts)
                )

    used = np.zeros(width, dtype=np.bool_)
    groups = np.empty((width // 3, 3), dtype=np.int64)

    for block in range(width // 3):
        best = -np.inf
        aa = bb = cc = -1
        for a in range(width - 2):
            if used[a]:
                continue
            for b in range(a + 1, width - 1):
                if used[b]:
                    continue
                for c in range(b + 1, width):
                    if not used[c] and score[a, b, c] > best:
                        best = score[a, b, c]
                        aa, bb, cc = a, b, c
        groups[block, 0] = aa
        groups[block, 1] = bb
        groups[block, 2] = cc
        used[aa] = used[bb] = used[cc] = True

    return groups


def sufficient_statistics(binary, groups):
    result = np.zeros((len(binary), len(groups) * 7))
    rows = np.arange(len(binary))
    for block, group in enumerate(groups):
        states = (
            binary[:, group[0]]
            + 2 * binary[:, group[1]]
            + 4 * binary[:, group[2]]
        )
        selected = states > 0
        result[
            rows[selected], block * 7 + states[selected] - 1
        ] = 1.0
    return result


@njit
def partition_and_mean(theta, picks):
    blocks = theta.size // 7
    weights = np.empty((blocks, 8))
    polynomial = np.zeros((blocks, 4))
    offset = 0.0

    for block in range(blocks):
        maximum = 0.0
        for pattern in range(1, 8):
            maximum = max(maximum, theta[block * 7 + pattern - 1])
        offset += maximum

        for pattern in range(8):
            energy = 0.0
            if pattern:
                energy = theta[block * 7 + pattern - 1]
            weight = math.exp(energy - maximum)
            weights[block, pattern] = weight
            polynomial[block, POPCOUNT[pattern]] += weight

    prefix = np.zeros((blocks + 1, picks + 1))
    suffix = np.zeros((blocks + 1, picks + 1))
    prefix[0, 0] = 1.0
    suffix[blocks, 0] = 1.0

    for block in range(blocks):
        for count in range(picks + 1):
            for degree in range(min(3, count) + 1):
                prefix[block + 1, count] += (
                    prefix[block, count - degree]
                    * polynomial[block, degree]
                )

    for block in range(blocks - 1, -1, -1):
        for count in range(picks + 1):
            for degree in range(min(3, count) + 1):
                suffix[block, count] += (
                    suffix[block + 1, count - degree]
                    * polynomial[block, degree]
                )

    normalizer = prefix[blocks, picks]
    if normalizer <= 0 or not math.isfinite(normalizer):
        raise ValueError("Neispravna normalizacija raspodele.")

    mean = np.zeros(theta.size)

    for block in range(blocks):
        for pattern in range(1, 8):
            remaining = picks - POPCOUNT[pattern]
            coefficient = 0.0
            if remaining >= 0:
                for count in range(remaining + 1):
                    coefficient += (
                        prefix[block, count]
                        * suffix[block + 1, remaining - count]
                    )
            mean[block * 7 + pattern - 1] = (
                weights[block, pattern] * coefficient / normalizer
            )

    return math.log(normalizer) + offset, mean


@dataclass
class Density:
    theta: np.ndarray
    logz: float

    def losses(self, statistics):
        return self.logz - statistics @ self.theta


def fit_density(statistics, regularization, prior=None):
    dimension = statistics.shape[1]
    if prior is None:
        prior = np.zeros(dimension)
    prior = np.asarray(prior, dtype=np.float64)
    empirical = statistics.mean(axis=0)

    def objective(theta):
        logz, mean = partition_and_mean(theta, K)
        delta = theta - prior
        value = (
            logz
            - empirical @ theta
            + 0.5 * regularization * (delta @ delta)
        )
        gradient = mean - empirical + regularization * delta
        if not np.isfinite(value) or not np.all(np.isfinite(gradient)):
            raise ValueError("Neispravan NLL ili gradijent.")
        return value, gradient

    theta = prior.copy()
    for attempt in range(3):
        result = minimize(
            objective,
            theta,
            method="L-BFGS-B",
            jac=True,
            options={
                "maxiter": 1200,
                "maxls": 60,
                "maxcor": 20,
                "ftol": 1e-15,
                "gtol": GRAD_TOL * 0.2,
            },
        )
        theta = result.x
        _, gradient = objective(theta)
        error = float(np.max(np.abs(gradient)))
        if error <= GRAD_TOL:
            logz, _ = partition_and_mean(theta, K)
            return Density(theta.copy(), float(logz))
        if DETAILS:
            say(
                f"Nastavak optimizacije {attempt + 1}: "
                f"gradijent={error:.6g}."
            )

    raise RuntimeError(
        f"Optimizacija nije konvergirala; gradijent={error:.6g}."
    )


def make_queries():
    lag_indices = []
    masks = []
    names = []

    for lag_index, lag in enumerate(LAGS):
        for number in range(N):
            lag_indices.append(lag_index)
            masks.append(1 << number)
            names.append(f"broj {number + 1}, zaostatak {lag}")

    for a in range(N - 1):
        for b in range(a + 1, N):
            lag_indices.append(0)
            masks.append((1 << a) | (1 << b))
            names.append(f"par {a + 1},{b + 1}, zaostatak 1")

    return (
        np.asarray(lag_indices, dtype=np.int64),
        np.asarray(masks, dtype=np.int64),
        names,
    )


QUERY_LAGS, QUERY_MASKS, QUERY_NAMES = make_queries()


def history_inputs(masks):
    times = np.arange(max(LAGS), len(masks) + 1)
    history = np.column_stack([masks[times - lag] for lag in LAGS])
    query_values = (
        history[:, QUERY_LAGS] & QUERY_MASKS[None, :]
    ) == QUERY_MASKS[None, :]

    if history[-1, 0] != masks[-1]:
        raise AssertionError("NEXT ne koristi poslednje kolo.")

    return times, history, query_values


@njit
def swap_probability(history, lag, query_mask, ancestor_lags,
                     ancestor_masks, ancestor_values):
    total = 0.0

    for row in range(len(history)):
        original = history[row, lag]
        original_value = (original & query_mask) == query_mask
        allowed = 0
        changed = 0

        for removed in range(N):
            if not (original & (1 << removed)):
                continue
            for added in range(N):
                if original & (1 << added):
                    continue
                modified = original ^ (1 << removed) ^ (1 << added)
                valid = True

                for a in range(len(ancestor_lags)):
                    if ancestor_lags[a] == lag:
                        value = (
                            modified & ancestor_masks[a]
                        ) == ancestor_masks[a]
                        if value != ancestor_values[a]:
                            valid = False
                            break

                if valid:
                    allowed += 1
                    value = (modified & query_mask) == query_mask
                    if value != original_value:
                        changed += 1

        if allowed:
            total += changed / allowed

    return total / len(history)


def hellinger_squared(left, right):
    logz, _ = partition_and_mean(
        0.5 * (left.theta + right.theta), K
    )
    log_coefficient = logz - 0.5 * (left.logz + right.logz)
    if log_coefficient > 1e-9:
        raise ArithmeticError("Neispravna Hellingerova udaljenost.")
    return float(-np.expm1(min(log_coefficient, 0.0)))


@dataclass
class Node:
    density: Density
    query: int = -1
    left: object = None
    right: object = None


def build_tree(statistics, history, queries, train, validation):
    best = None
    for regularization in REGULARIZATIONS:
        say(f"Ucenje zajednicke raspodele: reg={regularization:g}.")
        density = fit_density(statistics[train], regularization)
        loss = float(density.losses(statistics[validation]).mean())
        if best is None or loss < best[0]:
            best = (loss, regularization, density)

    _, regularization, density = best
    root = Node(density)
    root_count = len(train)
    middle = validation[len(validation) // 2]
    accepted = [0]

    def grow(node, training_rows, validation_rows, depth, ancestors):
        if depth >= MAX_DEPTH:
            return
        if len(training_rows) < 2 * MIN_BRANCH:
            return

        first_period = validation_rows < middle
        second_period = ~first_period
        if (
            first_period.sum() < MIN_PERIOD
            or second_period.sum() < MIN_PERIOD
        ):
            return

        x = queries[training_rows].astype(np.float64)
        count_one = x.sum(axis=0)
        count_zero = len(training_rows) - count_one

        valid_one = queries[validation_rows].sum(axis=0)
        valid_zero = len(validation_rows) - valid_one

        eligible = (
            (count_one >= MIN_BRANCH)
            & (count_zero >= MIN_BRANCH)
            & (valid_one >= MIN_VALID_BRANCH)
            & (valid_zero >= MIN_VALID_BRANCH)
        )
        for query, _ in ancestors:
            eligible[query] = False

        candidates = np.flatnonzero(eligible)
        if not len(candidates):
            return

        subset = statistics[training_rows]
        totals = subset.sum(axis=0)
        sums_one = x[:, candidates].T @ subset
        mean_one = sums_one / count_one[candidates, None]
        mean_zero = (
            totals[None, :] - sums_one
        ) / count_zero[candidates, None]

        pooled = totals / len(training_rows)
        fraction = count_one[candidates] / len(training_rows)
        proxy = fraction * (1.0 - fraction) * np.sum(
            (mean_one - mean_zero) ** 2
            / (pooled * (1.0 - pooled) + 1e-3),
            axis=1,
        )
        order = np.argsort(-proxy, kind="stable")[:SHORTLIST]
        candidates = candidates[order]

        parent_loss = node.density.losses(
            statistics[validation_rows]
        )
        best_split = None

        ancestor_lags = np.array(
            [QUERY_LAGS[q] for q, _ in ancestors], dtype=np.int64
        )
        ancestor_masks = np.array(
            [QUERY_MASKS[q] for q, _ in ancestors], dtype=np.int64
        )
        ancestor_values = np.array(
            [value for _, value in ancestors], dtype=np.bool_
        )

        for query in candidates:
            training_branch = queries[training_rows, query]
            validation_branch = queries[validation_rows, query]
            children = []

            for branch in (False, True):
                rows = training_rows[training_branch == branch]
                penalty = regularization * root_count / len(rows)
                children.append(
                    fit_density(
                        statistics[rows],
                        penalty,
                        node.density.theta,
                    )
                )

            loss = np.empty(len(validation_rows))
            for branch in (False, True):
                selected = validation_branch == branch
                loss[selected] = children[int(branch)].losses(
                    statistics[validation_rows[selected]]
                )

            improvement = parent_loss - loss
            gain = min(
                float(improvement[first_period].mean()),
                float(improvement[second_period].mean()),
            )
            if gain <= MIN_GAIN:
                continue

            distance = hellinger_squared(children[0], children[1])
            probability = swap_probability(
                history[training_rows],
                QUERY_LAGS[query],
                QUERY_MASKS[query],
                ancestor_lags,
                ancestor_masks,
                ancestor_values,
            )
            influence = probability * distance
            if influence <= 1e-12:
                continue

            score = gain * math.sqrt(influence)
            if best_split is None or score > best_split[0]:
                best_split = (
                    score, int(query), children, gain, influence
                )

        if best_split is None:
            return

        _, query, children, gain, influence = best_split
        node.query = query
        node.left = Node(children[0])
        node.right = Node(children[1])
        accepted[0] += 1

        if DETAILS:
            say(
                f"Prihvacen upit: {QUERY_NAMES[query]} | "
                f"dobitak={gain:.6g} | uticaj={influence:.6g}."
            )

        for branch, child in ((False, node.left), (True, node.right)):
            grow(
                child,
                training_rows[
                    queries[training_rows, query] == branch
                ],
                validation_rows[
                    queries[validation_rows, query] == branch
                ],
                depth + 1,
                ancestors + [(query, branch)],
            )

    grow(root, train, validation, 0, [])
    say(f"Prihvaceni istorijski upiti: {accepted[0]}.")
    return root, regularization


def tree_losses(node, statistics, queries, rows):
    result = np.empty(len(rows))

    def visit(current, positions):
        if not len(positions):
            return
        selected_rows = rows[positions]
        if current.query < 0:
            result[positions] = current.density.losses(
                statistics[selected_rows]
            )
            return

        branch = queries[selected_rows, current.query]
        visit(current.left, positions[~branch])
        visit(current.right, positions[branch])

    visit(node, np.arange(len(rows)))
    return result


def refit_tree(template, statistics, queries, rows, regularization):
    root_count = len(rows)

    def fit_node(source, selected_rows, parent):
        if not len(selected_rows):
            raise ValueError("Prazna grana pri zavrsnom ucenju.")

        penalty = regularization * root_count / len(selected_rows)
        density = fit_density(
            statistics[selected_rows],
            penalty,
            None if parent is None else parent.theta,
        )
        result = Node(density, source.query)

        if source.query >= 0:
            branch = queries[selected_rows, source.query]
            result.left = fit_node(
                source.left, selected_rows[~branch], density
            )
            result.right = fit_node(
                source.right, selected_rows[branch], density
            )

        return result

    return fit_node(template, rows, None)


def next_density(node, query_values):
    while node.query >= 0:
        node = node.right if query_values[node.query] else node.left
    return node.density


def legal_mask(mask, maximum_run):
    consecutive = mask
    for shift in range(1, maximum_run + 1):
        consecutive &= mask >> shift
    return consecutive == 0


def decode_next(density, groups, picks=K, maximum_run=MAX_RUN):
    blocks = len(groups)
    energy = np.zeros((blocks, 8))
    energy[:, 1:] = density.theta.reshape(blocks, 7)

    pattern_masks = []
    for group in groups:
        pattern_masks.append(
            [
                sum(
                    1 << int(group[position])
                    for position in range(3)
                    if pattern & (1 << position)
                )
                for pattern in range(8)
            ]
        )

    upper = np.full((blocks + 1, picks + 1), -np.inf)
    upper[blocks, 0] = 0.0

    for block in range(blocks - 1, -1, -1):
        for remaining in range(picks + 1):
            for pattern in range(8):
                count = int(POPCOUNT[pattern])
                if count <= remaining:
                    upper[block, remaining] = max(
                        upper[block, remaining],
                        energy[block, pattern]
                        + upper[block + 1, remaining - count],
                    )

    # Depth-first branch and bound keeps memory proportional to depth.
    stack = [(0, picks, 0, 0.0)]
    best_energy = -np.inf
    best_mask = None
    examined = 0

    while stack:
        block, remaining, mask, value = stack.pop()
        bound = value + upper[block, remaining]
        if bound <= best_energy + NEXT_TOL:
            continue

        if block == blocks:
            if remaining == 0:
                best_energy = value
                best_mask = mask
            continue

        examined += 1
        children = []

        for pattern in range(8):
            count = int(POPCOUNT[pattern])
            if count > remaining:
                continue
            new_remaining = remaining - count
            future = upper[block + 1, new_remaining]
            if not np.isfinite(future):
                continue

            new_mask = mask | pattern_masks[block][pattern]
            if not legal_mask(new_mask, maximum_run):
                continue

            new_value = value + energy[block, pattern]
            new_bound = new_value + future
            if new_bound > best_energy + NEXT_TOL:
                children.append(
                    (
                        new_bound,
                        block + 1,
                        new_remaining,
                        new_mask,
                        new_value,
                    )
                )

        children.sort(key=lambda item: (item[0], -item[3]))
        for _, next_block, count, new_mask, new_value in children:
            stack.append((next_block, count, new_mask, new_value))

    if best_mask is None:
        raise RuntimeError("Nije pronadjena dozvoljena NEXT kombinacija.")

    width = int(np.max(groups)) + 1
    selected = [
        number for number in range(width)
        if best_mask & (1 << number)
    ]
    if len(selected) != picks:
        raise AssertionError("Pogresan broj izabranih brojeva.")

    verified_energy = 0.0
    for block, group in enumerate(groups):
        pattern = sum(
            1 << position
            for position, number in enumerate(group)
            if best_mask & (1 << int(number))
        )
        verified_energy += energy[block, pattern]

    if abs(verified_energy - best_energy) > 1e-9:
        raise AssertionError("NEXT energija nije konzistentna.")
    if best_energy - density.logz > 1e-8:
        raise AssertionError("NEXT verovatnoca je veca od jedan.")

    return [number + 1 for number in selected], best_energy, examined


def internal_checks():
    groups = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    theta = 0.2 * np.cos(np.arange(14, dtype=float) + 0.3)
    combinations = list(itertools.combinations(range(6), 3))

    binary = np.zeros((len(combinations), 6), dtype=np.int8)
    for row, combination in enumerate(combinations):
        binary[row, list(combination)] = 1

    statistics = sufficient_statistics(binary, groups)
    energies = statistics @ theta
    weights = np.exp(energies)
    probabilities = weights / weights.sum()

    logz, mean = partition_and_mean(theta, 3)
    np.testing.assert_allclose(
        logz, np.log(weights.sum()), atol=1e-12, rtol=1e-12
    )
    np.testing.assert_allclose(
        mean, probabilities @ statistics, atol=1e-12, rtol=1e-12
    )

    step = 1e-5
    for index in range(len(theta)):
        plus = theta.copy()
        minus = theta.copy()
        plus[index] += step
        minus[index] -= step
        numeric = (
            partition_and_mean(plus, 3)[0]
            - partition_and_mean(minus, 3)[0]
        ) / (2 * step)
        if abs(numeric - mean[index]) > 2e-8:
            raise AssertionError("Gradijent normalizacije nije ispravan.")

    density = Density(theta, logz)
    decoded, optimum, _ = decode_next(
        density, groups, picks=3, maximum_run=2
    )
    legal_energies = []
    for combination, energy in zip(combinations, energies):
        mask = sum(1 << number for number in combination)
        if legal_mask(mask, 2):
            legal_energies.append(energy)
    np.testing.assert_allclose(
        optimum, max(legal_energies), atol=1e-11, rtol=0
    )
    if not legal_mask(sum(1 << (x - 1) for x in decoded), 2):
        raise AssertionError("NEXT ogranicenje nije ispravno.")

    original = sum(1 << number for number in range(7))
    history = np.array([[original, original, original]], dtype=np.int64)
    influence = swap_probability(
        history,
        0,
        np.int64(1),
        np.empty(0, dtype=np.int64),
        np.empty(0, dtype=np.int64),
        np.empty(0, dtype=np.bool_),
    )
    np.testing.assert_allclose(influence, 1 / 7, atol=1e-12)

    from qiskit import QuantumCircuit
    from qiskit.circuit.library import StatePreparation
    from qiskit.quantum_info import Statevector

    circuit = QuantumCircuit(6)
    for block in range(2):
        local_energy = np.zeros(8)
        local_energy[1:] = theta[block * 7:(block + 1) * 7]
        amplitudes = np.exp(0.5 * local_energy)
        amplitudes /= np.linalg.norm(amplitudes)
        circuit.append(
            StatePreparation(amplitudes),
            list(range(3 * block, 3 * block + 3)),
        )

    state = Statevector.from_instruction(circuit).data
    projected = []
    for combination in combinations:
        index = sum(1 << number for number in combination)
        projected.append(abs(state[index]) ** 2)
    projected = np.asarray(projected)
    projected /= projected.sum()

    np.testing.assert_allclose(
        projected, probabilities, atol=1e-12, rtol=1e-11
    )


def process_csv(path):
    say()
    say(f"CSV: {path.name}")
    draws = load_csv(path)
    binary = binary_draws(draws)
    masks = draw_masks(draws)

    train_end = int(0.70 * len(draws))
    test_start = int(0.85 * len(draws))

    groups = learn_groups(binary[:train_end])
    if sorted(groups.ravel().tolist()) != list(range(N)):
        raise AssertionError("Grupe ne pokrivaju svih 39 brojeva.")

    times, history, queries = history_inputs(masks)
    target_times = times[:-1]
    statistics = sufficient_statistics(binary[target_times], groups)
    observed_history = history[:-1]
    observed_queries = queries[:-1]

    train = np.flatnonzero(target_times < train_end)
    validation = np.flatnonzero(
        (target_times >= train_end) & (target_times < test_start)
    )
    test = np.flatnonzero(target_times >= test_start)

    if not len(train) or not len(validation) or not len(test):
        raise ValueError("Prazan hronoloski segment.")
    if target_times[-1] != len(draws) - 1:
        raise AssertionError("Poslednje istorijsko kolo nije cilj ucenja.")

    structure, regularization = build_tree(
        statistics,
        observed_history,
        observed_queries,
        train,
        validation,
    )

    validation_loss = tree_losses(
        structure, statistics, observed_queries, validation
    ).mean()

    say(
        f"Validacija NLL: {validation_loss:.6f} | "
        f"reg: {regularization:g}"
    )

    say("Ucenje modela za test.")
    before_test = np.flatnonzero(target_times < test_start)
    test_model = refit_tree(
        structure,
        statistics,
        observed_queries,
        before_test,
        regularization,
    )
    test_loss = tree_losses(
        test_model, statistics, observed_queries, test
    ).mean()
    say(f"Test NLL: {test_loss:.6f}")

    say("Zavrsno ucenje: svi istorijski prelazi.")
    final_model = refit_tree(
        structure,
        statistics,
        observed_queries,
        np.arange(len(statistics)),
        regularization,
    )
    density = next_density(final_model, queries[-1])

    say("NEXT: tacna pretraga grananjem i ogranicavanjem.")
    prediction, _, examined = decode_next(density, groups)
    say(f"NEXT: {prediction}")

    if DETAILS:
        say(f"Obradjeni cvorovi pretrage: {examined}.")
        say(f"Grupe: {(groups + 1).tolist()}")

    if prediction == (draws[-1] + 1).tolist():
        say("PROVERA: NEXT se poklapa sa poslednjim kolom.")

    return prediction, draws


def main():
    say("Aaronson-Ambainis V1: adaptivni istorijski upiti.")
    say("Ucena zajednicka raspodela sedmorke kroz 13 blokova.")
    say("Lokalne 3-qubitne amplitude proveravaju se Qiskitom.")
    say("Ucenje, izbor upita i NEXT pretraga: klasicni.")
    say("Tacan NLL; bez slucajnog generisanja.")
    say("NEXT: maksimum do tolerancije; najvise cetiri uzastopna broja.")
    say("Pokretanje internih provera.")

    try:
        internal_checks()
    except Exception as exc:
        say(f"STOP: {exc}")
        return 1

    say("Interne provere: prosle.")
    results = []
    failures = 0

    for path in FILES:
        try:
            prediction, draws = process_csv(path)
            for previous_path, previous_prediction, previous_draws in results:
                if prediction == previous_prediction:
                    same_content = np.array_equal(draws, previous_draws)
                    description = (
                        "CSV sadrzaji su isti."
                        if same_content
                        else "CSV sadrzaji su razliciti."
                    )
                    say(
                        f"PROVERA: isti NEXT za {previous_path.name} "
                        f"i {path.name}. {description}"
                    )
            results.append((path, prediction, draws))

        except KeyboardInterrupt:
            say()
            say("Obrada prekinuta korisnickim zahtevom.")
            return 130
        except Exception as exc:
            failures += 1
            say(f"STOP za ovaj CSV: {exc}")

    if failures:
        say()
        say("Obrada nije kompletna: neki CSV-ovi nisu prosli provere.")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())



"""
Aaronson-Ambainis V1: adaptivni istorijski upiti.
Ucena zajednicka raspodela sedmorke kroz 13 blokova.
Lokalne 3-qubitne amplitude proveravaju se Qiskitom.
Ucenje, izbor upita i NEXT pretraga: klasicni.
Tacan NLL; bez slucajnog generisanja.
NEXT: maksimum do tolerancije; najvise cetiri uzastopna broja.
Pokretanje internih provera.
Interne provere: prosle.

CSV: loto7_4732_k97.csv
Ucenje zajednicke raspodele: reg=0.03.
Ucenje zajednicke raspodele: reg=0.1.
Prihvaceni istorijski upiti: 0.
Validacija NLL: 16.549559 | reg: 0.1
Ucenje modela za test.
Test NLL: 16.551882
Zavrsno ucenje: svi istorijski prelazi.
NEXT: tacna pretraga grananjem i ogranicavanjem.
NEXT: [8, 9, 10, 11, 23, 26, 34]

CSV: loto7_4732_k97_loto_2988.csv
Ucenje zajednicke raspodele: reg=0.03.
Ucenje zajednicke raspodele: reg=0.1.
Prihvaceni istorijski upiti: 0.
Validacija NLL: 16.556934 | reg: 0.1
Ucenje modela za test.
Test NLL: 16.553888
Zavrsno ucenje: svi istorijski prelazi.
NEXT: tacna pretraga grananjem i ogranicavanjem.
NEXT: [8, 9, 21, 22, 23, 24, 38]

CSV: loto7_4732_k97_loto_plus_1744.csv
Ucenje zajednicke raspodele: reg=0.03.
Ucenje zajednicke raspodele: reg=0.1.
Prihvaceni istorijski upiti: 0.
Validacija NLL: 16.566657 | reg: 0.1
Ucenje modela za test.
Test NLL: 16.543247
Zavrsno ucenje: svi istorijski prelazi.
NEXT: tacna pretraga grananjem i ogranicavanjem.
NEXT: [4, 10, 11, 18, 29, 33, 34]
"""



"""
Izbor ulaznih veza prema njihovom uticaju na celu prediktivnu raspodelu.

Ograničen polinom niskog stepena, ako dovoljno varira, mora imati bar jednu dovoljno uticajnu promenljivu.

- Merim koliko promena određenog istorijskog podatka menja raspodelu naredne sedmorke.
- Ispitujem i zajednički uticaj promenljivih, da ne propustim veze koje pojedinačno izgledaju slabe.
- Zadržavam veze čiji uticaj prati poboljšanje predikcije kroz uzastopne validacione periode.
- Postepeno širim model oko takvih veza, umesto unapred birati fiksno jezgro.

Bira prediktivno korisne ulaze i interakcije.

Promena loto ulaza mora sačuvati sedam brojeva — zamenom jednog prisutnog i jednog odsutnog. Teorema za celu binarnu kocku ne prenosi se automatski na taj prostor. 

Adaptivni izbor interakcija prema uticaju i validacionom doprinosu. Potencijal je u boljem izboru strukture modela. 

Svaki upit meri promenu cele raspodele sedmorke pri dozvoljenoj zameni brojeva, a prihvaćen je samo ako poboljšava obe hronološke polovine validacije.

Model adaptivno bira istorijske upite samo kada popravljaju obe hronološke polovine validacije. 
Uči zajedničku raspodelu sedmorke; lokalne kvantne amplitude proverava Qiskitom. 
Ovo je primena ideje uticaja promenljivih. 
"""
