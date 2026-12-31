"""Draw the simulated people again from their seeds and compute the true choice shares, without any estimation.

    python simulate.py            the variance factor h of the sampling error, by spread between people
    python simulate.py --check    also compares h with ../data/sampling_error, and the true shares of 12 studies
                                  with the values stored in their run files

A choice share is the mean of the personal choice probabilities p. In a sample of n people its variance is Var(p) / n.
h = Var(p) / (P x (1 - P)) sets this against the poll in which every person makes one definite choice (h = 1), so
that the margin of a share P is k x sqrt(h x P x (1 - P) / n).

Needs Python 3.10 or newer with numpy.
"""
import json
import math
import sys
import zipfile
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
GENERATOR = json.loads((DATA / "generator.json").read_text(encoding="utf-8"))
TRUTH_PEOPLE, TRUTH_SEED = 200_000, 12345

# The 24 populations behind h: levels of the attributes and seed of the first of four populations per design.
DESIGNS = [([3] * 4, 7390), ([3] * 5, 7351), ([5] * 5, 7702), ([5] * 5, 7676), ([3] * 6, 7923), ([3, 4, 4, 3, 5], 7234)]
SPREADS = (0.4, 0.55, 0.75, 1.0, 1.3, 1.7, 2.2)     # 1.0 = the generator; the others multiply its spread between people
PEOPLE, MARKETS_PER_SIZE = 20_000, 60


def population(levels, seed, spread=1.0):
    """Mean utility and standard deviation between people for all levels but the last of every attribute."""
    rng = np.random.default_rng(seed)
    k = sum(levels) - len(levels)
    means = rng.standard_normal(k) * GENERATOR["mean_sd"]
    sds = GENERATOR["sd_median"] * spread * np.exp(rng.standard_normal(k) * GENERATOR["sd_logspread"])
    return means, sds


def draw_people(pop, n, rng):
    means, sds = pop
    return means + rng.standard_normal((n, len(means))) * sds


def attractions(people, levels):
    """exp(utility) of every level for every person, one array per attribute (levels x people)."""
    result, start = [], 0
    for count in levels:
        part = people[:, start:start + count - 1].T
        result.append(np.exp(np.vstack([part, -part.sum(axis=0)])))     # the utilities of an attribute add up to zero
        start += count - 1
    return result


def choice_probabilities(attraction, market):
    """Logit choice probability of every product of the market (rows) for every person (columns)."""
    e = np.stack([math.prod(a[level] for a, level in zip(attraction, product)) for product in market])
    return e / e.sum(axis=0)


def draw_market(levels, products, rng):
    """Random products; None if two of them are the same."""
    market = np.stack([rng.integers(0, count, size=products) for count in levels], axis=1)
    return market if len({tuple(p) for p in market}) == products else None


def study_markets(levels, pop_seed):
    """The six standard markets of a study, with three or four products."""
    rng, markets = np.random.default_rng(pop_seed + 7), []
    while len(markets) < 6:
        market = draw_market(levels, int(rng.integers(3, 5)), rng)
        if market is not None:
            markets.append(market)
    return markets


def variance_factors():
    """h for every spread between people, averaged over the 24 populations."""
    result = {spread: [] for spread in SPREADS}
    for levels, first_seed in DESIGNS:
        for pop_seed in (first_seed + 100_000 * i for i in range(4)):
            rng, markets = np.random.default_rng(1000 + pop_seed), []
            for products in (2, 3, 4, 5):
                made = 0
                while made < MARKETS_PER_SIZE:
                    market = draw_market(levels, products, rng)
                    if market is not None:
                        markets.append(market)
                        made += 1
            for spread in SPREADS:
                people = attractions(draw_people(population(levels, pop_seed, spread), PEOPLE, np.random.default_rng(777)), levels)
                between = poll = 0.0
                for market in markets:
                    p = choice_probabilities(people, market)
                    share = p.mean(axis=1)
                    between += p.var(axis=1).sum()
                    poll += (share * (1 - share)).sum()
                result[spread].append(between / poll)
    return {spread: float(np.mean(values)) for spread, values in result.items()}


def largest_difference(studies=12):
    """Largest difference between redrawn and stored true shares (population and respondents) over some run files."""
    worst = compared = 0
    with zipfile.ZipFile(DATA / "runs_fit.zip") as archive:
        names = sorted(n for n in archive.namelist() if n.endswith(".json"))
        for name in names[::len(names) // studies][:studies]:
            run = json.loads(archive.read(name).decode("utf-8"))
            levels, pop = run["levels"], population(run["levels"], run["pop_seed"])
            groups = {"pop": attractions(draw_people(pop, TRUTH_PEOPLE, np.random.default_rng(TRUTH_SEED)), levels),
                      "insample": attractions(draw_people(pop, run["n"], np.random.default_rng(run["data_seed"])), levels)}
            stored = [s for s in run["shares"] if s["rule"] == "share_of_preference"]
            for number, market in enumerate(study_markets(levels, run["pop_seed"])):
                for field, people in groups.items():
                    redrawn = choice_probabilities(people, market).mean(axis=1)
                    values = [s[field] for s in stored if s["scenario"] == number]
                    if len(values) != len(redrawn):
                        raise SystemExit(f"{name}: market {number} has another number of products")
                    worst = max(worst, float(np.abs(redrawn - values).max()))
                    compared += len(values)
    return worst, compared


def main():
    h = variance_factors()
    print("spread between people | h     | margin relative to a poll")
    for spread, value in h.items():
        print(f"  {spread:4.2f}                | {value:.3f} | {math.sqrt(value):.2f}")
    if "--check" not in sys.argv:
        return
    table = (DATA / "sampling_error" / "h_by_spread_between_people.txt").read_text(encoding="utf-8")
    stored = {}
    for line in table.splitlines():
        cells = line.split("|")
        if len(cells) == 6 and cells[0].strip()[:1].isdigit():
            stored[float(cells[0])] = float(cells[1])
    if set(stored) != set(h) or any(abs(stored[s] - h[s]) > 0.0006 for s in h):
        raise SystemExit(f"h differs from the stored values: {stored}")
    print("h matches data/sampling_error.")
    worst, compared = largest_difference()
    if worst > 1e-6:
        raise SystemExit(f"The true shares differ from the run files by up to {worst:.2g}")
    print(f"{compared} true shares of 12 studies match their run files (largest difference {worst:.1g}).")


if __name__ == "__main__":
    main()
