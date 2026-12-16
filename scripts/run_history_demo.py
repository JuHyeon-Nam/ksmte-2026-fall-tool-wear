"""Demonstrate stability and lag with synthetic probabilities, no experiment files."""

from temporal import StageHistory

# An isolated fluctuation is followed by a sustained transition in the example.
EXAMPLES = (
    (0.06, 0.87, 0.07),
    (0.05, 0.85, 0.10),
    (0.05, 0.36, 0.59),
    (0.03, 0.82, 0.15),
    (0.02, 0.13, 0.85),
    (0.02, 0.09, 0.89),
    (0.01, 0.04, 0.95),
)


def stage(p):
    return max(range(3), key=p.__getitem__)


def main():
    history = StageHistory()
    print("Illustration only | Synthetic inputs | No accuracy estimate")
    print("Step    Current P(2)   Smoothed P(2)    Current stage    Smoothed stage")
    for i, p in enumerate(EXAMPLES, 1):
        smoothed = history.update(p)
        print(
            f"{i:>4}    {p[2]:>12.3f}   {smoothed[2]:>13.3f}    "
            f"{stage(p):>13}    {stage(smoothed):>14}"
        )
    print("Step 3: transient change. Steps 5-7: sustained change.")
    print("A new machining run always starts with a fresh history.")


if __name__ == "__main__":
    main()
