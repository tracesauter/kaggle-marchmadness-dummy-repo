import itertools

all_probabilities = [
    0.989617861959344,
    0.4599829410181979, # in
    0.6829470197934537, # in
    0.9290984271457756,
    0.1580677085518159, # in
    0.8811728062080026,
    0.8474362098130344,
    0.9231949771471084, # in
]

def get_accuracy_and_brier_score(probabilities: list[float], verbose: bool = True) -> tuple[float, float]:
    accuracy = len([p for p in probabilities if p > 0.5]) / len(probabilities)

    if verbose:
        print(f"Accuracy: {accuracy:.2%}")

    brier_score = sum((1 - p) ** 2 for p in probabilities) / len(probabilities)
    if verbose:
        print(f"Brier Score: {brier_score:.4f}")

    return accuracy, brier_score

def iterate_through_subsets_of_probabilities(probabilities: list[float]) -> None:
    for r in range(1, len(probabilities) + 1):
        for subset in itertools.combinations(probabilities, r):
            accuracy, brier_score = get_accuracy_and_brier_score(list(subset), verbose=False)
            if 0.27 < brier_score < 0.28:
                print(f"Subset with Brier Score between 0.27 and 0.28: {subset}")
                print(f"Accuracy: {accuracy:.2%}, Brier Score: {brier_score:.4f}")
                print(f"Brier score minus 0.27672 = {brier_score - 0.27672:.6f}")

if __name__ == "__main__":
    iterate_through_subsets_of_probabilities(all_probabilities)
