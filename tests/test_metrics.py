from evaluation.metrics import aggregate, pairwise_agreement, question_metrics


def test_nine_of_ten_correct_and_one_different():
    preds = ["A"] * 9 + ["B"]
    metrics = question_metrics(preds, "A")
    assert metrics["accuracy"] == 0.9
    assert metrics["majority_agreement"] == 0.9
    assert metrics["majority_vote_correct"] is True
    assert metrics["all_runs_correct"] is False
    assert metrics["pairwise_agreement"] == 36 / 45
    assert metrics["unique_answer_count"] == 2
    assert metrics["reliability"] == "inconsistent"
    assert metrics["invalid_rate"] == 0


def test_ten_identical_wrong_answers_are_consistent_and_incorrect():
    metrics = question_metrics(["B"] * 10, "A")
    assert metrics["accuracy"] == 0
    assert metrics["majority_agreement"] == 1
    assert metrics["pairwise_agreement"] == 1
    assert metrics["majority_vote_correct"] is False
    assert metrics["all_runs_correct"] is False
    assert metrics["reliability"] == "consistently_incorrect"


def test_consistently_correct():
    metrics = question_metrics(["C"] * 5, "C")
    assert metrics["accuracy"] == 1
    assert metrics["reliability"] == "consistently_correct"
    assert metrics["all_runs_correct"] is True


def test_invalid_is_not_correct():
    metrics = question_metrics([None, None], "A")
    assert metrics["accuracy"] == 0
    assert metrics["invalid_rate"] == 1
    assert metrics["reliability"] == "invalid"


def test_pairwise_single_run_is_undefined():
    assert pairwise_agreement(["A"]) is None


def test_aggregate_is_unweighted_across_questions():
    rows = [
        question_metrics(["A"] * 10, "A"),
        question_metrics(["A"] * 10, "B"),
    ]
    summary = aggregate(rows)
    assert summary["n_questions"] == 2
    assert summary["accuracy"] == 0.5
    assert summary["all_runs_correct_rate"] == 0.5
    assert summary["consistency"] == 1
