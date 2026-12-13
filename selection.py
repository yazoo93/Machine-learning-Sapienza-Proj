from statistics import mean, stdev


def select(candidates, tie_break):
    eligible = [group for group in candidates if all(run.result["failure"] is None for run in group)]
    if not eligible:
        return None
    return min(eligible, key=lambda group: (
        mean(run.result["val"]["error"] for run in group),
        *tie_break(group[0].result["params"]),
    ))


def summarize(group):
    if group is None:
        return None
    results = [run.result for run in group]
    values = {"seconds": [run["seconds"] for run in results]}
    for split in ("train", "val", "test"):
        for metric in ("error", "bce"):
            values[f"{split}_{metric}"] = [run[split][metric] for run in results]
    return {
        "params": results[0]["params"],
        "run_ids": [run["id"] for run in results],
        "metrics": {
            name: None if items[0] is None else {
                "mean": mean(items),
                "sample_sd": stdev(items) if len(items) > 1 else None,
            }
            for name, items in values.items()
        },
    }
