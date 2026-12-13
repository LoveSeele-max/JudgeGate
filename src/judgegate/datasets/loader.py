"""Read inference indexes without loading external labels."""

from pathlib import Path

from judgegate.schemas import EvalSample


def load_inputs(path: Path) -> dict[str, EvalSample]:
    with path.open(encoding="utf-8") as stream:
        samples = {}
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                sample = EvalSample.model_validate_json(line)
            except ValueError as error:
                raise ValueError(f"{path.name}:{line_number}: invalid inference record") from error
            if sample.sample_id in samples:
                raise ValueError(f"{path.name}:{line_number}: duplicate sample ID {sample.sample_id}")
            samples[sample.sample_id] = sample
    return samples
