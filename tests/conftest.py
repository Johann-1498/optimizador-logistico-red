import json

import pytest

from src.dataio.loader import load_case
from src.dataio.synthetic import truth_models, write_case
from src.models import CongestionModel, DemandModel, LogisticsOptimizer


@pytest.fixture(scope="session")
def case_dir(tmp_path_factory):
    return write_case(tmp_path_factory.mktemp("arequipa"))


@pytest.fixture(scope="session")
def case(case_dir):
    return load_case(case_dir)


@pytest.fixture(scope="session")
def truth(case_dir):
    return truth_models(json.loads((case_dir / "verdad.json").read_text()))


@pytest.fixture(scope="session")
def models(case):
    dm = DemandModel.from_records(case.demand_records, 8, 6.0, 20.0)
    cm = CongestionModel.from_records(case.congestion_records, 8)
    return dm, cm


@pytest.fixture()
def optimizer(case, models):
    return LogisticsOptimizer(case.network(), *models)
