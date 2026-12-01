import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


class FakeModel:
    """Deterministic stand-in so API tests don't need trained weights."""
    name = "fake"

    def predict_proba(self, texts):
        return np.array([0.9 if ("좋" in t or "재밌" in t) else 0.1 for t in texts])


@pytest.fixture
def fake_model():
    return FakeModel()


@pytest.fixture
def tiny_nsmc(tmp_path):
    rows = ["id\tdocument\tlabel"]
    pos = ["정말 재밌어요", "최고의 영화 좋아요", "배우 연기 너무 좋다", "또 보고 싶다 재밌다", "감동적이고 좋았어요"]
    neg = ["진짜 지루하다", "돈 아깝다 최악", "시간 낭비였어요", "재미없고 별로다", "스토리가 엉망이다"]
    i = 0
    for _ in range(8):
        for t in pos:
            rows.append(f"{i}\t{t} {i}\t1"); i += 1
        for t in neg:
            rows.append(f"{i}\t{t} {i}\t0"); i += 1
    rows.append(f"{i}\t\t1")          # missing text -> dropped
    rows.append(f"{i+1}\t정말 재밌어요 0\t1")  # duplicate -> dropped
    p = tmp_path / "nsmc.txt"
    p.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return p
