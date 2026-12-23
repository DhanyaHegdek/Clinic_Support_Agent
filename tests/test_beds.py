import pytest
from fastapi import HTTPException

from app import main
from app.tools.auth import Caller


def test_staff_get_bed_counts_and_visitors_do_not():
    assert isinstance(main.beds(Caller("nurse")), (list, dict))
    for caller in (Caller(), Caller("patient", patient_id=1)):
        with pytest.raises(HTTPException) as e:
            main.beds(caller)
        assert e.value.status_code == 403
