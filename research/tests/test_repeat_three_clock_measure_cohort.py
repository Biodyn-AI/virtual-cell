import pytest
from repeat_three_clock_measure_cohort import enrolled, validate_records


def test_native_clock_availability_determines_enrollment_including_zero_counts():
    field={"date":"d","field":"f","clocks":[{"hour":t,"covered":True} for t in (0,12,24,36)]}
    assert enrolled(field)
    for clock in field["clocks"]:
        clock["covered"]=False
        assert not enrolled(field)
        clock["covered"]=True
    rows=[{"date":"d","field":"f","clocks":[{"hour":h,"count":0,"points_yx":[]} for h in (0,12,24)]}]
    assert validate_records(rows,[("d","f")],False)==rows
    with pytest.raises(ValueError):validate_records(rows*2,[("d","f")],False)
