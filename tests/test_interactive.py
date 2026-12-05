from embodiedforge.interactive import change_height

def test_height_controls_are_bounded():
    assert change_height(.80, 1) == .85
    assert change_height(.80, -1) == .75
    assert change_height(.60, -1) == .60
    assert change_height(1.00, 1) == 1.02
