from embodiedforge.force_adapt import ForceRegulator,ForceEnv
import numpy as np

def test_regulator_uses_measurements_and_bounds():
    r=ForceRegulator("adaptive")
    for x in np.linspace(0,.018,80):r.update(280*x,x)
    assert 40<=r.k<=800 and r.samples>0 and 0<=r.command_depth<=.024
    assert r.k>140

def test_physics_force_interface():
    e=ForceEnv()
    try:
        e.reset_force(.8,123,280)
        r=ForceRegulator("adaptive")
        for _ in range(3):o=e.force_step(r)
        assert np.isfinite(o["features"]).all() and e.step_count==3
    finally:e.close()
