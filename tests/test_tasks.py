import numpy as np
import pytest
from embodiedforge.tasks import (WorkbenchEnv, validate_props, DEFAULT_PROPS,
    parse_waypoints, format_waypoints, validate_scene, DEFAULT_WAYPOINTS)

def test_custom_scene_validation():
    assert validate_props(DEFAULT_PROPS)["box"][0]
    bad=dict(DEFAULT_PROPS);bad["box"]=(True,.2,.1)
    with pytest.raises(ValueError):validate_props(bad)
    bad=dict(DEFAULT_PROPS);bad["box"]=(True,.52,-.18)
    with pytest.raises(ValueError):validate_props(bad)

def test_task_catalogue_and_physical_objects():
    env=WorkbenchEnv()
    try:
        env.choose("reach");obs=env.reset(.8,123)
        assert obs["features"].shape==(47,) and env.object_position("box")[0]>2
        assert env.model.camera("torso_view").id>=0
        env.choose("sequence");env.reset(.8,123)
        a=env.data.mocap_pos[env.mocap["left_target"]].copy()
        env.stage=1;env._markers()
        assert not np.allclose(a,env.data.mocap_pos[env.mocap["left_target"]])
        env.choose("push");obs=env.reset(.8,123)
        p=env.object_position("box")
        assert .39<p[0]<.65 and .81<p[2]<.90
        assert not env.task_done
        assert not env.contact(), "Object-table support must not be counted as robot collision"
        with pytest.raises(ValueError):env.set_height(.85)
        env.choose("custom",DEFAULT_PROPS);env.reset(.85,123)
        assert env.object_position("cylinder")[2]>.85
        env.choose("clutter");env.reset(.8,123)
        assert env.object_position("obstacle")[0]<.7
        obs,touched=env.step(np.zeros(14))
        assert np.isfinite(obs["features"]).all()
    finally:env.close()

def test_scene_roundtrip_and_waypoint_bounds():
    import json
    points=parse_waypoints("0,0,0; .06,-.02,.05")
    assert parse_waypoints(format_waypoints(points))==points
    with pytest.raises(ValueError):parse_waypoints("0,0,.5")
    with pytest.raises(ValueError):parse_waypoints("nan,0,0")
    scene={"schema":1,"task":"custom","seed":13,"step_limit":200,"height_m":.85,
           "target_x_m":.40,"target_y_shift_m":.02,"props":DEFAULT_PROPS,
           "waypoints":points,"avoid_prop_contacts":True}
    assert validate_scene(json.loads(json.dumps(scene)))==validate_scene(scene)
    scene["height_m"]=5
    with pytest.raises(ValueError):validate_scene(scene)
