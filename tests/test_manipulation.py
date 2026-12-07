import numpy as np
import pytest
from embodiedforge.manipulation import ContactEnv,TASKS
from embodiedforge.suite import choose_action
from embodiedforge.plans import CONTROLLERS

def test_all_contact_scenes():
    e=ContactEnv()
    try:
        for task in TASKS:
            o=e.reset_task(task,.8,123)
            assert o["features"].shape==(47,) and np.isfinite(o["features"]).all()
            assert o["rgb"].shape==(192,192,3) and o["depth"].shape==(192,192)
            before=e.data.qpos.copy()
            a,info=choose_action(e,o,CONTROLLERS["predictive"],{})
            assert np.array_equal(before,e.data.qpos)
            assert np.isfinite(a).all()
            o,hit=e.step_task(np.zeros(14))
            assert np.isfinite(o["features"]).all() and e.step_count==1
            assert not e.done
    finally:e.close()
