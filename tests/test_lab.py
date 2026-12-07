import numpy as np
from embodiedforge.lab import METHODS, train_model, save_model, load_model
from embodiedforge.dashboard import parse_heights

def test_train_save_load_all_methods(tmp_path):
    episodes=[(np.zeros((4,47),np.float32),np.zeros((4,14),np.float32))]
    for method in METHODS:
        model,loss=train_model(method,episodes,1,.0003)
        assert np.isfinite(loss).all()
        path=tmp_path/(method+".pt")
        save_model(path,method,model,{})
        name,loaded=load_model(path)
        action=loaded.action({"valid":True,"features":np.zeros(47,np.float32)})
        assert name==method and action.shape==(14,) and np.isfinite(action).all()
        assert np.max(np.abs(action))<=.080001

def test_height_list():
    assert parse_heights(".8, .85, .8")==[.8,.85]
