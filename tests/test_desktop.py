import numpy as np
from embodiedforge.desktop import render_size,window_layout,fit_image

def test_side_by_side_geometry():
    for w,h in [(1366,768),(1920,1080),(3840,2160)]:
        a,b=window_layout(w,h)
        assert a[2]+a[0]<b[2] and b[2]+b[0]<=w
        assert a[1]+a[3]<=h and b[1]+b[3]<=h

def test_render_bounds_and_sensor_scaling():
    assert render_size(1920,1080,1440)==(1440,810)
    a=np.zeros((192,192,3),np.uint8)
    a[0,0]=255
    b=fit_image(a,384,300)
    assert b.shape==(300,300,3) and np.all(b[0,0]==255)
