#!/usr/bin/env python3
"""Zapisuje probki palety turbo (matplotlib) do JSON dla Blendera: kategorie 0.12/0.3/0.5/0.7/0.88 i tablica 256 + luminancja (skala szarosci)."""
import json, numpy as np, os
import matplotlib
from matplotlib import cm
HERE=os.path.dirname(os.path.abspath(__file__))
t=matplotlib.colormaps["turbo"]
tab=[list(map(float,t(x)[:3])) for x in np.linspace(0,1,256)]
cat={str(x):list(map(float,t(x)[:3])) for x in (0.12,0.3,0.5,0.7,0.88)}
# Kontrast WCAG: turbo 0.50 (#a4fc3b) ma 1.26:1 wzgledem bieli; kategoria 0.5 = ciemna zielen turbo(0.40)*0.65 (#2da055, 3.31:1)
cat['0.5']=[float(v) for v in (np.array(t(0.40)[:3])*0.65)]
def lum(c): 
    lin=[(v/12.92 if v<=0.04045 else ((v+0.055)/1.055)**2.4) for v in c]
    return 0.2126*lin[0]+0.7152*lin[1]+0.0722*lin[2]
L={k:round(lum(v),3) for k,v in cat.items()}
json.dump({"tab":tab,"cat":cat,"lum_cat":L},open(os.path.join(HERE,"figures","data","turbo.json"),"w"))
print("luminancja (0=czarny,1=bialy):",L)
