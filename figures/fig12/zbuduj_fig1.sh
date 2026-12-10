#!/bin/bash
# Rys. 1 TER (3D): obliczenia (cache npz) -> paleta -> rendery Blendera -> skladanie z nakladka LaTeX.
# Uzycie: ./zbuduj_fig1.sh [podglad|final]   (FORCE=1 przelicza dane)
set -e
cd "$(dirname "$0")"; export G3D_DIR="$PWD"
python3 kalk_fig1.py; python3 kalk_panel_testu.py; python3 kalk_panel_e.py; python3 kalk_panel_unitarny.py; python3 paleta_turbo.py   # + panel unitarny Rys. 2(a)
if [ "${1:-podglad}" = final ]; then
  blender -b -P blender_fig1.py -- a 0 3600 1700 384
  blender -b -P blender_fig1.py -- b 0 3600 1700 384
  # scena c (Hopf) nie jest uzywana na Rys. 2
  for F in fig1 fig2; do python3 rysuj_fig1.py A final $F; done        # Rys. 1 (test) i Rys. 2 (certyfikat)
else
  for s in a b; do for v in 0 1; do blender -b -P blender_fig1.py -- $s $v 1600 750 24; done; done
  for F in fig1 fig2; do python3 rysuj_fig1.py A podglad $F; done
fi
