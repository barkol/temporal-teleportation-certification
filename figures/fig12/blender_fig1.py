"""Blender 4.5 (headless, Cycles CPU): Rys. 1 pracy TER, sceny 3D.
Uzycie: blender -b -P blender_fig1.py -- <a|b|c> <widok 0|1> <res_x> <res_y> <probki>
a: amplitude damping (t=0.7) na sondzie mieszanej r=(0,0,-0.75) w bazie zaniku; kula Blocha -> elipsoida, srodek -> E(1/2), strzalka Theta_E(rho_A).
b: phase damping (e=0.1): kula -> igla; sonda |0> zachowuje pelna strzalke, pierscien stanow rownikowych zapada sie do osi.
c: ten sam kanal, sonda mieszana r=0.6 (krotsza, uczciwa strzalka).
Wejscie: figures/data/kalk_fig1.npz, figures/data/turbo.json. Wyjscie: render/scena_<s>_w<k>.png (alfa) + .json (rzuty 2D kotwic)."""
import bpy, sys, os, json, math
import numpy as np
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

HERE = os.environ.get("G3D_DIR", os.getcwd())
args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
SC = args[0] if args else "a"; VIEW = int(args[1]) if len(args) > 1 else 0
RX = int(args[2]) if len(args) > 2 else 1600; RY = int(args[3]) if len(args) > 3 else 700
SAMPLES = int(args[4]) if len(args) > 4 else 32
D = np.load(os.path.join(HERE, "figures", "data", "kalk_fig1.npz"), allow_pickle=True)
TURBO = json.load(open(os.path.join(HERE, "figures", "data", "turbo.json")))
OUT = os.path.join(HERE, "render"); os.makedirs(OUT, exist_ok=True)
lin = lambda c: [(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4) for v in c]
cat = lambda x: TURBO["cat"][str(x)]
tab = lambda x: TURBO["tab"][int(round(min(max(x, 0), 1) * 255))]

bpy.ops.wm.read_factory_settings(use_empty=True); scene = bpy.context.scene
X0 = np.array([0.0, 0, 0]); X1 = np.array([4.2, 0, 0]); XG = (X0 + X1) / 2

def material(name, rgb, alpha=1.0, rough=0.45, emission=0.0, spec=0.25, transmission=0.0, ior=1.45):
    m = bpy.data.materials.new(name); m.use_nodes = True; b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*lin(rgb), 1); b.inputs["Alpha"].default_value = alpha; b.inputs["Roughness"].default_value = rough
    b.inputs["Specular IOR Level"].default_value = spec; b.inputs["IOR"].default_value = ior
    b.inputs["Transmission Weight"].default_value = transmission
    if emission:
        b.inputs["Emission Color"].default_value = (*lin(rgb), 1); b.inputs["Emission Strength"].default_value = emission
    return m
def smooth(ob):
    for p in ob.data.polygons: p.use_smooth = True
    return ob
def cyl(p, q, r, mat, name="cyl", shadow=True):
    p, q = Vector(p), Vector(q); d = q - p
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=d.length, location=(p + q) / 2, vertices=24)
    ob = bpy.context.active_object; ob.name = name; ob.rotation_euler = d.to_track_quat("Z", "Y").to_euler(); ob.data.materials.append(mat)
    ob.visible_shadow = shadow; return smooth(ob)
def cone(p, q, r, mat, name="cone", shadow=True):
    p, q = Vector(p), Vector(q); d = q - p
    bpy.ops.mesh.primitive_cone_add(radius1=r, radius2=0, depth=d.length, location=(p + q) / 2, vertices=32)
    ob = bpy.context.active_object; ob.name = name; ob.rotation_euler = d.to_track_quat("Z", "Y").to_euler(); ob.data.materials.append(mat)
    ob.visible_shadow = shadow; return smooth(ob)
def sphere(c, r, mat, name="sph", seg=32, shadow=True, scale=None):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=tuple(map(float, c)), segments=seg, ring_count=seg // 2)
    ob = bpy.context.active_object; ob.name = name; ob.data.materials.append(mat); ob.visible_shadow = shadow
    if scale is not None: ob.scale = tuple(map(float, scale))
    return smooth(ob)
def arrow(p, q, r, mat, head_len=0.16, head_r=None, shadow=True, name="arr"):
    p, q = Vector(p), Vector(q); d = q - p; L = d.length; u = d / L; h = min(head_len, 0.45 * L); head_r = head_r or 2.6 * r
    cyl(p, q - u * h * 0.9, r, mat, name + "_shaft", shadow); cone(q - u * h, q, head_r, mat, name + "_head", shadow)
def ring(c, R, r, mat, plane="xy", name="ring"):
    bpy.ops.mesh.primitive_torus_add(major_radius=R, minor_radius=r, location=tuple(map(float, c)), major_segments=128, minor_segments=10)
    ob = bpy.context.active_object; ob.name = name; ob.data.materials.append(mat); ob.visible_shadow = False
    if plane == "xz": ob.rotation_euler = (math.pi / 2, 0, 0)
    if plane == "yz": ob.rotation_euler = (0, math.pi / 2, 0)
    return smooth(ob)
def tube(P, r, mat, name="tube"):
    cu = bpy.data.curves.new(name, "CURVE"); cu.dimensions = "3D"; cu.bevel_depth = r; cu.bevel_resolution = 4
    sp = cu.splines.new("POLY"); sp.points.add(len(P) - 1)
    for i, p in enumerate(P): sp.points[i].co = (*map(float, p), 1)
    ob = bpy.data.objects.new(name, cu); scene.collection.objects.link(ob); ob.data.materials.append(mat); ob.visible_shadow = False; return ob
def trail(p_in, p_out, n=160):
    """linia swiata punktu Blocha: prosto do szkla, przemiana wewnatrz kanalu, prosto do t_B"""
    s = np.linspace(0, 1, n); w = np.clip((s - 0.42) / 0.16, 0, 1); w = w * w * (3 - 2 * w)
    return np.array([X0 + si * (X1 - X0) + (1 - wi) * p_in + wi * p_out for si, wi in zip(s, w)])

# ---------- materialy ----------
INK = (0.10, 0.10, 0.11); GREY = (0.42, 0.42, 0.44)
m_ball = material("ball", (0.86, 0.88, 0.92), 0.13, 0.18, spec=0.6)
m_ref = material("refball", (0.86, 0.88, 0.92), 0.05, 0.3, spec=0.3)
m_ringIn = material("ringIn", GREY, 0.55, 0.5); m_ringOut = material("ringOut", GREY, 0.30, 0.5)
m_ell = material("ell", tab(0.22), 0.17, 0.25, spec=0.5)
m_glass = material("glass", (0.90, 0.97, 0.99), 1.0, 0.06, spec=0.5, transmission=1.0, ior=1.12)
m_ink = material("ink", INK, 1.0, 0.35); m_axis = material("axis", GREY, 1.0, 0.5)
m_ghost = material("ghost", (0.80, 0.80, 0.82), 0.85, 0.3, spec=0.4)
m_theta = material("theta", cat(0.88), 1.0, 0.3, emission=2.2); m_halo = material("halo", cat(0.88), 0.12, 0.5, emission=3.0)
m_bob = material("bob", cat(0.88), 0.85, 0.4, emission=0.4)
m_trail = material("trail", GREY, 0.55, 0.5); m_trailT = material("trailT", INK, 0.75, 0.5)
m_dep = material("dep", INK, 0.9, 0.4)

pts = {}
def P(k, v): pts[k] = tuple(map(float, v))
# ---------- wspolne: kula wejsciowa, kanal, os czasu ----------
def common():
  sphere(X0, 1.0, m_ball, "ball_in", seg=96, shadow=True)
  for pl in ("xy", "xz"): ring(X0, 1.0, 0.0055, m_ringIn, pl, "ringIn_" + pl)
  sphere(X1, 1.0, m_ref, "ball_ref", seg=96, shadow=False)
  for pl in ("xy", "xz"): ring(X1, 1.0, 0.0045, m_ringOut, pl, "ringOut_" + pl)
  bpy.ops.mesh.primitive_cube_add(size=1, location=tuple(XG)); g = bpy.context.active_object; g.name = "glass"
  g.scale = (0.20, 2.3, 2.3); bev = g.modifiers.new("bev", "BEVEL"); bev.width = 0.05; bev.segments = 8; g.data.materials.append(m_glass); smooth(g)
  ZG = -1.42
  arrow((X0[0] - 1.25, 0, ZG), (X1[0] + 1.45, 0, ZG), 0.011, m_axis, head_len=0.18, head_r=0.04, name="taxis")
  for x, k in ((X0[0], "tA"), (X1[0], "tB")):
      cyl((x, 0, ZG - 0.07), (x, 0, ZG + 0.07), 0.011, m_axis, "tick"); P(k, (x, 0, ZG - 0.09))
  P("t_end", (X1[0] + 1.45, 0, ZG)); P("glass_top", XG + np.array([0, 0, 1.18])); P("glass_low", XG + np.array([0.18, 0, -1.25]))
  P("c_in", X0); P("c_ref", X1)
if SC in ("a", "b"): common()


def alice(r_hat, f_hat, ghosts=True):
    for k, n in (("Z", r_hat), ("F", f_hat)):
        cyl(X0 - 1.16 * n, X0 + 1.16 * n, 0.006, m_axis, "alice_" + k, shadow=False); P("alice_" + k, X0 + 1.20 * n); P("alice_" + k + "m", X0 - 1.20 * n)
        if ghosts:
            for s in (1, -1): sphere(X0 + s * n, 0.045, m_ghost, "ghost", shadow=False)
def theta_arrow(p, q, name="theta"):
    arrow(p, q, 0.024, m_theta, head_len=0.20, head_r=0.065, name=name)
    cyl(p, q, 0.058, m_halo, name + "_halo", shadow=False)
def bob(th_hat):
    cyl(X1 - 1.16 * th_hat, X1 + 1.16 * th_hat, 0.006, m_bob, "bob", shadow=False); P("bob_tip", X1 + 1.20 * th_hat); P("bob_tipm", X1 - 1.20 * th_hat)
    for s in (1, -1): sphere(X1 + s * th_hat, 0.03, m_bob, "bob_end", shadow=False)

if SC == "a":
    T, c, r = D["T_a"], D["c_a"], D["r_a"]; nA = D["nA_a"]; th = D["th_a"]
    E = lambda v: T @ v + c
    sphere(X1 + c, 1.0, m_ell, "ell", seg=96, shadow=True, scale=np.diag(T)); P("ell_top", X1 + c + np.array([0, 0, T[2, 2]]))
    P("ell_side", X1 + c + np.array([0, -T[1, 1], 0]))
    alice(nA[0] * np.sign(nA[0] @ np.ones(3)), nA[1])            # sonda na -z: os Z rysowana z etykieta u gory
    arrow(X0, X0 + r, 0.010, m_dep, head_len=0.10, head_r=0.03, name="dep")       # rho_A - 1/d
    sphere(X0 + r, 0.055, m_ink, "rho"); sphere(X0, 0.035, m_ink, "c_in")
    sphere(X1, 0.030, m_ink, "c_out")
    # wektory Blocha zawsze od srodka kuli: E(1/d) = t (przesuniecie nieunitalne), E(rho_A) = t + Lambda r, Theta = Lambda r
    m_vec = material("vec", GREY, 0.9, 0.45)
    arrow(X1, X1 + c, 0.008, m_vec, head_len=0.08, head_r=0.024, name="Ec_vec"); arrow(X1, X1 + E(r), 0.008, m_vec, head_len=0.08, head_r=0.024, name="Erho_vec")
    sphere(X1 + c, 0.040, m_ink, "Ec"); sphere(X1 + E(r), 0.050, m_ink, "Erho")
    theta_arrow(X1, X1 + th); bob(-th / np.linalg.norm(th))     # y_star: etykieta na dolnym koncu osi
    tube(trail(np.zeros(3), c), 0.007, m_trail, "wl_c"); tube(trail(r, E(r)), 0.008, m_trailT, "wl_rho")
    P("rho", X0 + r); P("Erho", X1 + E(r)); P("Ec", X1 + c); P("theta_mid", X1 + 0.5 * th); P("theta_tip", X1 + th); P("dep_mid", X0 + 0.5 * r)
elif SC == "b":
    T, c = D["T_b"], D["c_b"]; E = lambda v: T @ v + c
    r = D["r_b"]; th = D["th_b"]
    sphere(X1 + c, 1.0, m_ell, "needle", seg=96, shadow=True, scale=np.diag(T)); P("ell_top", X1 + np.array([0, 0, 1.0])); P("ell_side", X1 + np.array([0, -T[0, 0], 0]))
    alice(np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), ghosts=(SC == "b"))
    arrow(X0, X0 + r, 0.010, m_dep, head_len=0.10, head_r=0.03, name="dep")
    sphere(X0 + r, 0.055, m_ink, "rho"); sphere(X0, 0.035, m_ink, "c_in"); sphere(X1 + E(r), 0.055, m_ink, "Erho")
    theta_arrow(X1 + c, X1 + E(r)); bob(np.array([0, 0, 1.0]))
    P("rho", X0 + r); P("Erho", X1 + E(r)); P("theta_mid", X1 + c + 0.5 * th); P("dep_mid", X0 + 0.5 * r)
    if SC == "b":
        RI, RO, phi = D["ring_in"], D["ring_out"], D["ring_phi"]
        for i, (pi, po) in enumerate(zip(RI, RO)):
            col = tab(0.06 + 0.88 * i / (len(RI) - 1)); m = material("ring%d" % i, col, 1.0, 0.35, emission=0.15); mt = material("ringT%d" % i, col, 0.70, 0.5)
            sphere(X0 + pi, 0.060, m, "rin%d" % i); sphere(X1 + po, 0.034, m, "rout%d" % i); tube(trail(pi, po), 0.0075, mt, "wl_r%d" % i)
            P("rin%d" % i, X0 + pi); P("rout%d" % i, X1 + po)
    tube(trail(np.zeros(3), c), 0.007, m_trail, "wl_c"); tube(trail(r, E(r)), 0.008, m_trailT, "wl_rho")

elif SC == "c":
    FC = lambda F: tab(0.10 + 0.80 * (F - 1 / 3) / (2 / 3))
    O = np.array([0, 0, 0.55])
    for R, F in zip(D["lev_R"], D["lev_F"]):
        m = material("lev%.2f" % F, FC(F), 0.26 if R < 0.99 else 0.09, 0.25, spec=0.5); sphere(O, float(R), m, "lev", seg=96, shadow=False)
    dl = np.array([0.55, -0.75, -0.40]); dl /= np.linalg.norm(dl); P("lev23", O + float(D["lev_R"][0]) * dl); P("lev13", O + dl)
    for pl in ("xy", "xz"): ring(O, 1.0, 0.0050, m_ringIn, pl, "ringU_" + pl)
    # okregi Hopfa nie sa rysowane
    sphere(O, 0.095, material("idm", FC(1.0), 1.0, 0.3, emission=0.6), "id"); P("id", O)
    for k_, e in (("X", (1, 0, 0)), ("Y", (0, 1, 0)), ("Z", (0, 0, 1))):
        sphere(O + np.array(e, float), 0.075, material("pm", FC(1 / 3), 1.0, 0.3, emission=0.2), "pauli"); P("pauli_" + k_, O + np.array(e, float))
    # baza S^4 z jednym punktem; rzut pi
    B = np.array([0, 0, -1.95]); RB = 0.52
    sphere(B, RB, material("base", (0.78, 0.79, 0.82), 0.35, 0.3, spec=0.5), "S4", seg=64)
    for pl in ("xy", "xz"): ring(B, RB, 0.004, m_ringIn, pl, "ringB")
    bp = B + RB * np.array([-0.30, -0.80, 0.52]) / np.linalg.norm([-0.30, -0.80, 0.52]); sphere(bp, 0.07, m_ink, "bpt")
    pp = B + RB * np.array([0.75, -0.45, 0.48]) / np.linalg.norm([0.75, -0.45, 0.48]); sphere(pp, 0.06, material("prodm", (0.55, 0.55, 0.58), 1.0, 0.35), "prod")
    arrow(O + np.array([0, 0, -1.08]), bp + np.array([0, 0, 0.09]), 0.011, m_axis, head_len=0.13, head_r=0.036, name="pi")
    P("bpt", bp); P("prod", pp); P("S4", B + np.array([RB * 0.9, 0, -RB * 0.6])); P("pi_mid", (O + np.array([0, 0, -1.08]) + bp) / 2)
    P("S3", O + np.array([0.75, -0.2, 0.95])); P("hc_top", O + np.array([0, 0, 1.0]))

# ---------- kamera, swiatlo ----------
VIEWS = {0: (-80, 15, 7.6), 1: (-50, 21, 8.9)}
az, el, osc = VIEWS[VIEW]; az, el = math.radians(az), math.radians(el)
tgt = Vector(tuple(XG)) + Vector((0, 0, -0.18)); dist = 20
if SC == "c": az, el, osc = math.radians(-62), math.radians(20), 4.7; tgt = Vector((0, 0, -0.40))
cd = bpy.data.cameras.new("cam"); cd.type = "ORTHO"; cd.ortho_scale = osc
co = bpy.data.objects.new("cam", cd); scene.collection.objects.link(co); scene.camera = co
co.location = tgt + dist * Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
co.rotation_euler = (tgt - co.location).to_track_quat("-Z", "Y").to_euler()
for nm, loc, e, size in (("key", (-2.5, -7, 8), 900, 7.0), ("fill", (8, -5, 3), 260, 6.0), ("rim", (2, 7, 6), 380, 5.0)):
    ld = bpy.data.lights.new(nm, "AREA"); ld.energy = e; ld.size = size; lo = bpy.data.objects.new(nm, ld); scene.collection.objects.link(lo)
    lo.location = loc; lo.rotation_euler = (tgt - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
w = bpy.data.worlds.new("w"); w.use_nodes = True; bg = w.node_tree.nodes["Background"]; bg.inputs["Color"].default_value = (1, 1, 1, 1); bg.inputs["Strength"].default_value = 0.55
scene.world = w
scene.render.engine = "CYCLES"; scene.cycles.device = "CPU"; scene.cycles.samples = SAMPLES; scene.cycles.use_denoising = True
try: scene.cycles.denoiser = "OPENIMAGEDENOISE"
except Exception: pass
scene.cycles.max_bounces = 12; scene.cycles.transparent_max_bounces = 32; scene.cycles.transmission_bounces = 12
scene.render.film_transparent = True; scene.cycles.film_transparent_glass = True
scene.render.resolution_x, scene.render.resolution_y = RX, RY; scene.render.resolution_percentage = 100
scene.view_settings.view_transform = "Standard"; scene.view_settings.look = "None"
scene.render.image_settings.file_format = "PNG"; scene.render.image_settings.color_mode = "RGBA"; scene.render.image_settings.color_depth = "16"
base = os.path.join(OUT, "scena_%s_w%d" % (SC, VIEW)); scene.render.filepath = base + ".png"
bpy.ops.render.render(write_still=True)
proj = {k: [world_to_camera_view(scene, co, Vector(v)).x * RX, (1 - world_to_camera_view(scene, co, Vector(v)).y) * RY] for k, v in pts.items()}
json.dump({"res": [RX, RY], "view": VIEWS[VIEW], "pts": proj}, open(base + ".json", "w"))
print("OK", base)
