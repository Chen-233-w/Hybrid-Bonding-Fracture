import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch, Polygon
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
from sklearn.metrics import r2_score
matplotlib.use("Agg")


def Gc_cal(sigma):
    return 10*sigma*sigma/30/30  # J/m2


sigma_iiRange = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
sigma_miRange = [1, 5, 10, 20, 30, 40, 50]
sigma_mm = 19  # MPa
Gc_mm = 1.3  # J/m2
dmgRange = ["0.01", "0.5", "0.99", "0.999"]

d = 20*0.4*1e-6  # m
h = 10*1e-6  # m
S_pad_side = np.pi*d*h/2
S_pad = np.pi*d*d/4

Gc_DCB = []
Gc_area = []
PD = []
CA = []  # crack area
stdInd = 4
areaInd = 4
dispCut = 1.5
scatterSize = 50
PD_grid = []
CA_grid = []  # crack area
for iSigma_ii in range(len(sigma_iiRange)):
    sigma_ii = sigma_iiRange[iSigma_ii]
    PD_ii = []
    CA_ii = []
    for iSigma_mi in range(len(sigma_miRange)):
        sigma_mi = sigma_miRange[iSigma_mi]
        print(f"checking ii-{sigma_ii:d} mi-{sigma_mi}")

        # fracture mode
        crackArea_ii = np.loadtxt(f"../crackarea/crackarea-dmgScan-{sigma_ii:d}-{sigma_mi:d}-ii.txt", skiprows=5)
        crackArea_ii = crackArea_ii[crackArea_ii[:, 0] <= dispCut, :]
        crackArea_side = np.loadtxt(f"../crackarea/crackarea-dmgScan-{sigma_ii:d}-{sigma_mi:d}-side.txt", skiprows=5)
        crackArea_side = crackArea_side[crackArea_side[:, 0] <= dispCut, :]

        crackArea_mm = np.loadtxt(f"../crackarea/crackarea-dmgScan-{sigma_ii:d}-{sigma_mi:d}-mm.txt", skiprows=5)
        crackArea_mm = crackArea_mm[crackArea_mm[:, 0] <= dispCut, :]
        crackArea_top = np.loadtxt(f"../crackarea/crackarea-dmgScan-{sigma_ii:d}-{sigma_mi:d}-top.txt", skiprows=5)
        crackArea_top = crackArea_top[crackArea_top[:, 0] <= dispCut, :]
        crackArea_bot = np.loadtxt(f"../crackarea/crackarea-dmgScan-{sigma_ii:d}-{sigma_mi:d}-bot.txt", skiprows=5)
        crackArea_bot = crackArea_bot[crackArea_bot[:, 0] <= dispCut, :]

        energy_area = Gc_mm*crackArea_mm[-1, areaInd] + \
                      Gc_cal(sigma_ii)*crackArea_ii[-1, areaInd] + \
                      Gc_cal(sigma_mi)*(crackArea_side[-1, areaInd] + crackArea_bot[-1, areaInd] + crackArea_top[-1, areaInd])

        if np.max(crackArea_ii[:, stdInd]/S_pad) > 0.1 and np.max(crackArea_side[:, stdInd]/S_pad_side) < 0.1:
            # 2D
            mode = -1
        # elif np.max(crackArea_ii[:, stdInd]/S_pad) < 0.1 and np.max(crackArea_side[:, stdInd]/S_pad_side) > 0.1:
        #     # 3D
        #     mode = 1
        else:
            # mixture
            mode = 0
        PD.append([sigma_ii, sigma_mi, mode])
        PD_ii.append(mode)
        CA.append([sigma_ii, sigma_mi, np.max(crackArea_ii[:, stdInd]/S_pad), np.max(crackArea_side[:, stdInd]/S_pad_side)])

        # Gc
        a = np.loadtxt(f"../cracklength/crackfront-main-load-{sigma_ii:d}-{sigma_mi:d}.txt", skiprows=5)
        a = a[a[:, 0] <= dispCut, :]
        P = np.loadtxt(f"../RFz/RFz-load-{sigma_ii:d}-{sigma_mi:d}.txt", skiprows=5)
        P = P[P[:, 0] <= dispCut, :]
        tb = P[:, 0] * 2
        # d = sep[:, 1]
        P = P[:, 1]
        B = 20  # um
        tw = 10  # um
        Gc_SBT = 3 * P * tb / (2 * B * 1e-6 * a[:, 1])
        condition = (a[:, 1] >= 20) & (a[:, 1] <= 80)
        Gc_DCB.append([sigma_ii, sigma_mi, np.mean(Gc_SBT[condition]), np.std(Gc_SBT[condition])])
        Gc_area.append([sigma_ii, sigma_mi, energy_area / (B * 1e-6 * a[-1, 1] * 1e-6)])
    PD_grid.append(PD_ii)

Gc_DCB = np.array(Gc_DCB)
Gc_area = np.array(Gc_area)

r2 = r2_score(Gc_DCB[:, 2], Gc_area[:, 2])

# comp between DCB and area
fig1 = plt.figure(1, figsize=(8, 6))
ax1 = fig1.add_axes((0.15, 0.1, 0.8, 0.8))

ax1.scatter(Gc_DCB[:, 2], Gc_area[:, 2])
ax1.plot([Gc_DCB[:, 2].min(), Gc_DCB[:, 2].max()], [Gc_DCB[:, 2].min(), Gc_DCB[:, 2].max()], "--")

ax1.legend(loc='best', frameon=False)
# ax1.set_xlim(-0.5, len(Gc_blades) - 0.5)
fig1.savefig(f"Gc_cmp-dmg{dmgRange[areaInd-1]:s}.svg", format="svg")
plt.close(fig1)

# pic for PD
fig1 = plt.figure(1, figsize=(8, 6))
ax1 = fig1.add_axes((0.15, 0.1, 0.8, 0.8))
PD = np.array(PD)
ax1.scatter(PD[:, 0], PD[:, 1], c=PD[:, 2], s=scatterSize)

ax1.plot([10, 100], np.array([10, 100])*(d/(d+2*h)), "--")

PD_grid = np.array(PD_grid)
boundry_ii = []
for iSigma_ii in range(len(sigma_iiRange)):
    for iSigma_mi in range(1, len(sigma_miRange)):
        if PD_grid[iSigma_ii, iSigma_mi] != PD_grid[iSigma_ii, iSigma_mi-1]:
            boundry_ii.append([sigma_iiRange[iSigma_ii], 0.5*(sigma_miRange[iSigma_mi]+sigma_miRange[iSigma_mi-1])])

boundry_mi = []
for iSigma_mi in range(len(sigma_miRange)):
    for iSigma_ii in range(1, len(sigma_iiRange)):
        if PD_grid[iSigma_ii, iSigma_mi] != PD_grid[iSigma_ii-1, iSigma_mi]:
            boundry_mi.append([0.5*(sigma_iiRange[iSigma_ii]+sigma_iiRange[iSigma_ii-1]), sigma_miRange[iSigma_mi]])

boundry = boundry_ii+boundry_mi
boundry_ii = np.array(boundry_ii)
boundry_mi = np.array(boundry_mi)
ax1.plot(boundry_ii[:, 0], boundry_ii[:, 1], "o", color="C5")
ax1.plot(boundry_mi[:, 0], boundry_mi[:, 1], "o", color="C6")

boundry = np.array(boundry)
poly_boundary = np.polyfit(boundry[:, 0], boundry[:, 1], 3)

temp = np.linspace(np.min(sigma_iiRange), np.max(sigma_iiRange), 100)
ax1.plot(temp, np.polyval(poly_boundary, temp), "--", color="C7")

ax1.legend(loc='best', frameon=False)
# ax1.set_xlim(-0.5, len(Gc_blades) - 0.5)
fig1.savefig(f"modePD-dmg{dmgRange[stdInd-1]:s}.svg", format="svg")
plt.close(fig1)

# for 3D pic
# ================= 你的数据（一维矢量）=================
x = np.asarray(Gc_DCB[:, 0], dtype=float)
y = np.asarray(Gc_DCB[:, 1], dtype=float)
p = np.asarray(PD[:, 2])
g = np.asarray(Gc_DCB[:, 2])
assert x.shape == y.shape == p.shape == g.shape

phases = np.unique(p)

# ================= 区域边界 =================
x_min, x_max = x.min(), x.max()
y_min, y_max = y.min(), y.max()

xf = np.linspace(x_min, x_max, 500)       # 边界曲线采样
yf_raw = np.polyval(poly_boundary, xf)    # 真实边界值
yf = np.clip(yf_raw, y_min, y_max)        # 裁剪到数据范围, 防止多边形越界

# 下方区域 (y < boundary): 底边 + 边界 + 底边闭合
poly_lower = ([(x_min, y_min, 0.0)] +
              [(xi, yi, 0.0) for xi, yi in zip(xf, yf)] +
              [(x_max, y_min, 0.0)])

# 上方区域 (y > boundary): 顶边 + 边界 + 顶边闭合
poly_upper = ([(x_min, y_max, 0.0)] +
              [(xi, yi, 0.0) for xi, yi in zip(xf, yf)] +
              [(x_max, y_max, 0.0)])

# ================= 画图 =================
fig = plt.figure(figsize=(12, 9))
ax = fig.add_subplot(111, projection='3d')

# ---------- z=0 平面: 两块区域 ----------
color_lower = 'tab:blue'
color_upper = 'tab:red'

ax.add_collection3d(Poly3DCollection(
    [poly_lower], facecolors=color_lower, alpha=0.35,
    edgecolors='none'))
ax.add_collection3d(Poly3DCollection(
    [poly_upper], facecolors=color_upper, alpha=0.35,
    edgecolors='none'))

# ---------- z=0 平面上的边界曲线 ----------
ax.plot(xf, yf_raw, np.zeros_like(xf),
        color='black', lw=1.5, label='Phase boundary')

# ---------- 顶部点: 按所在区域着色 ----------
y_boundary = np.polyval(poly_boundary, x)
is_upper = y >= y_boundary                  # True: 上方, False: 下方
phase_colors = np.array([
    mcolors.to_rgba(color_lower),
    mcolors.to_rgba(color_upper),
])
point_colors = phase_colors[is_upper.astype(int)]

ax.scatter(x, y, g, c=point_colors, s=scatterSize,
           edgecolors='white', linewidths=0.3,
           depthshade=False)

# ---------- 虚线 ----------
segments = [[(a, b, 0.0), (a, b, c)]
            for a, b, c in zip(x, y, g)]
ax.add_collection3d(Line3DCollection(
    segments, colors='gray', linestyles='dashed',
    linewidths=0.6, alpha=0.5))

# ---------- 美化 ----------
ax.set_xlabel('Sigma_Cu/Cu (MPa)'); ax.set_ylabel('Sigma_Cu/SiO2 (MPa)'); ax.set_zlabel('Gc (J/m2)')
# ax.set_title('z = 0 : phase regions split by cubic boundary')
ax.view_init(elev=25, azim=-60)

handles = [
    Patch(color=color_lower, alpha=0.35, label='3D'),
    Patch(color=color_upper, alpha=0.35, label='2D'),
    plt.Line2D([0], [0], color='black', lw=1.5, label='boundary'),
]
ax.legend(handles=handles, loc='upper right')

plt.tight_layout()
fig.savefig(f"modePD+Gc-dmg{dmgRange[stdInd-1]:s}.svg", format="svg")
plt.close(fig)

# for 2D PD
# ================= 区域边界 =================
x_min, x_max = x.min(), x.max()
y_min, y_max = y.min(), y.max()

xf = np.linspace(x_min, x_max, 500)
yf_raw = np.polyval(poly_boundary, xf)
yf = np.clip(yf_raw, y_min, y_max)      # 多边形用裁剪值, 曲线用真值

# 两个多边形 (逆时针/顺时针都行, Polygon 会处理闭合)
verts_lower = [(x_min, y_min)] + list(zip(xf, yf)) + [(x_max, y_min)]
verts_upper = [(x_min, y_max)] + list(zip(xf, yf)) + [(x_max, y_max)]

# ================= 画图 =================
fig = plt.figure(1, figsize=(8, 6))
ax = fig.add_axes((0.15, 0.1, 0.8, 0.8))
# fig, ax = plt.subplots(figsize=(8, 6))

color_lower = 'tab:blue'
color_upper = 'tab:red'

ax.add_patch(Polygon(verts_lower, closed=True,
                     facecolor=color_lower, alpha=0.35,
                     edgecolor='none'))
ax.add_patch(Polygon(verts_upper, closed=True,
                     facecolor=color_upper, alpha=0.35,
                     edgecolor='none'))

# 边界曲线 (用真实值, 不平滑裁剪)
ax.plot(xf, yf_raw, color='black', lw=1.8,
        label='Phase boundary')
ax.plot([10, 100], np.array([10, 100])*(d/(d+2*h)), "--", color="C5", lw=1.8, label="Theory")

# 可选: 叠加样本点, 按所在区域着色
y_boundary = np.polyval(poly_boundary, x)
is_upper = y >= y_boundary
pts_color = np.where(is_upper, color_upper, color_lower)
ax.scatter(x, y, s=scatterSize, c=pts_color,
           edgecolors='white', linewidths=0.3, zorder=3)

# ================= 美化 =================
ax.set_xlim(x_min, x_max)
ax.set_ylim(y_min, y_max)
# ax.set_aspect('auto')          # 若 x/y 等比例重要, 改成 'equal'
ax.set_xlabel('Sigma_Cu/Cu (MPa)')
ax.set_ylabel('Sigma_Cu/SiO2 (MPa)')
# ax.set_title('Phase map (2D)')

handles = [
    Patch(color=color_lower, alpha=0.35, label='3D'),
    Patch(color=color_upper, alpha=0.35, label='2D'),
    plt.Line2D([0], [0], color='black', lw=1.8, label='boundary'),
    plt.Line2D([0], [0], linestyle="--", color="C5", lw=1.8, label='theory'),
]
ax.legend(handles=handles, loc='best')

plt.tight_layout()
fig.savefig(f"modePD+boundary-dmg{dmgRange[stdInd-1]:s}.svg", format="svg")
plt.close(fig)

# project on sigma_ii = 0 MPa
fig1 = plt.figure(1, figsize=(8, 6))
ax1 = fig1.add_axes((0.15, 0.1, 0.8, 0.8))
# fig1, ax1 = plt.subplots(figsize=(8, 6))

for xv in np.unique(x):
    m = x == xv
    ys, gs = y[m], g[m]
    order = np.argsort(ys)
    ax1.plot(ys[order], gs[order], color='lightgray',
             lw=0.8, zorder=1)

ax1.scatter(y, g, c=point_colors, s=scatterSize,
            edgecolors='white', linewidths=0.3, zorder=2)

ax1.set_xlabel('Y')
ax1.set_ylabel('g')
ax1.set_title('Projection on x = 0 plane (lines: same x)')

handles = [Patch(color=phase_colors[i], label=f'Phase {ph}')
           for i, ph in enumerate(phases)]
ax1.legend(handles=handles, loc='best')
# ax1.grid(True, alpha=0.3)
plt.tight_layout()
fig1.savefig(f"Gc_miScan.svg", format="svg")
plt.close(fig1)

# project on sigma_mi = 0 MPa
fig2 = plt.figure(2, figsize=(8, 6))
ax2 = fig2.add_axes((0.15, 0.1, 0.8, 0.8))
# fig2, ax2 = plt.subplots(figsize=(8, 6))

for yv in np.unique(y):
    m = y == yv
    xs, gs = x[m], g[m]
    order = np.argsort(xs)
    ax2.plot(xs[order], gs[order], color='lightgray',
             lw=0.8, zorder=1)

ax2.scatter(x, g, c=point_colors, s=scatterSize,
            edgecolors='white', linewidths=0.3, zorder=2)

ax2.set_xlabel('X')
ax2.set_ylabel('g')
ax2.set_title('Projection on y = 0 plane (lines: same y)')

handles = [Patch(color=phase_colors[i], label=f'Phase {ph}')
           for i, ph in enumerate(phases)]
ax2.legend(handles=handles, loc='best')
# ax2.grid(True, alpha=0.3)
plt.tight_layout()
fig2.savefig(f"Gc_iiScan.svg", format="svg")
plt.close(fig2)

# for crack area
CA = np.array(CA)
ca_ii = CA[:, 2]
ca_side = CA[:, 3]
# project on sigma_ii = 0 MPa
fig1 = plt.figure(1, figsize=(8, 6))
ax1 = fig1.add_axes((0.15, 0.1, 0.8, 0.8))
# fig1, ax1 = plt.subplots(figsize=(8, 6))

for xv in np.unique(x):
    m = x == xv
    ys, gs = y[m], ca_side[m]
    order = np.argsort(ys)
    ax1.plot(ys[order], gs[order], color='lightgray',
             lw=0.8, zorder=1)

ax1.scatter(y, ca_side, c=point_colors, s=scatterSize,
            edgecolors='white', linewidths=0.3, zorder=2)

ax1.set_xlabel('Y')
ax1.set_ylabel('CA_side')
ax1.set_title('Projection on x = 0 plane (lines: same x)')

handles = [Patch(color=phase_colors[i], label=f'Phase {ph}')
           for i, ph in enumerate(phases)]
ax1.legend(handles=handles, loc='best')
# ax1.grid(True, alpha=0.3)
plt.tight_layout()
fig1.savefig(f"CA_side_miScan.svg", format="svg")
plt.close(fig1)

# project on sigma_mi = 0 MPa
fig2 = plt.figure(2, figsize=(8, 6))
ax2 = fig2.add_axes((0.15, 0.1, 0.8, 0.8))
# fig2, ax2 = plt.subplots(figsize=(8, 6))

for yv in np.unique(y):
    m = y == yv
    xs, gs = x[m], ca_side[m]
    order = np.argsort(xs)
    ax2.plot(xs[order], gs[order], color='lightgray',
             lw=0.8, zorder=1)

ax2.scatter(x, ca_side, c=point_colors, s=scatterSize,
            edgecolors='white', linewidths=0.3, zorder=2)

ax2.set_xlabel('X')
ax2.set_ylabel('CA_side')
ax2.set_title('Projection on y = 0 plane (lines: same y)')

handles = [Patch(color=phase_colors[i], label=f'Phase {ph}')
           for i, ph in enumerate(phases)]
ax2.legend(handles=handles, loc='best')
# ax2.grid(True, alpha=0.3)
plt.tight_layout()
fig2.savefig(f"CA_side_iiScan.svg", format="svg")
plt.close(fig2)
