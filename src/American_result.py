import numpy as np
import pandas as pd
import time
import pickle
from MC import CRR

with open('results_time_numpy.pkl','rb') as f:
    result=pickle.load(f)
    
with open("results_time_2_numpy.pkl", "rb") as f:
    results = pickle.load(f)



VMC_06_mean=np.array(result.get('price_dict').get(0.6)).mean()
IS_04_mean=np.array(result.get('price_dict').get(0.4)).mean()
VMC_06_se=np.array(result.get('price_dict').get(0.6)).std(ddof=1)/np.sqrt(len(result.get('price_dict').get(0.6)))
IS_04_se=np.array(result.get('price_dict').get(0.4)).std(ddof=1)/np.sqrt(len(result.get('price_dict').get(0.4)))
IS_06_mean=np.array(results.get('price_dict').get(0.6)).mean()
VMC_04_mean=np.array(result.get('price_dict00').get(0.4)).mean()
IS_06_se=np.array(results.get('price_dict').get(0.6)).std(ddof=1)/np.sqrt(len(results.get('price_dict').get(0.6)))
VMC_04_se=np.array(result.get('price_dict00').get(0.4)).std(ddof=1)/np.sqrt(len(result.get('price_dict00').get(0.4)))
IS_04_time=result.get('end_04')
IS_06_time=result.get('end_06')
VMC_04_time=result.get('end_004')
VMC_06_time=results.get('end_06')

# print('IS 0.4 mean',IS_04_mean)
# print('IS 0.6 mean',IS_06_mean)
# print(f'IS 0.4 CI [{round(IS_04_mean-1.96*IS_04_se,5)},{round(IS_04_mean+1.96*IS_04_se,5)}]')
# print(f'IS 0.6 CI [{round(IS_06_mean-1.96*IS_06_se,5)},{round(IS_06_mean+1.96*IS_06_se,5)}]')
# print('VMC 0.4 mean',VMC_04_mean)
# print('VMC 0.6 mean',VMC_06_mean)
# print(f'VMC 0.4 CI [{round(VMC_04_mean-1.96*VMC_04_se,5)},{round(VMC_04_mean+1.96*VMC_04_se,5)}]')
# print(f'VMC 0.6 CI [{round(VMC_06_mean-1.96*VMC_06_se,5)},{round(VMC_06_mean+1.96*VMC_06_se,5)}]')  


S0 = 3896.84
r = 0.040473
div = 0.0
sigma_yearly = 0.2283
T_N = 1.027397
t = 1000
sim = 10_000
experiment = 1
mus=[0,-25.5]
moneyness = np.array([0.6,0.4])



tree=CRR(S0,r,div,sigma_yearly,T_N,t,moneyness)
    
CRR_06=tree[0]
CRR_04=tree[1]

print(CRR,'VMC06m',VMC_06_mean,'IS06m',IS_06_mean,'VMC04m',VMC_04_mean,'IS04m',IS_04_mean)
print('VMC06s',VMC_06_se,'IS06s',IS_06_se,'VMC04m',VMC_04_se,'IS04s',IS_04_se)
print(IS_06_se/VMC_06_se,IS_04_se/VMC_04_se)
print(IS_04_time,VMC_04_time)


import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FormatStrFormatter

# ==========================================
# 1. Confidence intervals
# ==========================================

z = 1.96

means_06 = [VMC_06_mean, IS_06_mean]
errors_06 = [z * VMC_06_se, z * IS_06_se]

means_04 = [VMC_04_mean, IS_04_mean]
errors_04 = [z * VMC_04_se, z * IS_04_se]

widths_06 = [2 * e for e in errors_06]
widths_04 = [2 * e for e in errors_04]

# Computational times
times_06 = [VMC_06_time, IS_06_time]
times_04 = [VMC_04_time, IS_04_time]


# ==========================================
# 2. Figure layout
# ==========================================

fig = plt.figure(figsize=(17, 10))

gs = fig.add_gridspec(
    2, 2,
    height_ratios=[1.5, 1],
    width_ratios=[1, 1],
    hspace=0.40,
    wspace=0.32
)

ax06 = fig.add_subplot(gs[0, 0])

# Broken axis for rho = 0.4
gs04 = gs[0, 1].subgridspec(
    1, 2,
    width_ratios=[1, 1],
    wspace=0.08
)

ax04_left = fig.add_subplot(gs04[0, 0])
ax04_right = fig.add_subplot(gs04[0, 1])

ax_time06 = fig.add_subplot(gs[1, 0])
ax_time04 = fig.add_subplot(gs[1, 1])


# ==========================================
# 3. Function for mean and CI plotting
# ==========================================

def draw_estimate(ax, mean, error, y, width, method):

    # Horizontal confidence interval
    ax.hlines(
        y,
        mean - error,
        mean + error,
        color='C0',
        linewidth=2
    )

    # CI end caps
    ax.vlines(
        [mean - error, mean + error],
        y - 0.045,
        y + 0.045,
        color='C0',
        linewidth=2
    )

    # Vertical tick for mean
    ax.vlines(
        mean,
        y - 0.12,
        y + 0.12,
        color='C0',
        linewidth=3
    )

    # CI width annotation
    ax.annotate(
        f'{method}: CI width = {width:.4g}',
        xy=(mean, y),
        xytext=(0, 20),
        textcoords='offset points',
        ha='center',
        fontsize=9
    )


# ==========================================
# 4. Upper left: rho = 0.6
# ==========================================

y_vmc = 0
y_is = 1

draw_estimate(
    ax06, means_06[0], errors_06[0],
    y_vmc, widths_06[0], 'VMC'
)

draw_estimate(
    ax06, means_06[1], errors_06[1],
    y_is, widths_06[1], 'IS'
)

# CRR benchmark
ax06.axvline(
    CRR_06,
    color='red',
    linestyle='--',
    linewidth=2,
    label='CRR benchmark'
)

ax06.set_yticks([y_vmc, y_is])
ax06.set_yticklabels(['VMC', 'IS'])
ax06.set_ylim(-0.5, 1.5)

# X-axis limits
all_values_06 = [
    means_06[0] - errors_06[0],
    means_06[0] + errors_06[0],
    means_06[1] - errors_06[1],
    means_06[1] + errors_06[1],
    CRR_06
]

xmin, xmax = min(all_values_06), max(all_values_06)
padding = (xmax - xmin) * 0.15

ax06.set_xlim(xmin - padding, xmax + padding)

ax06.set_title(r'Price Estimates ($\rho=0.6$)', fontsize=13)
ax06.set_xlabel('Option Price')
ax06.set_ylabel('Method')
ax06.grid(alpha=0.3)


# ==========================================
# 5. Upper right: rho = 0.4
# Broken x-axis
# ==========================================

# Left side: IS and CRR
draw_estimate(
    ax04_left,
    means_04[1],
    errors_04[1],
    y_is,
    widths_04[1],
    'IS'
)

ax04_left.axvline(
    CRR_04,
    color='red',
    linestyle='--',
    linewidth=2
)

# Right side: VMC
draw_estimate(
    ax04_right,
    means_04[0],
    errors_04[0],
    y_vmc,
    widths_04[0],
    'VMC'
)


# ==========================================
# 6. Set broken-axis limits
# ==========================================

# Left: IS and CRR
left_min = min(
    means_04[1] - errors_04[1],
    CRR_04
)

left_max = max(
    means_04[1] + errors_04[1],
    CRR_04
)

left_padding = max(
    (left_max - left_min) * 0.25,
    abs(means_04[1]) * 0.005
)

ax04_left.set_xlim(
    left_min - left_padding,
    left_max + left_padding
)

# Right: VMC
right_min = means_04[0] - errors_04[0]
right_max = means_04[0] + errors_04[0]

right_padding = max(
    (right_max - right_min) * 0.35,
    abs(means_04[0]) * 0.005
)

ax04_right.set_xlim(
    right_min - right_padding,
    right_max + right_padding
)


# ==========================================
# 7. Format broken-axis plots
# ==========================================

ax04_left.set_yticks([y_is])
ax04_left.set_yticklabels(['IS'])

ax04_right.set_yticks([y_vmc])
ax04_right.set_yticklabels(['VMC'])

ax04_left.set_ylim(-0.5, 1.5)
ax04_right.set_ylim(-0.5, 1.5)

# Hide adjoining spines
ax04_left.spines['right'].set_visible(False)
ax04_right.spines['left'].set_visible(False)

ax04_right.tick_params(
    axis='y',
    left=False,
    labelleft=False
)

# Axis break marks
d = 0.012

kwargs = dict(
    color='black',
    clip_on=False,
    linewidth=1.2
)

ax04_left.plot(
    (1-d, 1+d), (-d, +d),
    transform=ax04_left.transAxes,
    **kwargs
)

ax04_left.plot(
    (1-d, 1+d), (1-d, 1+d),
    transform=ax04_left.transAxes,
    **kwargs
)

ax04_right.plot(
    (-d, +d), (-d, +d),
    transform=ax04_right.transAxes,
    **kwargs
)

ax04_right.plot(
    (-d, +d), (1-d, 1+d),
    transform=ax04_right.transAxes,
    **kwargs
)

# X-axis formatting
ax04_left.set_xlabel('Option Price')
ax04_right.set_xlabel('Option Price')
ax04_left.set_ylabel('Method')

# Reduce number of ticks
ax04_left.xaxis.set_major_locator(
    MaxNLocator(nbins=3)
)

ax04_right.xaxis.set_major_locator(
    MaxNLocator(nbins=3)
)

# Consistent decimal formatting
ax04_left.xaxis.set_major_formatter(
    FormatStrFormatter('%.5f')
)

ax04_right.xaxis.set_major_formatter(
    FormatStrFormatter('%.5f')
)

ax04_left.tick_params(axis='x', labelsize=9)
ax04_right.tick_params(axis='x', labelsize=9)

ax04_left.grid(alpha=0.3)
ax04_right.grid(alpha=0.3)

# Common title
fig.text(
    0.745, 0.94,
    r'Price Estimates ($\rho=0.4$)',
    ha='center',
    fontsize=13
)


# ==========================================
# 8. Common legend
# ==========================================

legend_elements = [

    Line2D(
        [0], [0],
        color='C0',
        marker='|',
        markersize=14,
        markeredgewidth=2.5,
        linestyle='none',
        label='Mean estimate'
    ),

    Line2D(
        [0], [0],
        color='red',
        linestyle='--',
        linewidth=2,
        label='CRR benchmark'
    ),

    Line2D(
        [0], [0],
        color='C0',
        linewidth=2,
        marker='|',
        markersize=9,
        label='95% Confidence Interval'
    )
]

ax06.legend(
    handles=legend_elements,
    loc='best',
    fontsize=9
)


# ==========================================
# 9. Computational time: rho = 0.6
# ==========================================

bars = ax_time06.bar(
    ['VMC', 'IS'],
    times_06,
    width=0.45
)

ax_time06.set_title(
    r'Computational Time ($\rho=0.6$)'
)

ax_time06.set_ylabel('Time (seconds)')
ax_time06.set_xlabel('Method')

ax_time06.set_ylim(
    0, max(times_06) * 1.30
)

ax_time06.grid(axis='y', alpha=0.3)

labels_06 = [
    '250 exp × 100k sim',
    '100 exp × 100k sim'
]

for bar, label, value in zip(bars, labels_06, times_06):

    ax_time06.annotate(
        f'{value:.2f} s\n{label}',
        xy=(
            bar.get_x() + bar.get_width()/2,
            bar.get_height()
        ),
        xytext=(0, 5),
        textcoords='offset points',
        ha='center',
        fontsize=9
    )


# ==========================================
# 10. Computational time: rho = 0.4
# ==========================================

bars = ax_time04.bar(
    ['VMC', 'IS'],
    times_04,
    width=0.45
)

ax_time04.set_title(
    r'Computational Time ($\rho=0.4$)'
)

ax_time04.set_ylabel('Time (seconds)')
ax_time04.set_xlabel('Method')

ax_time04.set_ylim(
    0, max(times_04) * 1.30
)

ax_time04.grid(axis='y', alpha=0.3)

labels_04 = [
    '10k exp × 100k sim',
    '100 exp × 100k sim'
]

for bar, label, value in zip(bars, labels_04, times_04):

    ax_time04.annotate(
        f'{value:.2f} s\n{label}',
        xy=(
            bar.get_x() + bar.get_width()/2,
            bar.get_height()
        ),
        xytext=(0, 5),
        textcoords='offset points',
        ha='center',
        fontsize=9
    )


# ==========================================
# 11. Final formatting
# ==========================================

fig.subplots_adjust(
    left=0.08,
    right=0.95,
    bottom=0.09,
    top=0.92,
    hspace=0.45,
    wspace=0.35
)

plt.show()

# Optional: save high-resolution figure
# fig.savefig('VMC_IS_comparison.png', dpi=300, bbox_inches='tight')


