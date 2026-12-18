
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D



BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

folder = os.path.join(BASE_DIR, 'Monte_Carlo_Results')

VMC_price = np.load(os.path.join(folder, 'VMC_price.npy'))
IS_price = np.load(os.path.join(folder, 'IS_price.npy'))
IS_SE = np.load(os.path.join(folder, 'IS_SE.npy'))
VMC_SE = np.load(os.path.join(folder, 'VMC_SE.npy'))
BS_price = np.load(os.path.join(folder, 'BS_price.npy'))

end_IS = np.load(os.path.join(folder, 'end_IS.npy'))
end_VMC = np.load(os.path.join(folder, 'end_VMC.npy'))


# confidence intervals


IS_lower = IS_price - 1.96 * IS_SE
IS_upper = IS_price + 1.96 * IS_SE

VMC_lower = VMC_price - 1.96 * VMC_SE
VMC_upper = VMC_price + 1.96 * VMC_SE

moneyness = np.array([1, 1.2, 1.4, 1.6, 1.8])





fig, axes = plt.subplots(3, 2, figsize=(15, 11))
axes = axes.flatten()

# Plot confidence intervals


for j in range(5):

    ax = axes[j]

    # VMC confidence interval
    rect_vmc = Rectangle(
        (VMC_lower[j], 0),
        VMC_upper[j] - VMC_lower[j],
        0.5,
        facecolor='red',
        edgecolor='black',
        alpha=0.4
    )

    # IS confidence interval
    rect_is = Rectangle(
        (IS_lower[j], 0.75),
        IS_upper[j] - IS_lower[j],
        0.5,
        facecolor='cyan',
        edgecolor='black',
        alpha=0.4
    )

    ax.add_patch(rect_vmc)
    ax.add_patch(rect_is)

    # Mean estimates
    ax.scatter(
        VMC_price[j], 0.25,
        color='darkred',
        zorder=3
    )

    ax.scatter(
        IS_price[j], 1,
        color='blue',
        zorder=3
    )

    # Black-Scholes benchmark
    ax.axvline(
        x=BS_price[j],
        color='black',
        linestyle=':',
        linewidth=2
    )

    # Individual x-axis limits
    xmin = min(VMC_lower[j], IS_lower[j])
    xmax = max(VMC_upper[j], IS_upper[j])

    padding = 0.05 * (xmax - xmin)

    ax.set_xlim(xmin - padding, xmax + padding)

    ax.set_ylim(-0.25, 1.75)
    ax.set_yticks([])
    ax.set_xlabel('Option price')
    ax.set_title(f'Moneyness {moneyness[j]}')
    ax.grid(axis='x', alpha=0.2)

# =====================================
# 5. Legend inside first subplot
# =====================================

legend_items = [
    Patch(
        facecolor='red',
        edgecolor='black',
        alpha=0.4,
        label='VMC 95% CI'
    ),
    Patch(
        facecolor='cyan',
        edgecolor='black',
        alpha=0.4,
        label='IS 95% CI'
    ),
    Line2D(
        [0], [0],
        color='black',
        linestyle=':',
        linewidth=2,
        label='Black-Scholes'
    ),
    Line2D(
        [0], [0],
        marker='o',
        color='darkred',
        linestyle='None',
        label='VMC mean'
    ),
    Line2D(
        [0], [0],
        marker='o',
        color='blue',
        linestyle='None',
        label='IS mean'
    )
]

axes[0].legend(
    handles=legend_items,
    loc='upper right',
    fontsize=8,
    frameon=True
)

# =====================================
# 6. Runtime comparison in bottom-right
# =====================================

ax_time = axes[5]

# Average runtime if arrays contain multiple runs
time_vmc = float(np.asarray(end_VMC).mean())
time_is = float(np.asarray(end_IS).mean())

times = [time_vmc, time_is]

bars = ax_time.bar(
    ['VMC', 'IS'],
    times,
    color=['red', 'cyan'],
    edgecolor='black',
    alpha=0.5,
    width=0.55
)

ax_time.set_title('Execution Time Comparison')
ax_time.set_ylabel('Time (seconds)')
ax_time.grid(axis='y', alpha=0.3)

# Display runtime values above bars
for bar in bars:

    height = bar.get_height()

    ax_time.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f'{height:.3f} s',
        ha='center',
        va='bottom'
    )

# =====================================
# 7. Final formatting
# =====================================

fig.suptitle(
    '95% Confidence Intervals: IS vs VMC vs Black-Scholes',
    fontsize=15
)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()

plt.savefig(
    "../results/results.png",
    dpi=300,
    bbox_inches="tight"
)