import os
import matplotlib.pyplot as plt
import numpy as np

import matplotlib.pyplot as plt
import os

def plot_xy_from_log(
    df,
    x="test_time",
    y="acc_val",
    groupby_cols=("model", "dataset"),
    hue=None,
    secondary_y=None,
    annotate_col=None,
    xlabel=None,
    ylabel=None,
    y2label=None,
    title=None,
    outdir="/content/drive/My Drive/Colab/E2N2/outputs",
    file_prefix="plot",
    style="o-"
):
    """
    Plots x vs y (and optional secondary_y) from experiment log DataFrame,
    grouped by groupby_cols (default: (model, dataset)).
    """
    os.makedirs(outdir, exist_ok=True)
    grouped = df.groupby(list(groupby_cols))
    for keys, group in grouped:
        plt.figure()
        label_main = None
        if hue is not None:
            hues = group[hue].unique()
            for h in hues:
                sub = group[group[hue]==h]
                plt.plot(sub[x], sub[y], style, label=f"{hue}={h}")
                if annotate_col:
                    for idx, row in sub.iterrows():
                        plt.annotate(str(row[annotate_col]), (row[x], row[y]), fontsize=8, alpha=0.7)
        else:
            plt.plot(group[x], group[y], style, label=label_main)
            plt.scatter(group[x], group[y], color='b')
            if annotate_col:
                for idx, row in group.iterrows():
                    plt.annotate(str(row[annotate_col]), (row[x], row[y]), fontsize=8, alpha=0.7)
        if secondary_y is not None:
            ax1 = plt.gca()
            ax2 = ax1.twinx()
            ax2.plot(group[x], group[secondary_y], "rs--", label=y2label or secondary_y)
            ax2.set_ylabel(y2label or secondary_y)
            ax2.legend(loc="upper right")
        plt.xlabel(xlabel or x)
        plt.ylabel(ylabel or y)
        # Title based on group
        if title:
            plt.title(title)
        else:
            plt.title(" vs ".join([str(y), str(x)]) + " | " + ", ".join([f"{col}={val}" for col, val in zip(groupby_cols, keys)]))
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.4)
        fname = f"{file_prefix}_{'_'.join(str(val) for val in keys)}.png"
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, fname))
        plt.close()
    print(f"✅ Plots saved in {outdir}")



# def plot_accuracy_vs_epoch(master_log, models, datasets, outdir="/content/drive/My Drive/Colab/E2N2/outputs"):
#     os.makedirs(outdir, exist_ok=True)
#     for dataset in datasets:
#         plt.figure()
#         for model in models:
#             data = master_log[(master_log['model'] == model) & (master_log['dataset'] == dataset)]
#             if data.empty: continue
#             plt.plot(data['epoch'], data['acc_train'], marker='o', label=f"{model} train")
#             plt.plot(data['epoch'], data['acc_val'], marker='x', label=f"{model} val")
#         plt.title(f"Accuracy vs Epoch [{dataset}]")
#         plt.xlabel("Epoch")
#         plt.ylabel("Accuracy (%)")
#         plt.legend()
#         plt.grid(True)
#         plt.savefig(os.path.join(outdir, f"accuracy_vs_epoch_{dataset}.png"), bbox_inches='tight')
#         plt.close()

# def plot_loss_vs_epoch(master_log, models, datasets, outdir="/content/drive/My Drive/Colab/E2N2/outputs"):
#     os.makedirs(outdir, exist_ok=True)
#     for dataset in datasets:
#         plt.figure()
#         for model in models:
#             data = master_log[(master_log['model'] == model) & (master_log['dataset'] == dataset)]
#             if data.empty: continue
#             plt.plot(data['epoch'], data['loss_train'], marker='o', label=f"{model} train")
#             plt.plot(data['epoch'], data['loss_val'], marker='x', label=f"{model} val")
#         plt.title(f"Loss vs Epoch [{dataset}]")
#         plt.xlabel("Epoch")
#         plt.ylabel("Loss")
#         plt.legend()
#         plt.grid(True)
#         plt.savefig(os.path.join(outdir, f"loss_vs_epoch_{dataset}.png"), bbox_inches='tight')
#         plt.close()

# def plot_acc_and_spikes_vs_T(master_log, models, datasets, outdir="/content/drive/My Drive/Colab/E2N2/outputs"):
#     os.makedirs(outdir, exist_ok=True)
#     for dataset in datasets:
#         plt.figure(figsize=(7,4))
#         for model in models:
#             data = master_log[(master_log['model'] == model) & (master_log['dataset'] == dataset)]
#             if data.empty: continue
#             # Get val accuracy/spikes as function of T (time steps)
#             grouped = data.groupby('T').mean(numeric_only=True)
#             color = None
#             ax1 = plt.gca()
#             l1 = ax1.plot(grouped.index, grouped['acc_val'], marker='o', label=f"{model} val acc")
#             color = l1[0].get_color()
#             ax2 = ax1.twinx()
#             l2 = ax2.plot(grouped.index, grouped['spikes_val'], marker='s', linestyle='--', color=color, label=f"{model} spikes")
#             # Handle legends
#             ax1.set_xlabel("Time Steps (T)")
#             ax1.set_ylabel("Accuracy (%)")
#             ax2.set_ylabel("Spike Count")
#             plt.title(f"Accuracy & Spikes vs T [{model}, {dataset}]")
#             lines = l1 + l2
#             labels = [line.get_label() for line in lines]
#             plt.legend(lines, labels, loc="center right")
#             plt.savefig(os.path.join(outdir, f"acc_spikes_vs_T_{model}_{dataset}.png"), bbox_inches='tight')
#             plt.close()

# def plot_acc_vs_time(master_log, models, datasets, outdir="/content/drive/My Drive/Colab/E2N2/outputs"):
#     os.makedirs(outdir, exist_ok=True)
#     for dataset in datasets:
#         plt.figure()
#         for model in models:
#             data = master_log[(master_log['model'] == model) & (master_log['dataset'] == dataset)]
#             if data.empty: continue
#             plt.plot(data['test_time'], data['acc_val'], marker='o', label=f"{model}")
#         plt.title(f"Accuracy vs Test Time [{dataset}]")
#         plt.xlabel("Test Time (s)")
#         plt.ylabel("Validation Accuracy (%)")
#         plt.legend()
#         plt.grid(True)
#         plt.savefig(os.path.join(outdir, f"accuracy_vs_time_{'_'.join(models)}_{dataset}.png"), bbox_inches='tight')
#         plt.close()

# def plot_acc_spikes_time_vs_model(master_log, models, datasets, outdir="/content/drive/My Drive/Colab/E2N2/outputs"):
#     os.makedirs(outdir, exist_ok=True)
#     for dataset in datasets:
#         for metric in ['acc_val', 'spikes_val', 'test_time']:
#             plt.figure()
#             for model in models:
#                 data = master_log[(master_log['model'] == model) & (master_log['dataset'] == dataset)]
#                 if data.empty: continue
#                 grouped = data.groupby('T').mean(numeric_only=True)
#                 plt.plot(grouped.index, grouped[metric], marker='o', label=f"{model}")
#             plt.title(f"{metric.replace('_',' ').title()} vs T [{dataset}]")
#             plt.xlabel("Time Steps (T)")
#             ylabel = "Accuracy (%)" if "acc" in metric else ("Spikes" if "spikes" in metric else "Test Time (s)")
#             plt.ylabel(ylabel)
#             plt.legend()
#             plt.grid(True)
#             plt.savefig(os.path.join(outdir, f"{metric}_vs_T_{'_'.join(models)}_{dataset}.png"), bbox_inches='tight')
#             plt.close()