"""Panda Dataframe and CSV Creation"""

import glob
import os
import pandas as pd
from function_telegram_bot import telegram_bot_file
from function_telegram_bot import telegram_bot_image

# <<<<<<<<<<<<< ORIGINAL >>>>>>>>>>>>>>>>>>>

# def panda_csv(panda_log, logpath, file_name="coccobello", print_dataframe=True, send_dataframe=True, print_dataimage=False, send_dataimage=True, validation_flag=1):
#     "create a CSV file from pandas dataframe"

#     file_path = logpath + "/%s" %(file_name) #creates a path to record results
#     panda_log_float = panda_log.astype(float)
#     panda_log.to_csv(file_path + ".csv", index=None)

#     # printing all data in figures
#     panda_log_lr = panda_log_float.plot(y='lr', figsize=(30, 30), grid=True, fontsize=50, linewidth=5, legend=False)
#     panda_log_acc_train = panda_log_float.plot(y='acc_train', figsize=(30, 30), grid=True, fontsize=50, linewidth=5, legend=False)
#     if validation_flag: panda_log_acc_val = panda_log_float.interpolate(method='linear').plot(y='acc_val', figsize=(30, 30), grid=True, fontsize=50, linewidth=5, legend=False) #interpolation to pass the NaN problem if the validation frequency is not 1
#     panda_log_loss_train = panda_log_float.plot(y='loss_train', figsize=(30, 30), grid=True, fontsize=50, linewidth=5, legend=False)
#     if validation_flag: panda_log_loss_val = panda_log_float.interpolate(method='linear').plot(y='loss_val', figsize=(30, 30), grid=True, fontsize=50, linewidth=5, legend=False) #interpolation to pass the NaN problem if the validation frequency is not 1

#     # saving all figures
#     panda_log_lr.get_figure().savefig(file_path + "_lr.png")
#     panda_log_acc_train.get_figure().savefig(file_path + "_acc_train.png")
#     if validation_flag: panda_log_acc_val.get_figure().savefig(file_path + "_acc_val.png")
#     panda_log_loss_train.get_figure().savefig(file_path + "_loss_train.png")
#     if validation_flag: panda_log_loss_val.get_figure().savefig(file_path + "_loss_val.png")

#     # shows all figures
#     if print_dataimage == True:
#         panda_log_lr.figure.show()
#         panda_log_acc_train.figure.show()
#         if validation_flag: panda_log_acc_val.figure.show()
#         panda_log_loss_train.figure.show()
#         if validation_flag: panda_log_loss_val.figure.show()

#     # sends all figures to telegram bot
#     if send_dataimage == True:
#         telegram_bot_image(file_path + "_lr.png", "learning rate")
#         telegram_bot_image(file_path + "_acc_train.png", "accuracy train")
#         if validation_flag: telegram_bot_image(file_path + "_acc_val.png", "accuracy validation")
#         telegram_bot_image(file_path + "_loss_train.png", "loss train")
#         if validation_flag: telegram_bot_image(file_path + "_loss_val.png", "loss validation")

#     if print_dataframe == True: #prints the dataframe
#         print(panda_log)
#     if send_dataframe == True: #sends dataframe to telegram
#         telegram_bot_file(file_path+ ".csv")

#     return panda_log.to_csv(file_path + ".csv", index=None)

#<<<<<<<<<<<<<<< UPDATED 29/05/2025 >>>>>>>>>>>>>>>>>>>

# import os
# import pandas as pd
# import matplotlib.pyplot as plt
# from function_telegram_bot import telegram_bot_file, telegram_bot_image

# def panda_csv(
#     panda_log,
#     logpath,
#     file_name="experiment",
#     print_dataframe=True,
#     send_dataframe=True,
#     print_dataimage=False,
#     send_dataimage=True,
#     validation_flag=1,
#     confusion_matrix=None,
#     norm_mean=None,
#     norm_std=None,
#     experiment_params=None,
#     error_samples=None
# ):
#     """
#     Create a CSV file from pandas dataframe, auto-plot results,
#     and optionally log confusion matrix, normalization, and params.
#     """
#     # Ensure output directory exists
#     os.makedirs(os.path.dirname(logpath), exist_ok=True)
#     file_path = os.path.join(logpath, file_name)
#     panda_log_float = panda_log.astype(float)

#     # --- Save Main DataFrame ---
#     panda_log.to_csv(file_path + ".csv", index=False)

#     # --- Save confusion matrix if available ---
#     if confusion_matrix is not None:
#         cm_df = pd.DataFrame(confusion_matrix)
#         cm_csv = file_path + "_confusion_matrix.csv"
#         cm_df.to_csv(cm_csv, index=False)
#         if send_dataframe:
#             telegram_bot_file(cm_csv)

#     # --- Save error samples if provided (list of dicts) ---
#     if error_samples is not None:
#         errors_df = pd.DataFrame(error_samples)
#         errors_csv = file_path + "_error_samples.csv"
#         errors_df.to_csv(errors_csv, index=False)
#         if send_dataframe:
#             telegram_bot_file(errors_csv)

#     # --- Save experiment params/norm info if provided ---
#     param_info = {}
#     if experiment_params is not None:
#         param_info.update(experiment_params)
#     if norm_mean is not None:
#         param_info["norm_mean"] = norm_mean
#     if norm_std is not None:
#         param_info["norm_std"] = norm_std
#     if param_info:
#         with open(file_path + "_params.txt", "w") as f:
#             for k, v in param_info.items():
#                 f.write(f"{k}: {v}\n")
#         if send_dataframe:
#             telegram_bot_file(file_path + "_params.txt")

#     # --- Plotting and saving figures ---
#     try:
#         # Learning Rate
#         if "lr" in panda_log.columns:
#             fig_lr = panda_log_float.plot(y="lr", title="Learning Rate", grid=True).get_figure()
#             fig_lr.savefig(file_path + "_lr.png")
#             if print_dataimage: plt.show()
#             if send_dataimage: telegram_bot_image(file_path + "_lr.png", "learning rate")
#             plt.close(fig_lr)
#         # Accuracy Train/Val
#         if "acc_train" in panda_log.columns:
#             fig_acc_train = panda_log_float.plot(y="acc_train", title="Accuracy Train", grid=True).get_figure()
#             fig_acc_train.savefig(file_path + "_acc_train.png")
#             if print_dataimage: plt.show()
#             if send_dataimage: telegram_bot_image(file_path + "_acc_train.png", "accuracy train")
#             plt.close(fig_acc_train)
#         if validation_flag and "acc_val" in panda_log.columns:
#             fig_acc_val = panda_log_float.interpolate(method='linear').plot(y="acc_val", title="Accuracy Validation", grid=True).get_figure()
#             fig_acc_val.savefig(file_path + "_acc_val.png")
#             if print_dataimage: plt.show()
#             if send_dataimage: telegram_bot_image(file_path + "_acc_val.png", "accuracy validation")
#             plt.close(fig_acc_val)
#         # Loss Train/Val
#         if "loss_train" in panda_log.columns:
#             fig_loss_train = panda_log_float.plot(y="loss_train", title="Loss Train", grid=True).get_figure()
#             fig_loss_train.savefig(file_path + "_loss_train.png")
#             if print_dataimage: plt.show()
#             if send_dataimage: telegram_bot_image(file_path + "_loss_train.png", "loss train")
#             plt.close(fig_loss_train)
#         if validation_flag and "loss_val" in panda_log.columns:
#             fig_loss_val = panda_log_float.interpolate(method='linear').plot(y="loss_val", title="Loss Validation", grid=True).get_figure()
#             fig_loss_val.savefig(file_path + "_loss_val.png")
#             if print_dataimage: plt.show()
#             if send_dataimage: telegram_bot_image(file_path + "_loss_val.png", "loss validation")
#             plt.close(fig_loss_val)
#     except Exception as e:
#         print(f"[panda_csv] Warning: Could not generate/save some plots: {e}")

#     # --- Print DataFrame in notebook ---
#     if print_dataframe:
#         print(panda_log)
#     # --- Send DataFrame CSV to telegram bot ---
#     if send_dataframe:
#         try:
#             telegram_bot_file(file_path + ".csv")
#         except Exception as e:
#             print(f"[panda_csv] Could not send log CSV: {e}")

#     return file_path + ".csv"


#<<<<<<<<<<<<<<<<<<<<< UPDATED 19:20 PM 30/05/2025 >>>>>>>>>>>>>>>>>>>>

import os
import pandas as pd
import matplotlib.pyplot as plt
from function_telegram_bot import telegram_bot_file, telegram_bot_image

def panda_csv(
    panda_log, logpath, file_name="experiment", print_dataframe=True,
    send_dataframe=True, print_dataimage=False, send_dataimage=True, validation_flag=1,
    confusion_matrix=None, norm_mean=None, norm_std=None, experiment_params=None, error_samples=None):
    os.makedirs(os.path.dirname(logpath), exist_ok=True)
    file_path = os.path.join(logpath, file_name)
    # Ensure spike logging in CSV if present
    if "spikes_train" not in panda_log.columns and "spikes_val" not in panda_log.columns:
        if "spikes_train" in panda_log: pass
        else: pass  # Already handled in main script loop
    panda_log.to_csv(file_path + ".csv", index=False)
    # Save confusion matrix
    if confusion_matrix is not None:
        pd.DataFrame(confusion_matrix).to_csv(file_path + "_confusion_matrix.csv", index=False)
        if send_dataframe: telegram_bot_file(file_path + "_confusion_matrix.csv")
    # Save errors
    if error_samples is not None:
        pd.DataFrame(error_samples).to_csv(file_path + "_error_samples.csv", index=False)
        if send_dataframe: telegram_bot_file(file_path + "_error_samples.csv")
    # Experiment params and normalization info
    param_info = {}
    if experiment_params: param_info.update(experiment_params)
    if norm_mean: param_info["norm_mean"] = norm_mean
    if norm_std: param_info["norm_std"] = norm_std
    if param_info:
        with open(file_path + "_params.txt", "w") as f:
            for k, v in param_info.items():
                f.write(f"{k}: {v}\n")
        if send_dataframe: telegram_bot_file(file_path + "_params.txt")
    # Plots
    try:
        if "lr" in panda_log.columns:
            fig = panda_log.plot(y="lr", title="Learning Rate", grid=True).get_figure()
            fig.savefig(file_path + "_lr.png")
            if send_dataimage: telegram_bot_image(file_path + "_lr.png", "learning rate")
            plt.close(fig)
        if "acc_train" in panda_log.columns:
            fig = panda_log.plot(y="acc_train", title="Accuracy Train", grid=True).get_figure()
            fig.savefig(file_path + "_acc_train.png")
            if send_dataimage: telegram_bot_image(file_path + "_acc_train.png", "accuracy train")
            plt.close(fig)
        if validation_flag and "acc_val" in panda_log.columns:
            fig = panda_log.interpolate(method='linear').plot(y="acc_val", title="Accuracy Validation", grid=True).get_figure()
            fig.savefig(file_path + "_acc_val.png")
            if send_dataimage: telegram_bot_image(file_path + "_acc_val.png", "accuracy validation")
            plt.close(fig)
        if "loss_train" in panda_log.columns:
            fig = panda_log.plot(y="loss_train", title="Loss Train", grid=True).get_figure()
            fig.savefig(file_path + "_loss_train.png")
            if send_dataimage: telegram_bot_image(file_path + "_loss_train.png", "loss train")
            plt.close(fig)
        if validation_flag and "loss_val" in panda_log.columns:
            fig = panda_log.interpolate(method='linear').plot(y="loss_val", title="Loss Validation", grid=True).get_figure()
            fig.savefig(file_path + "_loss_val.png")
            if send_dataimage: telegram_bot_image(file_path + "_loss_val.png", "loss validation")
            plt.close(fig)
    except Exception as e:
        print(f"[panda_csv] Warning: Could not plot: {e}")
    if print_dataframe: print(panda_log)
    if send_dataframe:
        try: telegram_bot_file(file_path + ".csv")
        except Exception as e: print(f"[panda_csv] Could not send log CSV: {e}")
    return file_path + ".csv"