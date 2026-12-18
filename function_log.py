"""Log Directory"""

from google.colab import drive
import shutil
import os
from datetime import datetime
from function_telegram_bot import telegram_bot_text

# <<<<<<<<<<<<< ORIGINAL >>>>>>>>>>>>>>>

# def log_directory(logdir=0, logname="coccobello"):
#    "save the log of the training"
#    #path = "logs/log_example"
#    path = "/content/drive/MyDrive/Colab/E2N2/logs/"
#    if logdir == -1: #for deleting existing log files
#       if os.path.exists(path) and os.path.isdir(path): #to verify if the folder exists and it is a directory or not
#          shutil.rmtree(path) #permanently removes past files
#    elif logdir == 0: #for using a temporary log file
#       return path
#    elif logdir == 1: #for using a scheduled log file
#       return "logs/log_%s___" %(logname) + datetime.now().strftime("%Y%m%d_%H%M%S")

# def log_zip(logpath, file_name="coccobello"):
#    "create results zips"
#    shutil.make_archive(logpath, 'zip', logpath) #creates zip for results


# <<<<<<<<<<< UPDATED 08:57 AM 29/05/2025 >>>>>>>>>>>>>>>>

import os
import datetime

def log_directory(logdir_flag=1, logname="experiment"):
    base_dir = "/content/drive/My Drive/Colab/E2N2/logs"
    os.makedirs(base_dir, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = f"{base_dir}/{logname}_{timestamp}" if logdir_flag else f"{base_dir}/{logname}"
    os.makedirs(log_dir, exist_ok=True)
    return log_dir