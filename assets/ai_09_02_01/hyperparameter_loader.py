# -*- coding: utf-8 -*-
#from google.colab import files #Colabで実行するとき。
import sys
import os
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from openpyxl import load_workbook
#from iTransformer import iTransformer  # iTransformerのインポート

###########################################################################
def files_download(output_filename):
    #Colabで実行するとき。
    #files.download(output_filename)# 予測結果ファイルの自動ダウンロード
    #print("files_download");
    print("---")
#----------------------------------------------------------------
# ハイパーパラメータをエクセルファイルから読み込む関数
def load_hyperparameters_from_excel(excel_file, sheet_name):

    df = pd.read_excel(excel_file, sheet_name=sheet_name, header=0, index_col=0)  # ヘッダー付きで読み込み、最初の列をインデックスに設定
    parameters = df.iloc[:, 0].to_dict()  # 最初の列の値を辞書形式で取得
    # エクセルファイルの名前（拡張子含む）を取得
    excel_file_name = os.path.basename(excel_file)

    # 特殊なケースを処理
    for key, value in parameters.items():
        if value == '_@_self_file':
            # '_@_self_file' の場合、実際のエクセルファイル名に置き換える
            parameters[key] = excel_file_name
        elif key == '_@_CurrentProjectFolder' and value == '_@_self_folder':
            # '_@_CurrentProjectFolder' キーで '_@_self_folder' の場合、
            # エクセルファイルが存在するフォルダのパスを設定
            excel_file_abs_path = os.path.abspath(excel_file)
            current_project_folder = os.path.dirname(excel_file_abs_path)
            parameters[key] = current_project_folder

    # '_@_CurrentProjectFolder' キーが存在しない場合のみ追加
    if '_@_CurrentProjectFolder' not in parameters:
        # エクセルファイルの絶対パスを取得
        excel_file_abs_path = os.path.abspath(excel_file)   
        # ファイルがあるフォルダの絶対パスを取得
        current_project_folder = os.path.dirname(excel_file_abs_path)
        # '_@_CurrentProjectFolder' キーを追加
        parameters['_@_CurrentProjectFolder'] = current_project_folder
        print(f"Added current project folder: {current_project_folder}")
    else:
        print(f"Current project folder already defined: {parameters['_@_CurrentProjectFolder']}")    
    #print(f"Parameters loaded from {excel_file}, sheet: {sheet_name}")
    print(f"パラメータを {excel_file} の {sheet_name} シートから読み込みました")
    return parameters

#----------------------------------------------------------------
# ハイパーパラメータをエクセルファイルに保存する関数
def save_hyperparameters_to_excel(excel_file, sheet_name, parameters):
    df = pd.DataFrame([parameters]).transpose()  # データフレームを転置
    #df.columns = ['']  # ヘッダーは空欄に設定
    #df.index.name = ''  # インデックスの名前も空欄に設定
    with pd.ExcelWriter(excel_file, engine='openpyxl', mode='a', if_sheet_exists='replace') as writer:
        df.to_excel(writer, sheet_name=sheet_name)  # ヘッダー付きでエクセルに保存（ヘッダーは空欄）
    print(f"Parameters saved to {excel_file}, sheet: {sheet_name}")

#----------------------------------------------------------------
# (使用廃止)ハイパーパラメータをCSVに保存する関数
def save_parameters(filepath, parameters):
    df = pd.DataFrame([parameters]).transpose()  # データフレームを転置
    df.to_csv(filepath)  # CSVに保存
    print(f"Parameters saved to {filepath}")

#----------------------------------------------------------------
# (使用廃止)ハイパーパラメータをCSVから読み込む関数
def load_parameters(filepath):
    df = pd.read_csv(filepath,  index_col=0)  # 最初の列をインデックスに設定
    parameters = df[1].to_dict()  # 第2列を辞書形式で取得
    print(f"Parameters loaded from {filepath}")
    return parameters

#----------------------------------------------------------------
# (使用廃止)ハイパーパラメータの保存(ファイルの生成)
def save_parametersHardCode():
    parameters = {
        "input_filename": 'all_landmarks_split64_mascle.xlsx',
        "model_save_path": 'trained_model.pth',
        "sequence_length": 64,
        "transformer_dim": 300,
        "transformer_depth": 6,
        "hidden_dim": 128,
        "num_epochs": 100,
        "output_dim": 102,
        "output_filename" : 'all_landmarks_split64_mascle_predictions.xlsx',
        "input_sheet_name": 'Pose_Landmarks_split64',
        "target_sheet_name": 'removed_Target',
        "predicted_sheet_name": 'predicted',
        "learning_rate":0.0001 #出力が全部同じ値になってしまったら小さくするなど工夫
    }

    save_parameters('parameters.csv', parameters)

#利用例
#    loaded_parameters = load_hyperparameters_from_excel(excel_file, sheet_name)# ハイパーパラメータの読み出し
