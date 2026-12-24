import pandas as pd
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
import random
import os
from openpyxl import load_workbook

##########################################################################
# 乱数シードを設定する関数
def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

##########################################################################
# ファイル一覧を読み込み、各ファイル名とシート名(inputシートとtargetシート)のリストを返す関数
def load_file_list(list_file_name, list_sheet_name, file_col, input_col, target_col=None):
    try:
        # Excelファイルが存在するか確認
        if not os.path.exists(list_file_name):
            raise FileNotFoundError(f"File not found: {list_file_name}")
        
        # シートが存在するか確認
        wb = load_workbook(list_file_name, read_only=True)
        if list_sheet_name not in wb.sheetnames:
            raise ValueError(f"Sheet '{list_sheet_name}' not found in file '{list_file_name}'")
        
        # データフレームの読み込み
        df = pd.read_excel(list_file_name, sheet_name=list_sheet_name)
        
        # 列名とデータを表示
        print(f"Columns in the file: {df.columns.tolist()}")
        print(f"First few rows of the data:\n{df.head()}")

        # 必要な列が存在するか確認
        required_columns = [file_col, input_col]
        if target_col is not None:
            required_columns.append(target_col)
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"Missing columns: {', '.join(missing_columns)}")
        
        # 欠損値がある行を削除
        df = df.dropna(subset=required_columns)
        
        # ファイル情報のリストを作成
        file_list = []
        for _, row in df.iterrows():
            file_info = {
                'file': row[file_col],            # ファイル名
                'input_column': row[input_col]    # 入力データのシート名
            }
            if target_col is not None:
                file_info['target_column'] = row[target_col]  # あればターゲットデータのシート名
            file_list.append(file_info)
        
        return file_list

    except FileNotFoundError as e:
        print(f"Error: The file {list_file_name} was not found.")
        raise e
    except ValueError as e:
        print(f"Error: {str(e)}")
        raise e
    except Exception as e:
        print(f"Error reading {list_file_name}: {e}")
        raise e
    
##########################################################################
def load_file_list_one(file_name, input_sheet_name,target_sheet_name=None):
    # ファイル情報のリストと同じ形式のデータを作成(1行だけのリストを作成)
    file_list = []
    file_info = {
        'file': file_name,            # ファイル名
        'input_column': input_sheet_name    # 入力データのシート名
    }
    if target_sheet_name is not None:
        file_info['target_column'] = target_sheet_name  # あればターゲットデータのシート名
    file_list.append(file_info)
    
    return file_list

##########################################################################
def load_file_or_file_list(params, is_training=True):
    """
    パラメータに応じてファイルリストまたは単一ファイルの情報を返す関数
    
    Parameters:
    params (dict): 設定パラメータ辞書
    is_training (bool): 学習モードか予測モードかを指定
    
    Returns:
    list: ファイル情報のリスト
    """
    try:
        if is_training:
            # 学習データの読み込み
            if 'train_input_filelist_filename' in params and params['train_input_filelist_filename']:
                # 大規模データモード: ファイルリストから読み込み
                return load_file_list(
                    params['train_input_filelist_filename'],
                    params['train_input_filelist_sheet_name'],
                    params['file_column_name'],
                    params['input_sheet_column_name'],
                    params.get('target_sheet_column_name')
                )
            else:
                # 中小規模データモード: 単一ファイルから読み込み
                return load_file_list_one(
                    params['train_input_filename'],
                    params['train_input_sheet_name'],
                    params.get('train_target_sheet_name')
                )
        else:
            # 予測データの読み込み
            if 'prediction_input_filelist_filename' in params and params['prediction_input_filelist_filename']:
                # 大規模データモード: ファイルリストから読み込み
                return load_file_list(
                    params['prediction_input_filelist_filename'],
                    params['prediction_input_filelist_sheet_name'],
                    params['file_column_name'],
                    params['input_sheet_column_name'],
                    params.get('target_sheet_column_name')
                )
            else:
                # 中小規模データモード: 単一ファイルから読み込み
                return load_file_list_one(
                    params['prediction_input_filename'],
                    params['prediction_input_sheet_name'],
                    params.get('prediction_target_sheet_name')
                )
    except Exception as e:
        print(f"Error in load_file_or_file_list: {str(e)}")
        raise

##########################################################################
def load_data_from_parameters(parameters, is_training=True):
    """
    パラメータ辞書からデータを読み込むラッパー関数
    
    Args:
        parameters (dict): 設定パラメータを含む辞書
        is_training (bool): 学習モードかどうか。デフォルトはTrue
        
    Returns:
        tuple: (input_tensor, target_tensor)のタプル
    """
    # ファイルリストの取得
    file_list = load_file_or_file_list(parameters, is_training)
    print(f"ファイルリスト: {file_list}")
    
    # パラメータから値を取得
    sequence_length = int(parameters.get('image_height', parameters.get('sequence_length', 64)))
    color_channels = int(parameters.get('input_channels', 0))
    target_offset = int(parameters.get('target_offset', -1))
    mode = int(parameters.get('input_data_type', 1))
    
    # データの読み込み
    return load_all_files_from_list(
        file_list=file_list,
        sequence_length=sequence_length,
        color_channels=color_channels,
        target_offset=target_offset,
        mode=mode,
        input_cols_to_skip_left=int(parameters.get("input_cols_skip_left", 0)),
        input_cols_to_skip_right=int(parameters.get("input_cols_skip_right", 0)),
        input_rows_to_skip_top=int(parameters.get("input_rows_skip_top", 0)),
        input_rows_to_extract=int(parameters.get("input_rows_to_extract", -1)),
        target_cols_to_skip_left=int(parameters.get("target_cols_skip_left", 0)),
        target_cols_to_skip_right=int(parameters.get("target_cols_skip_right", 0)),
        target_rows_to_skip_top=int(parameters.get("target_rows_skip_top", 0)),
        target_rows_to_extract=int(parameters.get("target_rows_to_extract", -1))
    )
##########################################################################
# データを抽出する関数（不要な列や行を削除する関数）
def extract_data(input_filename, input_sheet_name, cols_to_skip_left, cols_to_skip_right, rows_to_skip_top, rows_to_extract):
    try:
        if not os.path.exists(input_filename):
            raise FileNotFoundError(f"File not found: {input_filename}")
        
        wb = load_workbook(input_filename, read_only=True)
        if input_sheet_name not in wb.sheetnames:
            raise ValueError(f"Sheet '{input_sheet_name}' not found in file '{input_filename}'")
        
        # df_input = pd.read_excel(input_filename, sheet_name=input_sheet_name)
        df_input = pd.read_excel(input_filename, sheet_name=input_sheet_name, header=None, index_col=None)#使用。Excelファイルからヘッダーとインデックスなしでデータを読み込む。
        # 列と行の削除処理
        if cols_to_skip_right > 0:
            df_reduced = df_input.iloc[:, cols_to_skip_left:len(df_input.columns) - cols_to_skip_right]
        else:
            df_reduced = df_input.iloc[:, cols_to_skip_left:]

        if rows_to_extract < 0:
            final_df = df_reduced.iloc[rows_to_skip_top:]
        else:
            final_df = df_reduced.iloc[rows_to_skip_top:rows_to_skip_top + rows_to_extract]

        return final_df
    except Exception as e:
        print(f"Error extracting data from {input_filename}: {e}")
        raise e

##########################################################################
# ファイルから入力とターゲットデータを読み込む関数
def load_excel_file(file_name, input_sheet_name, target_sheet_name,
                    input_cols_to_skip_left, input_cols_to_skip_right, input_rows_to_skip_top, input_rows_to_extract,
                    target_cols_to_skip_left, target_cols_to_skip_right, target_rows_to_skip_top, target_rows_to_extract):
    try:
        input_data = extract_data(file_name, input_sheet_name, input_cols_to_skip_left, input_cols_to_skip_right, input_rows_to_skip_top, input_rows_to_extract)
        target_data = extract_data(file_name, target_sheet_name, target_cols_to_skip_left, target_cols_to_skip_right, target_rows_to_skip_top, target_rows_to_extract)

        #if input_data.shape[0] != target_data.shape[0]:
        #    min_length = min(input_data.shape[0], target_data.shape[0])
        #    print(f"Warning: Input data and target data have different lengths. Using the smaller length {min_length}.")
        #    input_data = input_data[:min_length]
        #    target_data = target_data[:min_length]

        return input_data.values, target_data.values

    except Exception as e:
        print(f"Error reading {file_name}: {e}")
        raise e

##########################################################################
# シーケンスを作成する親関数。モードによって３種類のデータを生成できる
def create_data(input_data, target_data, sequence_length, color_channels, target_offset, mode):
    """
    現在仕様維持版（エラー回避）
    """
    if mode == 0:
        return input_data, target_data
    elif mode == 1:
        return create_3d_data(input_data, sequence_length, color_channels), target_data
    elif mode == 2:
        # 入力シーケンス作成
        input_sequences = create_sequences(input_data, sequence_length)
        num_sequences = input_sequences.shape[0]
        
        # ターゲット作成（現在仕様維持）
        if target_offset < 0:
            # 負：各シーケンスの最終日を予測
            target_start = sequence_length - 1
            max_targets = len(target_data) - target_start
        else:
            # 正：指定インデックスから
            target_start = target_offset
            max_targets = len(target_data) - target_start
        
        # 利用可能な最大シーケンス数
        actual_sequences = min(num_sequences, max_targets)
        
        if actual_sequences <= 0:
            raise ValueError(f"利用可能なシーケンスがありません。target_offset: {target_offset}")
        
        # サイズ調整
        input_sequences = input_sequences[:actual_sequences]
        target_sequences = target_data[target_start:target_start + actual_sequences]
        
        return input_sequences, target_sequences
##########################################################################
# 3次元データ（batch,y,x）を生成する関数.画像群などbach個のXYデータ
def create_3d_data(input_data, Y_size, color_channels, channel_mode=0):
    """
    3次元データ（画像データ）を生成する関数
    
    Args:
        input_data (np.ndarray): 入力データ配列 (num_samples, num_features)
        Y_size (int): 画像の高さ（Y方向のサイズ）
        color_channels (int): カラーチャンネル数（0または1:モノクロ、3:RGB）
        channel_mode (int): チャンネル次元の位置
            0: (batch_size, channels, height, width) - PyTorch CNN向け
            1: (batch_size, height, width) - 一般的な画像形式向け
    """
    num_samples, num_features = input_data.shape
    actual_channels = 1 if color_channels <= 0 else color_channels
    X_size = num_features // actual_channels
    batch_size = num_samples // Y_size
    
    # チャンネルモードに応じてデータ形状を設定
    if channel_mode == 0:  # (batch, channels, height, width)
        sequences = np.zeros((batch_size, actual_channels, Y_size, X_size))
    else:  # (batch, height, width)
        sequences = np.zeros((batch_size, Y_size, X_size))
    
    for i in range(batch_size):
        start = i * Y_size
        end = (i + 1) * Y_size
        image_data = input_data[start:end, :]
        
        if color_channels <= 0:  # モノクロ画像
            if channel_mode == 0:
                sequences[i, 0] = image_data  # (batch, channels, height, width)形式
            else:
                sequences[i] = image_data  # (batch, height, width)形式
        else:  # カラー画像
            for c in range(actual_channels):
                channel_data = image_data[:, c*X_size:(c+1)*X_size]
                if channel_mode == 0:
                    sequences[i, c] = channel_data  # (batch, channels, height, width)形式
                else:
                    # カラー画像の場合は最初のチャネルのみ使用
                    if c == 0:
                        sequences[i] = channel_data  # (batch, height, width)形式
    
    print(f"生成されたデータの形状: {sequences.shape}")
    if channel_mode == 0:
        print("形状: (batch_size, channels, height, width)")
    else:
        print("形状: (batch_size, height, width)")
    
    return sequences
##########################################################################
# シーケンスを作成する関数
def create_sequences(input_data, sequence_length):
    num_samples, num_features = input_data.shape
    sequences = np.zeros((num_samples - sequence_length + 1, sequence_length, num_features))

    for i in range(num_samples - sequence_length + 1):
        sequences[i] = input_data[i:i+sequence_length]

    return sequences

##########################################################################
def reshape_for_Image(data, num_channels):
    """
    入力データを (バッチサイズ, 高さ, 幅) から (バッチサイズ, チャンネル数, 高さ, 幅) に変換します。
    
    Parameters:
    data (torch.Tensor): 形状が (バッチサイズ, 高さ, 幅) のテンソル
    num_channels (int): チャンネル数。0 or 1 の場合はモノクロ、それ以外はカラー画像として処理。
    
    Returns:
    torch.Tensor: 形状が (バッチサイズ, チャンネル数, 高さ, 幅) のテンソル
    """
    if data.dim() != 3:
        raise ValueError(f"Expected 3D input (バッチサイズ, 高さ, 幅), but got {data.dim()}D input")
    
    batch_size, height, width = data.shape
    
    if num_channels ==0:
        # モノクロ画像の場合
        return data.unsqueeze(1)
    return data
##########################################################################
# ファイルリスト(複数のファイル名一覧)に基づいてデータを読み込む関数
def load_all_files_from_list(file_list, sequence_length, color_channels, target_offset, mode,
                             input_cols_to_skip_left, input_cols_to_skip_right, input_rows_to_skip_top, input_rows_to_extract,
                             target_cols_to_skip_left, target_cols_to_skip_right, target_rows_to_skip_top, target_rows_to_extract):
    """
    ファイルリストから入力データとターゲットデータを読み込み、処理する関数
    
    引数:
    file_list: ファイル情報のリスト（ファイル名、入力シート名、ターゲットシート名を含む）
    sequence_length: シーケンスの長さ（画像の場合は高さ）
    color_channels: カラーチャンネル数（0または1:モノクロ、3:RGB）
    target_offset: ターゲットデータのオフセット
    mode: データ処理モード（0:処理なし、1:画像データ、2:シーケンスデータ）
    その他: スキップする行と列の数
    """
    # 結果を格納するリストを初期化
    all_input_sequences = []
    all_target_sequences = []

    print(f"処理するファイルの総数: {len(file_list)}")

    # ファイルリストを順に処理
    for idx, file_info in enumerate(file_list):
        try:
            print(f"ファイル処理中 {idx + 1}/{len(file_list)}: {file_info['file']}")
            
            # Excelファイルからデータを読み込む
            input_data, target_data = load_excel_file(
                file_info['file'], 
                file_info['input_column'], 
                file_info.get('target_column', None),
                input_cols_to_skip_left, input_cols_to_skip_right, 
                input_rows_to_skip_top, input_rows_to_extract,
                target_cols_to_skip_left, target_cols_to_skip_right, 
                target_rows_to_skip_top, target_rows_to_extract
            )
            
            print(f"読み込んだデータの形状 - 入力: {input_data.shape}, ターゲット: {target_data.shape}")
            
            # データの前処理（シーケンス作成や画像データへの変換）
            input_sequences, target_sequences = create_data(
                input_data, target_data, 
                sequence_length, color_channels, 
                target_offset, mode
            )
            
            print(f"生成されたシーケンスの形状 - 入力: {input_sequences.shape}, ターゲット: {target_sequences.shape}")
            
            # データ型をfloat32に変換（PyTorchで扱えるようにするため）
            input_sequences = input_sequences.astype(np.float32)
            target_sequences = target_sequences.astype(np.float32)
            
            # 処理済みデータをリストに追加
            all_input_sequences.append(input_sequences)
            all_target_sequences.append(target_sequences)

        except Exception as e:
            print(f"ファイル {file_info['file']} の処理中にエラーが発生: {e}")
            continue

    # データが正常に読み込まれたか確認
    if not all_input_sequences or not all_target_sequences:
        print("有効なデータが読み込まれませんでした。")
        return torch.tensor([]), torch.tensor([])

    try:
        # すべてのデータを結合し、float32型に変換
        all_input_sequences = np.vstack(all_input_sequences).astype(np.float32)
        all_target_sequences = np.vstack(all_target_sequences).astype(np.float32)

        print(f"最終的なデータの形状 - 入力: {all_input_sequences.shape}, ターゲット: {all_target_sequences.shape}")

        # NumPy配列からPyTorchテンソルに変換
        input_tensor = torch.tensor(all_input_sequences, dtype=torch.float32)
        target_tensor = torch.tensor(all_target_sequences, dtype=torch.float32)

        return input_tensor, target_tensor

    except Exception as e:
        print(f"最終データ処理中にエラーが発生: {e}")
        print(f"入力シーケンスの型: {type(all_input_sequences)}")
        print(f"ターゲットシーケンスの型: {type(all_target_sequences)}")
        # エラーの詳細情報を表示するため、例外を再送出
        raise
def load_all_files_from_list0(file_list, sequence_length,color_channels, target_offset,mode,
                             input_cols_to_skip_left, input_cols_to_skip_right, input_rows_to_skip_top, input_rows_to_extract,
                             target_cols_to_skip_left, target_cols_to_skip_right, target_rows_to_skip_top, target_rows_to_extract
                             ):
    all_input_sequences = []
    all_target_sequences = []

    for file_info in file_list:
        try:
            input_data, target_data = load_excel_file(file_info['file'], file_info['input_column'], file_info.get('target_column', None),
                                                      input_cols_to_skip_left, input_cols_to_skip_right, input_rows_to_skip_top, input_rows_to_extract,
                                                      target_cols_to_skip_left, target_cols_to_skip_right, target_rows_to_skip_top, target_rows_to_extract)
            
            input_sequences, target_sequences = create_data(input_data, target_data, sequence_length,color_channels, target_offset,mode)
            all_input_sequences.append(input_sequences)
            all_target_sequences.append(target_sequences)
            
            # 使用前にサイズを確認
            print(f"Input sequences shape: {input_sequences.shape}")
            print(f"Target sequences shape: {target_sequences.shape}")

        except Exception as e:
            print(f"Skipping file {file_info['file']} due to error: {e}")
            continue

    all_input_sequences = np.vstack(all_input_sequences)
    all_target_sequences = np.vstack(all_target_sequences)

    return torch.tensor(all_input_sequences, dtype=torch.float32), torch.tensor(all_target_sequences, dtype=torch.float32)

##########################################################################
# シーケンスをシャッフルする関数
def shuffle_data(input_sequences, target_sequences):
    permutation = torch.randperm(input_sequences.size(0))
    return input_sequences[permutation], target_sequences[permutation]

##########################################################################
# データローダーを作成する関数
def create_dataloader(input_tensor, target_tensor, batch_size, shuffle=False):
    dataset = TensorDataset(input_tensor, target_tensor)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

##########################################################################
# データサンプルを表示する関数
# データサンプルを表示する関数（続き）
def print_data_sample(input_tensor, target_tensor, num_samples=5):
    """
    指定された数のサンプルデータを表示する関数。
    
    Parameters:
    - input_tensor: torch.Tensor, 入力データ
    - target_tensor: torch.Tensor, ターゲットデータ
    - num_samples: int, 表示するサンプル数
    """
    num_samples = min(num_samples, input_tensor.shape[0])
    indices = torch.arange(0, num_samples)

    for i, idx in enumerate(indices):
        print(f"\nSample {i+1}:")
        print(f"サンプル {i+1}:")
        print(f"Input sequence:\n{input_tensor[idx]}")
        print(f"入力シーケンス:\n{input_tensor[idx]}")
        print(f"Target:\n{target_tensor[idx]}")
        print(f"ターゲット:\n{target_tensor[idx]}")
