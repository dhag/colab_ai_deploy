# ai_09_02 CNNで手書き数字を分類する（MNIST）

## 目的

エクセルに入っている手書き数字の画像データをCNNに学習させ、0〜9に分類する。

## 内容

- [mnistTestByCNN.zip](mnistTestByCNN.zip)

ZIPには次のファイルが入っている。

| ファイル | 内容 |
|---|---|
| `mnist.xlsx` | 手書き数字1,000枚。`Sheet1` は画像（1枚につき28行×28列の明るさ）、`Sheet2` は正解。どちらも1列目は、何の数字か |
| `hyperparameters.xlsx` | 学習の設定。`learning_rate` などを変えられる |
| `main.py` | 学習と予測を行うプログラム。CNNと学習の部分に説明のコメントが付いている |
| `hag/` | エクセルから設定とデータを読むローダー |
| `MNISTtoExcelConverter.py` | MNISTから `mnist.xlsx` の形のデータを作るプログラム |
| `requirements.txt` | 使うライブラリの一覧 |

[実習ノートブック](../../ai_09_02_CNN_MNist.ipynb)
