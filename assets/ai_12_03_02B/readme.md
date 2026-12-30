# ai_12_03_02B Style-Bert-VITS2による音声合成

## 目的

学習済みの音声モデルを使って、入力した文章を音声に変換する。

## 内容

音声モデルは、実行時に Hugging Face から取得する。標準は `amitaro`、追加モデルは `jvnv-F1-jp`、`jvnv-M1-jp`、`koharune-ami`、`Tsukimiyama_Suma`、`Tobu_Yunomaru`（1つ約250 MB）である。モデルのクレジットと利用条件は、ノートブック末尾の「参考資料と利用条件」に記載している。

[実習ノートブック](../../ai_12_03_02B_Style_Bert_VIT2.ipynb)
