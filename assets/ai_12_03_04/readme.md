# ai_12_03_04 GPT-SoVITSで声をまねる

## 目的

数秒の声をまねさせる「利用編（04A）」と、追加学習をする「学習編（04B）」で使う声を置く。

## 内容

- [sample_a_jvnv_f1.wav](sample_a_jvnv_f1.wav)：声の見本A（JVNVのF1、女性）。04Aで使う
- [sample_b_jvnv_m1.wav](sample_b_jvnv_m1.wav)：声の見本B（JVNVのM1、男性）。見本Aと同じ文章。04Aで使う
- [voice_data_jvnv_f1.zip](voice_data_jvnv_f1.zip)：追加学習用のデータ（JVNVのF1。学習18本、見本1本、本物1本）。04Bで使う

ノートブックが自動で取得するので、手で保存する必要はない。

04Aの第5章で使う追加学習済みのモデル（241 MB）は、大きいため [GPT-SoVITSのRelease](https://github.com/dhag/GPT-SoVITS/releases/tag/lesson-1) に置いている。

## ZIPの形式

`texts.csv`（file, text, role）と、録音のWAVファイルが入っている。role は「学習」「見本」「本物」のどれか。付録（04C）で作るZIPも同じ形である。

## 出典とライセンス

[JVNVコーパス](https://sites.google.com/site/shinnosuketakamichi/research-topics/jvnv_corpus)（Detai Xin, Junfeng Jiang, Shinnosuke Takamichi, Yuki Saito, Akiko Aizawa, Hiroshi Saruwatari）の、[笑い声などを除いた版](https://huggingface.co/datasets/litagin/jvnv_corpus_v1_no_nv)から選び、1チャンネル・32,000 Hzに変換した。ライセンスは [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/deed.ja)。
