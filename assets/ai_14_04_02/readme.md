# ai_14_04_02 「文の続きを書くAI」と「会話AI」をくらべる

## 目的

日本語の文の続きを書く小さなAI「rinna/japanese-gpt2」を動かし、会話AIとくらべる。ここには、文章を番号に直す道具（トークナイザ）のファイルを置く。

## 内容

- [tokenizer.json](tokenizer.json)：文字のまとまりと番号の対応表
- [tokenizer_config.json](tokenizer_config.json)：区切りの印の設定

ノートブックが自動で取得するので、手で保存する必要はない。xsmall、small、mediumの3つの大きさで、同じファイルを使える。

## 作った理由

[元のモデル](https://huggingface.co/rinna/japanese-gpt2-xsmall)（rinna株式会社、MITライセンス）には、古い形式の `spiece.model`（SentencePiece、Unigram方式）だけが入っている。Colabの `transformers`（5.24.1）でこの形式を直接読むと、`protobuf` の版が合わない問題や、文の区切り方が変わる問題が起きることがある。

そこで、Unigram方式のまま `tokenizer.json` に変換した。元の `spiece.model`（英字は小文字にそろえる）と2,416件の文で比べ、2,415件が一致した。残る1件は、`'#` のような未知の記号の扱いだけが違う。
