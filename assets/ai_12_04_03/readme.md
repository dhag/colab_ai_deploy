# ai_12_04_03 LoRAで会話AIを追加学習

## 目的

小さな日本語の会話AI「Sarashina2.2（0.5B）」に、LoRAで口調を教える。ここには、文章を番号に直す道具（トークナイザ）のファイルを置く。

## 内容

- [tokenizer.json](tokenizer.json)：文字のまとまりと番号の対応表
- [tokenizer_config.json](tokenizer_config.json)：区切りの印と、会話の書き方の設定
- [LICENSE](LICENSE)：元のモデルのライセンス（MIT）

ノートブックが自動で取得するので、手で保存する必要はない。

## 作った理由

[元のモデル](https://huggingface.co/sbintuitions/sarashina2.2-0.5b-instruct-v0.1)には、古い形式の `tokenizer.model`（SentencePiece、Unigram方式）だけが入っている。Colabの `transformers`（5.24.1）で直接読むと、次の問題が起きる。

- `protobuf` の版が合わず、`Error parsing line` で止まる
- 版を合わせて読めても、BPE方式に変換されるため、文の区切り方が元と変わる

そこで、Unigram方式のまま `tokenizer.json` に変換した。元の `tokenizer.model` と2,642件の文で比べ、2,641件が一致した。残る1件は、点数が同じ区切り方が2通りある連続した空白である。
