# translation_seq2seq
中英翻译，通过普通 nlp 网络做中英翻译。
## 效果
```python
"""
欢迎使用中英翻译模型, 请输入句子(输入 q 或 quit 退出)
中文: 我喜欢你
英文: I like you.
中文: 回家
英文: Go home with your home.
中文: 你好
英文: Hello!
中文: 你去上学
英文: You go to school.
中文: q
"""
```
## 分支
1. 初始代码: gru实现
2. attention: 增加注意力机制
3. transform: 使用transform模型实现
## 整体目录结构
```python
"""
+---data
|   +---processed
|   |       test.json
|   |       train.json
|   |
|   \---raw
|           cmn.txt
|
+---logs
|
+---models
|       en_vocab.txt
|       model.pt
|       zh_vocab.txt
|
+---src
|   |   config.py
|   |   dataset.py
|   |   evaluate.py
|   |   model.py
|   |   predict.py
|   |   process.py
|   |   tokenizer.py
|   |   train.py
|
\---test
        test_bleu.py
"""
```
